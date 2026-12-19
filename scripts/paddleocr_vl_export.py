"""Isolated CPU export and reference workers for the one-image PaddleOCR-VL route."""
import hashlib
import json
from pathlib import Path
import sys

import litert_torch  # load the converter before Transformers
import torch
from torch import nn
from safetensors import safe_open

import ocr_check
from paddleocr_vl_route import CACHE, LIMIT, PREFILLS, TEXT, canonical


def weights(snapshot, settings, vision):
    result = {}
    for shard in settings["weights"]:
        with safe_open(snapshot / shard, framework="pt", device="cpu") as f:
            for name in f.keys():
                key = canonical(name)
                if ".head." in key or ".packing_position_embedding." in key:
                    continue
                if key.startswith(("visual.", "mlp_AR.")) == vision:
                    result[key] = f.get_tensor(name).float()
    if not vision and "lm_head.weight" not in result:
        result["lm_head.weight"] = result["model.embed_tokens.weight"]
    return result


class PageRotary(nn.Module):
    """Linear KV addresses index the source model's temporal, row and column frequencies."""

    def __init__(self, inv_freq):
        super().__init__()
        pos = torch.arange(CACHE)
        offset = pos - 5
        axes = []
        for coord, width in ((torch.zeros_like(pos), 16), (offset // 20, 24), (offset % 20, 24)):
            axis = torch.where(offset < 0, pos, torch.where(offset < 400, coord + 5, pos - 380))
            axes.append(axis[:, None].expand(-1, width))
        self.register_buffer("angles", torch.cat(axes, 1).float() * inv_freq)

    def forward(self, x, position_ids):
        angles = torch.index_select(self.angles, 0, position_ids.flatten()).unsqueeze(0)
        both = torch.cat((angles, angles), dim=-1)
        return both.cos(), both.sin()


def decoder(snapshot, work, settings):
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    from quantizer_compat import export_bundle, fp16_recipe

    state = weights(snapshot, settings, False)
    config = LlamaConfig(**TEXT, vocab_size=state["lm_head.weight"].shape[0], rope_theta=500000.,
                         tie_word_embeddings=False, max_position_embeddings=131072,
                         architectures=["LlamaForCausalLM"])
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    model.load_state_dict(state, assign=True, strict=True)
    rotary = PageRotary(LlamaRotaryEmbedding(config).inv_freq)
    model.model.rotary_emb = rotary
    (work / "angles.sha256").write_text(
        hashlib.sha256(rotary.angles.numpy().tobytes()).hexdigest(), encoding="utf-8", newline="\n")
    recipe = work / "fp16.json"
    recipe.write_text(json.dumps(fp16_recipe()), encoding="utf-8", newline="\n")
    plan = export_bundle(model=model.eval(), output_dir=str(work), quantization_recipe=str(recipe),
                         cache_length=CACHE, prefill_lengths=PREFILLS, externalize_embedder=True,
                         single_token_embedder=True, bundle_litert_lm=False, keep_temporary_files=False,
                         apply_gpu_composites=True, use_rope_composite=False, use_sdpa_composite=False,
                         use_jinja_template=False, trust_remote_code=False)
    for part, path in (("model", plan.artifacts.prefill_decode_model_path),
                       ("embedder", plan.artifacts.embedder_model_path)):
        if not path or Path(path).stat().st_size == 0 or Path(path) == work / f"{part}.tflite":
            raise ValueError(f"missing quantized {part}")
        (work / f"{part}.tflite").unlink(missing_ok=True)
        Path(path).replace(work / f"{part}_quantized.tflite")


class Encoder(nn.Module):
    """Specialize the NaViT tower to a single raster, without dynamic sequence splits."""

    def __init__(self, tower):
        super().__init__()
        from transformers.vision_utils import get_vision_bilinear_indices_and_weights
        from transformers.models.paddleocr_vl.modeling_paddleocr_vl import PaddleOCRVisionRotaryEmbedding

        emb = tower.embeddings
        self.patch = emb.patch_embedding
        self.layers = tower.encoder.layers
        self.post_ln = tower.post_layernorm
        indices, coeff = get_vision_bilinear_indices_and_weights(
            torch.tensor([[1, 40, 40]]), num_grid_per_side=emb.num_grid_per_side, spatial_merge_size=1)
        pe = (emb.position_embedding(indices) * coeff[:, :, None]).sum(0).detach()
        self.register_buffer("positions", pe)
        ids = torch.arange(1600)
        angles = PaddleOCRVisionRotaryEmbedding(36)(torch.stack([ids // 40, ids % 40], 1)).repeat(1, 2)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    @staticmethod
    def normalize(x, layer):
        # Scale before multiplying by the input-dependent inverse deviation.
        # Otherwise LiteRT folds gamma into the next projection, enlarging
        # the range seen by the per-channel int8 quantizer.
        centered = x - x.mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + layer.eps)
        return (centered * layer.weight) * inv_std + layer.bias

    def forward(self, images):
        from transformers.models.paddleocr_vl.modeling_paddleocr_vl import apply_rotary_pos_emb_vision
        patches = self.patch((images * 2 - 1).permute(0, 3, 1, 2))
        h = patches.flatten(2).transpose(1, 2).squeeze(0) + self.positions
        for layer in self.layers:
            a = layer.self_attn
            x = self.normalize(h, layer.layer_norm1)
            q, k, v = (proj(x).reshape(1600, 16, 72) for proj in (a.q_proj, a.k_proj, a.v_proj))
            q, k = apply_rotary_pos_emb_vision(q, k, self.cos, self.sin)
            scores = (q.transpose(0, 1) @ k.permute(1, 2, 0)) * a.scaling
            context = scores.softmax(-1) @ v.transpose(0, 1)
            h = h + a.out_proj(context.transpose(0, 1).reshape(1600, 1152))
            h = h + layer.mlp(self.normalize(h, layer.layer_norm2))
        return self.post_ln(h).unsqueeze(0)


class Adapter(nn.Module):
    def __init__(self, projector):
        super().__init__()
        self.p = projector

    def forward(self, features):
        f = self.p.pre_norm(features).reshape(1, 40, 40, 1152)
        merged = torch.cat([f[:, i::2, j::2, :] for i in range(2) for j in range(2)], dim=-1)
        return self.p.linear_2(self.p.act(self.p.linear_1(merged.reshape(1, 400, 4608))))


def configuration(snapshot):
    from transformers import PaddleOCRVLConfig
    cfg = PaddleOCRVLConfig.from_dict(json.loads((snapshot / "config.json").read_text(encoding="utf-8")))
    cfg.tie_word_embeddings = cfg.text_config.tie_word_embeddings = False
    # An out-of-range padding sentinel cannot be used as an embedding index.
    # No row is padded and generate receives the full attention mask.
    pad = cfg.text_config.pad_token_id
    if pad is not None and not 0 <= pad < cfg.text_config.vocab_size:
        cfg.text_config.pad_token_id = None
    cfg.text_config.use_cache = True
    cfg.use_cache = True
    return cfg


def vision(snapshot, work, settings):
    from transformers.models.paddleocr_vl.modeling_paddleocr_vl import PaddleOCRVisionModel, PaddleOCRProjector
    from quantizer_compat import Quantizer, recipe
    from ai_edge_litert.interpreter import Interpreter

    cfg = configuration(snapshot)
    with torch.device("meta"):
        source = nn.Module()
        source.visual = PaddleOCRVisionModel(cfg.vision_config)
        source.mlp_AR = PaddleOCRProjector(cfg)
    source.load_state_dict(weights(snapshot, settings, True), assign=True, strict=True)
    for name, module, shape in (("adapter", Adapter(source.mlp_AR), (1, 1600, 1152)),
                                ("encoder", Encoder(source.visual.vision_model), (1, 560, 560, 3))):
        raw, dst = work / f"{name}.tflite", work / f"{name}_int8.tflite"
        litert_torch.convert(module.eval(), (torch.zeros(shape),)).export(str(raw))
        # Preserve activations in float. Dynamic per-token quantization can
        # flip close OCR token choices even with an fp16 text decoder.
        qt = Quantizer(str(raw), recipe.weight_only_wi8_afp32())
        qt.quantize().export_model(str(dst))
        graph = Interpreter(model_path=str(dst))
        if not any(t["dtype"].__name__ == "int8" for t in graph.get_tensor_details()):
            raise ValueError(f"no int8 tensors in {name}")
        raw.unlink()


def reference(snapshot, work, settings):
    import numpy as np
    from PIL import Image
    from tokenizers import Tokenizer
    from transformers import PaddleOCRVLForConditionalGeneration

    torch.set_num_threads(4)
    cfg = configuration(snapshot)
    model = PaddleOCRVLForConditionalGeneration(cfg).float().eval()
    state = {}
    for vision_part in (True, False):
        for k, v in weights(snapshot, settings, vision_part).items():
            key = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
            if k.startswith("visual."):
                key = "model." + k
            state[key.replace("mlp_AR.", "model.projector.")] = v
    model.load_state_dict(state, strict=True, assign=True)
    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))

    @torch.inference_mode()
    def generate(row):
        with Image.open(ocr_check.ROOT / row["file"]) as image:
            if image.mode != "RGB" or image.size != (560, 560):
                raise ValueError("expected 560 x 560 RGB page")
            rgb = np.asarray(image)
        # fast_vlm feeds the same-size RGB bytes scaled by a float32 reciprocal.
        raster = torch.from_numpy(rgb * np.float32(1 / 255)) * 2 - 1
        patches = raster.reshape(40, 14, 40, 14, 3).permute(0, 2, 4, 1, 3).reshape(1600, 3, 14, 14)
        ids = torch.tensor([settings["ids"][row["prompt"]]])
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=patches,
                                image_grid_thw=torch.tensor([[1, 40, 40]]),
                                mm_token_type_ids=(ids == cfg.image_token_id).long(),
                                do_sample=False, num_beams=1, use_cache=True, max_new_tokens=LIMIT + 1,
                                return_dict_in_generate=False, eos_token_id=settings["stops"],
                                pad_token_id=cfg.text_config.pad_token_id)
        sampled = output[0, ids.shape[1]:].tolist()
        reply = sampled[:LIMIT]
        ended = reply[-1] in settings["stops"]
        text = tok.decode(reply[:-1] if ended else reply, skip_special_tokens=False)
        return dict(text=text, tokens=len(reply), finish="stop" if ended else "length",
                    stop_id=reply[-1] if ended else None, finish_source="token_ids", sampled_tokens=len(sampled),
                    patch_sha256=hashlib.sha256(patches.numpy().tobytes()).hexdigest())

    pages = list(ocr_check.fixtures(settings["languages"]))
    # Schedule the probe before generation. It must never inherit an OCR reply.
    pages.extend(dict(row, prompt=ocr_check.TABLE) for row in pages.copy() if row["file"] == "table.png")
    for row in pages:
        if "error" not in row:
            try:
                row["original"] = generate(row)
            except Exception as exc:
                row["error"] = f"reference: {exc!r}"
                ocr_check.log_reply("Reference error", row["file"], exc)
            else:
                ocr_check.log_reply(row["file"], row["prompt"], row["original"])
        (work / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    stage, source, output = sys.argv[1:]
    folder = Path(output)
    workers = {"reference": reference, "decoder": decoder, "vision": vision}
    workers[stage](Path(source), folder, json.loads((folder / "settings.json").read_text(encoding="utf-8")))
