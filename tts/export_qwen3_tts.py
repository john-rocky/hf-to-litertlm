"""The TTS route's export: a Qwen3-TTS 12 Hz checkpoint folder -> the LiteRT graphs and host tables of a release.

    python tts/export_qwen3_tts.py <checkpoint dir> <out dir> [--recipe int4|int8|fp32] [--cache 1024]

<checkpoint dir> is a Qwen3-TTS 12 Hz checkpoint as transformers saves it (config.json with model_type qwen3_tts,
model.safetensors, speech_tokenizer/, vocab.json, merges.txt, tokenizer_config.json); scripts/tts_route.py writes a
merged one for adapter repos. Every size comes from config.json, so the 0.6B and the 1.7B checkpoints take the same
code (qwen3tts_work/ holds the hand-made 0.6B scripts this generalizes):

  talker/model.tflite (+ talker/model_quantized.tflite with --recipe int8 / int4)
      the talker transformer saved as a Qwen3ForCausalLM checkpoint and exported by litert-torch in float32
      (prefill_32 and decode, the embedder outside the graph: the host adds the 16 codebook embeddings and the text
      track), then quantized by the LiteRT quantizer. The output projection stays float32. The 1.7B CustomVoice
      int4 form uses weight-only int4 and float activations for the first attention key projection. Its
      multimodal RoPE gets the same position on all three streams, so it is plain RoPE. lm_head =
      [codec_head; identity] so decode's logits also carry the last hidden state, which seeds the code predictor
      (the identity's off-diagonal is 1e-6: blockwise int4 rejects all-zero blocks).
  mtp.tflite
      the residual-code predictor (num_hidden_layers x num_code_groups steps) unrolled in one graph with in-graph
      argmax and table gather (qwen3tts_work/export_mtp_folded.py's form), with small_to_mtp_projection when the
      talker is wider than the predictor (1.7B: 2048 -> 1024)
  codec_partA_T200.tflite, codec_partB_T64.tflite
      the 12 Hz codec decoder in two graphs: codes -> hidden (RVQ + its transformer, 200 frames a call with 136 of
      left context) and hidden -> 24 kHz PCM (the convnet, 64 frames a call with 8 of left context)
  tables/   codec_embedding_fp32.npy, text_projection_fp32.npz, text_embedding_fp16.npy, mtp_embeddings_fp16.npy
  tokenizer.json, qwen3_tts_litert.json (sizes, token ids, file names: what tts/qwen3_tts_runner.py reads)

Writes export.json (shapes, checks, seconds). Exit 0 done, 1 a check failed, 2 unsupported checkpoint, 3 raised.
"""
import argparse
import copy
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
INT4_RECIPE = REPO_ROOT / "recipes" / "qwen3_int4_block32_octav.json"  # convert.py's --recipe int4 file
# The codec's two halves take different windows (measured on 199-frame greedy runs of Qwen3-TTS-12Hz-0.6B-Base,
# chunked vs one-shot decode, the lowest correlation of four sentences): the whole decoder in one window of 64
# frames with 25 of context gave 0.970, 128 / 72 gave 0.9992, 200 / 136 gave 1.000000; the convnet half (B) alone
# on one-shot hidden states gave 1.000000 with 8 frames of context. The transformer half (A, a 72-frame sliding
# window over 8 layers) is what needs the long window.
CODEC_A = (200, 136)  # frames a call, frames of left context
CODEC_B = (64, 8)
PREFILL = 32
RUNNER_FORMAT = 1


def log(msg):
    print(msg, flush=True)


def load_config(src):
    cfg = json.loads((src / "config.json").read_text())
    why = []
    if cfg.get("model_type") != "qwen3_tts":
        why.append(f"model_type {cfg.get('model_type')!r} is not qwen3_tts")
    if cfg.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz":
        why.append(f"tokenizer_type {cfg.get('tokenizer_type')!r}: the export reads the 12 Hz codec only")
    tc = cfg.get("talker_config") or {}
    cp = tc.get("code_predictor_config") or {}
    if not tc or not cp:
        why.append("config.json has no talker_config.code_predictor_config")
    return cfg, tc, cp, why


# ---------------------------------------------------------------- talker
def write_talker_llm(src, cfg, tc, dst):
    """The talker as a standard Qwen3ForCausalLM checkpoint (what litert-torch's export reads)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    hid, voc = tc["hidden_size"], tc["vocab_size"]
    dst.mkdir(parents=True, exist_ok=True)
    out = {}
    with safe_open(str(src / "model.safetensors"), framework="pt") as r:
        for key in r.keys():
            if not key.startswith("talker.model.") and key != "talker.codec_head.weight":
                continue
            if key.startswith("talker.model.text_embedding"):
                continue  # the text track is added on the host
            t = r.get_tensor(key).to(torch.float32)
            if key == "talker.model.codec_embedding.weight":
                out["model.embed_tokens.weight"] = torch.cat([t, torch.zeros(hid, hid)], 0)
            elif key == "talker.codec_head.weight":
                eye = torch.eye(hid)
                out["lm_head.weight"] = torch.cat([t, eye + 1e-6 * (1.0 - eye)], 0)
            else:
                out[key.replace("talker.model.", "model.")] = t
    save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
    llm_cfg = {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "attention_bias": bool(tc.get("attention_bias", False)), "attention_dropout": 0.0,
        "bos_token_id": tc["codec_bos_id"], "eos_token_id": tc["codec_eos_token_id"],
        "head_dim": tc["head_dim"], "hidden_act": tc.get("hidden_act", "silu"), "hidden_size": hid,
        "initializer_range": 0.02, "intermediate_size": tc["intermediate_size"],
        "max_position_embeddings": tc.get("max_position_embeddings", 32768),
        "max_window_layers": tc["num_hidden_layers"], "num_attention_heads": tc["num_attention_heads"],
        "num_hidden_layers": tc["num_hidden_layers"], "num_key_value_heads": tc["num_key_value_heads"],
        "rms_norm_eps": tc["rms_norm_eps"], "rope_scaling": None, "rope_theta": tc["rope_theta"],
        "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "float32", "use_cache": True,
        "vocab_size": voc + hid,
    }
    (dst / "config.json").write_text(json.dumps(llm_cfg, indent=1))
    (dst / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": tc["codec_bos_id"], "eos_token_id": tc["codec_eos_token_id"]}))
    for name in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    return llm_cfg


def rope_check(tc):
    """The talker's multimodal RoPE equals plain RoPE only when its three sections cover head_dim / 2."""
    rs = tc.get("rope_scaling") or {}
    sec = rs.get("mrope_section")
    if sec is not None and sum(sec) != tc["head_dim"] // 2:
        return f"talker mrope_section {sec} does not cover head_dim/2 = {tc['head_dim'] // 2}"
    return None


def talker_recipe(recipe, cfg=None):
    """Keep the joint codec-logit and hidden-state readout in float32."""
    from quantizer_compat import recipe as recipe_lib

    rec = (copy.deepcopy(recipe_lib.dynamic_wi8_afp32()) if recipe == "int8"
           else json.loads(INT4_RECIPE.read_text()))
    # litert-torch names the decode signature's output projection decode_logits_output
    rec.append({"regex": ".*logits.*", "operation": "FULLY_CONNECTED", "algorithm_key": "no_quantize"})
    if (recipe == "int4" and cfg and cfg.get("tts_model_type") == "custom_voice"
            and cfg.get("tts_model_size") == "1b7"):
        # Keep float activations at the first key projection, where the CPU paths first diverge.
        rec.append(dict(recipe_lib.weight_only_wi4_afp32()[0], regex=r"Qwen3DecoderLayer_0/[^;]*Linear_k_proj",
                        operation="FULLY_CONNECTED"))
    return rec


def export_talker(llm_dir, out, recipe, cache, cfg=None):
    from quantizer_compat import export_bundle as export

    out.mkdir(parents=True, exist_ok=True)
    export(model=str(llm_dir), output_dir=str(out), quantization_recipe=None, externalize_embedder=True,
           single_token_embedder=True, cache_length=cache, prefill_lengths=[PREFILL], bundle_litert_lm=False,
           keep_temporary_files=True, use_jinja_template=False)
    for p in out.glob("embedder*.tflite"):
        p.unlink()  # the host keeps the codec embedding table itself
    if recipe != "fp32":
        from quantizer_compat import Quantizer
        qt = Quantizer(str(out / "model.tflite"))
        qt.load_quantization_recipe(talker_recipe(recipe, cfg))
        qt.quantize().export_model(str(out / "model_quantized.tflite"), overwrite=True)
    files = sorted(p.name for p in out.glob("*.tflite"))
    log(f"talker files: {files}")
    return files


# ---------------------------------------------------------------- code predictor (MTP)
def build_mtp(src, cfg, tc, cp):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open

    if __package__:
        from .mtp_ops import book_argmax
    else:
        from mtp_ops import book_argmax

    L, H, KV, HD = cp["num_hidden_layers"], cp["num_attention_heads"], cp["num_key_value_heads"], cp["head_dim"]
    V, STEPS = cp["vocab_size"], tc["num_code_groups"]
    TH, CH = tc["hidden_size"], cp["hidden_size"]
    EPS, THETA = cp["rms_norm_eps"], cp["rope_theta"]
    pre = "talker.code_predictor."
    w, heads, tables = {}, [], []
    with safe_open(str(src / "model.safetensors"), framework="pt") as r:
        keys = set(r.keys())
        for k in keys:
            if k.startswith(pre + "model.layers.") or k == pre + "model.norm.weight":
                w[k[len(pre + "model."):]] = r.get_tensor(k).to(torch.float32)
        for i in range(STEPS - 1):
            heads.append(r.get_tensor(f"{pre}lm_head.{i}.weight").to(torch.float32))
            tables.append(r.get_tensor(f"{pre}model.codec_embedding.{i}.weight").to(torch.float32))
        proj = None
        if pre + "small_to_mtp_projection.weight" in keys:
            proj = (r.get_tensor(pre + "small_to_mtp_projection.weight").to(torch.float32),
                    r.get_tensor(pre + "small_to_mtp_projection.bias").to(torch.float32))
    if proj is None and TH != CH:
        raise ValueError(f"talker hidden {TH} != predictor hidden {CH} and no small_to_mtp_projection")
    heads, tables = torch.stack(heads), torch.stack(tables)  # [15,V,CH], [15,V,TH]

    def rms(x, wt):
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(v + EPS)) * wt

    def rot_half(x):
        a, b = x[..., : HD // 2], x[..., HD // 2:]
        return torch.cat((-b, a), dim=-1)

    def repeat_kv(cache):
        # Duplicate each head's contiguous [time, head_dim] block.
        if H == KV:
            return cache
        blocks = cache.reshape(KV, -1)
        return torch.cat([blocks] * (H // KV), dim=-1).reshape(1, H, -1, HD)

    class MTPFolded(nn.Module):
        """past_hidden [1,1,TH], cb0_embed [1,1,TH], noise [S-1,V] -> codes [S-1] int32, logits [S-1,V]."""

        def __init__(self):
            super().__init__()
            for k, t in w.items():
                self.register_buffer(k.replace(".", "_"), t, persistent=False)
            self.register_buffer("heads", heads, persistent=False)
            self.register_buffer("tables", tables, persistent=False)
            if proj is not None:
                self.register_buffer("proj_w", proj[0], persistent=False)
                self.register_buffer("proj_b", proj[1], persistent=False)
            inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
            ang = torch.arange(STEPS, dtype=torch.float32).reshape(-1, 1) * inv
            emb = torch.cat((ang, ang), dim=-1)
            self.register_buffer("cos_t", emb.cos().reshape(STEPS, 1, 1, 1, HD), persistent=False)
            self.register_buffer("sin_t", emb.sin().reshape(STEPS, 1, 1, 1, HD), persistent=False)

        def _proj(self, e):
            return F.linear(e, self.proj_w, self.proj_b) if proj is not None else e

        def _step(self, x, t, ks, vs):
            cos, sin = self.cos_t[t], self.sin_t[t]
            for i in range(L):
                g = lambda n: getattr(self, f"layers_{i}_{n}")  # noqa: E731
                h = rms(x, g("input_layernorm_weight"))
                q = F.linear(h, g("self_attn_q_proj_weight")).view(1, 1, H, HD)
                k = F.linear(h, g("self_attn_k_proj_weight")).view(1, 1, KV, HD)
                v = F.linear(h, g("self_attn_v_proj_weight")).view(1, 1, KV, HD)
                q = rms(q, g("self_attn_q_norm_weight")).transpose(1, 2)
                k = rms(k, g("self_attn_k_norm_weight")).transpose(1, 2)
                v = v.transpose(1, 2)
                q = q * cos + rot_half(q) * sin
                k = k * cos + rot_half(k) * sin
                kc = k if ks[i] is None else torch.cat((ks[i], k), dim=2)
                vc = v if vs[i] is None else torch.cat((vs[i], v), dim=2)
                ks[i], vs[i] = kc, vc
                # With only the first key, softmax is exactly one.
                vr = repeat_kv(vc)
                if t == 0:
                    o = vr
                else:
                    kr = repeat_kv(kc)
                    att = (torch.matmul(q, kr.transpose(2, 3)) * (HD ** -0.5)).softmax(dim=-1)
                    o = torch.matmul(att, vr)
                o = o.transpose(1, 2).reshape(1, 1, H * HD)
                x = x + F.linear(o, g("self_attn_o_proj_weight"))
                h2 = rms(x, g("post_attention_layernorm_weight"))
                x = x + F.linear(F.silu(F.linear(h2, g("mlp_gate_proj_weight"))) *
                                 F.linear(h2, g("mlp_up_proj_weight")), g("mlp_down_proj_weight"))
            return rms(x, self.norm_weight)

        def forward(self, past_hidden, cb0_embed, noise):
            ks, vs = [None] * L, [None] * L
            codes, logits_seq = [], []
            embed = past_hidden
            for t in range(STEPS):
                hidden = self._step(self._proj(embed), t, ks, vs)
                if t == 0:
                    embed = cb0_embed
                    continue
                head = t - 1
                logits = F.linear(hidden, self.heads[head]).reshape(V)
                logits_seq.append(logits)
                code = book_argmax((logits + noise[head]).reshape(1, V))
                codes.append(code)
                if t < STEPS - 1:
                    # ML Drift can share float32 FC weights with this axis-zero GATHER.
                    embed = torch.ops.tfl.gather(self.tables[head], code, 0).reshape(1, 1, TH)
            return torch.cat(codes), torch.stack(logits_seq)

    return MTPFolded().eval(), tables, (TH, V, STEPS)


def export_mtp(model, dims, out_path, checks):
    import torch
    import litert_torch
    from ai_edge_litert.interpreter import Interpreter

    TH, V, STEPS = dims
    sample = (torch.zeros(1, 1, TH), torch.zeros(1, 1, TH), torch.zeros(STEPS - 1, V))
    litert_torch.convert(model, sample).export(str(out_path))
    sig = Interpreter(model_path=str(out_path), num_threads=4).get_signature_runner()
    g = torch.Generator().manual_seed(0)
    exact, worst = 0, 0.0
    zero = np.zeros((STEPS - 1, V), np.float32)
    for _ in range(3):
        ph = (torch.randn(1, 1, TH, generator=g) * 0.5).numpy()
        ce = (torch.randn(1, 1, TH, generator=g) * 0.05).numpy()
        with torch.no_grad():
            c_t, l_t = model(torch.tensor(ph), torch.tensor(ce), torch.tensor(zero))
        o = sig(args_0=ph, args_1=ce, args_2=zero)
        exact += int((o["output_0"] == c_t.numpy()).all())
        worst = max(worst, float(np.abs(o["output_1"] - l_t.numpy()).max()))
    checks["mtp_tflite_vs_torch"] = {"inputs": 3, "all_codes_equal": exact, "logits_max_abs_diff": worst}
    log(f"mtp: tflite vs torch {exact}/3 inputs with all {STEPS - 1} codes equal, logits max|d| {worst:.3e}")
    return exact == 3


# ---------------------------------------------------------------- codec
def prepare_codec_for_gpu(path, part):
    """Preserve the codec's CPU arithmetic in LiteRT GPU softmax and channel scaling."""
    from collections import Counter
    from tempfile import TemporaryDirectory

    sys.path.insert(0, str(REPO_ROOT / "tools/gpu_graph"))
    from gpu_graph_retrofit import OP, fb, load_tflite, write_tflite

    model, data_start, size = load_tflite(path)
    graph = model.subgraphs[0]
    codes = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]
    changed = False
    if part == "A":
        scores = {op.inputs[0] for op in graph.operators if codes[op.opcodeIndex] == OP.SOFTMAX}
        mask_terms = {i for op in graph.operators if codes[op.opcodeIndex] == OP.ADD and op.outputs[0] in scores
                      for i in op.inputs}
        for op in graph.operators:
            if codes[op.opcodeIndex] != OP.SELECT_V2 or op.outputs[0] not in mask_terms:
                continue
            predicate, allowed, blocked = (graph.tensors[i] for i in op.inputs)
            if (predicate.type != fb.TensorType.BOOL or len(predicate.shape) != 4
                    or allowed.type != fb.TensorType.FLOAT32 or blocked.type != fb.TensorType.FLOAT32
                    or len(allowed.shape) or len(blocked.shape)):
                continue
            yes, no = (model.buffers[t.buffer].data for t in (allowed, blocked))
            if yes is None or no is None or yes.view("<f4").item() != 0 or not np.isneginf(no.view("<f4").item()):
                continue
            # The first four keys can all be masked. Online softmax subtracts
            # their maximum before it reaches a visible key: -inf - -inf is NaN.
            # Keep SELECT in the graph and give only its false arm a finite value.
            replacement = copy.copy(blocked)
            replacement.buffer = len(model.buffers)
            model.buffers.append(fb.BufferT(data=np.array([-10000], dtype="<f4").view(np.uint8)))
            op.inputs[2] = len(graph.tensors)
            graph.tensors.append(replacement)
            changed = True
    elif part == "B":
        uses = Counter(i for op in graph.operators for i in op.inputs)
        for fc, scale in zip(graph.operators, graph.operators[1:]):
            if codes[fc.opcodeIndex] != OP.FULLY_CONNECTED or codes[scale.opcodeIndex] != OP.MUL:
                continue
            projected, = fc.outputs
            if projected not in scale.inputs or uses[projected] != 1 or projected in graph.outputs:
                continue
            inp, out = graph.tensors[fc.inputs[0]], graph.tensors[projected]
            scaled = graph.tensors[scale.outputs[0]]
            # The converter flattened [1,T,C] to [T,C] for FC, then restored rank
            # by broadcasting in MUL. LiteRT GPU maps the T axis differently at rank two.
            if (len(inp.shape) == 3 and inp.shape[0] == 1 and len(out.shape) == 2
                    and tuple(scaled.shape) == (1, *out.shape) and inp.shape[1] == out.shape[0]):
                fc.builtinOptions.keepNumDims = True
                out.shape = scaled.shape.copy()
                if out.shapeSignature is not None:
                    out.shapeSignature = scaled.shapeSignature
                changed = True
    else:
        raise ValueError(f"unknown codec part {part}")
    if changed:
        with TemporaryDirectory(dir=path.parent) as tmp:
            fixed = Path(tmp) / path.name
            write_tflite(model, path, data_start, size, fixed)
            fixed.replace(path)


def export_codec(src, out, checks):
    import torch
    import litert_torch
    from ai_edge_litert.interpreter import Interpreter

    sys.path.insert(0, str(REPO_ROOT / "qwen3tts_work"))
    from qtok12.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
    from qtok12.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

    st = src / "speech_tokenizer"
    m = Qwen3TTSTokenizerV2Model.from_pretrained(str(st), config=Qwen3TTSTokenizerV2Config.from_pretrained(str(st)),
                                                 torch_dtype=torch.float32).eval()
    dec = m.decoder
    dec.pre_transformer.config.use_cache = False
    rot = dec.pre_transformer.rotary_emb  # transformers 5.x meta loading zeroes inv_freq: recompute it
    dim, theta = dec.pre_transformer.config.head_dim, dec.pre_transformer.config.rope_theta
    with torch.no_grad():
        rot.inv_freq.copy_(1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)))
    rot.attention_scaling = 1.0
    nq = int(dec.config.num_quantizers)

    class PartA(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dec = dec

        def forward(self, codes):
            h = self.dec.quantizer.decode(codes)
            h = self.dec.pre_conv(h).transpose(1, 2)
            h = self.dec.pre_transformer(inputs_embeds=h).last_hidden_state
            return h.permute(0, 2, 1)

    class PartB(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dec = dec

        def forward(self, hidden):
            for blocks in self.dec.upsample:
                for block in blocks:
                    hidden = block(hidden)
            wav = hidden
            for block in self.dec.decoder:
                wav = block(wav)
            return wav.clamp(min=-1, max=1)

    a, b = PartA().eval(), PartB().eval()
    (ta, ca), (tb, cb) = CODEC_A, CODEC_B
    with torch.no_grad():
        hid = a(torch.zeros(1, nq, ta, dtype=torch.int32))
    pa, pb = out / f"codec_partA_T{ta}.tflite", out / f"codec_partB_T{tb}.tflite"
    litert_torch.convert(a, (torch.zeros(1, nq, ta, dtype=torch.int32),)).export(str(pa))
    litert_torch.convert(b, (torch.zeros(1, hid.shape[1], tb),)).export(str(pb))
    prepare_codec_for_gpu(pa, "A")
    prepare_codec_for_gpu(pb, "B")
    ra = Interpreter(model_path=str(pa), num_threads=4).get_signature_runner()
    rb = Interpreter(model_path=str(pb), num_threads=4).get_signature_runner()
    # the runner's chunking (tts/qwen3_tts_runner.py decode) on 300 random frames against one-shot torch decode
    g = torch.Generator().manual_seed(0)
    n = 300
    codes = torch.randint(0, 2048, (1, nq, n), generator=g, dtype=torch.int32)
    with torch.no_grad():
        wav_full = dec(codes).numpy().ravel()
    spf = len(wav_full) // n
    h_all = np.zeros((hid.shape[1], n), np.float32)
    i = 0
    while i < n:
        ctx = min(ca, i)
        j = min(i + ta - ctx, n)
        buf = np.zeros((1, nq, ta), np.int32)
        buf[0, :, : j - i + ctx] = codes.numpy()[0, :, i - ctx: j]
        h = next(iter(ra(args_0=buf).values()))[0]
        h_all[:, i:j] = h[:, ctx: ctx + j - i]
        i = j
    wav, i = [], 0
    while i < n:
        ctx = min(cb, i)
        j = min(i + tb - ctx, n)
        buf = np.zeros((1, hid.shape[1], tb), np.float32)
        buf[0, :, : j - i + ctx] = h_all[:, i - ctx: j]
        w = next(iter(rb(args_0=buf).values())).ravel()
        wav.append(w[ctx * spf: (j - i + ctx) * spf])
        i = j
    wav = np.concatenate(wav)
    c_tfl = float(np.corrcoef(wav, wav_full[: len(wav)])[0, 1])
    checks["codec"] = {"chunked_tflite_vs_one_shot_torch_corr": c_tfl, "frames": n, "num_quantizers": nq,
                       "samples_per_frame": spf, "part_a_window": list(CODEC_A), "part_b_window": list(CODEC_B)}
    log(f"codec: chunked tflite vs one-shot torch on {n} random frames, corr {c_tfl:.6f}")
    return c_tfl > 0.999, int(hid.shape[1]), spf, nq


# ---------------------------------------------------------------- host tables
def write_tables(src, out, mtp_tables):
    import torch
    from safetensors import safe_open

    t = out / "tables"
    t.mkdir(parents=True, exist_ok=True)
    with safe_open(str(src / "model.safetensors"), framework="pt") as r:
        get = lambda k: r.get_tensor(k).to(torch.float32).numpy()  # noqa: E731
        np.save(t / "codec_embedding_fp32.npy", get("talker.model.codec_embedding.weight"))
        np.savez(t / "text_projection_fp32.npz",
                 w1=get("talker.text_projection.linear_fc1.weight"), b1=get("talker.text_projection.linear_fc1.bias"),
                 w2=get("talker.text_projection.linear_fc2.weight"), b2=get("talker.text_projection.linear_fc2.bias"))
        np.save(t / "text_embedding_fp16.npy", get("talker.model.text_embedding.weight").astype(np.float16))
    np.save(t / "mtp_embeddings_fp16.npy", mtp_tables.numpy().astype(np.float16))


def write_tokenizer(src, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(src))
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--recipe", choices=("int4", "int8", "fp32"), default="int4")
    ap.add_argument("--cache", type=int, default=1024)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"src": str(src), "recipe": a.recipe, "cache": a.cache, "checks": {}, "seconds": {}}
    exp_json = out / "export.json"

    def save():
        exp_json.write_text(json.dumps(rec, indent=2))

    cfg, tc, cp, why = load_config(src)
    r = rope_check(tc) if tc else None
    if r:
        why.append(r)
    if why:
        rec["unsupported"] = why
        save()
        print("FAIL export: unsupported: " + "; ".join(why), file=sys.stderr)
        return 2
    ok = True
    t0 = time.time()
    write_talker_llm(src, cfg, tc, out / "talker-llm")
    rec["seconds"]["talker_ckpt"] = round(time.time() - t0, 1)
    t0 = time.time()
    rec["talker_files"] = export_talker(out / "talker-llm", out / "talker", a.recipe, a.cache, cfg)
    rec["seconds"]["talker_export"] = round(time.time() - t0, 1)
    save()
    t0 = time.time()
    mtp, tables, dims = build_mtp(src, cfg, tc, cp)
    ok &= export_mtp(mtp, dims, out / "mtp.tflite", rec["checks"])
    rec["seconds"]["mtp"] = round(time.time() - t0, 1)
    save()
    t0 = time.time()
    c_ok, codec_hidden, spf, nq = export_codec(src, out, rec["checks"])
    ok &= c_ok
    rec["seconds"]["codec"] = round(time.time() - t0, 1)
    t0 = time.time()
    write_tables(src, out, tables)
    write_tokenizer(src, out)
    rec["seconds"]["tables"] = round(time.time() - t0, 1)
    shutil.rmtree(out / "talker-llm", ignore_errors=True)  # 4 bytes a parameter; the tables hold what it had

    talker_q = "talker/model_quantized.tflite" if a.recipe != "fp32" else None
    manifest = {
        "format": RUNNER_FORMAT, "kind": "qwen3_tts_12hz", "recipe": a.recipe,
        "talker": {"fp32": "talker/model.tflite", "quantized": talker_q, "hidden": tc["hidden_size"],
                   "codec_vocab": tc["vocab_size"], "cache": a.cache, "prefill": PREFILL},
        "mtp": {"file": "mtp.tflite", "steps": tc["num_code_groups"], "vocab": cp["vocab_size"]},
        "codec": {"part_a": f"codec_partA_T{CODEC_A[0]}.tflite", "part_b": f"codec_partB_T{CODEC_B[0]}.tflite",
                  "a_frames": CODEC_A[0], "a_context": CODEC_A[1], "b_frames": CODEC_B[0],
                  "b_context": CODEC_B[1], "hidden": codec_hidden, "samples_per_frame": spf,
                  "num_quantizers": nq, "sample_rate": 24000},
        "tables": {"codec_embedding": "tables/codec_embedding_fp32.npy",
                   "text_projection": "tables/text_projection_fp32.npz",
                   "text_embedding": "tables/text_embedding_fp16.npy",
                   "mtp_embeddings": "tables/mtp_embeddings_fp16.npy"},
        "tokenizer": "tokenizer.json",
        "tokens": {k: cfg[k] for k in ("tts_bos_token_id", "tts_eos_token_id", "tts_pad_token_id")},
        "codec_ids": {k: tc[k] for k in ("codec_bos_id", "codec_eos_token_id", "codec_pad_id", "codec_think_id",
                                         "codec_nothink_id", "codec_think_bos_id", "codec_think_eos_id")},
        "languages": tc.get("codec_language_id") or {},
        "speakers": tc.get("spk_id") or {},
        "dialects": tc.get("spk_is_dialect") or {},
        "tts_model_type": cfg.get("tts_model_type"),
        "sampling": {"repetition_penalty": 1.05, "min_new_tokens": 2},
        "voices": {},
    }
    (out / "qwen3_tts_litert.json").write_text(json.dumps(manifest, indent=1))
    rec["manifest"] = "qwen3_tts_litert.json"
    rec["ok"] = bool(ok)
    save()
    log(f"EXPORT_{'DONE' if ok else 'CHECK_FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 — exit 3 = raised, the traceback above
        traceback.print_exc()
        sys.exit(3)
