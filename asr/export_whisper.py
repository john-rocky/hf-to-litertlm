#!/usr/bin/env python3
"""Export a local WhisperForConditionalGeneration snapshot for MediaPipe's stateless Whisper session."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from litert_torch.generative.export_hf.model_ext.whisper.whisper import WhisperEncoder, WhisperDecoder


def metadata(cfg, generation, fe, token_id, decode_tokens):
    """Resolve the English transcription prompt from this tokenizer, including .en and v3 offsets."""
    if cfg.get("architectures") not in (None, ["WhisperForConditionalGeneration"]):
        raise ValueError("expected WhisperForConditionalGeneration")
    mels = cfg.get("num_mel_bins", 80)
    if mels not in (80, 128) or cfg.get("max_source_positions", 1500) != 1500:
        raise ValueError("Whisper needs 80 or 128 mel bins and 1500 source positions")
    if not 5 <= decode_tokens <= cfg.get("max_target_positions", 448):
        raise ValueError("decode buffer outside the checkpoint's position table")
    for key, value in dict(feature_size=mels, sampling_rate=16000, n_fft=400, hop_length=160,
                           nb_max_frames=3000, chunk_length=30, n_samples=480000,
                           padding_value=0, padding_side="right", dither=0).items():
        if fe.get(key, value) != value:
            raise ValueError(f"Whisper feature extractor {key}={fe[key]!r}, expected {value}")

    def control(name, *expected):
        idx = token_id(f"<|{name}|>")
        if idx is None or not 0 <= idx < cfg["vocab_size"]:
            raise ValueError(f"missing or out-of-range Whisper token <|{name}|>")
        if any(i is not None and idx != i for i in expected):
            raise ValueError(f"tokenizer id for <|{name}|> disagrees with checkpoint config")
        return idx

    start = control("startoftranscript", cfg.get("decoder_start_token_id"), generation.get("decoder_start_token_id"))
    stop = control("endoftext", cfg.get("eos_token_id"), generation.get("eos_token_id"))
    prompt = [start]
    # Even the English-only tokenizer has a language table. Its SOT follows GPT-2 EOT (50256).
    if generation.get("is_multilingual", stop != 50256):
        prompt += [control("en", (generation.get("lang_to_id") or {}).get("<|en|>")),
                   control("transcribe", (generation.get("task_to_id") or {}).get("transcribe"))]
    prompt.append(control("notimestamps", generation.get("no_timestamps_token_id")))
    return {"asr_model_type": {"whisper": {}}, "log_mel_spectrogram_config": {"n_mels": mels},
            "decode_start_token_ids": prompt, "decode_stop_token_id": stop, "vocab_size": cfg["vocab_size"]}


class Projection(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, kv):
        return kv[self.index:self.index + 1]


class Encoder(nn.Module):
    """Compute each cross-attention projection once per window, before the stateless decode loop."""

    def __init__(self, model):
        super().__init__()
        self.encoder = WhisperEncoder(model)
        self.projections = nn.ModuleList()
        for layer in model.get_decoder().layers:
            attn = layer.encoder_attn
            self.projections.extend([attn.k_proj, attn.v_proj])
            attn.k_proj = Projection(len(self.projections) - 2)
            attn.v_proj = Projection(len(self.projections) - 1)

    def forward(self, mel):
        hidden, = self.encoder(mel)
        return torch.cat([proj(hidden) for proj in self.projections])


def first_logits(path, features, tokens, mask):
    """Run the exported graph on the same mel tensor as transformers, before logits processors."""
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path), num_threads=4)
    encode = it.get_signature_runner("encode")
    decode = it.get_signature_runner("decode")
    kv = encode(args_0=features.numpy())["output_0"]
    out = decode(args_0=kv, args_1=tokens.numpy(), args_2=mask.numpy())
    return out["output_0"]


def compare(ref, actual):
    diff = actual - ref
    if not np.isfinite(diff).all():
        raise ValueError("non-finite decoder logits")
    return {"max_abs": float(np.abs(diff).max()), "mean_abs": float(np.abs(diff).mean()),
            "reference_top1": int(ref.argmax()), "top1": int(actual.argmax())}


def read_config(snapshot, name):
    path = snapshot / name
    return json.loads(path.read_text()) if path.exists() else {}


@torch.no_grad()
def export(args, rec):
    import litert_torch
    from tokenizers import Tokenizer
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    snap, work, n = args.snapshot, args.work_dir, args.decode_tokens
    fe = read_config(snap, "processor_config.json").get("feature_extractor") or read_config(
        snap, "preprocessor_config.json")
    tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    try:
        if args.input_sec != 30:
            raise ValueError("Whisper requires a 30 second encoder window")
        meta = metadata(read_config(snap, "config.json"), read_config(snap, "generation_config.json"),
                        fe, tok.token_to_id, n)
    except ValueError as exc:
        rec["unsupported"] = [str(exc)]
        print("UNSUPPORTED:", exc, file=sys.stderr)
        return 2
    rec["speech2text_metadata"] = meta
    mels = meta["log_mel_spectrogram_config"]["n_mels"]
    rec["front_end"] = {"feature_size": mels, "sampling_rate": 16000, "n_fft": 400, "hop_length": 160}
    model, info = WhisperForConditionalGeneration.from_pretrained(
        snap, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        rec["unsupported"] = ["missing or mismatched Whisper weights"]
        return 2
    model.eval()
    model.config.use_cache = False
    if args.clip_npy:
        features = WhisperFeatureExtractor(feature_size=mels)(
            np.load(args.clip_npy), sampling_rate=16000, return_tensors="pt").input_features
    else:
        features = torch.randn(1, mels, 3000, generator=torch.Generator().manual_seed(0))
    prompt = torch.tensor([meta["decode_start_token_ids"]], dtype=torch.int32)
    pos = prompt.shape[1] - 1
    ref = model(input_features=features, decoder_input_ids=prompt).logits[0, pos].numpy().copy()

    enc = Encoder(model).eval()
    dec = WhisperDecoder(model).eval()
    kv = enc(features)
    tokens = torch.zeros(1, n, dtype=torch.int32)
    tokens[:, :pos + 1] = prompt
    mask = torch.triu(torch.full((1, 1, n, n), -1e9), 1)
    rec["shapes"] = {"mel": list(features.shape), "cross_kv": list(kv.shape), "tokens": list(tokens.shape),
                     "causal_mask": list(mask.shape), "logits": [1, n, meta["vocab_size"]]}
    t0 = time.monotonic()
    conv = litert_torch.signature("encode", enc, (features,)).signature("decode", dec, (kv, tokens, mask))
    fp = work / "asr_model_float32.tflite"
    conv.convert().export(str(fp))
    rec["convert_s"] = round(time.monotonic() - t0, 1)
    rec["quantization_recipe"] = "none"
    paths = {"float32": fp}
    if args.recipe != "float32":
        from litert_torch.generative.export_hf.core.export_lib import quantize_model
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import convert
        t0 = time.monotonic()
        if args.recipe == "int4":
            convert.install_int4_scale_floor(rec)
        recipe = convert.RECIPES[args.recipe]
        rec["quantization_recipe"] = Path(recipe).name
        paths[args.recipe] = work / f"asr_model_{args.recipe}.tflite"
        Path(quantize_model(str(fp), recipe)).replace(paths[args.recipe])
        rec["quantize_s"] = round(time.monotonic() - t0, 1)

    for tag, path in paths.items():
        logits = first_logits(path, features, tokens, mask)
        if list(logits.shape) != rec["shapes"]["logits"]:
            raise ValueError(f"unexpected {tag} decoder shape {logits.shape}")
        rec["checks"][tag] = compare(ref, logits[0, pos])
        print(tag, rec["checks"][tag], flush=True)
    (work / "speech2text_metadata.json").write_text(json.dumps(meta, indent=2))
    return int(rec["checks"]["float32"]["max_abs"] > 0.01)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--input-sec", type=float, default=30)
    ap.add_argument("--decode-tokens", type=int, default=192)
    ap.add_argument("--recipe", choices=("float32", "int8", "int4"), default="int8")
    ap.add_argument("--clip-npy")
    args = ap.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rec = {"recipe": args.recipe, "checks": {}, "decisions": {}}
    rc = export(args, rec)
    (args.work_dir / "export.json").write_text(json.dumps(rec, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
