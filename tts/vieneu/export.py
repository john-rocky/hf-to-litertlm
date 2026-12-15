"""Export the root two-layer VieNeu v3 Turbo checkpoint and its MOSS decoder."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import litert_torch
import numpy as np
from safetensors.torch import load_file

from .graphs import Backbone, Predictor


def convert(module, inputs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    litert_torch.convert(module.eval(), inputs).export(str(path))


def export(model, codec, sdk, out, voice="Minh Quân", cache=1024):
    cfg = json.loads((model / "config.json").read_text())
    if cfg["model_type"] != "vieneu_v3_turbo" or cfg.get("use_speaker_embedding"):
        raise ValueError("expected the root VieNeu v3 Turbo reference-code checkpoint")
    if not 2 <= cache <= cfg["max_position_embeddings"]:
        raise ValueError("cache length outside the checkpoint position range")
    w = load_file(model / "model.safetensors")
    bb, pred = Backbone(cfg, w), Predictor(cfg, w)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    np.save(tables / "text.npy", w["text_embeddings.weight"].float().numpy())
    np.save(
        tables / "audio.npy",
        np.stack([w[f"audio_embeddings.{i}.weight"].float().numpy() for i in range(cfg["n_vq"])]),
    )
    np.save(tables / "slots.npy", w["acoustic_decoder.slot_pos_emb.weight"].float().numpy())
    with zipfile.ZipFile(sdk) as archive:
        presets = json.loads(archive.read("vieneu/assets/voices_v3_turbo.json"))["presets"]
    if voice not in presets:
        raise ValueError(f"unknown preset {voice!r}. Available presets: {', '.join(presets)}")
    preset = presets[voice]
    (out / "frontend").mkdir(exist_ok=True)
    shutil.copyfile(sdk, out / "frontend" / sdk.name)
    shutil.copyfile(codec / "README.md", out / "MOSS-card.md")
    (out / "ATTRIBUTION.md").write_text(
        "VieNeu v3 Turbo by Phạm Nguyễn Ngọc Bảo (pnnbao97/VieNeu-TTS and "
        "pnnbao-ump/VieNeu-TTS-v3-Turbo). MOSS Audio Tokenizer Nano by OpenMOSS-Team. "
        "The graphs are LiteRT conversions of these Apache-2.0 weights. "
        "The selected preset and text helpers come from the VieNeu 3.7.1 SDK.\n"
    )
    (out / "voices").mkdir(exist_ok=True)
    np.save(out / "voices" / "preset.npy", np.array(preset["codes"], dtype=np.int32))
    shutil.copyfile(model / "tokenizer.json", out / "tokenizer.json")
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(model / name, out / name)
    from .codec import export_codec

    meta = dict(cfg, cache=cache, voice=voice, default_style_token_id=cfg.get("default_style_token_id", 16))
    path = out / "talker/model.tflite"
    convert(bb, bb.inputs(cache), path)
    convert(pred, pred.inputs(cfg["n_vq"] + 1), out / "mtp.tflite")
    meta["codec"] = export_codec(codec, out)
    from ai_edge_quantizer import quantizer, recipe

    qt = quantizer.Quantizer(str(path))
    qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    qt.quantize().export_model(str(path.with_name("model_quantized.tflite")), overwrite=True)
    (out / "vieneu.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "codec", "sdk", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--voice", default="Minh Quân")
    p.add_argument("--cache", type=int, default=1024)
    export(**vars(p.parse_args()))
