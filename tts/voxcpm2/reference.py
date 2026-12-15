"""Trace the pinned author's unmodified generate() on CPU, without a prompt."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from voxcpm.model.voxcpm2 import VoxCPM2Model

SEED = 42
STEPS = 10


def load(model):
    # Upstream preserves bfloat16 on CPU. Set precision before constructing
    # its KV caches and rotary tables, leaving the snapshot untouched.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "model.safetensors",
            "audiovae.pth",
        ):
            (root / name).symlink_to((model / name).resolve())
        cfg = json.loads((model / "config.json").read_text())
        cfg["dtype"] = "float32"
        (root / "config.json").write_text(json.dumps(cfg))
        return VoxCPM2Model.from_local(str(root), device="cpu", optimize=False)


@torch.inference_mode()
def reference(model, texts, out):
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    m = load(model)
    assert m.sample_rate == 48000
    states, conditioning = [], []

    def before_step(_, inputs):
        # CFG-Zero* skips step one (identity). The nine estimator
        # inputs are precisely the states AFTER Euler steps 1..9.
        states.append(inputs[0][0].T.numpy().copy())

    def after_patch(_, args, kwargs, output):
        conditioning.append(kwargs["mu"].numpy().copy())
        states.append(output[0].T.numpy().copy())

    m.feat_decoder.estimator.register_forward_pre_hook(before_step)
    m.feat_decoder.register_forward_hook(after_patch, with_kwargs=True)
    rows = []
    for i, text in enumerate(json.loads(texts.read_text())):
        states.clear()
        conditioning.clear()
        torch.manual_seed(SEED)
        start = time.perf_counter()
        wave = m.generate(target_text=text, inference_timesteps=STEPS, cfg_value=2.0).flatten().numpy()
        elapsed = time.perf_counter() - start
        trajectory = np.stack(states).reshape(-1, STEPS, 4, 64)
        assert len(wave) == len(trajectory) * 7680
        np.savez(
            out / f"{i}.npz",
            steps=trajectory,
            frames=trajectory[:, -1],
            mu=np.concatenate(conditioning),
            ids=m.text_tokenizer(text) + [101],
        )
        sf.write(out / f"{i}.wav", wave, 48000, subtype="FLOAT")
        rows.append(
            {"text": text, "patches": len(trajectory), "seconds": elapsed, "rtf": elapsed * 48000 / len(wave)}
        )
        print(rows[-1], flush=True)
        (out / "reference.json").write_text(
            json.dumps({"seed": SEED, "steps": STEPS, "rows": rows}, indent=2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "texts", "out"):
        parser.add_argument(key, type=Path)
    reference(**vars(parser.parse_args()))
