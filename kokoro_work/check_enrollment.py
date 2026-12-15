"""Compare the complete INNO pack with upstream torch enrollment on a local reference clip."""

import argparse
import json
from pathlib import Path

import numpy as np
from inno_kokoro.enroll import REF_MAX_S, Tuner, enroll, read
from inno_kokoro.prosody import SR_ENC, resample
from enroll import LiteTuner


def check(source, model, clip, out):
    gold = Tuner(str(source / "model.safetensors"), backend="torch", check_update=False)
    lite = LiteTuner(model)
    waveform, sr = read(clip)

    samples = resample(waveform[: sr * REF_MAX_S], sr, SR_ENC)[: SR_ENC * REF_MAX_S]
    reference = gold.embed(samples)
    actual = lite.embed(samples)
    ref_pack, ref_blend = enroll(waveform, sr, gold)
    pack, blend = enroll(waveform, sr, lite)
    if ref_pack.shape != (510, 1, 256) or pack.shape != ref_pack.shape:
        raise ValueError("expected two 510 x 1 x 256 voice packs")

    def max_error(a, b):
        return float(np.max(np.abs(a - b)))

    errors = dict(
        embedding=max_error(reference[0], actual[0]),
        style=max_error(reference[1], actual[1]),
        pack=max_error(ref_pack, pack),
    )
    out.mkdir(parents=True, exist_ok=True)
    ref_pack.astype("<f4").tofile(out / "reference.f32")
    pack.astype("<f4").tofile(out / "enrolled.f32")
    record = dict(clip=clip.name, max_absolute_errors=errors, identical_blend=blend == ref_blend)
    (out / "comparison.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record))
    if blend != ref_blend or not all(v < 1e-4 for v in errors.values()):
        raise ValueError("enrollment differs from the upstream reference")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "clip", "out"):
        ap.add_argument(name, type=Path)
    check(**vars(ap.parse_args()))
