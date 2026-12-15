"""Generate the fixed CPU reference with the author's SDK and local snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

TEXTS = [
    "Xin chào, rất vui được gặp bạn.",
    "Sáng nay mẹ đi chợ mua rau.",
    "Hà Nội có nhiều hồ đẹp.",
    "Bạn có muốn uống một tách trà không?",
    "Chiếc xe buýt dừng lại trước cổng trường.",
    "Ngoài trời đang mưa, em nhớ mang ô nhé.",
    "Chúng tôi đi bộ dọc bờ sông.",
    "Ngày mai cả nhà sẽ về thăm ông bà.",
]


def main():
    from vieneu._v3_turbo_engine import VieNeuTTSv3Turbo
    from vieneu_utils.core_utils import max_expected_frames
    from importlib.resources import files

    p = argparse.ArgumentParser()
    for name in ("model", "codec", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--voice", default="Minh Quân")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.manual_seed(2026)
    engine = VieNeuTTSv3Turbo(
        str(args.model),
        model_subfolder=None,
        moss_tokenizer_path=str(args.codec),
        device="cpu",
        dtype="float32",
    )
    voice = json.loads(files("vieneu").joinpath("assets/voices_v3_turbo.json").read_text())["presets"][
        args.voice
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(TEXTS[:1] if args.smoke else TEXTS):
        phones = engine._resolve_phonemes(None, text)
        cap = min(300, max_expected_frames(phones))
        codes = engine._generate_codes(
            phones, None, np.array(voice["codes"]), voice["speaker_emb"], None, True, 1.0, 1, 1.0, cap
        )
        wav = engine._decode_codes(codes)
        prompt = engine._build_prompt_2d(phones, None, np.array(voice["codes"]), engine._resolve_style_id())
        np.savez(
            args.out / f"{i}.npz",
            codes=codes.numpy(),
            phones=phones,
            text=text,
            cap=cap,
            prompt=prompt.numpy(),
        )
        sf.write(args.out / f"{i}.wav", wav, 48000, subtype="FLOAT")
        print(i, text, phones, codes.shape, wav.shape, flush=True)


if __name__ == "__main__":
    main()
