"""Greedy CPU Whisper small.en on the reference and the complete synthesized WAVs."""

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tts"))
from asr_score import ASR, edits, words


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("whisper", "reference"):
        ap.add_argument(name, type=Path)
    ap.add_argument("candidates", type=Path, nargs="+")
    args = ap.parse_args()
    torch.set_num_threads(2)
    processor = WhisperProcessor.from_pretrained(args.whisper)
    model = WhisperForConditionalGeneration.from_pretrained(args.whisper).eval()

    def transcript(path):
        wav, rate = sf.read(path, dtype="float32")
        if rate != 24000:
            raise ValueError(f"{path}: expected 24 kHz, got {rate}")
        features = processor.feature_extractor(
            resample_poly(wav, 2, 3), sampling_rate=16000, return_tensors="pt"
        )
        ids = model.generate(features.input_features, num_beams=1, do_sample=False)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    rows = json.loads((args.reference / "reference.json").read_text())
    references = [transcript(args.reference / f"ref_{i}.wav") for i in range(len(rows))]
    for folder in args.candidates:
        scores = []
        for i, row in enumerate(rows):
            ref = references[i]
            hyp = transcript(folder / f"litert_{i}.wav")
            target = words(row["text"])
            scores.append(
                dict(
                    text=row["text"],
                    words=len(target),
                    reference=ref,
                    litert=hyp,
                    reference_errors=edits(target, words(ref)),
                    litert_errors=edits(target, words(hyp)),
                    transcript_edits=edits(words(ref), words(hyp)),
                )
            )
            print(folder.name, i + 1, scores[-1], flush=True)
        (folder / "asr.json").write_text(
            json.dumps(dict(model=ASR[0], revision=ASR[1], rows=scores), indent=2)
        )


if __name__ == "__main__":
    main()
