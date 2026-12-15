"""Greedy Whisper small.en, using the Qwen3-TTS word normalization and edit distance."""

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_score import ASR, edits, words


@torch.inference_mode()
def score(whisper, ref, candidates):
    torch.set_num_threads(4)
    processor = WhisperProcessor.from_pretrained(whisper, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(whisper, local_files_only=True).eval()

    def transcript(path):
        wav, rate = sf.read(path, dtype="float32")
        if rate != 48000:
            raise ValueError(f"expected 48 kHz audio in {path}")
        features = processor(
            resample_poly(wav, 1, 3), sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        tokens = model.generate(**features, do_sample=False, num_beams=1)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    sources = json.loads((ref / "reference.json").read_text())["rows"]
    baseline = [transcript(ref / f"{i}.wav") for i in range(len(sources))]
    for out in candidates:
        rows = []
        for i, src in enumerate(sources):
            hyp = transcript(out / f"{i}.wav")
            target = words(src["text"])
            rows.append(
                {
                    "text": src["text"],
                    "words": len(target),
                    "reference": baseline[i],
                    "litert": hyp,
                    "reference_errors": edits(target, words(baseline[i])),
                    "litert_errors": edits(target, words(hyp)),
                    "transcript_edits": edits(words(baseline[i]), words(hyp)),
                }
            )
            print(out.name, i, rows[-1], flush=True)
        (out / "asr.json").write_text(
            json.dumps({"model": ASR[0], "revision": ASR[1], "rows": rows}, indent=2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("whisper", "ref"):
        parser.add_argument(key, type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    score(**vars(parser.parse_args()))
