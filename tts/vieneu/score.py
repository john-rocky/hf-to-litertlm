"""Score Vietnamese transcription against the input, using pinned multilingual Whisper small."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from ..asr_score import edits

ASR_ID = "openai/whisper-small"
ASR_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text.casefold()), re.UNICODE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("asr", "reference", "wavs", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--forms", nargs="+", choices=("reference", "fp32", "int8"), default=("reference", "fp32", "int8")
    )
    a = p.parse_args()
    proc = WhisperProcessor.from_pretrained(a.asr, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(a.asr, local_files_only=True).eval()
    report = dict(model=ASR_ID, revision=ASR_REVISION, forms={})
    with torch.inference_mode():
        for form in a.forms:
            rows = []
            for i in range(1 if a.smoke else 8):
                text = str(np.load(a.reference / f"{i}.npz")["text"])
                path = a.reference / f"{i}.wav" if form == "reference" else a.wavs / f"{form}_{i}.wav"
                wav, sr = sf.read(path, dtype="float32")
                features = proc(
                    resample_poly(wav, 16000, sr),
                    sampling_rate=16000,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                tokens = model.generate(
                    **features,
                    language="vi",
                    task="transcribe",
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=128,
                )
                transcript = proc.batch_decode(tokens, skip_special_tokens=True)[0].strip()
                count = edits(words(text), words(transcript))
                rows.append(
                    dict(
                        text=text,
                        transcript=transcript,
                        edits=count,
                        words=len(words(text)),
                        wer=count / len(words(text)),
                    )
                )
                print(form, i, rows[-1], flush=True)
            report["forms"][form] = dict(
                rows=rows, wer=sum(r["edits"] for r in rows) / sum(r["words"] for r in rows)
            )
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
