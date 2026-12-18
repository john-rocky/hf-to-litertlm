"""Use Caramel's pinned greedy English Whisper check on both 24 kHz streams."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caramel_tts_work.score import edits, words


def score(whisper, evidence):
    torch.set_num_threads(4)
    processor = WhisperProcessor.from_pretrained(whisper, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(whisper, local_files_only=True).cpu().eval()
    rows = json.loads((evidence / "rows.json").read_text())
    for i, row in enumerate(rows):
        target = words(row["text"])
        row["words"] = len(target)
        for key in ("reference", "litert"):
            audio = np.load(evidence / f"{key}_{i}.npy")
            inputs = processor(resample_poly(audio, 2, 3), sampling_rate=16000, return_tensors="pt",
                               return_attention_mask=True)
            with torch.inference_mode():
                tokens = model.generate(**inputs, language="en", task="transcribe", num_beams=1, do_sample=False)
            hyp = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
            row[key + "_transcript"] = hyp
            row[key + "_errors"] = edits(target, words(hyp))
            print(i, key, row[key + "_errors"], hyp, flush=True)
    (evidence / "scores.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    score(Path(sys.argv[1]), Path(sys.argv[2]))
