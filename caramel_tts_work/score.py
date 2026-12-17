"""Compare greedy English Whisper transcriptions of both 48 kHz waveforms."""

import json
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tts"))
from asr_score import edits


def words(text):
    return "".join(c for c in text.lower() if not unicodedata.category(c).startswith("P")).split()


def score(whisper, evidence, recipe):
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(4)
    processor = WhisperProcessor.from_pretrained(whisper, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(whisper, local_files_only=True).cpu().eval()

    @torch.inference_mode()
    def transcript(path):
        audio, rate = sf.read(path, dtype="float32")
        if rate != 48000 or audio.ndim != 1:
            raise ValueError(f"expected mono 48 kHz speech in {path}")
        inputs = processor(resample_poly(audio, 1, 3), sampling_rate=16000,
                           return_tensors="pt", return_attention_mask=True)
        tokens = model.generate(**inputs, language="en", task="transcribe", num_beams=1, do_sample=False)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    rows = []
    requests, full, shipped = [json.loads((evidence / f"{name}.json").read_text())
                               for name in ("requests", "float32", recipe)]
    for i, (req, fp, kit) in enumerate(zip(requests, full, shipped, strict=True)):
        target = words(req["text"])
        row = dict(**req, words=len(target), reference_frames=fp["reference_frames"],
                   float32_frames=fp["frames"], litert_frames=kit["frames"],
                   float32_cosine=fp["cosine"], litert_cosine=kit["cosine"])
        for key, name in (("reference", "reference"), ("litert", recipe)):
            hyp = transcript(evidence / f"{name}_{i}.wav")
            row[key + "_transcript"] = hyp
            row[key + "_errors"] = edits(target, words(hyp))
        print(row, flush=True)
        rows.append(row)
    (evidence / "scores.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    score(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
