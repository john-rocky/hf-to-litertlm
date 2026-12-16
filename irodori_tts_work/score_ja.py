"""Japanese character errors on paired reference and shipped audio."""

import json
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tts"))
from asr_score import edits


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def main(whisper, evidence, recipe):
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(3)
    processor = WhisperProcessor.from_pretrained(whisper)
    model = WhisperForConditionalGeneration.from_pretrained(whisper, dtype=torch.float32).cpu().eval()

    @torch.inference_mode()
    def transcribe(path):
        audio, rate = sf.read(path, dtype="float32")
        assert rate == 48000
        inputs = processor(resample_poly(audio, 1, 3), sampling_rate=16000, return_tensors="pt",
                           return_attention_mask=True)
        tokens = model.generate(**inputs, language="ja", task="transcribe", num_beams=1, do_sample=False)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    form = "float32" if recipe == "float32" else "fp16"
    requests = json.loads((evidence / "requests.json").read_text())
    fp32 = json.loads((evidence / "float32.json").read_text())
    shipped = json.loads((evidence / f"{form}.json").read_text())
    rows = []
    for i, (req, full, kit) in enumerate(zip(requests, fp32, shipped, strict=True)):
        text = normalize(req["text"])
        row = dict(**req, characters=len(text), reference_frames=full["reference_frames"],
                   float32_frames=full["frames"], litert_frames=kit["frames"],
                   float32_cosine=full["cosine"], litert_cosine=kit["cosine"])
        for key, prefix in (("reference", "reference"), ("litert", form)):
            transcript = transcribe(evidence / f"{prefix}_{i}.wav")
            row[key + "_transcript"] = transcript
            row[key + "_errors"] = edits(text, normalize(transcript))
        print(row, flush=True)
        rows.append(row)
    (evidence / "scores.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
