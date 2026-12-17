"""Run the pinned Speech2Text checkpoint on the mono float32 arrays saved by smoke.py."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import transformers


def parakeet(snapshot, model, prompt):
    from tokenizers import Tokenizer
    from transformers import ParakeetFeatureExtractor

    blank = model.config.blank_token_id
    if prompt != [blank]:
        raise ValueError(f"TDT blank {blank} differs from the bundle start {prompt}")
    if getattr(model.config.encoder_config, "nemo_local_attention", None):
        raise ValueError("transformers cannot run the original NeMo local attention")
    for name in ("processor_config.json", "preprocessor_config.json"):
        if (snapshot / name).exists():
            cfg = json.loads((snapshot / name).read_text())
            fe = ParakeetFeatureExtractor.from_dict(cfg.get("feature_extractor", cfg))
            break
    else:
        fe = ParakeetFeatureExtractor(feature_size=model.config.encoder_config.num_mel_bins)
    if (snapshot / "tokenizer.json").exists():
        decode = Tokenizer.from_file(str(snapshot / "tokenizer.json")).decode
    else:  # The .nemo import preserves its SentencePiece model.
        import sentencepiece
        decode = sentencepiece.SentencePieceProcessor(model_file=str(snapshot / "tokenizer.model")).decode

    def transcribe(x):
        inputs = fe(x, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
        out = model.generate(**inputs, decoder_start_token_id=blank, do_sample=False, num_beams=1)
        ids = out.sequences[0].tolist()
        if ids[:1] != prompt:
            raise ValueError("TDT did not start on the blank")
        # A TDT can emit a repeated token. Only CTC would collapse adjacent repeats.
        return decode([i for i in ids if i not in (blank, model.config.pad_token_id)])

    return transcribe


def cohere(snapshot, model, prompt, v2):
    processor = transformers.AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)

    def transcribe(x):
        if v2:
            inputs = processor.apply_transcription_request(x, language="en")
        else:
            inputs = processor(x, language="en", sampling_rate=16000)
        if inputs["decoder_input_ids"].tolist() != [prompt]:
            raise ValueError("Cohere processor prompt differs from the bundle")
        ids = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=448)
        if ids[0, :len(prompt)].tolist() != prompt:
            raise ValueError("Cohere generated with a different prompt")
        return processor.decode(ids[0], skip_special_tokens=True)

    return transcribe


def transcripts(mt, snapshot, prompt, audio):
    if mt == "whisper":
        from compare_whisper import reference
        clips = ((cid, audio[cid], 16000, "") for cid in audio.files)
        for row, _, _ in reference(snapshot, clips, prompt=prompt):
            yield dict(id=row["id"], original=row["hf"], original_s=row["reference_s"])
        return

    cls = transformers.ParakeetForTDT if mt == "parakeet_tdt" else transformers.AutoModelForSpeechSeq2Seq
    model, info = cls.from_pretrained(snapshot, dtype=torch.float32, local_files_only=True,
                                      use_safetensors=True, output_loading_info=True)
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"{key}: {list(info[key])[:5]}")
    model.eval()
    if mt == "parakeet_tdt":
        transcribe = parakeet(snapshot, model, prompt)
    else:
        transcribe = cohere(snapshot, model, prompt, mt == "cohere_asr_v2")
    for cid in audio.files:
        start = time.monotonic()
        text = transcribe(audio[cid])
        yield dict(id=cid, original=text, original_s=round(time.monotonic() - start, 4))


@torch.inference_mode()
def main(mt, snapshot, metadata, work):
    torch.set_num_threads(4)
    torch.manual_seed(0)
    meta = json.loads(metadata.read_text())
    prompt = meta.get("decode_start_token_ids", [8192]) if mt == "parakeet_tdt" else meta["decode_start_token_ids"]
    with np.load(work / "audio.npz") as audio:
        rows = list(transcripts(mt, snapshot, prompt, audio))
    data = dict(transformers=transformers.__version__, backend="cpu", dtype="float32", do_sample=False,
                num_beams=1, decode_start_token_ids=prompt, clips=rows)
    (work / "original.json").write_text(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
