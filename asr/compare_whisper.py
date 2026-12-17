#!/usr/bin/env python3
"""Compare gated Whisper exports with greedy transformers on the same LibriSpeech clips.

Run in the root environment with pyarrow and soundfile (docs/asr-route.md).
AudioTranscriber supplies the text. For raw logits, replay the packed TFLite section on HF features.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from smoke import dummy_clips, edits, words


def reference(snapshot, clips, prompt=None):
    import torch
    from tokenizers import Tokenizer
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    torch.set_num_threads(4)
    model = WhisperForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.float32, local_files_only=True, use_safetensors=True).eval()
    fe = WhisperFeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    # English-only Whisper rejects both controls. Multilingual Whisper would otherwise detect a language.
    controls = dict(language="en", task="transcribe") if prompt and len(prompt) == 4 else {}
    with torch.no_grad():
        for cid, samples, sr, label in clips:
            start = time.perf_counter()
            inputs = fe(samples, sampling_rate=sr, return_tensors="pt", return_attention_mask=True)
            out = model.generate(**inputs, do_sample=False, num_beams=1, return_timestamps=False,
                                 return_dict_in_generate=True, output_logits=True, **controls)
            elapsed = time.perf_counter() - start
            ids = out.sequences[0].tolist()
            if prompt and ids[:len(prompt)] != prompt:
                raise ValueError(f"{cid} has a different transformers prompt")
            text = tokenizer.decode(ids, skip_special_tokens=True)
            row = dict(id=cid, reference=label, hf=text, samples=len(samples), hf_ids=ids,
                       reference_s=elapsed, hf_edits=edits(words(label), words(text)), hf_words=len(words(text)))
            yield row, inputs.input_features.numpy(), out.logits[0][0].numpy().copy()
            del out


def replay(path, prompt, refs):
    from ai_edge_litert.interpreter import Interpreter
    from export_whisper import compare

    it = Interpreter(model_path=str(path), num_threads=3)
    encode = it.get_signature_runner("encode")
    decode = it.get_signature_runner("decode")
    n = int(decode.get_input_details()["args_1"]["shape"][1])
    ids = np.zeros((1, n), np.int32)
    ids[0, :len(prompt)] = prompt
    mask = np.triu(np.full((1, 1, n, n), -1e9, np.float32), 1)
    for row, features, logits in refs:
        if row["hf_ids"][:len(prompt)] != prompt:
            raise ValueError(f"{row['id']} has a different transformers prompt")
        kv = encode(args_0=features)["output_0"]
        actual = decode(args_0=kv, args_1=ids, args_2=mask)["output_0"][0, len(prompt) - 1]
        yield compare(logits, actual)


def score(gate, reference_rows, comparisons):
    rows = []
    for clip, ref, logits in zip(gate["clips"], reference_rows, comparisons, strict=True):
        if clip["id"] != ref["id"] or ref["reference"] != clip["reference"]:
            raise ValueError(f"gate and reference differ at {clip['id']}")
        rows.append({**clip, **ref, "vs_hf": edits(words(ref["hf"]), words(clip["text"])), "logits": logits})
    audio_s = sum(r["samples"] for r in rows) / 16000
    label_words = sum(r["ref_words"] for r in rows)
    hf_words = sum(r["hf_words"] for r in rows)
    return {
        "clips": rows, "audio_s": audio_s, "label_words": label_words, "hf_words": hf_words,
        "hf_edits": sum(r["hf_edits"] for r in rows), "edits": sum(r["edits"] for r in rows),
        "vs_hf": sum(r["vs_hf"] for r in rows),
        "rtf": sum(r["transcribe_s"] for r in rows) / audio_s,
        "hf_rtf": sum(r["reference_s"] for r in rows) / audio_s,
        "max_abs": max(r["logits"]["max_abs"] for r in rows),
        "mean_abs": sum(r["logits"]["mean_abs"] for r in rows) / len(rows),
        "top1_matches": sum(r["logits"]["reference_top1"] == r["logits"]["top1"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("runs", type=Path, nargs="+", help="separate convert.py --out directories for the same snapshot")
    ap.add_argument("--parquet", help="pinned LibriSpeech dummy parquet (default downloads it)")
    args = ap.parse_args()
    refs = None
    for run in args.runs:
        gate = json.loads((run / "asr_gate.json").read_text())
        report = json.loads((run / "convert_report.json").read_text())
        lock = json.loads((run / (report["model"].split("/")[-1] + ".lock.json")).read_text())
        for item in lock["source"]["files"]:
            with (args.snapshot / item["path"]).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"snapshot differs from the lock at {item['path']}")
        graph = run / "asr_work" / f"asr_model_{report['recipe']}.tflite"
        with graph.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != lock["bundle"]["sections"][2]["sha256"]:
                raise ValueError(f"{graph} differs from the packed section")
        if refs is None:
            clips = dummy_clips("out/_asr_clips", len(gate["clips"]), args.parquet)
            refs = list(reference(args.snapshot, clips))
        prompt = lock["recipe"]["export"]["speech2text_metadata"]["decode_start_token_ids"]
        result = score(gate, (r[0] for r in refs), replay(graph, prompt, refs))
        result.update(model=report["model"], revision=report["revision"], bundle=report["bundle"])
        (run / "comparison.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
        print(run, {k: v for k, v in result.items() if k != "clips"})


if __name__ == "__main__":
    main()
