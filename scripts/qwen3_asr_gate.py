"""Matched CPU transcripts for one Qwen3-ASR bundle and its native checkpoint."""
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "asr"))
from smoke import edits, words

CHARACTERS = {"cmn_hans_cn", "yue_hant_hk", "ja_jp", "th_th", "km_kh", "lo_la", "my_mm"}


def units(text, lang):
    """Keep the LibriSpeech scorer, retaining combining marks in non-English words."""
    if lang == "en":
        return words(text)
    s = unicodedata.normalize("NFKC", text).lower()
    if lang in CHARACTERS:
        return [c for c in s if not (unicodedata.category(c)[0] in "PZ" or c.isspace())]
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in s).split()


def score(rows, expected, lang):
    """Score one language. Use integer counts for both inclusive boundaries."""
    ids = [r["id"] for r in rows]
    complete = sorted(ids) == sorted(expected) and len(set(ids)) == len(expected)
    failures = []
    for r in rows:
        ref, original, chat, lite = (units(r[key], lang) for key in ("reference", "original", "chat", "litert"))
        n = len(ref)
        r.update(units=n, original_units=len(original), original_edits=edits(ref, original),
                 chat_edits=edits(ref, chat), litert_edits=edits(ref, lite), vs_original=edits(original, lite),
                 identical=lite == original, exact_text=r["original"] == r["litert"])
        if (original and not lite) or (r["original"].strip() and not r["litert"].strip()):
            failures.append(dict(id=r["id"], reason="empty"))
        if 2 * r["litert_edits"] > n >= 2 * r["original_edits"]:
            failures.append(dict(id=r["id"], reason="crossed 0.5"))
    totals = {key: sum(r[key] for r in rows)
              for key in ("units", "original_units", "original_edits", "litert_edits", "chat_edits",
                          "vs_original", "identical", "exact_text")}
    n = totals["units"]
    for key in ("original", "chat", "litert"):
        totals[key + "_rate"] = totals[key + "_edits"] / n if n else None
    totals["vs_original_rate"] = (totals["vs_original"] / totals["original_units"]
                                  if totals["original_units"] else None)
    if 10 * totals["original_edits"] > 3 * n:
        failures.append(dict(id=None, reason="the source model itself is above 0.3 with this prompt"))
    totals["pass"] = bool(complete and n and not failures and
                          100 * (totals["litert_edits"] - totals["original_edits"]) <= n)
    return dict(totals, metric="CER" if lang in CHARACTERS else "WER", clips=len(rows),
                complete=complete, failures=failures)


def run_litert(bundle, work, clips):
    import litert_lm
    from litert_lm import interfaces
    from common import LITERT_TORCH_PROMPT

    cpu = interfaces.CPU(thread_count=4)
    sampler = interfaces.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0)
    with litert_lm.Engine(str(bundle), backend=cpu, audio_backend=cpu, cache_dir=str(work)) as engine:
        for r in clips:
            with engine.create_conversation(sampler_config=sampler, max_output_tokens=512) as conv:
                msg = litert_lm.Message.user(litert_lm.Contents.of(litert_lm.Content.AudioFile(str(work / r["file"]))))
                render = conv.render_message_to_string(msg)
                if render != LITERT_TORCH_PROMPT:
                    raise ValueError(f"unexpected runtime audio prompt {render!r}")
                t0 = time.monotonic()
                raw = str(conv.send_message(msg))
                record(r, "litert", raw, t0)
    return dict(runtime="litert-lm " + importlib.metadata.version("litert-lm"), prompt=render, backend="cpu")


def record(row, key, raw, start):
    from common import split_raw
    row[key + "_s"] = round(time.monotonic() - start, 4)
    row[key + "_raw"] = raw
    row[key] = split_raw(raw)[1]
    print(row["id"], key, row[key + "_s"], row[key][:65], flush=True)


def collate(pairs, pad_token_id):
    """Left-pad text and right-pad already extracted features with their masks."""
    import torch

    result = {}
    for key in ("input_ids", "attention_mask", "input_features", "input_features_mask"):
        width = max(p[key].shape[-1] for p in pairs)
        rows = []
        for pair in pairs:
            tensor = pair[key]
            extra = width - tensor.shape[-1]
            padding = (0, extra) if key.startswith("input_features") else (extra, 0)
            rows.append(torch.nn.functional.pad(tensor, padding, value=pad_token_id if key == "input_ids" else 0))
        result[key] = torch.cat(rows)
    return result


def run_original(model, work, clips, prompt):
    import torch
    import transformers
    from common import read_wav

    torch.set_num_threads(3)
    net, info = transformers.Qwen3ASRForConditionalGeneration.from_pretrained(
        model, dtype=torch.float32, local_files_only=True, output_loading_info=True)
    for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"{key}: {list(info[key])[:5]}")
    net.eval()
    processor = transformers.AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    chat = processor.apply_chat_template([{"role": "user", "content": [{"type": "audio", "audio": "x"}]}],
                                         tokenize=False, add_generation_prompt=True)
    with torch.inference_mode():
        ordered = sorted(clips, key=lambda r: r["samples"])
        for i in range(0, len(ordered), 6):
            batch = ordered[i:i + 6]
            t0 = time.monotonic()
            pairs = []
            for r in batch:
                # Do not pad waveforms to other clips before the centered FFT.
                x = read_wav(str(work / r["file"]))
                pairs.append(processor(text=[prompt, chat], audio=[x, x], sampling_rate=16000, return_tensors="pt"))
            inputs = collate(pairs, processor.tokenizer.pad_token_id)
            out = net.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=512)
            replies = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
            for r, original, native in zip(batch, replies[::2], replies[1::2], strict=True):
                record(r, "original", original, t0)
                record(r, "chat", native, t0)
    return dict(chat_prompt=chat, transformers=transformers.__version__, dtype="float32",
                reference_batch="both prompts, up to six clips, timings per batch")


def main(work, bundle, model):
    sys.path.insert(0, str(ROOT / "qwen3_asr17_work"))
    data = json.loads((work / "clips.json").read_text())
    clips = data["clips"]
    plan = json.loads((work / "plan.json").read_text())
    expected = {lang: [r["id"] for r in clips if r["language"] == lang] for lang in plan}
    for lang, spec in plan.items():
        omitted = [r for r in data["excluded"] if r["language"] == lang]
        if (len(expected[lang]) + len(omitted) != spec["count"] or
                any(r["samples"] <= 480000 for r in omitted)):
            raise ValueError(f"incomplete or invalid selection for {lang}")
    if not clips:
        raise ValueError("empty gate")
    data.update(run_litert(bundle, work, clips))
    data.update(run_original(model, work, clips, data["prompt"]))
    data["datasets"] = {lang: {k: v for k, v in spec.items() if k != "path"} for lang, spec in plan.items()}
    data["languages"] = {lang: score([r for r in clips if r["language"] == lang], ids, lang)
                         for lang, ids in expected.items()}
    data["pass"] = all(s["pass"] for s in data["languages"].values())
    for r in clips:
        del r["file"]
    (work / "asr_gate.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(data["languages"], indent=2))
    return 0 if data["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(*(Path(arg) for arg in sys.argv[1:])))
