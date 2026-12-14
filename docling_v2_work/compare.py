"""Score greedy and teacher-forced decoding with the packed CPU LiteRT-LM engine."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import litert_lm


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def greedy_scores(ids, text, case):
    teacher = case["token_ids"]
    matching = next((i for i, (a, b) in enumerate(zip(teacher, ids)) if a != b), min(len(teacher), len(ids)))
    similarity = 1 - edit_distance(text, case["text"]) / max(1, len(text), len(case["text"]))
    return matching, min(len(teacher), 32), similarity


def generate(engine, message, template=None):
    with engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1), max_output_tokens=128,
                                    chat_template=template) as conv:
        prompt = conv.render_message_to_string(message)
        pieces = [str(chunk) for chunk in conv.send_message_async(message) if str(chunk)]
        count = conv.get_benchmark_info().last_decode_token_count
        if len(pieces) > 128 or count != min(len(pieces) + 1, 128):
            raise ValueError(f"runtime decoded {count} tokens for {len(pieces)} streamed pieces")
    return prompt, pieces


def token_ids(engine, pieces, eos):
    # These ASCII document outputs stream one complete token per callback.
    # Verify each individual piece's encoding; tokenizing a concatenated
    # response can merge two generated tokens into one.
    ids = []
    for piece in pieces:
        tokens = engine.tokenize(piece)
        if len(tokens) != 1 or engine.detokenize(tokens) != piece:
            raise ValueError(f"cannot identify streamed token {piece!r} unambiguously: {tokens}")
        ids.extend(tokens)
    if len(ids) < 128:
        ids.append(eos)
    return ids


def expanded_ids(engine, rendered, image_count):
    before, after = rendered.split("<image_soft_token>")
    return engine.tokenize(before) + engine.tokenize("<image>") * image_count + engine.tokenize(after)


def measure(engine, message, case, eos):
    prompt, pieces = generate(engine, message)
    teacher = case["token_ids"]
    image_count = case["image_tokens"]
    prompt_ids = expanded_ids(engine, prompt, image_count)
    if prompt_ids != case["prompt_ids"]:
        raise ValueError("packed image/text prompt ids differ from source")
    greedy = token_ids(engine, pieces, eos)
    # A greedy rollout supplies the teacher-forced top-1s until its first
    # error. Resume on the true source prefix there; never score a prediction
    # conditioned on an earlier wrong token.
    predictions = []
    rollout = greedy
    while len(predictions) < len(teacher):
        for got, expected in zip(rollout, teacher[len(predictions):]):
            predictions.append(got)
            if got != expected:
                break
        if len(predictions) < len(teacher):
            prefix = teacher[:len(predictions)]
            forced = prompt + engine.detokenize(prefix)
            template = "{% if messages %}{{ " + json.dumps(forced, ensure_ascii=False) + " }}{% endif %}"
            rendered, chunks = generate(engine, message, template)
            if rendered != forced or expanded_ids(engine, rendered, image_count) != prompt_ids + prefix:
                raise ValueError("runtime teacher prompt does not encode the exact source prefix")
            rollout = token_ids(engine, chunks, eos)
    correct = sum(a == b for a, b in zip(predictions, teacher, strict=True))
    text = "".join(pieces)
    matching, n, similarity = greedy_scores(greedy, text, case)
    return {"text": text, "runtime_token_ids": greedy, "matching_prefix_tokens": matching,
            "first_32_match": matching >= n, "prefix_tokens_compared": n, "prompt_ids_equal": True,
            "character_edit_similarity": similarity, "teacher_top1_ids": predictions, "teacher_correct": correct,
            "teacher_total": len(teacher), "teacher_top1_agreement": correct / len(teacher),
            "passed": matching >= n and similarity >= 0.9 and correct / len(teacher) >= 0.95}


def score(bundle, fixtures, source):
    cases = source["images"]
    prompts = json.loads((fixtures / "prompts.json").read_text())
    if {n: c["prompt"] for n, c in cases.items()} != prompts or not cases:
        raise ValueError("the reference does not contain all fixed image/prompt pairs")
    results = {}
    cpu = litert_lm.Backend.CPU(thread_count=min(8, int(os.environ.get("OMP_NUM_THREADS", "8"))))
    # Let XNNPACK reuse file-backed packed weights across the larger decoder's signatures.
    tile_lengths = {case["image_tokens"] for case in cases.values()}
    cache = TemporaryDirectory(prefix="docling-cpu-") if tile_lengths == {256} else nullcontext(":nocache")
    with cache as directory, litert_lm.Engine(str(bundle), backend=cpu, vision_backend=cpu,
                                              enable_benchmark=True, cache_dir=directory) as engine:
        ((eos,),) = engine.eos_token_ids
        for name, case in cases.items():
            path = (fixtures / name).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
                raise ValueError(f"{name} changed since the source run")
            message = {"role": "user", "content": [{"type": "image", "path": str(path)},
                                                   {"type": "text", "text": case["prompt"]}]}
            results[name] = measure(engine, message, case, eos)
            print(name, results[name]["matching_prefix_tokens"], results[name]["teacher_top1_agreement"], flush=True)
        observed = {i for row in results.values() for key in ("runtime_token_ids", "teacher_top1_ids") for i in row[key]}
        spellings = {engine.detokenize([i]): i for i in observed}
        for i in range(source["vocab_size"]):
            piece = engine.detokenize([i])
            if piece in spellings and spellings[piece] != i:
                raise ValueError(f"streamed spelling {piece!r} has multiple vocabulary ids")
    with bundle.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"passed": all(row["passed"] for row in results.values()), "images": results, "bundle_sha256": digest,
            "revision": source["revision"], "backend": "cpu", "litert_lm": importlib.metadata.version("litert-lm"),
            "streamed_token_counts_and_spellings_verified": True}


def main():
    parser = argparse.ArgumentParser()
    for name in ("bundle", "fixtures", "source", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = score(args.bundle, args.fixtures, json.loads(args.source.read_text()))
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(args.output, result["passed"])


if __name__ == "__main__":
    main()
