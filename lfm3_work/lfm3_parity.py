#!/usr/bin/env python3
"""Compare the CPU float32 writer with LiquidAI's code on the eight chat questions.

This script alone executes the pinned snapshot's Python. Review the snapshot
before running it. The converter never calls this script. Exit 0 requires
identical greedy token IDs, including the stop token, on every question.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from convert_lfm3 import CACHE, PREFILL, graph_options, read_snapshot
from remote_code import LFM3_17B, RECIPES
from verify_quality import QUESTIONS, SUFFIX

SLIDING_WINDOW = RECIPES["lfm3"].requires["sliding_window"]
# One prompt longer than the sliding window (and so more than two prefill windows), so the conv state and the
# positions are carried across prefill windows. It is checked for identical greedy ids like the 8 questions and
# is kept out of reference.json, which the converter's exit gate reads for its 8 questions.
LONG_LABEL = "long-prompt"
LONG_PROMPT = ("Read the list, then answer.\n" + "".join(
    f"Line {i}: the {c} box holds {n} apples.\n" for i, (c, n) in enumerate(
        [("red", 3), ("green", 5), ("blue", 9), ("white", 2), ("black", 7), ("yellow", 4), ("purple", 6), ("orange", 8)]
        * 6, 1)) + "How many apples does the blue box on line 43 hold? Answer with the number only.")


def check_code(snapshot):
    for name, expected in RECIPES["lfm3"].code_blobs.items():
        data = (snapshot / name).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != expected:
            raise ValueError(f"refusing to execute unreviewed {name}")


def step(module, state, tokens, start, width, pad):
    """Use the runtime's zero position and fully masked rows for prefill padding."""
    import torch

    n = len(tokens)
    ids = torch.tensor([tokens + [pad] * (width - n)], dtype=torch.int32)
    pos = torch.zeros(width, dtype=torch.int32)
    pos[:n] = torch.arange(start, start + n, dtype=torch.int32)
    mask = torch.full((1, 1, width, CACHE), -0.7 * torch.finfo(torch.float32).max, dtype=torch.float32)
    for row in range(n):
        mask[0, 0, row, :start + row + 1] = 0
    return module(tokens=ids, input_pos=pos, kv_cache=state, mask=mask)


def writer_greedy(prefill, decode, cfg, ids, limit, penalty):
    import torch
    from transformers import RepetitionPenaltyLogitsProcessor

    inputs, _ = prefill.get_sample_kv_cache(cfg)
    state = torch.utils._pytree.tree_map(torch.zeros_like, inputs["kv_cache"])
    body = ids[:-1]
    for start in range(0, len(body), PREFILL):
        state = step(prefill, state, body[start:start + PREFILL], start, PREFILL, cfg.pad_token_id)["kv_cache"]
    history = ids.copy()
    processor = RepetitionPenaltyLogitsProcessor(penalty)
    for i in range(limit):
        result = step(decode, state, history[-1:], len(history) - 1, 1, cfg.pad_token_id)
        state = result["kv_cache"]
        logits = result["logits"][:, -1, :]
        if i == 0:
            first_logits = logits.clone()
        scores = processor(torch.tensor([history]), logits)
        history.append(int(scores.argmax()))
        if history[-1] == cfg.eos_token_id:
            break
    return history[len(ids):], first_logits


def compare(snapshot, labels, prompts, answers, limit, penalty):
    # Import the exporter only after collecting the author's answers, so its
    # transformers patches cannot change the reference implementation.
    from litert_torch.generative.export_hf.core import export_lib
    from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
    from litert_torch.generative.export_hf.model_ext import patches

    config = ExportableModuleConfig(model=str(snapshot), quantization_recipe="none", **graph_options())
    source = export_lib.load_model(str(snapshot), config, trust_remote_code=False)
    config = export_lib.update_export_config(config, source)
    model = source.model.eval()
    with patches.patch_model(model, "lfm3", config):
        model.set_attn_implementation("lrt_transposed_attention")
        pre, dec = export_lib.get_prefill_decode_exportable_cls(model.config, config)
        prefill, decode = pre(model, config, source).eval(), dec(model, config, source).eval()
        rows = []
        for label, ids, (expected, ref) in zip(labels, prompts, answers, strict=True):
            got, logits = writer_greedy(prefill, decode, model.config, ids, limit, penalty)
            diff = (ref - logits).abs().max().item()
            first = next((i for i, (x, y) in enumerate(zip(expected, got)) if x != y),
                         None if expected == got else min(len(expected), len(got)))
            rows.append(dict(label=label, prompt_tokens=len(ids), total_tokens=len(ids) + len(expected),
                             author_ids=expected, writer_ids=got,
                             first_decode_max_abs_logit_diff=diff, greedy_identical=expected == got,
                             first_divergence=first))
            print(f"{label}: first decode max |logit diff| {diff:.3g}, "
                  f"{len(expected)} / {len(got)} tokens, first difference {first}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-new-tokens", type=int, default=3200)
    # The author code needs a newer transformers than the converter's lock. Run the author side in such an
    # environment with --author-out, then the writer side in the converter's environment with --author-in.
    side = ap.add_mutually_exclusive_group()
    side.add_argument("--author-out", type=Path, help="run only the author side and save its answers here")
    side.add_argument("--author-in", type=Path, help="read the author side's answers from --author-out")
    args = ap.parse_args()
    snap = args.snapshot.resolve()
    check_code(snap)
    template, gen = read_snapshot(snap, LFM3_17B)
    penalty = float(gen.get("repetition_penalty", 1.0))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False, local_files_only=True)
    messages = [[{"role": "user", "content": q + SUFFIX}] for _, q, _ in QUESTIONS]
    labels = [label for label, _, _ in QUESTIONS] + [LONG_LABEL]
    prompts = [tok.apply_chat_template(m, chat_template=template, add_generation_prompt=True,
                                       tokenize=True, return_dict=False)
               for m in messages + [[{"role": "user", "content": LONG_PROMPT}]]]
    limit = args.max_new_tokens
    if limit < 1 or max(map(len, prompts)) + limit > CACHE:
        ap.error("the prompt and positive generation budget must fit the exported cache")
    if args.author_in:
        saved = torch.load(args.author_in, weights_only=True)
        if saved["prompts"] != prompts or saved["max_new_tokens"] != limit or saved["repetition_penalty"] != penalty:
            ap.error("--author-in was made for other prompts or generation settings")
        answers = list(zip(saved["ids"], saved["first_logits"], strict=True))
        author_versions = saved["versions"]
    else:
        import transformers
        author = AutoModelForCausalLM.from_pretrained(snap, trust_remote_code=True, local_files_only=True,
                                                      dtype=torch.float32, attn_implementation="eager").eval()
        answers = []
        with torch.no_grad():
            for ids in prompts:
                inputs = torch.tensor([ids])
                ref = author(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                output = author.generate(inputs, do_sample=False, max_new_tokens=limit,
                                         repetition_penalty=penalty)
                answers.append((output[0, len(ids):].tolist(), ref))
        del author
        author_versions = dict(torch=str(torch.__version__), transformers=str(transformers.__version__))
        if args.author_out:
            args.author_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(prompts=prompts, max_new_tokens=limit, repetition_penalty=penalty,
                            ids=[a for a, _ in answers], first_logits=[r for _, r in answers],
                            versions=author_versions), args.author_out)
            print(f"author answers saved to {args.author_out}")
            return 0
    with torch.no_grad():
        rows = compare(snap, labels, prompts, answers, limit, penalty)
    identical = all(r["greedy_identical"] for r in rows)
    # the long prompt must itself pass the sliding window, so the prefill carries state across its windows
    longest = max(r["prompt_tokens"] for r in rows)
    crossed = longest > SLIDING_WINDOW
    if not crossed:
        print(f"the long prompt has {longest} tokens, not more than the {SLIDING_WINDOW}-token sliding window")
    ok = identical and crossed
    common = dict(snapshot=str(snap), dtype="float32", device="cpu", max_new_tokens=limit,
                  repetition_penalty=penalty, torch=torch.__version__, author_side=author_versions)
    result = dict(common, cache=CACHE, prefill_window=PREFILL, greedy_identical_all=identical,
                  longest_prompt_tokens=longest, crossed_sliding_window=crossed, prompts=rows)
    reference = dict(common, source="author code (trust_remote_code), greedy, lfm3_work/lfm3_parity.py",
                     prompts=[dict(messages=m, decoded_text=tok.decode(a[:-1] if a[-1] == tok.eos_token_id else a))
                              for m, (a, _) in zip(messages, answers[:len(messages)], strict=True)])
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in (("parity", result), ("reference", reference)):
        (args.out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print("IDENTICAL" if ok else "NOT IDENTICAL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
