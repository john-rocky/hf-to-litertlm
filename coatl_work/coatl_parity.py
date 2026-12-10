"""Compare prompt logits and independently decode to a stop id with the float32 static writer."""
import argparse
import json
import sys
from pathlib import Path

import torch
from coatl_ext import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_quality import QUESTIONS, SUFFIX  # noqa: E402

STOPS = {1376, 1370}  # generation_config.json eos_token_id
PAD = 1370


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("reference_dir", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    ref = json.loads((a.reference_dir / "reference_8q.json").read_text())
    assert [row["messages"] for row in ref["prompts"]] == [
        [{"role": "user", "content": q + SUFFIX}] for _, q, _ in QUESTIONS]
    model = load(a.snapshot)
    rows = []
    for i, row in enumerate(ref["prompts"]):
        prompt, want = row["prompt_ids"], row["reply_ids"]
        # The exported signatures have a fixed cache. Round up to a prefill boundary (a multiple of the 64-row
        # block), leaving enough room to check the author's complete reply.
        window = 128
        cache = ((len(prompt) + len(want)) // window + 1) * window
        state = {k: torch.zeros(shape) for k, shape in model.state_shapes(cache).items()}

        def forward(tokens, offset, width):
            nonlocal state
            pad = width - len(tokens)
            ids = torch.tensor([tokens + [PAD] * pad], dtype=torch.int32)
            pos = torch.tensor(list(range(offset, offset + len(tokens))) + [0] * pad, dtype=torch.int32)
            mask = torch.where(torch.arange(cache) <= pos[:, None], 0., torch.finfo(torch.float32).min)
            out = model.run(ids, pos, mask[None, None], state, logits=True)
            state = out["kv_cache"]
            return out["logits"][0, :len(tokens)]

        # Prefill the prefix in runtime-sized windows, then decode the final prompt token as the runtime does.
        # Compare all positions, including it.
        chunks = []
        for s in range(0, len(prompt) - 1, window):
            chunks.append(forward(prompt[s:min(s + window, len(prompt) - 1)], s, window))
        last = forward(prompt[-1:], len(prompt) - 1, 1)
        got = torch.cat(chunks + [last])
        author = torch.load(a.reference_dir / f"logits_{i}.pt", weights_only=True)
        agree = int((got.argmax(-1) == author.argmax(-1)).sum())
        diff = (got - author).abs().max().item()
        ids = [int(last[-1].argmax())]
        while ids[-1] not in STOPS and len(ids) < len(want):
            logits = forward(ids[-1:], len(prompt) + len(ids) - 1, 1)
            ids.append(int(logits[-1].argmax()))
        first = next((j for j, (x, y) in enumerate(zip(ids, want)) if x != y), None)
        same = ids == want and (ids[-1] in STOPS or len(ids) == ref["max_new_tokens"])
        result = dict(label=row["label"], prompt_positions=len(prompt), prompt_argmax_equal=agree,
                      max_abs_logit_diff=diff, greedy_identical=same, writer_ids=ids, first_diff=first)
        rows.append(result)
        print(row["label"], f"{agree}/{len(prompt)} prompt argmax, max |diff| {diff:.6g},",
              f"{len(ids)} reply ids, identical={same}, first diff={first}", flush=True)
    record = dict(dtype="float32", prefill=128, torch=torch.__version__, prompts=rows)
    a.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0 if all(r["greedy_identical"] and r["prompt_argmax_equal"] == r["prompt_positions"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
