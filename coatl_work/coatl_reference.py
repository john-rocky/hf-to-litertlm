"""Measure the pinned author's float32 greedy replies to the 8 questions. Runs the author's model and tokenizer code,
for the reference only."""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_quality import QUESTIONS, SUFFIX  # noqa: E402

REVISION = "f479fd5eee0bde941bcf6ba5b76d3cc308556dd4"


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-new-tokens", type=int, default=3200)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True,
                                                 dtype=torch.float32).eval()
    stops = {1376, 1370}  # generation_config.json eos_token_id
    rows = []
    for i, (label, q, _) in enumerate(QUESTIONS):
        messages = [{"role": "user", "content": q + SUFFIX}]
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
        # The author's cached decode proposes the reply. A cache-free forward over the whole sequence then checks
        # each id; a disagreement continues cache-free from the first differing position.
        out = model.generate(torch.tensor([prompt]), max_new_tokens=args.max_new_tokens, do_sample=False,
                             eos_token_id=sorted(stops), pad_token_id=1370)
        candidate = out[0, len(prompt):].tolist()
        logits = model(torch.tensor([prompt + candidate[:-1]]), use_cache=False).logits[0]
        greedy = logits[len(prompt) - 1:].argmax(-1).tolist()
        first = next((n for n, (x, y) in enumerate(zip(greedy, candidate)) if x != y), len(greedy))
        reply = greedy if first == len(greedy) else greedy[:first + 1]
        resumed = first != len(greedy)
        while reply[-1] not in stops and len(reply) < args.max_new_tokens:
            reply.append(int(model(torch.tensor([prompt + reply]), use_cache=False).logits[0, -1].argmax()))
        prompt_logits = model(torch.tensor([prompt]), use_cache=False).logits[0]
        torch.save(prompt_logits, args.out / f"logits_{i}.pt")
        parsed = tok.parse_completion(reply)
        rows.append(dict(label=label, messages=messages, prompt_ids=prompt, reply_ids=reply,
                         cached_matched_cache_free=not resumed, raw_text=tok.decode(reply),
                         reasoning=parsed["reasoning_content"], decoded_text=parsed["content"]))
        print(label, "reply tokens", len(reply), "stop", reply[-1] in stops, "resumed", resumed,
              "answer", repr(parsed["content"][:120]), flush=True)
        (args.out / "partial.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    record = dict(model="Recension/Coatl-1", revision=REVISION, dtype="float32",
                  source="author code, cached greedy proposal checked by cache-free forwards, coatl_reference.py",
                  max_new_tokens=args.max_new_tokens, prompts=rows)
    (args.out / "reference_8q.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
