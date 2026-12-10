"""Measure the pinned Aurora2 reference on CPU using the author's reviewed model."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "aurora2_5_work"))
from aurora_parity import load_source
from remote_code import AURORA2_BASE, AURORA2_QAT, AURORA2_SFT
from verify_continuation import NEW_TOKENS, OPENINGS
from verify_quality import QUESTIONS, SUFFIX


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path, help="local snapshot including the pinned upstream Python files")
    ap.add_argument("source_id", choices=(AURORA2_BASE, AURORA2_SFT, AURORA2_QAT))
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    tokenizer, model = load_source(args.snapshot, args.source_id)
    repo, sha = args.source_id.split("@")
    result = dict(model=repo, revision=sha, dtype="float32", source="Upstream Aurora2, greedy CPU generation")
    prompts = []

    def generate(ids, budget):
        inputs = torch.tensor([ids])
        outputs = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
                                 max_new_tokens=budget, use_cache=True)
        new = outputs[0, len(ids):].tolist()
        return new, tokenizer.decode(new, skip_special_tokens=True)

    if args.source_id == AURORA2_SFT:
        result["max_context_tokens"] = 512
        for _, question, _ in QUESTIONS:
            messages = [{"role": "user", "content": question + SUFFIX}]
            ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
            new, text = generate(ids, 512 - len(ids))
            prompts.append(dict(messages=messages, prompt_ids=ids, generated_ids=new, decoded_text=text))
    else:
        result.update(kind="continuation_reference", new_tokens=NEW_TOKENS, stop=model.generation_config.eos_token_id)
        for opening in OPENINGS:
            ids = tokenizer.encode(opening, add_special_tokens=True)
            new, text = generate(ids, NEW_TOKENS)
            prompts.append(dict(prompt=opening, source_prompt_ids=ids, source_generated_ids=new, source_text=text))
    result["prompts"] = prompts
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
