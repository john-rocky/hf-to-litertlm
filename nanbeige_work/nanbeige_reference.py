"""Measure the pinned author's float32 greedy replies. Runs trusted model code, for the reference only."""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_quality import QUESTIONS, SUFFIX


class LoopCache:
    """Eager attention calls update with a physical index on both visits to a layer."""
    def __init__(self, layers, loops):
        self.layers = layers
        self.slots = [None] * (layers * loops)
        self.slot = 0

    def update(self, key, value, layer_idx, cache_kwargs):
        assert layer_idx == self.slot % self.layers
        previous = self.slots[self.slot]
        if previous is not None:
            key = torch.cat((previous[0], key), dim=2)
            value = torch.cat((previous[1], value), dim=2)
        self.slots[self.slot] = key, value
        self.slot = (self.slot + 1) % len(self.slots)
        return key, value


def propose(model, prompts, limit, eos):
    # Left-pad independent rows. The cache only speeds up proposals. Every id,
    # including EOS, must also be predicted by the original cache-free model.
    width = max(map(len, prompts))
    ids = torch.tensor([[model.config.pad_token_id] * (width-len(p)) + p for p in prompts])
    mask = torch.tensor([[0] * (width-len(p)) + [1] * len(p) for p in prompts])
    positions = mask.cumsum(-1).sub(1).clamp_min(0)
    cache_pos = torch.arange(width)
    cache = LoopCache(model.config.num_hidden_layers, model.config.num_loops)
    replies = [[] for p in prompts]
    for step in range(limit):
        logits = model(ids, position_ids=positions, cache_position=cache_pos, attention_mask=mask,
                       use_cache=False, past_key_values=cache).logits
        ids = logits[:, -1].argmax(-1, keepdim=True)
        for reply, token in zip(replies, ids.flatten().tolist()):
            if not reply or reply[-1] != eos:
                reply.append(token)
        if all(r[-1] == eos for r in replies):
            break
        positions = positions[:, -1:] + 1
        cache_pos = cache_pos[-1:] + 1
        mask = torch.cat((mask, torch.ones_like(ids)), dim=-1)
        if (step + 1) % 50 == 0:
            print("proposed", step + 1, "tokens, lengths", list(map(len, replies)), flush=True)
    return replies


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-new-tokens", type=int, default=3200)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True,
                                                torch_dtype=torch.float32, attn_implementation="eager").eval()
    cfg = model.config
    expected_freq = 1 / cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim)
    for layer in model.model.layers:
        torch.testing.assert_close(layer.self_attn.rotary_emb.inv_freq, expected_freq)
    messages = [[{"role": "user", "content": q + SUFFIX}] for _, q, _ in QUESTIONS]
    prompts = [tok.apply_chat_template(chat, add_generation_prompt=True) for chat in messages]
    candidates = propose(model, prompts, args.max_new_tokens, cfg.eos_token_id)
    rows = []
    for i, (prompt, candidate) in enumerate(zip(prompts, candidates)):
        # Each position is causal. Accept only the author's own argmax on each prefix.
        # A numerical tie between batched and single-prompt evaluation is resolved
        # by ordinary cache-free greedy decoding starting at the first disagreement.
        logits = model(torch.tensor([prompt + candidate[:-1]]), use_cache=False).logits[0]
        greedy = logits[len(prompt)-1:].argmax(-1).tolist()
        first = next((n for n, (a,b) in enumerate(zip(greedy, candidate)) if a != b), len(greedy))
        reply = greedy if first == len(greedy) else greedy[:first+1]
        while reply[-1] != cfg.eos_token_id and len(reply) < args.max_new_tokens:
            next_id = model(torch.tensor([prompt + reply]), use_cache=False).logits[0,-1].argmax()
            reply.append(int(next_id))
        prompt_logits = model(torch.tensor([prompt]), use_cache=False).logits[0]
        torch.save(prompt_logits, args.out / f"logits_{i}.pt")
        rows.append(dict(label=QUESTIONS[i][0], messages=messages[i], prompt_ids=prompt, reply_ids=reply,
                         decoded_text=tok.decode([t for t in reply if t != cfg.eos_token_id])))
        print(QUESTIONS[i][0], "reply tokens", len(reply), "EOS", reply[-1] == cfg.eos_token_id, flush=True)
    record = dict(model="Nanbeige/Nanbeige4.3-3B", revision="963be8dceaa1c122bf76d50bbc56c5eaff3c0e23",
                  dtype="float32", source="author eager attention, cache-free greedy verification, nanbeige_reference.py",
                  max_new_tokens=args.max_new_tokens, prompts=rows)
    (args.out / "reference_8q.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
