"""Check the two float32 LiteRT signatures at each position of three raw prompts."""
import argparse

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from transformers import AutoModelForCausalLM, AutoTokenizer

from klm_parity import OPENINGS, T, causal_mask, window


@torch.inference_mode()
def check(snapshot, graph):
  author = AutoModelForCausalLM.from_pretrained(snapshot, trust_remote_code=True, dtype=torch.float32).eval()
  tokenizer = AutoTokenizer.from_pretrained(snapshot, config=author.config, trust_remote_code=False)
  interpreter = Interpreter(model_path=graph, num_threads=torch.get_num_threads())
  prefill = interpreter.get_signature_runner(f"prefill_{T}")
  decode = interpreter.get_signature_runner("decode")
  details = decode.get_input_details()
  cache = int(details["mask"]["shape"][-1])
  zeros = {n: np.zeros(d["shape"], d["dtype"]) for n, d in details.items() if n.startswith("kv_cache_")}
  for prompt in OPENINGS[:3]:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    ref = author(input_ids=torch.tensor([ids]), use_cache=False).logits[0].numpy()
    errors = []
    for i, token in enumerate(ids):
      # The deployed prefill returns only state. Decode the last token of each prefix.
      state = zeros
      if i:
        tokens, pos = window(ids[:i], 0)
        state = prefill(tokens=tokens.numpy(), input_pos=pos.numpy(), mask=causal_mask(pos, cache).numpy(), **state)
      pos = torch.tensor([i], dtype=torch.int32)
      logits = decode(tokens=np.array([[token]], np.int32), input_pos=pos.numpy(),
                      mask=causal_mask(pos, cache).numpy(), **state)["logits"][0, 0]
      err = float(np.abs(logits - ref[i]).max())
      if logits.argmax() != ref[i].argmax() or not np.isfinite(err) or err >= 0.005:
        raise ValueError(f"{prompt!r} position {i}: expected {ref[i].argmax()}, got {logits.argmax()}, error {err}")
      errors.append(err)
    print(f"{prompt!r}: {len(ids)}/{len(ids)} top tokens agree, maximum absolute logit error {max(errors):.6g}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("snapshot")
  parser.add_argument("graph")
  args = parser.parse_args()
  check(args.snapshot, args.graph)
