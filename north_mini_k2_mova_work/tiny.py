"""tiny.py k2|nm OUT [--ckpt DIR]: a very small random checkpoint with the model's own architecture and config keys, to try build.py (--local OUT)
and check_logits.py without the real weights. The real config, code and tokenizer are fetched to DIR (default: ckpt_MODEL here)."""
import argparse
import json
import os
import shutil

import torch

import mkl_warm  # noqa: F401  before any other torch call (a CPU without AVX2 can die in MKL otherwise)
from safetensors.torch import save_file

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["k2", "nm"])
ap.add_argument("out")
ap.add_argument("--ckpt")
a_ = ap.parse_args()
key, out = a_.model, a_.out
real = C.Repo(key, a_.ckpt or "ckpt_" + key).dir
os.makedirs(out, exist_ok=True)
for f in os.listdir(real):
    if f.endswith((".py", ".jinja")) or f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "special_tokens_map.json"):
        shutil.copy(os.path.join(real, f), out)
c = json.load(open(os.path.join(real, "config.json")))
c.update(hidden_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=512)
if key == "k2":
    c.update(num_hidden_layers=4, mlp_only_layers=[0], rope_head_dim=32, intermediate_size=96, moe_intermediate_size=64, num_experts=10,
             num_experts_per_tok=4, mova_num_experts=6)
    c.pop("layer_types", None)
else:
    c.update(num_hidden_layers=5, layer_types=["full_attention"] + ["sliding_attention"] * 3 + ["full_attention"], intermediate_size=64,
             prefix_dense_intermediate_size=96, num_experts=12)
D, H, K, h, V = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["vocab_size"]
g = torch.Generator().manual_seed(7)


def w(r, n, s=1.0):
    return (torch.randn((r, n), generator=g) * s / n ** 0.5).to(torch.bfloat16)


def norm():
    return (1 + 0.2 * torch.randn(D, generator=g)).to(torch.bfloat16)


t = {"model.embed_tokens.weight": w(V, D, D ** 0.5), "model.norm.weight": norm()}
if key == "k2":
    t["lm_head.weight"] = w(V, D, 4.0)
for l in range(c["num_hidden_layers"]):
    p = f"model.layers.{l}."
    a = p + "self_attn."
    t[a + "q_proj.weight"], t[a + "k_proj.weight"], t[a + "o_proj.weight"] = w(H * h, D, 2.0), w(K * h, D, 2.0), w(D, H * h)
    t[p + "input_layernorm.weight"] = norm()
    dense = l == 0
    if key == "k2":
        t[p + "post_attention_layernorm.weight"] = norm()
        t[a + "gate_proj.weight"] = w(H * h, D, 3.0)
    if key == "nm" or dense:
        t[a + "v_proj.weight"] = w(K * h, D)
    else:
        t[a + "v_router.weight"] = w(c["mova_num_experts"], D, 2.0)
        t[a + "v_router.bias"] = (0.1 * torch.randn(c["mova_num_experts"], generator=g)).to(torch.bfloat16)
        for e in range(c["mova_num_experts"]):
            t[a + f"v_experts.{e}.weight"] = w(K * h, D, 2.0)

    def mlp(q, I):
        for n in ("gate", "up"):
            t[q + n + "_proj.weight"] = w(I, D, 1.5)
        t[q + "down_proj.weight"] = w(D, I)

    if dense:
        mlp(p + "mlp.", c["intermediate_size"] if key == "k2" else c["prefix_dense_intermediate_size"])
        continue
    I = c["moe_intermediate_size"] if key == "k2" else c["intermediate_size"]
    t[p + "mlp.gate.weight"] = w(c["num_experts"], D, 2.0)
    for e in range(c["num_experts"]):
        mlp(p + f"mlp.experts.{e}.", I)
    if key == "k2":
        t[p + "mlp.gate.bias"] = (0.1 * torch.randn(c["num_experts"], generator=g)).to(torch.bfloat16)
        mlp(p + "mlp.shared_experts.", I * c["num_shared_experts"])
t = {k: v.contiguous() for k, v in t.items()}
save_file(t, os.path.join(out, "model-00001-of-00001.safetensors"))
json.dump({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in t}},
          open(os.path.join(out, "model.safetensors.index.json"), "w"))
json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=1)
print("TINY_DONE", key, sum(v.numel() for v in t.values()))
