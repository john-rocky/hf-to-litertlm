#!/usr/bin/env python3
"""tiny_ckpt.py REAL_CONFIG.json OUT_DIR [--seed N]: a random 5-layer NemotronH checkpoint (Mamba-2, MoE, Mamba-2,
attention, MoE) in this checkpoint's layout: layers_block_type and no hybrid_override_pattern, the real vocabulary, bf16
tensors, one mtp.* tensor that every reader must leave alone. It runs the packer, the graph writer and make_litertlm.py in
minutes without the real weights.
"""
import argparse
import json
import os

import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=20261222)
    a = ap.parse_args()
    c = json.load(open(a.config))
    assert "hybrid_override_pattern" not in c
    c.update({"hidden_size": 128, "num_hidden_layers": 5,
              "layers_block_type": ["mamba", "moe", "mamba", "attention", "moe"],
              "mamba_num_heads": 8, "mamba_head_dim": 32, "ssm_state_size": 16, "n_groups": 2, "chunk_size": 128,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "n_routed_experts": 16,
              "num_experts_per_tok": 3, "moe_intermediate_size": 192, "moe_shared_expert_intermediate_size": 256,
              "intermediate_size": 192})
    os.makedirs(a.out, exist_ok=True)
    g = torch.Generator().manual_seed(a.seed)

    def rn(*shape, s=1.0, base=0.0, dt=torch.bfloat16):
        return (base + torch.randn(*shape, generator=g) * s).to(dt)

    D, V, H, P, N, G, K = (c[k] for k in ("hidden_size", "vocab_size", "mamba_num_heads", "mamba_head_dim",
                                         "ssm_state_size", "n_groups", "conv_kernel"))
    E, Im, Is = c["n_routed_experts"], c["moe_intermediate_size"], c["moe_shared_expert_intermediate_size"]
    nh, kv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    Inn = H * P
    Cd = Inn + 2 * G * N
    w = {"backbone.embeddings.weight": rn(V, D), "backbone.norm_f.weight": rn(D, s=0.1, base=1.0),
         "lm_head.weight": rn(V, D, s=D ** -0.5), "mtp.layers.0.eh_proj.weight": rn(D, 2 * D)}
    for l, kind in enumerate(c["layers_block_type"]):
        p = f"backbone.layers.{l}."
        m = p + "mixer."
        w[p + "norm.weight"] = rn(D, s=0.1, base=1.0)
        if kind == "mamba":
            w.update({m + "in_proj.weight": rn(Inn + Cd + H, D, s=D ** -0.5), m + "conv1d.weight": rn(Cd, 1, K, s=0.5),
                      m + "conv1d.bias": rn(Cd, s=0.1), m + "dt_bias": rn(H),
                      m + "A_log": torch.log(torch.arange(1, H + 1, dtype=torch.float32)).to(torch.bfloat16),
                      m + "D": rn(H, s=0.1, base=1.0), m + "norm.weight": rn(Inn, s=0.1, base=1.0),
                      m + "out_proj.weight": rn(D, Inn, s=Inn ** -0.5)})
        elif kind == "moe":
            w.update({m + "gate.weight": rn(E, D, s=D ** -0.5), m + "gate.e_score_correction_bias": rn(E, s=0.05),
                      m + "shared_experts.up_proj.weight": rn(Is, D, s=D ** -0.5),
                      m + "shared_experts.down_proj.weight": rn(D, Is, s=Is ** -0.5)})
            for e in range(E):
                w[m + f"experts.{e}.up_proj.weight"] = rn(Im, D, s=D ** -0.5)
                w[m + f"experts.{e}.down_proj.weight"] = rn(D, Im, s=Im ** -0.5)
        else:
            w.update({m + "q_proj.weight": rn(nh * hd, D, s=D ** -0.5), m + "k_proj.weight": rn(kv * hd, D, s=D ** -0.5),
                      m + "v_proj.weight": rn(kv * hd, D, s=D ** -0.5),
                      m + "o_proj.weight": rn(D, nh * hd, s=(nh * hd) ** -0.5)})
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(a.out, "model.safetensors"),
              metadata={"format": "pt"})
    json.dump(c, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print("TINY", len(w), "tensors", a.out)


if __name__ == "__main__":
    main()
