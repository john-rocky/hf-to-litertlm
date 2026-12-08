#!/usr/bin/env python3
"""Check asr/export_parakeet_tdt.py's nemo_local_forward against NeMo's own RelPositionMultiHeadAttentionLongformer.

    python asr/check_nemo_local_attention.py     # in an environment with nemo_toolkit[asr] and transformers >= 5.14

One attention layer, random weights copied into both implementations (NeMo's linear_q/k/v/out, linear_pos,
pos_bias_u/v -> transformers' q/k/v/o_proj, relative_k_proj, bias_u/v, the mapping asr/nemo_to_hf.py uses), each with
its own relative positional encoding (NeMo's LocalAttRelPositionalEncoding, transformers'
ParakeetEncoderRelPositionalEncoding), on windows of T frames that fit the band, for 0 and 1 global tokens (the
counts asr/nemo_to_hf.py accepts: with 2 or more, NeMo 3.0.0's _compute_out_global_to_all reshapes [batch, g, heads,
d] after transpose(0, 1), which mixes tokens and heads; --show-two prints that case too).
Exit 0 when every max |difference| is under 1e-4, 1 otherwise, 2 when NeMo or transformers is missing.

Run on 2026-12-08 (NeMo 3.0.0, transformers 5.27.0, CPU): see docs/asr-route.md, section "NeMo `.nemo` repos".
"""
import sys
import types

import torch


def main():
    try:
        from nemo.collections.asr.parts.submodules.multi_head_attention import (
            LocalAttRelPositionalEncoding, RelPositionMultiHeadAttentionLongformer)
        from transformers import ParakeetEncoderConfig
        from transformers.models.parakeet.modeling_parakeet import (
            ParakeetEncoderAttention, ParakeetEncoderRelPositionalEncoding)
    except ImportError as e:
        print(f"needs nemo_toolkit[asr] and transformers: {e}", file=sys.stderr)
        return 2
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from export_parakeet_tdt import nemo_local_forward

    torch.manual_seed(0)
    d, h, band = 256, 4, [16, 16]
    worst = 0.0
    for g in ((0, 1, 2) if "--show-two" in sys.argv else (0, 1)):
        nemo = RelPositionMultiHeadAttentionLongformer(
            n_head=h, n_feat=d, dropout_rate=0.0, pos_bias_u=None, pos_bias_v=None, att_context_size=band,
            global_tokens=g, global_tokens_spacing=1, global_attn_separate=False).eval()
        with torch.no_grad():
            for p in nemo.parameters():
                p.normal_(0, 0.2)
        cfg = ParakeetEncoderConfig(hidden_size=d, num_attention_heads=h, attention_bias=True,
                                    nemo_local_attention={"context": band, "global_tokens": g})
        hf = ParakeetEncoderAttention(cfg, 0).eval()
        with torch.no_grad():
            for a, b in (("q_proj", "linear_q"), ("k_proj", "linear_k"), ("v_proj", "linear_v"),
                         ("o_proj", "linear_out")):
                getattr(hf, a).weight.copy_(getattr(nemo, b).weight)
                getattr(hf, a).bias.copy_(getattr(nemo, b).bias)
            hf.relative_k_proj.weight.copy_(nemo.linear_pos.weight)
            hf.bias_u.copy_(nemo.pos_bias_u)
            hf.bias_v.copy_(nemo.pos_bias_v)
        hf.forward = types.MethodType(nemo_local_forward, hf)
        nemo_pos = LocalAttRelPositionalEncoding(att_context_size=band, d_model=d, dropout_rate=0.0, max_len=5000)
        nemo_pos.extend_pe(length=1, device="cpu", dtype=torch.float32)
        hf_pos = ParakeetEncoderRelPositionalEncoding(cfg)
        for t in (5, 12, min(band) + 1):
            x = torch.randn(1, t, d)
            with torch.no_grad():
                _, pe = nemo_pos(x)
                ref = nemo(query=x, key=x, value=x, pad_mask=torch.zeros(1, t, dtype=torch.bool), pos_emb=pe)
                mine, _ = hf(hidden_states=x, position_embeddings=hf_pos(x))
            diff = float((mine - ref).abs().max())
            worst = max(worst, diff) if g < 2 else worst
            print(f"global tokens {g}, T {t}: max |nemo_local_forward - NeMo| {diff:.2e} (NeMo output max "
                  f"{float(ref.abs().max()):.2f})")
    print("PASS" if worst < 1e-4 else "FAIL", f"worst {worst:.2e}")
    return 0 if worst < 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())
