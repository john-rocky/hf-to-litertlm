"""Aurora2 hashed n-gram embeddings and LittleBit checkpoint reader."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from aurora2_5_work.aurora_model import Aurora, parameter


class Aurora2(Aurora):
    def __init__(self, cfg, quantized):
        # The upstream config names these shared decoder dimensions differently.
        cfg = dict(cfg, hidden_size=cfg["d_model"], num_hidden_layers=cfg["n_layers"],
                   num_attention_heads=cfg["n_heads"], num_key_value_heads=cfg["n_kv_heads"],
                   expert_intermediate_size=cfg["ffn_dim"], shared_intermediate_size=cfg["ffn_shared_dim"],
                   rope_base=cfg["rope_theta"])
        super().__init__(cfg, quantized)
        self.orders = cfg["ngram_sizes"]
        self.ng_emb = parameter(len(self.orders), cfg["ngram_buckets"], cfg["ngram_dim"])
        self.ng_proj = parameter(cfg["hidden_size"], len(self.orders) * cfg["ngram_dim"])
        self.ng_gate = parameter(cfg["hidden_size"])

    def state_shapes(self, cache):
        return dict(super().state_shapes(cache), history=(1, max(self.orders) - 1))

    def embedding(self, tokens, input_pos, kv_cache, state):
        history = kv_cache["history"].int()
        joined = torch.cat((history, tokens), dim=-1)
        width, length = history.shape[1], tokens.shape[1]
        features = []
        for table, order in enumerate(self.orders):
            h = torch.full_like(tokens, self.cfg["ngram_seed"] + 7919 * order)
            for offset in range(order):
                token = joined[:, width - offset:width - offset + length]
                # The low 31 bits of the int32 product equal the source's masked int64 product.
                raw = h * 1000003 + token + 1
                low = torch.where(raw < 0, raw + (-2147483648), raw)
                # Truncating division lowers through fp32. Clearing the low 13
                # bits first makes even the largest dividend exactly representable.
                upper = torch.div(low - torch.remainder(low, 8192), 8192, rounding_mode="trunc")
                h = torch.bitwise_xor(low, upper)
            # Only bits 4..17 of the final product enter the 16,384-row table.
            rows = torch.div(torch.remainder(h * 40503, 16 * self.cfg["ngram_buckets"]), 16, rounding_mode="trunc")
            features.append(F.embedding(rows, self.ng_emb[table]))
        # Padded prefill positions are zero. Carry only real tokens into the next call.
        valid = input_pos == input_pos[0] + torch.arange(length, dtype=input_pos.dtype)
        end = valid.int().sum().int()
        state["history"] = joined.index_select(1, end + torch.arange(width, dtype=input_pos.dtype)).float()
        return (self.tok_emb(tokens) + self.ng_gate * F.linear(torch.cat(features, -1), self.ng_proj))[0]


def littlebit_weights(f):
    """Yield one reconstructed expert bank at a time from the reviewed packed layout."""
    meta = json.loads(f.metadata()["littlebit"])
    if meta["linears"] or meta.get("alias") or any("alias" in v for v in meta["q4"].values()):
        raise ValueError("unsupported LittleBit linears or aliases")
    def signs(key, rank):
        bits = np.unpackbits(f.get_tensor(key).numpy(), axis=-1)[..., :rank]
        return torch.from_numpy(bits).float() * 2 - 1

    for name, spec in meta["stacks"].items():
        prefix = f"lb::{name}."
        weight = None
        for path in range(spec["paths"]):
            h, g, scale = [f.get_tensor(f"{prefix}{key}{path}").float() for key in ("h", "g", "l")]
            u = signs(f"{prefix}U{path}.bits", spec["rank"]) * (h.unsqueeze(-1) * scale.unsqueeze(1))
            v = signs(f"{prefix}V{path}.bits", spec["rank"]) * g.unsqueeze(-1)
            product = torch.bmm(u, v.transpose(1, 2))
            weight = product if weight is None else weight + product
        yield name, weight
    for name, spec in meta["q4"].items():
        packed = f.get_tensor(f"q4::{name}.q").flatten()
        q = torch.stack((packed & 15, packed >> 4), dim=-1).float() - 8
        scale = f.get_tensor(f"q4::{name}.s").float()
        yield name, (q.reshape(*scale.shape, spec["group"]) * scale[..., None]).reshape(spec["shape"])
    for name in f.keys():
        if name.startswith("fp::"):
            yield name[4:], f.get_tensor(name).float()
