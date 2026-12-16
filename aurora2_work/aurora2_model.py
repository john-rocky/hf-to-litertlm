"""Aurora2 hashed n-gram embeddings and LittleBit checkpoint reader."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import torch
from torch.nn import functional as F

from aurora2_5_work.aurora_model import Aurora, parameter
from tfl_ops import tfl_gather


class Aurora2(Aurora):
    def __init__(self, cfg, quantized, gpu=False):
        # The upstream config names these shared decoder dimensions differently.
        cfg = dict(cfg, hidden_size=cfg["d_model"], num_hidden_layers=cfg["n_layers"],
                   num_attention_heads=cfg["n_heads"], num_key_value_heads=cfg["n_kv_heads"],
                   expert_intermediate_size=cfg["ffn_dim"], shared_intermediate_size=cfg["ffn_shared_dim"],
                   rope_base=cfg["rope_theta"])
        super().__init__(cfg, quantized, gpu)
        self.orders = cfg["ngram_sizes"]
        self.ng_emb = parameter(len(self.orders), cfg["ngram_buckets"], cfg["ngram_dim"])
        self.ng_proj = parameter(cfg["hidden_size"], len(self.orders) * cfg["ngram_dim"])
        self.ng_gate = parameter(cfg["hidden_size"])

    def state_shapes(self, cache):
        # The GPU runtime copies recurrent state via texture rows aligned to
        # 256 bytes. Three token IDs occupy the first three float32 lanes.
        shape = (1, 1, 16, 4) if self.gpu else (1, max(self.orders) - 1)
        return dict(super().state_shapes(cache), history=shape)

    def embedding(self, tokens, input_pos, kv_cache, state):
        if self.gpu:
            return self.gpu_embedding(tokens, input_pos, kv_cache["history"], state)
        # A reused engine starts at position zero with the previous session's history.
        history = torch.where(input_pos[0] == 0, 0.0, kv_cache["history"]).int()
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

    def gpu_embedding(self, tokens, input_pos, history, state):
        from aurora2_work.gpu_hash import hash_rows

        width, length = max(self.orders) - 1, tokens.shape[1]
        lanes = history.flatten()
        # A new Session may inherit the previous Session's state buffers.
        if getattr(self, "reset_history_on_start", False):
            lanes = torch.where(input_pos[0] == 0, 0.0, lanes)
            prior = lanes[:width]
        else:
            # Only the token lanes feed the hash. Carry the texture padding through.
            start = input_pos[0]
            fresh = (start == torch.zeros_like(start)).float()
            prior = lanes[:width] - lanes[:width] * fresh
        joined = torch.cat((prior.int(), tokens.flatten()))
        features = []
        for order, table in zip(self.orders, self.ng_tables):
            rows = hash_rows(joined, width, length, order, self.cfg["ngram_seed"], self.xor_table)
            features.append(tfl_gather(table, rows, 0))
        if length == 1:
            history_out = joined[1:]
        else:
            # Position zero is valid in every bucket. Count the rest with
            # int32 adds (the exporter's SUM decomposition widens to int64).
            valid = (input_pos[1:] == input_pos[0] + torch.arange(1, length, dtype=torch.int32)).int()
            end = valid[0] + 1
            for i in range(1, length - 1):
                end = end + valid[i]
            idx = end + torch.arange(width, dtype=torch.int32)
            history_out = tfl_gather(joined, idx, 0)
        state["history"] = torch.cat((history_out.float(), lanes[width:])).reshape_as(history)
        return self.tok_emb(tokens)[0] + F.linear(torch.cat(features, -1), self.ng_proj) * self.ng_gate

    def prepare_gpu(self):
        # Materialize each table before tracing. Slicing a constant in the
        # exported graph makes the delegate treat the table as an activation.
        self.ng_tables = torch.nn.ParameterList(self.ng_emb.unbind())
        digits = torch.arange(128, dtype=torch.int32)
        self.register_buffer("xor_table", (digits[:, None] ^ digits).flatten())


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
