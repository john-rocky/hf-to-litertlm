"""authors.py: one decoder layer at a time through the source model's own code (float32, eager attention, no cache).

K2: modeling_k2_horizon.py of the checkpoint's repository. North Mini Code: transformers' cohere2_moe.
"""
import importlib
import json
import os
import sys
import types

import torch

import mkl_warm  # noqa: F401  before any other torch call (a CPU without AVX2 can die in MKL otherwise)


def _package(name, folder):
    """The repository's modeling files import each other relatively: load them as a package."""
    mod = types.ModuleType(name)
    mod.__path__ = [folder]
    sys.modules[name] = mod
    return mod


class Source:
    def __init__(self, key, folder):
        self.key = key
        cfg = json.load(open(os.path.join(folder, "config.json")))
        if key == "k2":
            _package("k2_src", folder)
            C = importlib.import_module("k2_src.configuration_k2_horizon")
            self.M = importlib.import_module("k2_src.modeling_k2_horizon")
            self.cfg = C.K2HorizonConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "auto_map")})
            self.Layer, self.Norm = self.M.K2HorizonDecoderLayer, self.M.K2HorizonRMSNorm
            self.rot = self.M.K2HorizonRotaryEmbedding(config=self.cfg)
        else:
            from transformers.models.cohere2_moe import configuration_cohere2_moe as C
            from transformers.models.cohere2_moe import modeling_cohere2_moe as M
            self.M = M
            self.cfg = C.Cohere2MoeConfig(**{k: v for k, v in cfg.items() if k != "architectures"})
            self.Layer, self.Norm = M.Cohere2MoeDecoderLayer, M.Cohere2MoeRMSNorm
            self.rot = M.Cohere2MoeRotaryEmbedding(config=self.cfg)
        self.cfg._attn_implementation = "eager"
        if hasattr(self.cfg, "_experts_implementation"):
            self.cfg._experts_implementation = "eager"

    def layer(self, i, state):
        """state: {name without "model.layers.i.": float32 tensor}."""
        with torch.device("meta"):
            l = self.Layer(self.cfg, i)
        if self.key == "nm" and any(k.startswith("mlp.experts.0.") for k in state):
            state = dict(state)
            E = self.cfg.num_experts
            g = [torch.cat([state.pop(f"mlp.experts.{e}.gate_proj.weight"), state.pop(f"mlp.experts.{e}.up_proj.weight")]) for e in range(E)]
            state["mlp.experts.gate_up_proj"] = torch.stack(g)
            state["mlp.experts.down_proj"] = torch.stack([state.pop(f"mlp.experts.{e}.down_proj.weight") for e in range(E)])
        l.load_state_dict(state, strict=True, assign=True)
        return l.eval()

    def masks(self, L):
        m = torch.full((L, L), torch.finfo(torch.float32).min).triu(1)[None, None]
        return m

    @torch.no_grad()
    def run(self, layer, x):
        """x [B, L, D] float32 -> the layer's output."""
        L = x.shape[1]
        sw = getattr(self.cfg, "sliding_window", None)
        assert sw is None or L <= sw, "the sliding window is not reached in these checks"
        pos = torch.arange(L)[None]
        y = layer(x, position_embeddings=self.rot(x, pos), attention_mask=self.masks(L), position_ids=pos)
        return y[0] if isinstance(y, tuple) else y

    @torch.no_grad()
    def final_norm(self, w, x):
        if self.key == "k2":
            n = self.Norm(hidden_size=self.cfg.hidden_size, n_groups=self.cfg.layernorm_num_groups, eps=self.cfg.rms_norm_eps)
        else:
            n = self.Norm(hidden_size=self.cfg.hidden_size, eps=self.cfg.rms_norm_eps)
        n.weight = torch.nn.Parameter(w.float())
        return n(x)
