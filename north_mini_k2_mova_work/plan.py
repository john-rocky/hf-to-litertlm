"""plan.py: what the weight region of a file holds, in order, with every offset known before the first byte is downloaded.

Kinds
  fp32  float32, used as it is (routers)
  pc8   int8, one float32 scale per row (the scales live in the graph's quantization parameters: kept in the side files)
  bw4   int4 [R, C] in blocks of 32, float16 scales [R, C / 32] behind the codes
  x4    experts int4 [O, E, 1, I], scales [O, E, 1, I / 32] behind the codes (float16 or float32)
  x8    experts int8 [O, E, 1, I], float32 scales [O, E, 1, 1] behind the codes
"""
import json

ALIGN = 64
BLOCK = 32
CONST = 32  # K2: channels appended to the value experts' input; the first one is the constant 1

FORMS = {  # experts, other layer weights, token table, head
    "mixed_int4": ("x4", "bw4", "pc8", "pc8"),
    "int4": ("x4", "bw4", "bw4", "bw4"),
    "int8": ("x8", "pc8", "pc8", "pc8"),
    # for the check of the graph alone: every plain layer float32, so the CPU rounds no layer's input
    "float_fc": ("x4", "fp32", "fp32", "fp32"),
}


class Cfg:
    def __init__(self, key, cfg):
        self.key = key
        self.D, self.H, self.KV = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd, self.vocab, self.layers = cfg["head_dim"], cfg["vocab_size"], cfg["num_hidden_layers"]
        self.E, self.K, self.eps = cfg["num_experts"], cfg["num_experts_per_tok"], cfg["rms_norm_eps"]
        if key == "k2":
            self.dense = set(cfg["mlp_only_layers"])
            self.dense_inter, self.inter = cfg["intermediate_size"], cfg["moe_intermediate_size"]
            self.shared = cfg["moe_intermediate_size"] * cfg["num_shared_experts"]
            self.VE, self.VK, self.groups = cfg["mova_num_experts"], cfg["mova_num_experts_per_tok"], cfg["layernorm_num_groups"]
            self.route_scale, self.theta = cfg["router_scaling_factor"], cfg["rope_parameters"]["rope_theta"]
            self.rope = [True] * self.layers
            self.tied = False
            assert cfg["attention_gate_func"] == "softplus" and not cfg["query_key_norm"] and cfg["norm_topk_prob"]
            assert cfg["router_score_func"] == "sigmoid" and cfg["moe_gate_bias"] and cfg["hidden_act"] == "silu"
            assert cfg["rope_head_dim"] == cfg["head_dim"] and cfg["sliding_window"] is None and not cfg["attention_bias"]
        else:
            self.dense = set(range(cfg["first_k_dense_replace"]))
            self.dense_inter, self.inter, self.shared = cfg["prefix_dense_intermediate_size"], cfg["intermediate_size"], 0
            self.VE, self.VK, self.groups, self.route_scale, self.theta = 0, 0, 1, 1.0, cfg["rope_theta"]
            # rotary positions only in the sliding layers and in the dense layer (Cohere2MoeAttention.force_rope)
            self.rope = [t == "sliding_attention" or (i in self.dense and cfg["prefix_dense_sliding_window_pattern"] == 1)
                         for i, t in enumerate(cfg["layer_types"])]
            self.sliding = [t == "sliding_attention" for t in cfg["layer_types"]]
            self.window = cfg["sliding_window"]
            self.tied = True
            assert cfg["num_shared_experts"] == 0 and cfg["expert_selection_fn"] == "sigmoid" and not cfg["norm_topk_prob"]
            assert cfg["use_parallel_block"] and not cfg["use_qk_norm"] and cfg["logit_scale"] == 1.0 and not cfg["attention_bias"]
        self.O = self.KV * self.hd  # one value expert's outputs

    def attn_parts(self, l):
        """Row ranges of the fused attention projection."""
        q, kv = self.H * self.hd, self.KV * self.hd
        if self.key == "nm":
            p = [("q", q), ("k", kv), ("v", kv)]
        elif l in self.dense:
            p = [("q", q), ("k", kv), ("v", kv), ("gate", q)]
        else:
            p = [("q", q), ("k", kv), ("gate", q)]
        out, at = {}, 0
        for n, r in p:
            out[n] = (at, r)
            at += r
        return out, at


class Plan:
    def __init__(self, c, form, layers=None, xscale="f16"):
        self.c, self.form, self.xscale = c, form, xscale
        self.layers = list(range(c.layers)) if layers is None else list(layers)
        self.e, self.order, self.size = {}, [], 0
        ex, rest, emb, head = FORMS[form]
        D = c.D
        if c.VE:
            self.add("vu", ex, (c.O, c.VE, 1, D + CONST))
            self.add("vd", ex, (D + CONST, c.VE, 1, c.O))
        for l in self.layers:
            p = f"L{l}."
            rows = c.attn_parts(l)[1]
            self.add(p + "attn", rest, (rows, D))
            self.add(p + "o", rest, (D, c.H * c.hd))
            if l in c.dense:
                self.add(p + "gu", rest, (2 * c.dense_inter, D))
                self.add(p + "d", rest, (D, c.dense_inter))
                continue
            if c.VE:
                self.add(p + "vrouter", "fp32", (c.VE, D))
                self.add(p + "vx", ex, (c.O, c.VE, 1, D + CONST))
            self.add(p + "router", "fp32", (c.E, D))
            self.add(p + "xg", ex, (c.inter, c.E, 1, D))
            self.add(p + "xu", ex, (c.inter, c.E, 1, D))
            self.add(p + "xd", ex, (D, c.E, 1, c.inter))
            if c.shared:
                self.add(p + "sgu", rest, (2 * c.shared, D))
                self.add(p + "sd", rest, (D, c.shared))
        self.tail = self.size  # the token table and the head stand last: the two int4 forms differ only from here on
        self.add("embed", emb, (c.vocab, D))
        if not c.tied:
            self.add("head", head, (c.vocab, D))

    def _take(self, n):
        self.size += -self.size % ALIGN
        at = self.size
        self.size += n
        return at

    def add(self, name, kind, shape):
        n = 1
        for s in shape:
            n *= s
        r = {"kind": kind, "shape": list(shape)}
        r["bytes"] = {"fp32": 4 * n, "pc8": n, "x8": n, "bw4": n // 2, "x4": n // 2}[kind]
        r["off"] = self._take(r["bytes"])
        if kind in ("bw4", "x4", "x8"):
            blocks = 1 if kind == "x8" else shape[-1] // BLOCK
            assert kind == "x8" or shape[-1] % BLOCK == 0, (name, shape)
            r["sshape"] = list(shape[:-1]) + [blocks]
            r["stype"] = {"bw4": "f16", "x4": self.xscale, "x8": "f32"}[kind]
            cnt = n // shape[-1] * blocks
            r["sbytes"] = cnt * (2 if r["stype"] == "f16" else 4)
            r["soff"] = self._take(r["sbytes"])
        self.e[name] = r
        self.order.append(name)

    def dump(self, path):
        json.dump({"form": self.form, "layers": self.layers, "size": self.size, "tail": self.tail, "entries": self.e}, open(path, "w"), indent=0)
