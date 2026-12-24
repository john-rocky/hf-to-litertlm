"""graph.py: the decoder graphs (prefill_128, prefill_1024, decode) of the two models over a planned weight region.

The composites, their attributes and their input order are those of litert-community/K2-Horizon-7B's graph, which LiteRT-LM 0.21.0 runs
on the CPU and the Mac GPU. Experts are LiteRT's "moe" custom op (SiLU).

K2's value experts ("MoVA"): v = sum over 4 of 64 experts of r_e * silu(W_e h). The moe op computes D_e (silu(G_e x) * (U_e x)) with as many
outputs as inputs. So x = h with 32 more channels, the first of them the constant 1; G_e = W_e (zeros for the new channels), U_e reads the
constant (U_e x = 1), D_e is the identity on the first 1,024 outputs; the rest of the output is cut off. U and D are the same for every
layer and are stored once. All three are exact at int4 and int8 (code 1, scale 1).
"""
import numpy as np

import tfl
from flatbuffers import flexbuffers
from plan import BLOCK, CONST
from tfl import BOOL, F16, F32, I4, I8, I32


def moe_options(E, K, D, I, kind):
    return bytes(flexbuffers.Dumps({"num_experts": E, "num_active_experts": K, "model_dim": D, "hidden_dim": I, "activation": "silu",
                                    "weight_type": {"x4": "int4", "x8": "int8"}[kind], "renormalized_top_weights": True}))


class Decoder:
    def __init__(self, c, plan, side, cache, data_start):
        """side: {"L3.attn.scales": array, "L3.in_norm": array, ...}"""
        self.c, self.p, self.side, self.C = c, plan, side, cache
        self.M = tfl.Model(data_start)

    # ---- weights
    def weight(self, g, name, rows=None):
        """The planned tensor, or a range (begin, count) of its rows as a tensor of its own over the same bytes."""
        e = self.p.e[name]
        kind, shape = e["kind"], list(e["shape"])
        b, n = rows or (0, shape[0])
        per = e["bytes"] // shape[0]
        shape[0] = n
        off, size = e["off"] + b * per, n * per
        nm = name if rows is None else f"{name}[{b}:{b + n}]"
        if kind == "fp32":
            return g.region(nm, shape, F32, off, size)
        if kind == "pc8":
            return g.region(nm, shape, I8, off, size, tfl.per_channel(self.side[name + ".scales"][b:b + n]))
        sper = e["sbytes"] // e["shape"][0]
        s = g.region(nm + "_scales", [n] + e["sshape"][1:], F16 if e["stype"] == "f16" else F32, e["soff"] + b * sper, n * sper)
        if kind == "bw4":
            return g.region(nm, shape, I4, off, size, tfl.blockwise(s, BLOCK))
        blk = BLOCK if kind == "x4" else shape[-1]
        return g.region(nm, shape, I4 if kind == "x4" else I8, off, size, tfl.blockwise(s, blk, [1, 1, 1, blk])), s

    # ---- blocks
    def norm(self, g, x, name):
        c, w = self.c, self.side[name]
        T = x.shape[1]
        if c.groups == 1:
            return tfl.rms_norm(g, x, g.const(w, F32, (c.D,)), c.eps)
        d = c.D // c.groups
        y = g.reshape(x, [1, T, c.groups, d])
        y = tfl.rms_norm(g, y, g.const(np.ones(d, np.float32), F32, (d,)), c.eps)
        return g.bin("MUL", g.reshape(y, [1, T, c.D]), g.const(w, F32, (1, 1, c.D)))

    def route(self, g, h, router, bias, E, K):
        """-> weights [1, T, K], expert ids [1, T, K]"""
        T = h.shape[1]
        logits = g.fc(h, self.weight(g, router), E)
        if bias is None:  # North Mini Code: the top 8 logits, their plain sigmoids
            v, idx = g.topk(g.reshape(logits, [T, E]), K)
            return g.un("LOGISTIC", g.reshape(v, [1, T, K])), g.reshape(idx, [1, T, K])
        # K2: chosen on sigmoid + bias, weighted by the plain sigmoid, normalized over the chosen (the factor 2.5 is the op's per-expert
        # scale). The scores of the chosen are picked with 1 - min(|id - e|, 1), exact for small integers.
        s = g.un("LOGISTIC", g.reshape(logits, [1, 1, T, E]))
        _, idx = g.topk(g.reshape(g.bin("ADD", s, g.const(self.side[bias], F32, (1, 1, 1, E))), [T, E]), K)
        f = g.op("CAST", [g.reshape(idx, [1, T, K, 1])], [g.tensor([1, T, K, 1])])
        d = g.un("ABS", g.bin("SUB", f, g.const(np.arange(E, dtype=np.float32), F32, (1, 1, 1, E))))
        hot = g.un("RELU", g.bin("SUB", g.const(1.0, F32, ()), d))
        w = g.reduce("SUM", g.bin("MUL", hot, g.reshape(s, [1, T, 1, E])), 3, True)  # [1, T, K, 1]
        w = g.bin("DIV", w, g.reduce("SUM", w, 2, True))
        return g.reshape(w, [1, T, K]), g.reshape(idx, [1, T, K])

    def moe(self, g, x, w, idx, names, E, K, I, scale):
        D = x.shape[-1]
        kind = self.p.e[names[0]]["kind"]
        ins = [x, w, idx]
        for n in names:
            ins += list(self.weight(g, n))
        ins.append(g.const(np.full(E, scale, np.float32), F32, (1, 1, 1, E)))
        return g.op("CUSTOM", ins, [g.tensor([1, x.shape[1], D])], custom="moe", custom_options=moe_options(E, K, D, I, kind))

    def values(self, g, h, l):
        """K2's routed value projection -> [1, T, KV * hd]"""
        c, T = self.c, h.shape[1]
        w, idx = self.route(g, h, f"L{l}.vrouter", f"L{l}.vbias", c.VE, c.VK)
        one = np.zeros((1, T, CONST), np.float32)
        one[..., 0] = 1.0
        x = g.concat([h, g.const(one, F32)], 2)
        y = self.moe(g, x, w, idx, [f"L{l}.vx", "vu", "vd"], c.VE, c.VK, c.O, c.route_scale)
        return g.slice(y, [0, 0, 0], [1, T, c.O])

    def softplus2(self, g, y):
        """softplus with beta = ln 2: log2(1 + 2^y) = max(y, 0) + log2(1 + 2^-|y|), which cannot overflow float16."""
        ln2 = float(np.log(2.0))
        e = g.un("EXP", g.bin("MUL", g.un("ABS", y), g.const(-ln2, F32, ())))
        t = g.bin("MUL", g.un("LOG", g.bin("ADD", e, g.const(1.0, F32, ()))), g.const(1.0 / ln2, F32, ()))
        return g.bin("ADD", g.un("RELU", y), t)

    def heads(self, g, x, n):
        """[1, T, n * hd] -> [1, n, T, hd]"""
        T, hd = x.shape[1], self.c.hd
        return g.reshape(x, [1, n, 1, hd]) if T == 1 else g.transpose(g.reshape(x, [1, T, n, hd]), [0, 2, 1, 3])

    def glu(self, g, h, gu, d, inter):
        y = tfl.swiglu(g, g.fc(h, self.weight(g, gu), 2 * inter), inter)
        return g.fc(y, self.weight(g, d), self.c.D)

    def layer(self, g, x, l, kv, env, last_prefill):
        """-> x, K, V. last_prefill: only the caches are needed."""
        c, p = self.c, f"L{l}."
        T = x.shape[1]
        h = self.norm(g, x, p + "in_norm")
        parts, rows = c.attn_parts(l)
        if last_prefill:
            y = {n: g.fc(h, self.weight(g, p + "attn", parts[n]), parts[n][1]) for n in ("k", "v") if n in parts}
        else:
            f = g.fc(h, self.weight(g, p + "attn"), rows)
            y = {n: g.slice(f, [0, 0, b], [1, T, r]) for n, (b, r) in parts.items()}
        v = y["v"] if "v" in y else self.values(g, h, l)
        k = self.heads(g, y["k"], c.KV)
        if c.rope[l]:
            k = tfl.rope(g, k, env["pos2"], c.theta)
        K, V = tfl.cache_update(g, k, self.heads(g, v, c.KV), env["param"], kv[0], kv[1], env["ks"], env["vs"])
        if last_prefill:
            return None, K, V
        q = self.heads(g, y["q"], c.H)
        if c.rope[l]:
            q = tfl.rope(g, q, env["pos2"], c.theta)
        q = g.bin("MUL", q, g.const(np.float32(c.hd ** -0.5), F32, ()))
        o = tfl.sdpa(g, q, K, V, env["mask"], env["param"])
        o = g.reshape(o if T == 1 else g.transpose(o, [0, 2, 1, 3]), [1, T, c.H * c.hd])
        if "gate" in y:
            o = g.bin("MUL", o, self.softplus2(g, y["gate"]))
        o = g.fc(o, self.weight(g, p + "o"), c.D)
        if c.key == "k2":
            x = g.bin("ADD", x, o)
            h = self.norm(g, x, p + "post_norm")
        if l in c.dense:
            m = self.glu(g, h, p + "gu", p + "d", c.dense_inter)
        else:
            w, idx = self.route(g, h, p + "router", p + "bias" if c.key == "k2" else None, c.E, c.K)
            m = self.moe(g, h, w, idx, [p + "xg", p + "xu", p + "xd"], c.E, c.K, c.inter, c.route_scale)
            if c.shared:
                m = g.bin("ADD", m, self.glu(g, h, p + "sgu", p + "sd", c.shared))
        if c.key == "nm":  # one norm, attention and experts side by side
            x = g.bin("ADD", x, o)
        return g.bin("ADD", x, m), K, V

    def signature(self, T, key, g):
        c, C = self.c, self.C
        decode = key == "decode"
        tokens, pos = g.input([1, T], I32, "tokens"), g.input([T], I32, "input_pos")
        mask, param = g.input([1, 1, T, C], BOOL, "mask"), g.input([1, 1, 1, 7], I32, "param_tensor")
        L = self.p.layers
        kv = [(g.input([1, c.KV, C, c.hd], F32, f"kv_cache_k_{i}"), g.input([1, c.KV, c.hd, C], F32, f"kv_cache_v_{i}")) for i in range(len(L))]
        # param_tensor's fourth value becomes the number of active tokens (its second minus its first), as the 7B graph does
        one, z4 = [1, 1, 1, 1], [0, 0, 0, 0]
        n = g.bin("SUB", g.slice(param, [0, 0, 0, 1], one), g.slice(param, z4, one))
        prm = g.concat([g.slice(param, z4, [1, 1, 1, 3]), n, g.slice(param, [0, 0, 0, 4], [1, 1, 1, 3])], 3)
        p0 = pos if T == 1 else g.slice(pos, [0], [1])
        z = g.const([0], I32)
        env = {"mask": mask, "param": prm, "pos2": g.reshape(pos, [1, T]), "ks": g.concat([z, z, p0, z], 0), "vs": g.concat([z, z, z, p0], 0)}
        x = g.op("EMBEDDING_LOOKUP", [g.reshape(tokens, [T]), self.weight(g, "embed")], [g.tensor([T, c.D])])
        x = g.reshape(x, [1, T, c.D])
        outs = []
        for i, l in enumerate(L):
            x, K, V = self.layer(g, x, l, kv[i], env, not decode and i == len(L) - 1)
            outs += [(f"kv_cache_k_{i}", K), (f"kv_cache_v_{i}", V)]
        if decode:
            x = self.norm(g, x, "norm")
            outs.append(("logits", g.fc(x, self.weight(g, "embed" if c.tied else "head"), c.vocab)))
        ins = [("tokens", tokens), ("input_pos", pos), ("mask", mask), ("param_tensor", param)]
        for i, (a, b) in enumerate(kv):
            ins += [(f"kv_cache_k_{i}", a), (f"kv_cache_v_{i}", b)]
        g.signature(key, ins, outs)

    def build(self, prefill=(128, 1024)):
        # the entry graphs first, their decompositions behind them: the order the converter writes
        keys = [(n, f"prefill_{n}") for n in prefill] + [(1, "decode")]
        for (n, k), g in zip(keys, [tfl.Graph(self.M, k) for _, k in keys]):
            self.signature(n, k, g)
        raw = self.M.pack()
        assert len(raw) <= self.M.data_start, f"the flatbuffer is {len(raw)} B, the reserve {self.M.data_start} B"
        return raw
