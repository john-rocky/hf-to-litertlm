"""Pooled region memory and one cached four-lane Mirage step, 512 input positions."""
import numpy as np

from .graph import MirageGraph, OP, TT

BLOCK = "stack/layers/block/"


def cross(weights, path):
    g = MirageGraph(weights)
    cells = g.input("cells", [256, 512])
    pool = g.input("pool", [96, 256])
    regions = g.input("regions", [96, 192])
    pooled = g.bmm(pool, cells)
    slots = g.add(g.project(regions, "slot_proj"), g.project(pooled, "slot_pool"))
    slots = g.add(g.norm(slots, "slot_norm"), g.const(weights["embedding/embedding"][-96:] * np.sqrt(512.)))
    freq = 10000. ** (-np.arange(128) / 128)
    angles = [axis.reshape(-1, 1) * freq for axis in np.indices((16, 16))]
    pe = np.hstack([f(a) for a in angles for f in (np.sin, np.cos)])
    cells = g.add(cells, g.const(pe / (1 + np.exp(-weights["pe_gate"]))))
    memory = g.cat([cells, slots], 0)
    outputs = []
    for i in range(8):
        p = BLOCK + "cross_attn/"
        for key, width in (("k", 48), ("v", 64)):
            x = g.fc(memory, g.matrix(weights[p + key + "_proj/kernel"][i].T))
            x = g.transpose(g.reshape(x, 352, 8, width), 1, 0, 2)
            if key == "k":
                x = g.rms(x, weights[p + "k_norm/scale"][i])
            outputs.append(x)
    g.write(path, *outputs)


def sinkhorn(g, logits):
    # Alternate row and column normalization in probability space. The first
    # softmax also removes the large offset in the learned lane logits.
    x = g.op(OP.SOFTMAX, [logits], options="Softmax", beta=1.)
    for j in range(39):
        den = g.reduce(x, [j % 2], OP.SUM)
        x = g.op(OP.DIV, [x, den], options="Div")
    return x


def hmlp(g, x, p, permutations):
    def kron(y, i):
        a, b = p[f"w{i}a"], p[f"w{i}b"]
        z = g.transpose(g.reshape(y, 16, 32), 1, 0)
        z = g.transpose(g.fc(z, g.const(a.T)), 1, 0)
        return g.reshape(g.fc(z, g.const(b.T)), 1, 512)

    cond = g.op(OP.SOFTMAX, [g.fc(x, g.const(p["cond_v"].T))], options="Softmax", beta=1.)
    cond = g.add(g.fc(cond, g.const(p["cond_u"].T)), g.const([1.]))
    z = g.fc(kron(g.scale(x, p["d1"]), 1), permutations[0])
    z = g.silu(g.add(g.mul(g.scale(z, p["d2"]), cond), g.const(p["b2"])))
    z = g.fc(kron(z, 2), permutations[1])
    return g.scale(kron(g.scale(z, p["d3"]), 3), p["d4"])


def layer(g, x, i, masks, rope, perms, updates):
    p = {k[len(BLOCK):]: v[i] for k, v in g.weights.items() if k.startswith(BLOCK)}

    def norm(y, name):
        return g.rms(y, p[name + "/scale"])

    def project(y, name):
        return g.fc(y, g.matrix(p[name + "/kernel"].T))

    def lanes(kind, offset):
        prefix = "stack/mhc_"
        a, b, phi = [g.weights[prefix + name + "_" + kind][i] for name in ("a", "b", "phi")]
        z = g.fc(flat, g.const(phi.T))
        return g.add(g.scale(g.reshape(z, *b.shape), a), g.const(b + offset))

    flat = g.rms(g.reshape(x, 1, 2048))
    lane = np.eye(4, dtype="f")[i % 4]
    pre = g.sigmoid(lanes("pre", 8 * lane - 4))
    post = g.scale(g.sigmoid(lanes("post", 4 * lane - 4)), 2)
    residual = sinkhorn(g, lanes("res", 0))
    u = y = g.bmm(g.reshape(pre, 1, 4), x)
    if i in (3, 7):
        name = f"engrams_{i//4}/"
        rows = g.input(f"engram_{i}", [1, 512])
        past = g.input(f"history_{i}", [3, 512])
        key, value = [g.project(rows, name + k + "_proj") for k in ("key", "value")]
        updates.append(value)
        values = g.scale(g.cat([value, past], 0), g.weights[name + "taps"])
        alpha = g.bmm(g.rms(y), g.rms(key), True)
        y = g.add(y, g.mul(g.reduce(values, [0], OP.SUM), g.sigmoid(g.scale(alpha, 512**-.5))))

    z = norm(y, "ZCRMSNorm_0")
    qkv = []
    for name, heads, width in (("q", 8, 48), ("k", 2, 48), ("v", 2, 64)):
        raw = project(z, f"self_attn/{name}_proj")
        updates.append(raw)
        history = g.input(f"raw_{i}_{name}", [2, heads * width])
        taps = g.scale(g.cat([raw, history], 0), p[f"self_attn/{name}_taps"])
        v = g.reshape(g.reduce(taps, [0], OP.SUM), heads, width)
        if name != "v":
            v = g.rotate(norm(v, f"self_attn/{name}_norm"), *rope)
        qkv.append(v)
    q, k, v = qkv
    updates.extend([k, v])
    ks = g.cat([g.input(f"keys_{i}", [2, 511, 48]), g.reshape(k, 2, 1, 48)], 1)
    vs = g.cat([g.input(f"values_{i}", [2, 511, 64]), g.reshape(v, 2, 1, 64)], 1)
    att = g.attend(g.reshape(q, 2, 4, 48), ks, vs, masks[0])

    def gated(skip, z, att, prefix, gate, scale):
        gated = g.mul(g.reshape(att, 1, 512), g.sigmoid(project(z, prefix + "/gate_proj")))
        out = project(gated, prefix + "/out_proj")
        return g.add(skip, g.scale(norm(out, scale), 1 / (1 + np.exp(-p[gate]))))

    y = gated(y, z, att, "self_attn", "attn_gate", "post_attn_norm")
    z = norm(y, "cross_norm")
    q = norm(g.reshape(project(z, "cross_attn/q_proj"), 8, 1, 48), "cross_attn/q_norm")
    k = g.input(f"cross_{i}_k", [8, 352, 48])
    v = g.input(f"cross_{i}_v", [8, 352, 64])
    y = gated(y, z, g.attend(q, k, v, masks[1]), "cross_attn", "cross_gate", "post_cross_norm")
    mlp = {key.split("/")[1]: val for key, val in p.items() if key.startswith("hadamard_mlp/")}
    y = g.add(y, hmlp(g, norm(y, "pre_hada_norm"), mlp, perms))
    delta = g.op(OP.SUB, [y, u], options="Sub")
    return g.add(g.bmm(residual, x), g.op(OP.MUL, [g.reshape(post, 4, 1), delta], [4, 512], "Mul"))


def decode(weights, path):
    g = MirageGraph(weights)
    token = g.input("token", [1], TT.INT32)
    masks = g.input("mask", [512]), g.input("memory_mask", [352])
    rope = g.input("cos", [24]), g.input("sin", [24])
    # Two shared permutation matrices avoid static GATHER indices on WebGPU.
    perms = [g.const(np.eye(512, dtype="f")[np.random.RandomState(seed).permutation(512)]) for seed in (11, 13)]
    embedding = g.matrix(weights["embedding/embedding"])
    row = g.scale(g.gather(embedding, token), np.sqrt(512))
    x = g.cat([row]*4, 0)
    updates = []
    for i in range(8):
        x = layer(g, x, i, masks, rope, perms, updates)
    y = g.norm(g.reduce(x, [0]), "stack/final_norm")
    g.write(path, g.fc(y, embedding), *updates)
