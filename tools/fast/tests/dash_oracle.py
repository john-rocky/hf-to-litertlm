"""Recompute a packed page from scratch, independent of the graph and its verifier."""
import numpy as np

from tests.plain_router import softmax, silu


def angles(n, answer):
    page = np.zeros(n, int)
    page[1:275] = 1
    if answer is not None:
        page[answer:] = 1
    offsets = np.empty(n, int)
    for i in (0, 1):
        offsets[page == i] = np.arange((page == i).sum())
    return np.column_stack((offsets[:, None]/10000**(np.arange(7)/7), page))


def route(q, k, cls, answer):
    """Pool physical blocks. Bisect the entmax equation on the top 16,
    then keep the top 12, including any masked entries among them."""
    n = len(q)
    blocks = (n+31)//32
    keys = np.pad(k, ((0, blocks*32-n), (0, 0))).reshape(blocks, 32, 16)
    pooled = (softmax(keys @ cls / 4)[..., None]*keys).sum(1)
    slots = np.arange(n)
    remote = np.arange(blocks) <= slots[:, None]//32-4
    if answer is not None:
        remote[answer:, 9:] = False
    score = np.where(remote, q @ pooled.T * 8, -10000.)
    order = np.argsort(-score)[:, :16]
    x = np.take_along_axis(score, order, 1)/2
    hi = x[:, :1]
    lo = hi-1
    for _ in range(48):
        mid = (hi+lo)/2
        high = (np.maximum(x-mid, 0)**2).sum(1, keepdims=True) < 1
        lo, hi = np.where(high, lo, mid), np.where(high, mid, hi)
    kept = order[:, :12]
    valid = np.take_along_axis(remote, kept, 1)
    log = np.log(np.maximum(1e-4, np.maximum(x[:, :12]-hi, 0)**2))
    center = (log*valid).sum(1)/np.maximum(1, valid.sum(1))
    by_block = np.full_like(score, -np.inf)
    np.put_along_axis(by_block, kept, np.where(valid, log-center[:, None], -np.inf), 1)
    return np.where(slots > slots[:, None]-128, 0., by_block[:, slots//32])


def original_logits(w, rows, answer, phases=angles, routing=route, guard=True):
    """Run the full sequence with the checkpoint matrices in their native order."""
    x = rows.astype("f8")
    n = len(rows)
    angle = phases(n, answer)

    def rotate(z):
        a, b = np.split(z, 2, -1)
        return np.concatenate([a*np.cos(angle)-b*np.sin(angle), b*np.cos(angle)+a*np.sin(angle)], -1)

    def norm(x, name):
        return x/np.sqrt((x**2).mean(-1, keepdims=True)+1e-6)*w[name+".weight"]

    def mlp(y, name):
        gate, up, down = [w[name+s+"_proj.weight"] for s in ("gate", "up", "down")]
        return (silu(y @ gate.T)*(y @ up.T)) @ down.T

    for layer in range(3):
        base = f"model.layers.{layer}."
        y = norm(x, base+"input_layernorm")
        attn = base+"self_attn."
        router = attn+"dash_router."

        def project(side):
            z = y @ w[router+side+"_proj.weight"].T
            normalized = z/np.sqrt((z*z).mean(-1, keepdims=True)+1e-6)
            return rotate(normalized*(1+w[router+side+"_norm.weight"]))

        bias = routing(project("q"), project("k"), w[router+"head_cls"], answer)
        q, k, v = [(y @ w[attn+side+"_proj.weight"].T).reshape(n, 4, 16).transpose(1, 0, 2) for side in "qkv"]
        scores = rotate(q) @ rotate(k).transpose(0, 2, 1)/4+bias
        scores[:, *np.triu_indices(n, 1)] = -np.inf
        attention = softmax(scores) @ v
        x += attention.transpose(1, 0, 2).reshape(n, 64) @ w[attn+"o_proj.weight"].T
        y = norm(x, base+"post_attention_layernorm")
        p = base+"mlp."
        if layer == 0:
            x += mlp(y, p)
        else:
            shares = softmax(y @ w[p+"gate.weight"].T)
            chosen = shares.argsort()[:, -6:]
            for expert in range(8):
                selected = (chosen == expert).any(axis=1)
                x[selected] += shares[selected, expert, None]*mlp(y[selected], p+f"experts.{expert}.")
            x += mlp(y, p+"shared_experts.")
    logits = norm(x, "model.norm") @ w["lm_head.weight"].T
    if guard:
        logits[:answer, 1] = -np.inf
    return logits
