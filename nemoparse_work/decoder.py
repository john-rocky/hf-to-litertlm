"""Single-token mBART. Project the page once and return only new self KV rows."""
from safetensors import safe_open

from .graph import Graph, OP, TT

CONTEXT = 1024


def heads(g, x):
    return g.transpose(g.reshape(x, g.shape(x)[0], 16, 64), 1, 0, 2)


def cross_cache(g):
    page = g.reshape(g.input("page", [1, 1281, 1024]), 1281, 1024)
    return [heads(g, g.linear(page, f"decoder.layers.{i}.encoder_attn.{key}_proj"))
            for i in range(10) for key in ("k", "v")]


def decode(g):
    token = g.input("token", [1], TT.INT32)
    mask = g.input("mask", [1, 1, CONTEXT])
    # Nemotron Parse omits mBART position embeddings and ties the LM head.
    table = g.matrix(g.weights.get_tensor("decoder.embed_tokens.weight"))
    x = g.op(OP.GATHER, [table, token], [1, 1024], "Gather")
    x = g.norm(g.mul(x, g.const([32])), "decoder.layernorm_embedding", 1e-5)
    updates = []
    for i in range(10):
        p = f"decoder.layers.{i}."
        for kind in ("self", "encoder"):
            prefix = p + kind + "_attn"
            y = g.norm(x, prefix + "_layer_norm", 1e-5)
            q = heads(g, g.linear(y, prefix + ".q_proj"))
            kv = []
            for key in ("k", "v"):
                if kind == "self":
                    prev = g.input(f"self_{i}_{key}", [16, CONTEXT - 1, 64])
                    row = g.reshape(g.linear(y, prefix + f".{key}_proj"), 16, 1, 64)
                    updates.append(row)
                    # Reserve the final slot for the current token. The host
                    # unmasks the populated prefix and this slot, in that order.
                    kv.append(g.cat([prev, row], 1))
                else:
                    kv.append(g.input(f"cross_{i}_{key}", [16, 1281, 64]))
            y = g.attention(q, *kv, mask=mask if kind == "self" else None)
            x = g.add(x, g.linear(g.reshape(y, 1, 1024), prefix + ".out_proj"))
        y = g.linear(g.norm(x, p + "final_layer_norm", 1e-5), p + "fc1")
        y = g.op(OP.GELU, [y], options="Gelu")
        x = g.add(x, g.linear(y, p + "fc2"))
    logits = g.linear(g.norm(x, "decoder.layer_norm", 1e-5), "lm_head", table, bias=False)
    return [logits, *updates]


def export_decoder(source, out, int8):
    with safe_open(source / "model.safetensors", framework="np") as weights:
        for name, build in [("cross", cross_cache), ("decode", decode)]:
            g = Graph(weights, int8)
            g.write(out / f"{name}.tflite", *build(g))
