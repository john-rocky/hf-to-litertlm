"""Small checkpoints and full-prefix equations in the library's order, independent of the file reader."""
import math

import numpy as np

from test_classic import save

CLASSES = dict(gpt_neo="GPTNeoForCausalLM", gpt_bigcode="GPTBigCodeForCausalLM", starcoder2="Starcoder2ForCausalLM",
               falcon="FalconForCausalLM", bloom="BloomForCausalLM")


def checkpoint(folder, kind, **settings):
    c = dict(model_type=kind, architectures=[CLASSES[kind]], vocab_size=128, bos_token_id=1, eos_token_id=2,
             layer_norm_epsilon=.0003)
    h, heads, f = 64, 4, 96
    prefix = "transformer."
    root, table, norm = "h.", "wte", "ln_f"
    shapes, layer, bias = {}, {}, True
    if kind in ("gpt_neo", "gpt_bigcode"):
        shapes["transformer.wpe.weight"] = (256, h)
        layer = {"ln_1": (h,), "ln_2": (h,)}
        if kind == "gpt_neo":
            c.update(hidden_size=h, num_heads=heads, num_layers=2, max_position_embeddings=256, intermediate_size=f,
                     window_size=13, attention_types=[[["global", "local"], 1]])
            layer.update({f"attn.attention.{x}_proj": (h, h) for x in ("q", "k", "v", "out")})
        else:
            c.update(n_embd=h, n_head=heads, n_layer=2, n_positions=256, n_inner=f, multi_query=True,
                     attention_softmax_in_fp32=True, scale_attention_softmax_in_fp32=True)
            rows = h + 2*h//heads if settings.get("multi_query", True) else 3*h
            layer.update({"attn.c_attn": (rows, h), "attn.c_proj": (h, h)})
    elif kind == "starcoder2":
        prefix, root, table, norm = "", "model.layers.", "model.embed_tokens", "model.norm"
        c.update(hidden_size=h, num_hidden_layers=2, num_attention_heads=heads, num_key_value_heads=2, intermediate_size=f,
                 norm_epsilon=c.pop("layer_norm_epsilon"), sliding_window=17, rope_theta=2500., max_position_embeddings=256)
        layer = {"input_layernorm": (h,), "post_attention_layernorm": (h,)}
        layer.update({f"self_attn.{x}_proj": (h if x in "qo" else h//2, h) for x in "qkvo"})
        bias = settings.get("use_bias", True)
    else:
        table = "word_embeddings"
        if kind == "falcon":
            c.update(hidden_size=h, num_hidden_layers=2, num_attention_heads=heads, ffn_hidden_size=f,
                     parallel_attn=True, multi_query=True, rope_theta=2500., max_position_embeddings=256,
                     new_decoder_architecture=False, bias=False, alibi=False, tie_word_embeddings=False)
            c.update(settings)
            kv = c.get("num_kv_heads", heads) if c["new_decoder_architecture"] else 1 if c["multi_query"] else heads
            bias = c["bias"]
            if not c["tie_word_embeddings"]:
                shapes["lm_head.weight"] = (128, h)
        else:
            prefix, h, heads, kv = "", 96, 6, 6
            f = 4*h
            c.update(n_embed=h, num_attention_heads=heads, n_layer=2)
            shapes.update({"word_embeddings_layernorm." + x: (h,) for x in ("weight", "bias")})
        if c.get("new_decoder_architecture") and c.get("num_ln_in_parallel_attn", 2) == 2:
            layer.update(ln_attn=(h,), ln_mlp=(h,))
        else:
            layer["input_layernorm"] = (h,)
            if not c.get("parallel_attn"):
                layer["post_attention_layernorm"] = (h,)
        layer.update({"self_attention.query_key_value": (h + 2*kv*h//heads, h), "self_attention.dense": (h, h),
                      "mlp.dense_h_to_4h": (f, h), "mlp.dense_4h_to_h": (h, f)})
    if kind not in ("falcon", "bloom"):
        layer.update({"mlp.c_fc": (f, h), "mlp.c_proj": (h, f)})
    shapes[prefix + table + ".weight"] = (128, h)
    for name, shape in {norm: (h,), **{f"{root}{i}.{k}": v for i in range(2) for k, v in layer.items()}}.items():
        shapes[prefix + name + ".weight"] = shape
        if len(shape) == 1 or bias and not (kind == "gpt_neo" and name.endswith(("q_proj", "k_proj", "v_proj"))):
            shapes[prefix + name + ".bias"] = shape[:1]
    return save(folder, c | settings, shapes)


def logits(c, weights, ids):
    kind, n = c["model_type"], len(ids)
    w = {name.removeprefix("transformer."): x.astype("f8") for name, x in weights.items()}
    heads = c.get("num_heads", c.get("n_head", c.get("num_attention_heads")))
    star, neo = kind == "starcoder2", kind == "gpt_neo"
    dense = kind in ("falcon", "bloom")
    alibi = kind == "bloom" or c.get("alibi")
    eps = c.get("norm_epsilon", c.get("layer_norm_epsilon"))

    def norm(x, path):
        return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) * w[path + ".weight"] + w[path + ".bias"]

    def linear(x, path):
        return x @ w[path + ".weight"].T + w.get(path + ".bias", 0)

    table = w["model.embed_tokens.weight" if star else "word_embeddings.weight" if dense else "wte.weight"]
    h = table[ids]
    if not (dense or star):
        h += w["wpe.weight"][:n]
    if kind == "bloom":
        h = norm(h, "word_embeddings_layernorm")
    width, pos = h.shape[1], np.arange(n)
    d = width // heads

    def turn(x):
        angle = pos[:, None, None] / c["rope_theta"] ** (np.arange(0, d, 2)/d)
        a, b = np.split(x, 2, -1)
        return np.concatenate([a*np.cos(angle) - b*np.sin(angle), b*np.cos(angle) + a*np.sin(angle)], -1)

    for i in range(2):
        p = ("model.layers." if star else "h.") + str(i) + "."
        two = p + "ln_attn.weight" in w
        x = norm(h, p + ("ln_attn" if two else "input_layernorm" if star or dense else "ln_1"))
        if neo or star:
            a = p + ("attn.attention." if neo else "self_attn.")
            q, k, v = [linear(x, a + part + "_proj").reshape(n, -1, d) for part in "qkv"]
            out = a + ("out_proj" if neo else "o_proj")
        else:
            joined = linear(x, p + ("self_attention.query_key_value" if dense else "attn.c_attn"))
            if c.get("new_decoder_architecture"):
                groups = joined.reshape(n, c["num_kv_heads"], -1, d)
                q, k, v = groups[:, :, :-2].reshape(n, heads, d), groups[:, :, -2], groups[:, :, -1]
            elif c.get("multi_query"):
                q, k, v = np.split(joined.reshape(n, -1, d), [heads, heads+1], axis=1)
            else:
                q, k, v = joined.reshape(n, heads, 3, d).transpose(2, 0, 1, 3)
            out = p + ("self_attention.dense" if dense else "attn.c_proj")
        if (star or dense) and not alibi:
            q, k = turn(q), turn(k)
        k, v = (a.repeat(heads // a.shape[1], axis=1) for a in (k, v))
        scores = np.einsum("ihd,jhd->hij", q, k)
        if not neo and c.get("scale_attn_weights", True):
            scores /= math.sqrt(d)
        if alibi:
            scores += library_bias(heads, np.ones(n, int), d if kind == "falcon" else None)
        window = c["window_size"] if neo and i else c.get("sliding_window", n)
        distance = pos[:, None] - pos
        scores[:, (distance < 0) | (distance >= window)] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        y = np.einsum("hij,jhd->ihd", prob / prob.sum(-1, keepdims=True), v)
        attention = linear(y.reshape(n, width), out)
        if two:
            x = norm(h if c["parallel_attn"] else h + attention, p + "ln_mlp")
        elif not c.get("parallel_attn"):
            x = norm(h + attention, p + ("post_attention_layernorm" if star or dense else "ln_2"))
        a = linear(x, p + ("mlp.dense_h_to_4h" if dense else "mlp.c_fc"))
        if kind == "falcon":
            a *= .5 * (1 + np.vectorize(math.erf)(a / math.sqrt(2)))
        else:
            a *= .5 * (1 + np.tanh(math.sqrt(2 / math.pi) * (a + .044715 * a**3)))
        h = h + attention + linear(a, p + ("mlp.dense_4h_to_h" if dense else "mlp.c_proj"))
    return norm(h, "model.norm" if star else "ln_f") @ w.get("lm_head.weight", table).T


def library_bias(heads, mask, falcon_width=None):
    """The library numbers real keys by cumulative sum, with an odd-power tail for extra heads."""
    size = 2 ** math.floor(math.log2(heads))

    def slope(count, power):
        base = np.float32(2 ** -(2 ** -(math.log2(count) - 3)))
        return float(base) ** power

    slopes = [slope(size, i+1) for i in range(size)]
    slopes.extend(slope(2*size, 2*i+1) for i in range(heads-size))
    factors = np.array(slopes, "f4")[:, None, None]
    key = ((mask.cumsum() - 1) * mask).astype("f4")
    if falcon_width:
        def bf(x):
            mantissa, exponent = np.frexp(x)
            return np.ldexp(np.rint(mantissa * 256), exponent - 8)
        return bf(bf(factors) * bf(key)) / np.float32(math.sqrt(falcon_width))
    return factors * key
