"""Read the published layouts separately so a packing error cannot verify itself."""
from copy import copy

import numpy as np

from .check_sources import NUMBERS, SelectedRows, mapped_tensor
from .errors import Refused


def check_alibi(model, c, activation_note="fp32"):
    """A constant shift of a whole row is invisible after softmax."""
    from .precision import FULL
    from .reference import alibi

    if activation_note not in FULL:
        raise Refused("ALiBi needs 32-bit activations.")
    slots = model.signature("decode").inputs["mask"].shape[-1]
    expected = alibi(c, np.arange(slots)).reshape(1, c.heads, 1, slots)
    seen = set()
    for name in model.signature_names:
        call = model.signature(name)
        tables = [op.inputs[1] for op in call.graph.operators if op.kind == "ADD"
                  and op.inputs[1].shape == expected.shape and op.inputs[1].place]
        if len(tables) != c.layers - ("logits" not in call.outputs):
            raise Refused(f"Each attention in {name} needs an ALiBi table.")
        for table in tables:
            if table.place[:2] not in seen:
                if table.type != "FLOAT32" or not np.array_equal(table.values(), expected):
                    raise Refused(f"The ALiBi table in {name} differs from the expected position biases.")
                seen.add(table.place[:2])


def original(entries, settings, file=None):
    from .hf_config import to_config

    c = to_config(settings)
    if c.alibi and file is not None:
        from .container import Source
        from .old_graph import Model

        check_alibi(Model(Source(memoryview(file.bytes)), file.decoder.begin), c, file.activation_note)
    kind = settings["model_type"]
    gpt, phi = kind == "gpt2", kind == "phi"
    absolute = kind in ("gpt2", "gpt_neo", "gpt_bigcode")
    shares = absolute or kind in ("starcoder2", "bloom") or kind == "falcon" and "lm_head.weight" not in entries
    tied = settings.get("tie_word_embeddings", shares)
    h, f = c.hidden, c.ffn
    files, found = {}, {}
    prefix = "transformer." if any(k.startswith("transformer.") for k in entries) else ""

    def read(name, shape):
        entry = entries.pop(name, None)
        if not entry or tuple(entry[3]) != shape or entry[2] not in NUMBERS:
            raise Refused(f"The original needs floating point {name} of shape {shape}.")
        return mapped_tensor(files, entry)

    if absolute:
        table, norm, root = prefix + "wte", prefix + "ln_f", prefix + "h."
        found[None, "position"] = read(prefix + "wpe.weight", (c.learned_positions, h))
    elif kind == "internlm2":
        table, norm, root = "model.tok_embeddings", "model.norm", "model.layers."
    elif kind in ("starcoder2", "internlm3"):
        table, norm, root = "model.embed_tokens", "model.norm", "model.layers."
    elif kind in ("falcon", "bloom"):
        table, norm, root = prefix + "word_embeddings", prefix + "ln_f", prefix + "h."
    elif phi:
        table, norm, root = "model.embed_tokens", "model.final_layernorm", "model.layers."
        found[None, "head bias"] = read("lm_head.bias", (c.vocab,))
    else:
        table, norm, root = "gpt_neox.embed_in", "gpt_neox.final_layer_norm", "gpt_neox.layers."
    found[None, "table"] = read(table + ".weight", (c.vocab, h))
    head = "embed_out.weight" if kind == "gpt_neox" and "embed_out.weight" in entries else "lm_head.weight"
    if kind == "internlm2":
        head = "output.weight"
    if not tied or head in entries:
        found[None, "head"] = read(head, (c.vocab, h))
    if tied:
        if (None, "head") in found:
            for start in range(0, c.vocab, 256):
                if not np.array_equal(*(found[None, key].floats(start, start + 256) for key in ("table", "head"))):
                    raise Refused("The original's tied output and token weights disagree.")
        found[None, "head"] = found[None, "table"]

    def affine(i, part, path, shape, bias=True):
        matrix = read(path + ".weight", shape[::-1] if gpt else shape)
        if gpt and len(shape) == 2:
            matrix.data = matrix.data.T
        found[i, part] = matrix
        if bias:
            found[i, part + " bias"] = read(path + ".bias", shape[:1])

    def split(i, bias, consecutive=False):
        # Map only the requested rows, even when the file is several GB.
        indices = np.arange(c.joined)
        if consecutive:
            pieces = np.split(indices, [h, h + c.kv_heads * c.head_dim])
        else:
            groups = indices.reshape(c.kv_heads, -1, c.head_dim)
            pieces = groups[:, :-2], groups[:, -2], groups[:, -1]
        for suffix in ("", " bias") if bias else ("",):
            joined = found.pop((i, "q k v" + suffix))
            for key, rows in zip("qkv", pieces):
                part = copy(joined)
                part.data = SelectedRows(joined.data, rows.flatten())
                found[i, key + suffix] = part

    if kind in ("internlm2", "internlm3"):
        second = kind == "internlm2"
        bias = settings.get("bias", second)
        affine(None, "last norm", norm, (h,), False)
        for i in range(c.layers):
            p = f"{root}{i}."
            affine(i, "first norm", p + ("attention_norm" if second else "input_layernorm"), (h,), False)
            affine(i, "second norm", p + ("ffn_norm" if second else "post_attention_layernorm"), (h,), False)
            if second:
                affine(i, "q k v", p + "attention.wqkv", (c.joined, h), bias)
                split(i, bias)
            else:
                for part in "qkv":
                    rows = (c.heads if part == "q" else c.kv_heads) * c.head_dim
                    affine(i, part, p + "self_attn." + part + "_proj", (rows, h), settings.get("qkv_bias", False))
            affine(i, "o", p + ("attention.wo" if second else "self_attn.o_proj"), (h, c.heads * c.head_dim), bias)
            for part, name, size in (("gate", "w1", (f, h)), ("down", "w2", (h, f)), ("up", "w3", (f, h))):
                path = "feed_forward." + name if second else "mlp." + part + "_proj"
                affine(i, part, p + path, size, bias and not second)
        if entries:
            raise Refused(f"The original has an unexpected InternLM weight {min(entries)}.")
        return found, [], 1, 1, tied

    if kind == "bloom":
        affine(None, "table norm", prefix + "word_embeddings_layernorm", (h,))
    affine(None, "last norm", norm, (h,))
    for i in range(c.layers):
        p = f"{root}{i}."
        first, second = ("ln_1", "ln_2") if absolute else ("input_layernorm", "post_attention_layernorm")
        if kind == "falcon" and c.parallel_mlp:
            first, second = "ln_attn", "ln_mlp"
        affine(i, "first norm", p + first, (h,))
        if not c.side_by_side:
            affine(i, "second norm", p + second, (h,))
        if absolute:
            attention = p + ("attn.attention." if kind == "gpt_neo" else "attn.")
            for suffix in ("bias", "masked_bias"):
                entries.pop(attention + suffix, None)
        if kind in ("phi", "gpt_neo", "starcoder2"):
            attention = "attn.attention." if kind == "gpt_neo" else "self_attn."
            for part in "qkv":
                rows = (c.heads if part == "q" else c.kv_heads) * c.head_dim
                affine(i, part, p + attention + part + "_proj", (rows, h), c.qkv_bias)
            out = attention + {"phi": "dense", "gpt_neo": "out_proj", "starcoder2": "o_proj"}[kind]
        else:
            if not absolute:
                attention = p + ("attention." if kind == "gpt_neox" else "self_attention.")
                if kind == "gpt_neox":
                    for suffix in ("bias", "masked_bias"):
                        entries.pop(attention + suffix, None)
            affine(i, "q k v", attention + ("c_attn" if absolute else "query_key_value"), (c.joined, h), c.qkv_bias)
            split(i, c.qkv_bias, gpt or kind == "gpt_bigcode" and settings.get("multi_query", True))
            out = "attn.c_proj" if absolute else "attention.dense" if kind == "gpt_neox" else "self_attention.dense"
        up, down = ("c_fc", "c_proj") if absolute or kind == "starcoder2" else ("fc1", "fc2") if phi else ("dense_h_to_4h", "dense_4h_to_h")
        affine(i, "o", p + out, (h, c.heads * c.head_dim), c.o_bias)
        affine(i, "up", p + "mlp." + up, (f, h), c.mlp_bias)
        affine(i, "down", p + "mlp." + down, (h, f), c.mlp_bias)
    return found, list(entries), 1, 1, tied


def vectors(graph, signature, original, count):
    """Match the two constants of each LayerNorm, including all-zero biases."""
    from .check_file import TYPE

    sub = graph.subgraph(signature)
    inputs, outputs = graph.ports(signature)
    expected = [(None, "table norm")] if (None, "table norm") in original else []
    for i in range(count):
        for part in ("first norm", "second norm"):
            if (i, part) in original and (part == "first norm" or i < count - 1 or "logits" in outputs):
                expected.append((i, part))
    if "logits" in outputs:
        expected.append((None, "last norm"))

    def same(index, tensor):
        t = sub.tensors[index]
        return (t.type == TYPE.FLOAT32 and graph.stored(t) is not None
                and np.array_equal(graph.constant(t).ravel(), tensor.floats(0, len(tensor.data)).ravel()))

    products = {}
    seen = 0
    position = original.get((None, "position"))
    for op in sub.operators:
        name = graph.name(op)
        if name == "EMBEDDING_LOOKUP" and op.inputs[0] == inputs["input_pos"] and position:
            if tuple(sub.tensors[op.inputs[1]].shape) != position.data.shape or not same(op.inputs[1], position):
                return ["the learned position table differs from the original"]
            position = None
        if name == "MUL":
            products[op.outputs[0]] = op.inputs[1]
        if name == "ADD" and op.inputs[0] in products and graph.stored(sub.tensors[op.inputs[1]]) is not None:
            gain = products[op.inputs[0]]
            if graph.stored(sub.tensors[gain]) is None or np.prod(sub.tensors[gain].shape) == 1:
                continue
            if seen >= len(expected):
                return ["the graph has an extra affine norm"]
            i, part = expected[seen]
            if not same(gain, original[i, part]) or not same(op.inputs[1], original[i, part + " bias"]):
                return [f"the gain or bias of {part} differs from the original at norm {seen}"]
            seen += 1
    if position or seen != len(expected):
        return ["a learned position lookup or an affine norm is missing"]
    return []
