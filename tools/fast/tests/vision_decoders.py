"""Small full-precision checkpoints and a causal pass over the makers' arrays."""
import json
import math

import numpy as np

from fast.read_hf import ELEMENT_BYTES
from tests import makers, picture_model
from tests.test_docling_pictures import read
from tests.test_earlier_minicpm import write
from tests.test_minicpm_pictures import random_eye, settings

MINI = ("v-4.0", "v-2.6")
PHI = ("phi-3.5-v", "phi-3-v")


def published(folder, name):
    source = makers.folders()[name]
    for path in source.iterdir():
        if path.name != "tensors.json":
            (folder/path.name).write_bytes(path.read_bytes())
    return read(source, "config")


def sparse(folder, name):
    """Cover even the unused last CLIP block, with no dense allocation."""
    published(folder, name)
    header, offset = {}, 0
    for key, (kind, shape) in read(makers.folders()[name], "tensors").items():
        end = offset + math.prod(shape)*ELEMENT_BYTES[kind]
        header[key] = dict(dtype=kind, shape=shape, data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    with (folder/"model.safetensors").open("wb") as file:
        file.write(len(raw).to_bytes(8, "little") + raw)
        file.truncate(file.tell()+offset)


def checkpoint(folder, name):
    mini = name in MINI
    words = dict(image_end_token="</image>", image_token="<image>", image_break_token="<slice>")
    picture_model.checkpoint(folder, processor=words, static=False)
    (folder/"processor_config.json").unlink()
    c = published(folder, name)
    tokens = read(folder, "tokenizer")
    vocab = tokens["model"]["vocab"]
    special = ("</slice>", "<image_id>", "</image_id>", "<|im_end|>") if mini else ("<|user|>", "<|assistant|>", "<|end|>", "<|system|>")
    for i, word in enumerate(special, 7):
        token = tokens["added_tokens"][i]
        del vocab[token["content"]]
        token["content"], vocab[word] = word, i
    word = "<|endoftext|>"
    vocab[word] = len(vocab)
    tokens["added_tokens"].append(dict(tokens["added_tokens"][2], content=word, id=vocab[word]))
    write(folder, "tokenizer", tokens)
    write(folder, "tokenizer_config", dict(bos_token="<s>", eos_token="<|im_end|>" if mini else word))
    c.update(hidden_size=128, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
             intermediate_size=192, vocab_size=len(vocab), bos_token_id=1, eos_token_id=2, pad_token_id=3,
             max_position_embeddings=2048)
    d = 48 if name == MINI[0] else 32
    if mini:
        c["slice_config"].update(patch_size=4, scale_resolution=32)
        c.update(patch_size=4, image_size=32)
        c["vision_config"].update(hidden_size=32, intermediate_size=48, image_size=56, num_attention_heads=2,
                                  num_hidden_layers=3, patch_size=4)
        image = read(folder, "preprocessor_config")
        write(folder, "preprocessor_config", image | dict(patch_size=4, scale_resolution=32))
        if "head_dim" in c:
            c["head_dim"] = d
        else:
            c["max_window_layers"] = 2
    else:
        c["original_max_position_embeddings"] = 1024
    if rope := c.get("rope_scaling"):
        rope.update(short_factor=rope["short_factor"][:d//2], long_factor=[3.]* (d//2))
    write(folder, "config", c)
    prefix = "llm." if mini else ""
    shapes = {"model.embed_tokens": (len(vocab), 128), "model.norm": (128,), "lm_head": (len(vocab), 128)}
    layer = {"input_layernorm": (128,), "post_attention_layernorm": (128,), "self_attn.o_proj": (128, 4*d),
             "mlp.down_proj": (128, 192)}
    if mini:
        layer.update({f"self_attn.{k}_proj": (n*d, 128) for k, n in zip("qkv", (4, 2, 2))})
        layer.update({"mlp.gate_proj": (192, 128), "mlp.up_proj": (192, 128)})
    else:
        layer.update({"mlp.gate_up_proj": (384, 128), "self_attn.qkv_proj": (8*d, 128)})
    shapes.update({f"model.layers.{i}.{k}": v for i in range(2) for k, v in layer.items()})
    rng = np.random.default_rng(16)
    w = {}
    for key, shape in shapes.items():
        if len(shape) == 1:
            value = rng.uniform(.8, 1.2, shape)
        else:
            # One exact scale per row makes the 8-bit file lossless.
            value = rng.integers(-64, 65, shape)
            value[np.arange(len(value)), rng.integers(shape[1], size=len(value))] = 127
            value = value / 1024
        w[prefix+key+".weight"] = value.astype("f4")
        if name == MINI[1] and key.endswith(("q_proj", "k_proj", "v_proj")):
            w[prefix+key+".bias"] = rng.normal(0, .1, shape[0]).astype("f4")
    data = dict(w)
    if mini:
        data.update({k.replace("vision_tower.", "vpm."): v for k, v in random_eye(settings(folder, ())).items()})
    picture_model.save(folder, {k: ("F32", v) for k, v in data.items()})
    return c, w


def logits(c, weights, tokens):
    """No cache, graph helpers, or unpacked weights from either reader."""
    w = {k.removeprefix("llm."): v.astype("f8") for k, v in weights.items()}
    h = w["model.embed_tokens.weight"][tokens]
    n, heads, groups = len(h), c["num_attention_heads"], c["num_key_value_heads"]
    d = c.get("head_dim", h.shape[-1]//heads)
    rope = c.get("rope_scaling", {})
    gain = 1.
    if rope.get("type") == "su":
        gain = math.sqrt(math.log(c["max_position_embeddings"])/math.log(c["original_max_position_embeddings"]))
    angle = np.outer(np.arange(n), c["rope_theta"]**(-np.arange(0, d, 2)/d)/rope.get("short_factor", 1))

    def turn(y):
        a, b = np.split(y, 2, axis=-1)
        return gain*np.concatenate((a*np.cos(angle)-b*np.sin(angle), b*np.cos(angle)+a*np.sin(angle)), -1)

    def norm(x, key):
        return w[key+".weight"]*x/np.sqrt((x*x).mean(-1, keepdims=True)+c["rms_norm_eps"])

    def linear(x, key):
        return x @ w[key+".weight"].T + w.get(key+".bias", 0)

    for i in range(c["num_hidden_layers"]):
        layer = f"model.layers.{i}."
        x = norm(h, layer+"input_layernorm")
        if c["model_type"] == "phi3_v":
            q, k, v = np.split(linear(x, layer+"self_attn.qkv_proj"), [heads*d, (heads+groups)*d], -1)
        else:
            q, k, v = [linear(x, layer+"self_attn."+a+"_proj") for a in "qkv"]
        q, k, v = [y.reshape(n, -1, d).transpose(1, 0, 2) for y in (q, k, v)]
        k, v = [y.repeat(heads//groups, 0) for y in (k, v)]
        scores = turn(q) @ turn(k).swapaxes(1, 2) / math.sqrt(d)
        scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf
        prob = np.exp(scores-scores.max(-1, keepdims=True))
        out = (prob/prob.sum(-1, keepdims=True)) @ v
        h += linear(out.transpose(1, 0, 2).reshape(n, -1), layer+"self_attn.o_proj")
        x = norm(h, layer+"post_attention_layernorm")
        if c["model_type"] == "phi3_v":
            gate, up = np.split(linear(x, layer+"mlp.gate_up_proj"), 2, -1)
        else:
            gate, up = [linear(x, layer+"mlp."+a+"_proj") for a in ("gate", "up")]
        h += linear(gate*up/(1+np.exp(-gate)), layer+"mlp.down_proj")
    return linear(norm(h, "model.norm"), "lm_head")
