"""Small copies of the published layouts with exactly representable 8-bit rows."""
import json

import numpy as np

from tests import makers, picture_model
from tests.test_draft_sentencepiece import field, pieces
from tests.test_internvl_pictures import tower


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def write(folder, name, content):
    (folder / (name + ".json")).write_text(json.dumps(content))


def tokenizer(folder, source, prefix=False, template=True):
    """Keep the authors' added words in order behind a tiny BPE alphabet."""
    settings = read(source, "tokenizer_config")
    words = ["<unk>", "<s>", "</s>", "▁", "\n", "\t", *map(chr, range(33, 127)), "ab", "▁ab", "th", "the", "▁the"]
    normal = field(3, 0, bytes([prefix])) + field(4, 0, b"\0")
    data = pieces(words) + field(2, 2, field(3, 0, b"\x02")) + field(3, 2, normal)
    (folder / "tokenizer.model").write_bytes(data)
    added = settings["added_tokens_decoder"]
    ids = {int(i): j if j < 3 else len(words) + j - 3 for j, i in enumerate(added)}
    settings["added_tokens_decoder"] = {str(ids[int(i)]): v for i, v in added.items()}
    if not template:
        del settings["chat_template"]
    write(folder, "tokenizer_config", settings)
    if (source / "added_tokens.json").exists():
        write(folder, "added_tokens", {w: ids[i] for w, i in read(source, "added_tokens").items()})
    generation = read(source, "generation_config")
    generation["eos_token_id"] = [ids[i] for i in generation["eos_token_id"]]
    write(folder, "generation_config", generation)
    return words + [v["content"] for v in list(added.values())[3:]]


def checkpoint(folder, name, bias=True, qkv=False, template=True):
    source = makers.folders()[name]
    outer = read(source, "config")
    c = outer.get("llm_config", outer)
    second = c["model_type"] == "internlm2"
    c.update(num_hidden_layers=2, hidden_size=64, intermediate_size=96, num_attention_heads=4,
             num_key_value_heads=2, vocab_size=128, max_position_embeddings=256, bias=bias)
    if not second:
        c.update(head_dim=24, qkv_bias=qkv)
    tokenizer(folder, source, template=template)
    shapes = {"model.norm": (64,), "model.tok_embeddings" if second else "model.embed_tokens": (128, 64),
              "output" if second else "lm_head": (128, 64)}
    biases = {}
    for i in range(2):
        p = f"model.layers.{i}."
        if second:
            layer = {"attention_norm": (64,), "ffn_norm": (64,), "attention.wqkv": (128, 64),
                     "attention.wo": (64, 64), "feed_forward.w1": (96, 64), "feed_forward.w2": (64, 96),
                     "feed_forward.w3": (96, 64)}
        else:
            layer = {"input_layernorm": (64,), "post_attention_layernorm": (64,), "self_attn.q_proj": (96, 64),
                     "self_attn.k_proj": (48, 64), "self_attn.v_proj": (48, 64), "self_attn.o_proj": (64, 96),
                     "mlp.gate_proj": (96, 64), "mlp.up_proj": (96, 64), "mlp.down_proj": (64, 96)}
        for part, shape in layer.items():
            shapes[p+part] = shape
            if len(shape) == 2 and (bias and part.startswith(("attention.", "self_attn.o", "mlp.")) or
                                    qkv and part.startswith(("self_attn.q", "self_attn.k", "self_attn.v"))):
                biases[p+part+".bias"] = shape[:1]
    rng = np.random.default_rng(358)
    w = {k: rng.normal(0, .08, s).astype("f4") for k, s in biases.items()}
    for key, shape in shapes.items():
        if len(shape) == 1:
            value = rng.normal(1, .08, shape)
        else:
            value = rng.integers(-80, 81, shape)
            value[np.arange(len(value)), rng.integers(shape[1], size=len(value))] = 127
            value = value / 1024
        w[key+".weight"] = value.astype("f4")
    data = w
    if c is not outer:
        outer["vision_config"].update(image_size=32, patch_size=4, hidden_size=32, intermediate_size=48,
                                      num_attention_heads=2, num_hidden_layers=2)
        outer.update(force_image_size=32)
        write(folder, "preprocessor_config", read(source, "preprocessor_config") | dict(size=32, crop_size=32))
        data = {"language_model."+k: v for k, v in w.items()} | tower()
    picture_model.save(folder, {k: ("F32", v) for k, v in data.items()})
    write(folder, "config", outer)
    return c, w


def logits(c, weights, ids):
    """Run the entire prefix, grouping the projected activations as in the authors' attention."""
    w = {k: v.astype("f8") for k, v in weights.items()}
    second = c["model_type"] == "internlm2"
    heads, keys = c["num_attention_heads"], c["num_key_value_heads"]
    n, d = len(ids), c.get("head_dim", c["hidden_size"] // heads)
    angle = np.arange(n)[:, None, None] / c["rope_theta"] ** (np.arange(0, d, 2) / d)

    def turn(x):
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a*np.cos(angle) - b*np.sin(angle), b*np.cos(angle) + a*np.sin(angle)), axis=-1)

    def norm(x, name):
        return x * w[name+".weight"] / np.sqrt((x*x).mean(-1, keepdims=True) + c["rms_norm_eps"])

    def linear(x, name):
        return x @ w[name+".weight"].T + w.get(name+".bias", 0)

    h = w["model.tok_embeddings.weight" if second else "model.embed_tokens.weight"][ids]
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        x = norm(h, p + ("attention_norm" if second else "input_layernorm"))
        if second:
            groups = linear(x, p+"attention.wqkv").reshape(n, keys, heads//keys + 2, d)
            q = groups[:, :, :-2].reshape(n, heads, d)
            k, v = groups[:, :, -2], groups[:, :, -1]
            out, gate, up, down = "attention.wo", "feed_forward.w1", "feed_forward.w3", "feed_forward.w2"
        else:
            q, k, v = (linear(x, p+"self_attn."+s+"_proj").reshape(n, -1, d) for s in "qkv")
            out, gate, up, down = "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
        scores = np.einsum("ihd,jhd->hij", turn(q), turn(k).repeat(heads//keys, axis=1)) / np.sqrt(d)
        scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        y = np.einsum("hij,jhd->ihd", prob / prob.sum(-1, keepdims=True), v.repeat(heads//keys, axis=1))
        h += linear(y.reshape(n, heads*d), p+out)
        x = norm(h, p + ("ffn_norm" if second else "post_attention_layernorm"))
        g = linear(x, p+gate)
        h += linear(g / (1 + np.exp(-g)) * linear(x, p+up), p+down)
    return linear(norm(h, "model.norm"), "output" if second else "lm_head")
