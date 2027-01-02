"""Small random originals keep the published layouts and templates, including the picture tower."""
import ast
import json
import math

import numpy as np

from fast.check_text import TEXT
from tests import makers
from tests.test_original import write_original
from tests.test_qwen3_vl import VISION, tower

VL, ERNIE, SEED = "qwen3_vl_moe", "ernie4_5_moe", "seed_oss"
FOLDERS = {kind: makers.of_kind(kind) for kind in (VL, ERNIE, SEED)}


def published(kind):
    return json.loads((FOLDERS[kind] / "config.json").read_text())


def headers(folder, kind):
    """Expand every wildcard using the first and last names, without allocating the weights."""
    c = published(kind)
    (folder / "config.json").write_text(json.dumps(c))
    header, offset = {}, 0
    for key, (count, first, last) in json.loads((FOLDERS[kind] / "tensors.json").read_text()).items():
        pattern, value = key.split(" ", 1)
        dtype, shape = ast.literal_eval(value)
        names = [first]
        if "*" in pattern:
            pre, post = pattern.split("*")
            start = int(first.removeprefix(pre).removesuffix(post))
            names = [pre + str(i) + post for i in range(start, start + count)]
        # Some shards list blocks in lexical order, ending in 9 instead of 26.
        assert len(names) == count and names[0] == first and last in (names[-1], max(names))
        for name in names:
            assert name not in header
            end = offset + math.prod(shape) * (4 if dtype == "F32" else 2)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
            offset = end
    raw = json.dumps(header).encode()
    with (folder / "model.safetensors").open("wb") as file:
        file.write(len(raw).to_bytes(8, "little") + raw)
        file.truncate(file.tell() + offset)
    return len(header)


def words(folder, kind):
    names = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]
    if kind == SEED:
        names = ["<seed:bos>", "<seed:pad>", "<seed:eos>", "<unk>"]
    if kind == VL:
        names = ["<unk>", "<|endoftext|>", "<|im_end|>", "<|im_start|>", "<|vision_end|>",
                 "<|image_pad|>", "<|vision_start|>", "<|video_pad|>"]
    added = [dict(id=i, content=w, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False)
             for i, w in enumerate(names)]
    vocab = list(dict.fromkeys(names + TEXT.split() + [f"word{i}" for i in range(128)]))[:128]
    doc = dict(added_tokens=added, pre_tokenizer=dict(type="WhitespaceSplit"),
               model=dict(type="WordLevel", vocab={word: i for i, word in enumerate(vocab)}, unk_token="<unk>"))
    (folder / "tokenizer.json").write_text(json.dumps(doc))
    source = json.loads((FOLDERS[kind] / "tokenizer_config.json").read_text())
    special = {key: source[key] for key in ("bos_token", "eos_token", "pad_token") if source.get(key)}
    (folder / "tokenizer_config.json").write_text(json.dumps(special))
    template = next(FOLDERS[kind].glob("chat_template.*"))
    text = template.read_text()
    if template.suffix == ".json":
        text = json.loads(text)["chat_template"]
    (folder / "chat_template.jinja").write_text(text)


def small(folder, kind, layout="packed", four=False, split_shared=False, **changes):
    outer = published(kind)
    c = outer.get("text_config", outer)
    c.update(hidden_size=64, vocab_size=128, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=512, eos_token_id=2)
    if kind == VL:
        c.update(head_dim=32, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, bos_token_id=1)
        c["rope_scaling"]["mrope_section"] = [6, 5, 5]
        outer.update(image_token_id=5, video_token_id=7, vision_start_token_id=6, vision_end_token_id=4,
                     vision_config=VISION | dict(model_type=kind))
        pre = json.loads((FOLDERS[kind] / "preprocessor_config.json").read_text())
        (folder / "preprocessor_config.json").write_text(json.dumps(pre | dict(patch_size=8)))
    elif kind == ERNIE:
        c.update(moe_num_experts=8, moe_k=2, moe_intermediate_size=32)
    else:
        c.update(head_dim=32)
    c.update(changes)
    rng = np.random.default_rng(42)
    w = {}

    def matrix(*shape):
        if four:
            # Also exactly representable if a table or router keeps eight bits.
            a = rng.integers(-1, 2, shape)
            a.reshape(-1, 32)[:, 0] = 1
            return (a * (7*127 / 8192)).astype("f4")
        # Exact row scales in eight bits make even small changes to a bias visible.
        a = rng.integers(-83, 84, shape)
        rows = a.reshape(-1, shape[-1])
        rows[np.arange(len(rows)), rng.integers(shape[-1], size=len(rows))] = 127
        return (a / 512).astype("f4")

    base = "model.language_model." if kind == VL else "model."
    w[base + "embed_tokens.weight"] = matrix(128, 64)
    w[base + "norm.weight"] = rng.normal(1, .1, 64).astype("f4")
    if not outer["tie_word_embeddings"]:
        w["lm_head.weight"] = matrix(128, 64)
    for i in range(4):
        p = base + f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            w[p + norm + ".weight"] = rng.normal(1, .1, 64).astype("f4")
        d = c.get("head_dim", 16)
        for part, heads in zip("qkv", (4, 2, 2)):
            key = p + "self_attn." + part
            w[key + "_proj.weight"] = matrix(heads*d, 64)
            if c.get("attention_bias"):
                w[key + "_proj.bias"] = rng.normal(0, .1, heads*d).astype("f4")
            if kind == VL and part != "v":
                w[key + "_norm.weight"] = rng.normal(1, .1, d).astype("f4")
        w[p + "self_attn.o_proj.weight"] = matrix(64, 4*d)
        p += "mlp."

        def feed(prefix, width):
            for part in ("gate", "up", "down"):
                w[prefix + part + "_proj.weight"] = matrix(64, width) if part == "down" else matrix(width, 64)

        end = c.get("moe_layer_end_index", -1)
        if kind == SEED or kind == ERNIE and not (c["moe_layer_start_index"] <= i <= (3 if end == -1 else end)
                                                   and (i+1) % c["moe_layer_interval"] == 0):
            feed(p, 96)
            continue
        n = c.get("moe_num_experts", c.get("num_experts"))
        w[p + "gate.weight"] = matrix(n, 64)
        if kind == ERNIE:
            w[p + "moe_statics.e_score_correction_bias"] = rng.normal(0, .12, (1, n)).astype("f4")
            if shared := c["moe_num_shared_experts"]:
                feed(p + "shared_experts.", 32*shared)
                # With experts.with_dense each piece of the down projection gets its own scales.
                if split_shared and shared > 1 and not four:
                    w[p + "shared_experts.down_proj.weight"][:, ::32] = 127/512
        p += "experts."
        if kind == ERNIE or layout == "individual":
            for j in range(n):
                feed(p + str(j) + ".", 32)
        else:
            gate, up = matrix(n, 32, 64), matrix(n, 32, 64)
            if layout == "packed":
                w[p + "gate_up_proj"] = np.concatenate((gate, up), 1).transpose(0, 2, 1)
            else:
                w[p + "gate_proj"], w[p + "up_proj"] = gate.transpose(0, 2, 1), up.transpose(0, 2, 1)
            w[p + "down_proj"] = matrix(n, 64, 32).transpose(0, 2, 1)
    if kind == VL:
        w.update({"model." + key: x for key, x in tower()[1].items()})
    if kind == ERNIE:
        w["model.mtp_block.proj.weight"] = matrix(64, 64)
    write_original(folder, "llama", w)
    (folder / "config.json").write_text(json.dumps(outer))
    words(folder, kind)
    return c, w
