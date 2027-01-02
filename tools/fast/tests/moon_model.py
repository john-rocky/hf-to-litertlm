"""Small examples and full sparse headers from the two authors' checkpoints."""
import json
import math

import numpy as np

from tests import makers
from tests.latent_model import settings, shapes
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import write_original


def source(kind):
    return makers.of_kind(kind)


def published(folder, kind):
    directory = source(kind)
    for name in ("config.json", "preprocessor_config.json", "generation_config.json"):
        if (directory / name).exists():
            (folder / name).write_bytes((directory / name).read_bytes())
    return json.loads((folder / "config.json").read_text())


def headers(folder, kind):
    c = published(folder, kind)
    text = c.get("text_config", c)
    header, offset = {}, 0
    for line in (source(kind) / "tensors.json").read_text().splitlines():
        row = json.loads(line)
        name = row["name"]
        names = [name]
        if ".N." in name:
            experts = ".experts." in name
            count = row["count"] // (text["n_routed_experts"] if experts else 1)
            first = text["first_k_dense_replace"] if count < text["num_hidden_layers"] and count > 1 else 0
            names = [name.replace(".N.", f".{i}.", 1) for i in range(first, first+count)]
            if experts:
                names = [key.replace(".N.", f".{j}.") for key in names for j in range(text["n_routed_experts"])]
        assert (len(names), min(names), max(names)) == (row["count"], row["first"], row["last"])
        for key in names:
            end = offset + 2 * math.prod(row["shape"])
            header[key] = dict(dtype=row["type"], shape=row["shape"], data_offsets=[offset, end])
            offset = end
    raw = json.dumps(header).encode()
    with (folder / "model.safetensors").open("wb") as file:
        file.write(len(raw).to_bytes(8, "little") + raw)
        file.truncate(file.tell() + offset)
    return c


def checkpoint(folder, kind, **changes):
    kimi = kind == "kimi_vl"
    outer = published(folder, kind)
    c = settings("deepseek_v3" if kimi else kind) | dict(num_hidden_layers=2, vocab_size=267, bos_token_id=1) | changes
    if kimi:
        c["rope_theta"] = 800000.
    rng = np.random.default_rng(414 if c.get("q_lora_rank") else 413)
    weights = {}
    for name, shape in shapes(c):
        if name.startswith(("model.layers.2.", "model.layers.3.")):
            continue
        if len(shape) == 1:
            value = rng.normal(float("norm" in name), .1, shape)
        elif name.endswith("kv_b_proj.weight"):
            # Random coordinate selections leave folded rows exactly representable in INT8.
            value = np.vstack([np.eye(16)[rng.permutation(16)[:count]] for _ in range(4) for count in (12, 10)])
        else:
            value = rng.integers(-65, 66, shape)
            value[np.arange(len(value)), rng.integers(shape[1], size=len(value))] = 127
            value = value / 1024
        weights[name] = value.astype("<f4")
    words = ["<unk>", "<|start|>", "<|end|>"]
    if kimi:
        words += ["<|media_pad|>", "<|media_start|>", "<|media_content|>", "<|media_end|>",
                  "<|im_user|>", "<|im_assistant|>", "<|im_system|>", "<|im_middle|>"]
        words[2] = "<|im_end|>"
        text = {k: v for k, v in c.items() if k not in ("model_type", "architectures")}
        vision = outer["vision_config"] | dict(hidden_size=32, num_attention_heads=4, intermediate_size=48,
                                               num_hidden_layers=2, init_pos_emb_height=5, init_pos_emb_width=7)
        outer.update(text_config=text, vision_config=vision, vocab_size=c["vocab_size"], media_placeholder_token_id=259)
        raw = {"language_model."+k: v for k, v in weights.items()}
        for i in range(2):
            raw[f"language_model.model.layers.{i}.self_attn.rotary_emb.inv_freq"] = np.ones(8, "<f4")
        for line in (source(kind) / "tensors.json").read_text().splitlines():
            row = json.loads(line)
            if row["name"].startswith("language_model."):
                continue
            for i in range(min(row["count"], 2)):
                name = row["name"].replace(".N.", f".{i}.")
                shape = (5, 7, 32) if "pos_emb" in name else tuple({1152: 32, 3456: 96, 4304: 48, 4608: 128, 2048: 64}.get(n, n) for n in row["shape"])
                raw[name] = rng.normal(float("norm" in name and "weight" in name), .06, shape).astype("<f4")
    else:
        outer = c | dict(auto_map=outer["auto_map"])
        raw = weights
        words += [f"<extra{i}>" for i in range(8)]
    write_original(folder, "llama", raw)
    (folder / "config.json").write_text(json.dumps(outer))
    (folder / "generation_config.json").write_text(json.dumps(dict(bos_token_id=1, eos_token_id=2)))
    path = folder / "tokenizer.json"
    token = json.loads(path.read_text())
    token["added_tokens"] = [dict(token["added_tokens"][0], id=i if i < 3 else i+256, content=w) for i, w in enumerate(words)]
    path.write_text(json.dumps(token))
    byte_tokenizer(path)
    if kimi:
        (folder / "chat_template.jinja").write_bytes((source(kind) / "chat_template.jinja").read_bytes())
    else:
        meta = json.loads((source(kind) / "tokenizer_config.json").read_text())
        (folder / "tokenizer_config.json").write_text(json.dumps(dict(bos_token=words[1], eos_token=words[2])))
        (folder / "chat_template.jinja").write_text(meta["chat_template"])
    return c, weights
