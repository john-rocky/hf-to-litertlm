"""A small document checkpoint and a direct, causal float64 decoder."""
import json

import numpy as np

from fast import ocr, ocr_eye, read_hf
from tests.picture_model import save
from tests.plain_router import softmax, silu
from tests.test_expert_checks import byte_tokenizer


def checkpoint(folder, size=512, name="DeepseekOCR"):
    words = ["<bos>", "<eos>", "<image>", *ocr.MARKS]
    added = [dict(id=i if i < 3 else i+256, content=w, special=True,
                  single_word=False, normalized=False, lstrip=False, rstrip=False) for i, w in enumerate(words)]
    path = folder / "tokenizer.json"
    path.write_text(json.dumps(dict(added_tokens=added[:3])))
    byte_tokenizer(path)
    path.write_text(json.dumps(json.loads(path.read_text()) | dict(added_tokens=added)))
    (folder/"tokenizer_config.json").write_text(json.dumps(dict(bos_token=words[0], eos_token=words[1])))
    text = dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=3,
                vocab_size=256+len(words), intermediate_size=128, max_position_embeddings=8192, bos_token_id=0,
                eos_token_id=1, use_mla=False, topk_method="greedy", first_k_dense_replace=1, n_shared_experts=2,
                moe_intermediate_size=32, num_experts_per_tok=6, n_routed_experts=8)
    sam = dict(layers=2, heads=2, width=16, global_attn_indexes=[1], downsample_channels=[16, 16])
    clip = dict(layers=2, heads=2, width=16, image_size=224, patch_size=14)
    v = dict(image_size=size, width={"sam_vit_b": sam, "clip-l-14-224": clip})
    projector = dict(model_type="mlp_projector", projector_type="linear", input_dim=32, n_embed=64)
    config = dict(model_type="deepseek_vl_v2", architectures=[name+"ForCausalLM"], language_config=text,
                  vision_config=v, projector_config=projector, bos_token_id=0, eos_token_id=1)
    if name == "UnlimitedOCR":
        config.update(model_type="unlimited_ocr", sliding_window=128, sliding_window_size=128)
        text["sliding_window_size"] = 128
    (folder/"config.json").write_text(json.dumps(config))
    c = read_hf.read_settings(folder)[2]
    eye = ocr_eye.settings(folder, c, [256], 8, frozenset())
    shapes = dict(eye.shapes())
    shapes.update({"model.embed_tokens.weight": (c.vocab, 64), "lm_head.weight": (c.vocab, 64), "model.norm.weight": (64,)})
    for i in range(3):
        prefix = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes[prefix+norm+".weight"] = (64,)
        for part in "qkvo":
            shapes[prefix+f"self_attn.{part}_proj.weight"] = (64, 64)
        p = prefix+"mlp."
        branches = [("", 128)]
        if i:
            shapes[p+"gate.weight"] = (8, 64)
            branches = [("shared_experts.", 64)]+[(f"experts.{j}.", 32) for j in range(8)]
        for branch, ffn in branches:
            for part in ("gate", "up", "down"):
                shapes[p+branch+part+"_proj.weight"] = (64, ffn) if part == "down" else (ffn, 64)
    rng = np.random.default_rng(1284)
    weights = {}
    for key, shape in shapes.items():
        gain = len(shape) == 1 and key.endswith(".weight")
        scale = .12 if len(shape) == 1 or "pos" in key else .62 / np.sqrt(np.prod(shape[1:]))
        weights[key] = rng.normal(float(gain), scale, shape).astype("<f4")
    save(folder, {key: ("F32", a) for key, a in weights.items()})
    return config, weights, eye


def logits(weights, rows, prompt=None):
    x = rows.astype("f8")
    n = len(rows)
    angle = np.arange(n)[:, None, None] / 10000.**(np.arange(8)/8)

    def norm(x, name):
        return x/np.sqrt((x**2).mean(-1, keepdims=True)+1e-6)*weights[name+".weight"]

    def rotate(x):
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate([a*np.cos(angle)-b*np.sin(angle), b*np.cos(angle)+a*np.sin(angle)], -1)

    def mlp(y, name):
        gate, up, down = [weights[name+s+"_proj.weight"] for s in ("gate", "up", "down")]
        return (silu(y @ gate.T)*(y @ up.T)) @ down.T

    for i in range(3):
        p = f"model.layers.{i}."
        y = norm(x, p+"input_layernorm")
        q, k, v = [(y @ weights[p+"self_attn."+s+"_proj.weight"].T).reshape(n, 4, 16) for s in "qkv"]
        scores = np.einsum("ihd,jhd->hij", rotate(q), rotate(k))/4
        scores[:, *np.triu_indices(n, 1)] = -np.inf
        if prompt:
            for t in range(prompt+128, n):
                scores[:, t, prompt:t-127] = -np.inf
        attention = np.einsum("hij,jhd->ihd", softmax(scores), v)
        x += attention.reshape(n, 64) @ weights[p+"self_attn.o_proj.weight"].T
        y = norm(x, p+"post_attention_layernorm")
        p += "mlp."
        if i == 0:
            x += mlp(y, p)
        else:
            shares = softmax(y @ weights[p+"gate.weight"].T)
            for token, probs in enumerate(shares):
                for expert in probs.argsort()[-6:]:
                    x[token] += probs[expert]*mlp(y[token], p+f"experts.{expert}.")
            x += mlp(y, p+"shared_experts.")
    return norm(x, "model.norm") @ weights["lm_head.weight"].T


def stored(file, original):
    """Expand this tiny file to matrices in the author's order."""
    from fast.check_model import Numbers
    from fast.check_checkpoint import expected

    numbers = Numbers(file, original, None, None)
    weights = {}
    for name, role, _, shape in expected(original.config, "deepseek_vl_v2"):
        key = name.split(".")[2]+"."+role if name.startswith("model.layers.") else role
        if key == "embed":
            weights[name] = numbers.table.floats(0, shape[0])
        elif len(shape) == 1:
            weights[name] = numbers(key)
        else:
            stack, first, count = numbers.parts[key]
            weights[name] = np.vstack([m.floats(0, m.rows) for m in stack])[first:first+count]
        assert weights[name].shape == shape
    for i, tables in numbers.experts.items():
        for part, table in tables.items():
            for j in range(8):
                weights[f"model.layers.{i}.mlp.experts.{j}.{part}_proj.weight"] = table.floats(j)
    return weights
