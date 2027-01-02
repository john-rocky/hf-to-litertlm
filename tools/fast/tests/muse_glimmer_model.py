"""A four-layer checkpoint and a direct translation of the Transformers text forward pass."""
import json

import numpy as np

from tests.test_expert_checks import byte_tokenizer
from tests.test_original import BASE, OWN, write_original

TEXT = "muse_glimmer_text"
ROOT = "model.language_model."
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")


def settings():
    text = BASE | OWN[TEXT] | dict(model_type=TEXT, vocab_size=259, final_logit_softcapping=.43)
    del text["rope_theta"], text["hidden_act"]
    return dict(model_type="muse_glimmer", architectures=["MuseGlimmerForConditionalGeneration"],
                text_config=text, vision_config=dict(model_type="muse_glimmer_vision"),
                image_token_id=257, video_token_id=258)


def checkpoint(folder, alter=None):
    outer = settings()
    rng = np.random.default_rng(358)
    w = {}

    def add(name, shape, std=.08, mean=0.):
        w[name + ".weight"] = rng.normal(mean, std, shape).astype("<f4")

    add(ROOT + "embed_tokens", (259, 64), .012)
    add(ROOT + "norm", (64,), .12, 1.)
    add("lm_head", (259, 64), .14)
    for i in range(4):
        p = ROOT + f"layers.{i}."
        for norm in NORMS:
            add(p + norm, (64,), .12)
        for part in ("q", "k", "v", "gate"):
            add(p + "self_attn." + part + "_proj", (32 if part in ("k", "v") else 64, 64))
        # Small outputs make the two epsilons easy to distinguish.
        add(p + "self_attn.o_proj", (64, 64), .001)
        add(p + "mlp.gate_proj", (96, 64))
        add(p + "mlp.up_proj", (96, 64))
        add(p + "mlp.down_proj", (64, 96), .001)
    for part in ("vision_adapter.fc1", "vision_projection", "vision_tower.ln_pre"):
        add("model." + part, (4, 4))
    if alter:
        alter(w)
    write_original(folder, TEXT, w)
    (folder / "config.json").write_text(json.dumps(outer))
    byte_tokenizer(folder / "tokenizer.json")
    return outer, w


def forward(c, w, tokens):
    """Use the unmodified checkpoint, including the four offsets in each layer."""
    eps, post = c["rms_norm_eps"], c["post_norm_eps"]
    d, heads, kv = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    pos = np.arange(len(tokens))
    inv = c["rope_parameters"]["rope_theta"] ** (-np.arange(0, d, 2) / d)
    angles = np.tile(pos[:, None] * inv, (1, 2))

    def rotate(x):
        first, second = np.split(x, 2, axis=-1)
        return x * np.cos(angles) + np.concatenate((-second, first), axis=-1) * np.sin(angles)

    def rms(x, epsilon):
        return x * (np.mean(x ** 2, axis=-1, keepdims=True) + epsilon) ** -.5

    h = rms(w[ROOT + "embed_tokens.weight"][tokens].astype("f8"), eps)
    for i, kind in enumerate(c["layer_types"]):
        p = ROOT + f"layers.{i}."

        def project(x, name):
            return x @ w[p + name + "_proj.weight"].T

        def norm(x, index):
            return rms(x, post if index % 2 else eps) * (1. + w[p + NORMS[index] + ".weight"])

        x = norm(h, 0)
        q, k, v = (project(x, "self_attn." + part).reshape(len(tokens), -1, d).transpose(1, 0, 2)
                   for part in ("q", "k", "v"))
        q = rms(q, eps) * c["qk_scale_factor"]
        k = rms(k, eps)
        if c["layer_rope_theta"][i]:
            q, k = rotate(q), rotate(k)
        k, v = (np.repeat(y, heads // kv, axis=0) for y in (k, v))
        scores = q @ k.transpose(0, 2, 1) * d ** -.5
        allowed = pos <= pos[:, None]
        if kind == "sliding_attention":
            allowed &= pos > pos[:, None] - c["sliding_window"]
        scores = np.where(allowed, scores, -np.inf)
        shares = np.exp(scores - scores.max(-1, keepdims=True))
        shares /= shares.sum(-1, keepdims=True)
        a = (shares @ v).transpose(1, 0, 2).reshape(len(tokens), -1)
        a *= 1 / (1 + np.exp(-project(x, "self_attn.gate")))
        h += norm(project(a, "self_attn.o"), 1)
        x = norm(h, 2)
        gate = project(x, "mlp.gate")
        y = gate / (1 + np.exp(-gate)) * project(x, "mlp.up")
        h += norm(project(y, "mlp.down"), 3)
    h = rms(h, eps) * w[ROOT + "norm.weight"]
    logits = (h @ w["lm_head.weight"].T) * c["output_multiplier"]
    cap = c["final_logit_softcapping"]
    return cap * np.tanh(logits / cap)
