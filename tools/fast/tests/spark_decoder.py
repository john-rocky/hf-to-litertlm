"""Spark modeling_spark.py in PyTorch, without Transformers or a cache."""
from fast.optional_torch import torch


def rotate(x, positions, params):
    # modeling_spark.py:25-57. The second half starts halfway through the prefix.
    width = int(x.size(-1) * params["partial_rotary_factor"])
    inv = 1 / params["rope_theta"] ** (torch.arange(0, width, 2).float() / width)
    phase = torch.outer(positions.float(), inv).repeat(1, 2)
    prefix = x[..., :width]
    a, b = prefix.chunk(2, dim=-1)
    turned = prefix * phase.cos() + torch.cat((-b, a), dim=-1) * phase.sin()
    return torch.cat((turned, x[..., width:]), dim=-1)


def attention(x, weight, c, kind):
    h, k, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    positions = torch.arange(len(x))
    params = c["rope_parameters"][kind]
    qkv = x @ weight("self_attn.q_k_v_proj").T
    q, key, v = (z.view(len(x), -1, d).transpose(0, 1) for z in qkv.split([h*d, k*d, k*d], dim=-1))
    q, key = rotate(q, positions, params), rotate(key, positions, params)
    # modeling_spark.py:78-93, 146, 355-359
    scores = q @ key.repeat_interleave(h // k, 0).transpose(1, 2) * d**-.5
    age = positions[:, None] - positions
    allowed = age >= 0
    if kind == "sliding_attention":
        allowed &= age < c["sliding_window"]
    scores.masked_fill_(~allowed, -torch.inf)
    probs = (scores - scores.amax(-1, keepdim=True)).softmax(-1)
    y = probs @ v.repeat_interleave(h // k, 0)
    gate = (x @ weight("self_attn.g_proj").T).sigmoid()
    y = (y.transpose(0, 1) * gate[..., None]).flatten(1)
    return y @ weight("self_attn.out_proj").T, key, v


def forward(c, weights, tokens):
    def norm(x, gain):
        return gain * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + c["rms_norm_eps"]))

    w = {name: torch.from_numpy(value) for name, value in weights.items()}
    h = w["model.embedding.weight"][tokens]
    cache = {}
    for i, kind in enumerate(c["layer_types"]):
        def weight(name):
            return w[f"model.layers.{i}.{name}.weight"]

        y, key, value = attention(norm(h, weight("input_layernorm")), weight, c, kind)
        for part, rows in zip("kv", (key, value)):
            cache[f"kv_cache_{part}_{i}"] = rows.transpose(0, 1).numpy()
        h = h + y
        x = norm(h, weight("post_attention_layernorm"))
        gate = torch.nn.functional.gelu(x @ weight("mlp.gate_proj").T)
        h = h + (gate * (x @ weight("mlp.up_proj").T)) @ weight("mlp.down_proj").T
    head = w["model.embedding.weight" if c["tie_word_embeddings"] else "lm_head.weight"]
    return (norm(h, w["model.norm.weight"]) @ head.T).numpy(), cache
