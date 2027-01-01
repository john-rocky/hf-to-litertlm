"""Small deterministic checkpoints for TinyNX, KLM and Kestrel."""
import json
import numpy as np

from fast.graph import frequencies
from fast.hf_config import to_config
from fast.small_hybrids import layout

MODELS = "tinynx", "klm", "kestrel"
TOKENS = [5, 6, 7, 8, 3, 5, 6, 2, 5, 6, 7, 9, 0, 5, 6, 7, 2, 4, 5, 6, 7, 8, 9, 4, 2, 2, 8, 5, 6, 7, 5, 6, 7, 5, 4, 9, 6]


def settings(kind):
    name = {"tinynx": "TinyNX", "klm": "KLM", "kestrel": "Kestrel"}[kind]
    c = dict(model_type=kind, architectures=[name + "ForCausalLM"], hidden_size=64, intermediate_size=96,
             num_hidden_layers=4, max_position_embeddings=128, num_attention_heads=4, num_key_value_heads=2,
             vocab_size=128, gdn_head_dim=32, eos_token_id=2, pad_token_id=0, tie_word_embeddings=True,
             rms_norm_eps=1e-6, rope_theta=10000., auto_map={"AutoConfig": f"configuration_{kind}.{name}Config",
             "AutoModelForCausalLM": f"modeling_{kind}.{name}ForCausalLM"})
    if kind == "tinynx":
        c.update(d_model=64, d_ff=96, num_physical_layers=4, full_attn_interval=2, gdn_num_heads=2,
                 gqa_num_heads=4, gqa_num_kv_heads=2, gqa_head_dim=16, max_seq_len=128, shared_layer_indices=[2, 3],
                 gdn_chunk_size=8, gdn_allow_neg_eigval=True, gdn_conv_kernel=4, qk_norm=True, attn_gate_mode="elementwise",
                 use_value_residual=True, partial_rotary_factor=.5, rope_theta=100000.)
    else:
        c.update(attention_every=2, gdn_heads=2, gdn_norm_eps=1e-5, bos_token_id=1)
        if kind == "klm":
            c.update(n_bigrams=5, n_trigrams=4, ngram_dim=32, decay_floor=-20.)
        else:
            c.update(lookup_rows=[5, 4], lookup_dim=32, repeat=[1, 3], gate_rank=32, erase_rank=[16, 32],
                     attnres_group=3, compose_misses=True, recurrent_rule="kda_plus", write_rank=0, static_query_gain=True)
    return c


def tensors(settings):
    c = to_config(settings)
    rng = np.random.default_rng(42)
    tensors = {}
    for name, (source, shape, _, _) in layout(c).items():
        if source in tensors:
            continue
        center = 1. if "norm" in name or name.endswith((".gain", "absorb", ".qn", ".kn")) else 0.
        scale = .05
        if name.endswith("filter"):
            scale = .35
        if name.endswith("blend"):
            center, scale = .55, .25
        tensors[source] = rng.normal(center, scale, shape).astype("<f4")
    if c.lexical:
        prefix = "model.lexical." if c.erase else "model.memory."
        tensors[prefix + "bigram_keys"] = np.array([5, 4*128+5, 5*128+6, 6*128+7, 7*128+8], "<i4")
        tensors[prefix + "trigram_keys"] = np.array([5, 646, 4*128**2+646, 5*128**2+6*128+7], "<i8")
    else:
        inv = frequencies(c.theta, c.turned)
        a = np.arange(128, dtype="f4")[:, None] * np.tile(inv, 2)
        for key, x in (("cos_cached", np.cos(a)), ("sin_cached", np.sin(a)), ("inv_freq", inv)):
            tensors["rotary_emb." + key] = x
    return tensors


def write(folder, kind):
    folder.mkdir(exist_ok=True)
    spec = settings(kind)
    weights = tensors(spec)
    header, data = {}, bytearray()
    for name, x in weights.items():
        dtype = {"f": "F32", "i": "I" + str(x.itemsize * 8)}[x.dtype.kind]
        header[name] = dict(dtype=dtype, shape=list(x.shape), data_offsets=[len(data), len(data) + x.nbytes])
        data.extend(x.tobytes())
    raw = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + data)
    (folder / "config.json").write_text(json.dumps(spec))
    words = ["<unk>", "<|start|>", "<|end|>", *(f"word{i}" for i in range(125))]
    added = [dict(id=i, content=w, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False) for i, w in enumerate(words[:3])]
    tokenizer = dict(added_tokens=added, model=dict(type="WordLevel", vocab={w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer))
    (folder / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ '<|start|>' + m.role + '\\n' + m.content + '<|end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|start|>assistant\\n' }}{% endif %}")
    return folder
