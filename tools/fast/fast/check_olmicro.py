"""What the tensors of an Olmicro checkpoint are, for the check of a written file. The writer (olmicro.py) has its own names and its own sums."""
import numpy as np

from . import bailing_file
from .errors import Refused

KIND = "olmicro"
TABLE_NORM = "gain of the table"
ROLES = {
    **{f"linear_attn.{x}_proj": x for x in "qkvoab"}, "linear_attn.g_proj": "z",
    **{f"linear_attn.{x}_conv1d": f"{x} filter" for x in "qkv"},
    "linear_attn.A_log": "rate", "linear_attn.dt_bias": "a_bias", "linear_attn.o_norm": "norm in front of z",
    "self_attn.attn_gate": "channel_gate",
    "post_attention_layernorm": "norm behind the first part", "ffn_layernorm": "second norm", "post_feedforward_layernorm": "third norm",
}


class Table:
    """The rows of the token table behind the scale and the norm that the model puts on them."""

    computed = True  # so the last digit may differ

    def __init__(self, tensor, scale, epsilon, gain):
        self.tensor, self.data = tensor, tensor.data
        self.scale, self.epsilon, self.gain = scale, epsilon, gain

    def floats(self, start, stop):
        rows = self.tensor.floats(start, stop).astype("f8")
        # With x = scale * row: gain * x / sqrt(mean(x^2) + e) = gain * row / sqrt(mean(row^2) + e / scale^2)
        energy = np.einsum("ij,ij->i", rows, rows) / rows.shape[1] + self.epsilon / self.scale**2
        return (rows * self.gain / np.sqrt(energy)[:, None]).astype("f4")


def part(layer, short, default):
    """`layer`: the match of a name in a layer. `default`: what other types of models call this."""
    if layer:
        return ROLES.get(layer[2], default)
    return TABLE_NORM if short == "embed_norm.weight" else default


def fold(found, settings):
    """Replaces what the file holds in another form than the checkpoint."""
    bailing_file.vectors(found, settings)
    gain, table = found.pop((None, TABLE_NORM), None), found.get((None, "table"))
    if gain is None or table is None or gain.data.size != table.data.shape[1]:
        raise Refused("Give model.embed_tokens.weight and a model.embed_norm.weight with one number for each of its columns.")
    if settings["tie_word_embeddings"]:
        head = found.get((None, "head"))
        if head is not None and (head.data.shape != table.data.shape or any(
                not np.array_equal(head.floats(start, start + 256), table.floats(start, start + 256)) for start in range(0, len(table.data), 256))):
            raise Refused("The tied lm_head.weight differs from the token table.")
        found[None, "head"] = table
    elif (None, "head") not in found:
        raise Refused("Olmicro needs lm_head.weight when tie_word_embeddings is false.")
    found[None, "table"] = Table(table, settings["embed_scale"], settings["embedding_norm_eps"], gain.floats(0, len(gain.data)).ravel().astype("f8"))


def states(graph, c):
    """Compare every input and output before reshaping the checkpoint's cache rows."""
    from .check_file import TYPE
    from .kv_cache import PORTS

    slots, wanted = graph.slots(), {}
    for i in range(c.layers):
        if i in c.conv_layers:
            conv, state = c.states(i)
            wanted[conv] = (1, c.conv_length - 1, c.channels)
            wanted[state] = (1, c.linear_heads, c.key_width, c.linear_value)
        else:
            wanted[f"kv_cache_k_{i}"] = (1, c.kv_heads, slots, c.head_dim)
            wanted[f"kv_cache_v_{i}"] = (1, c.kv_heads, c.head_dim, slots)
    for name in graph.signatures:
        tensors = graph.subgraph(name).tensors
        for ports in graph.ports(name):
            if different := {p for p in ports if p.startswith("kv_cache_")} ^ wanted.keys():
                raise Refused(f"The Olmicro state {min(different)} in {name} does not match the checkpoint's layer schedule.")
            for port, shape in wanted.items():
                t = tensors[ports[port]]
                kind = TYPE.INT8 if port.startswith(PORTS) and graph.file.kv_scales else TYPE.FLOAT32
                if t.type != kind or t.shape is None or tuple(t.shape) != shape:
                    dtype = "INT8" if kind == TYPE.INT8 else "FLOAT32"
                    raise Refused(f"The Olmicro state {port} in {name} must have shape {shape} and type {dtype} to match the checkpoint and cache format.")
