"""Read the schedule of a Nemotron-H file and check it against the graphs.

The note distinguishes dense blocks, which have no ports. Recover dimensions from
decode. As for paired layers, the proof then uses the places of the weights.
"""
import math
from types import SimpleNamespace

import numpy as np

from . import metadata, precision
from .errors import Refused
from .read_hf import shapes
from .record import NemotronConfig
from .stored import StoredMatrix, StoredRow


def dimensions(call, blocks, tensors):
    vocab, hidden = tensors["head"].shape
    eps = next(op.attributes["epsilon"] for op in call.graph.operators if op.kind == "odml.rms_norm")
    cache = call.inputs["mask"].shape[-1]
    heads, keys, width = 1, 1, 16
    if "*" in blocks:
        i = blocks.index("*")
        _, keys, _, width = call.inputs[f"kv_cache_k_{i}"].shape
        heads = tensors[f"{i}.o"].shape[1] // width
    ffn = tensors[f"{blocks.index('-')}.up"].shape[0] if "-" in blocks else hidden
    h, d, s, groups = 0, 16, 16, 1
    if "M" in blocks:
        i = blocks.index("M")
        _, h, s, d = call.inputs[f"kv_cache_mr_{i}"].shape
        channels = call.inputs[f"kv_cache_mc_{i}"].shape[-1]
        groups = (channels - h * d) // (2 * s)
    return NemotronConfig(len(blocks), hidden, heads, keys, width, ffn, vocab, cache, 10000., eps,
                          prefill_input="tokens", blocks=blocks, mamba_heads=h, mamba_width=d, state_size=s,
                          groups=groups, back="back" in tensors, q_scale=float(np.float32(width ** -.5)))


def load(old):
    blocks = tuple(old.section.items["nemotron_h"])
    if not blocks or set(blocks) - set("M*-") or not precision.fact(old.section):
        raise Refused("Check the Nemotron-H schedule and the 32-bit activation setting in the file.")
    graph = old.decode.graph
    tensors = {t.name: t for t in graph.tensors if t.place}
    try:
        c = old.config = dimensions(old.decode, blocks, tensors)
    except (ValueError, KeyError, StopIteration, ZeroDivisionError) as e:
        raise Refused(f"Check the block sizes and ports of the Nemotron-H decoder ({e}).") from None
    notes = [s for s in old.container.sections if s.kind == "ExecutorMetadataProto"]
    if len(notes) != 1 or bytes(old.container.data(notes[0])) != metadata.caches(c).SerializeToString(deterministic=True):
        raise Refused("The state buffers disagree with the Nemotron-H schedule. Rebuild the file from the original.")
    old.matrices, old.biases, rows = {}, {}, {}
    for name, size in shapes(c).items():
        layer, _, role = name.rpartition(".")
        joined = layer + ".qkv"
        runs = None
        if role in ("q", "k", "v") and joined in tensors:
            start = {"q": 0, "k": c.heads, "v": c.heads + c.kv_heads}[role] * c.head_dim
            runs = [(start, size[0])]
        tensor = tensors.get(joined if runs else name)
        row = len(size) == 1 or role == "filter"
        shape = (1, math.prod(size)) if row else size
        if tensor is None:
            raise Refused(f"The Nemotron-H schedule needs {name} in decode. Check the checkpoint and block order.")
        weight = (StoredRow if row else StoredMatrix)(graph, tensor, runs)
        if weight.shape != shape:
            raise Refused(f"Check {name} in decode. Its size must be {shape}.")
        if row:
            values = tensor.values()
            if not np.isfinite(values).all() or role == "rate" and np.any(values >= 0):
                raise Refused(f"Check {name}. Nemotron-H needs finite constants and negative rates.")
            old.biases[weight.at] = name
        old.matrices[name], rows[name] = weight, runs
    for signature in old.model.signature_names:
        call = old.model.signature(signature)
        for t in call.graph.tensors:
            if t.place and t.name in tensors and t.name in old.matrices and t.place != tensors[t.name].place:
                raise Refused(f"Use the same {t.name} in {signature} and decode.")
    first = f"{blocks.index('*')}." if "*" in blocks else ""
    old.roles = SimpleNamespace(first=first, rows=rows)
    old.experts = old.front = None
    old.passes = old.in_pieces = old.is_wide = False
