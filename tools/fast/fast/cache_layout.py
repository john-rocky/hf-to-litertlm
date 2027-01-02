"""Physical key and value lengths in a finished decoder. The mask still sets the context."""
from typing import NamedTuple

import numpy as np
from flatbuffers import flexbuffers

from .draft_caches import scratch
from .errors import Refused


class Layout(NamedTuple):
    lengths: dict  # physical slots by port, across signatures
    blocks: dict  # extra rows written by verify, before rounding


def layout(graph):
    """Trace combined writes to named K/V outputs. Ordinary and look-ahead writes have no block."""
    verify = "verify" in graph.signatures
    if not verify and ("decode" not in graph.signatures or
                       not getattr(graph.file, "kv_scales", None) and "per_layer_embeddings" not in graph.ports("decode")[0]):
        return Layout({}, {})
    signature = "verify" if verify else "decode"
    slots, sub = graph.slots(), graph.subgraph(signature)
    inputs, outputs = graph.ports(signature)
    if verify and ("tokens" not in inputs or not len(sub.tensors[inputs["tokens"]].shape)):
        raise Refused("The verify graph needs an input named tokens with a length.")
    width = int(sub.tensors[inputs["tokens"]].shape[-1]) if verify else 0
    pair = ("kv_cache_k_", "kv_cache_v_")
    names = {i: name for name, i in outputs.items() if name.startswith(pair)}
    blocks, declared = {}, {}
    for op in sub.operators if verify else ():
        if graph.name(op) != "odml.cache_update":
            continue
        extra = int(sub.tensors[op.inputs[0]].shape[2]) - width
        if extra > 0:
            size = flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes)).get("cache_size")
            if size is None or len(op.outputs) != 2 or len(op.inputs) < 5:
                raise Refused("The block write in verify needs a cache size and two cache ports.")
            for i, old in zip(op.outputs, op.inputs[3:5], strict=True):
                name = names.get(i)
                if not name or inputs.get(name) != old:
                    raise Refused("The block write in verify does not connect matching cache ports.")
                blocks[name], declared[name] = extra, size

    # Legacy files used the context for every write. Choose one layout for
    # the whole graph, independently of the shape of the cache under test.
    legacy = all(size == slots for size in declared.values())
    wanted = {name: slots + (0 if legacy else scratch(blocks.get(name, 0))) for name in names.values()}
    for name, size in declared.items():
        if size != wanted[name]:
            raise Refused(f"The block write to {name} needs {wanted[name]} slots.")
    for signature in graph.signatures:
        sub = graph.subgraph(signature)
        tensors = sub.tensors
        inputs, outputs = graph.ports(signature)
        if "mask" not in inputs or tensors[inputs["mask"]].shape[-1] != slots:
            raise Refused(f"The mask of {signature} needs {slots} slots.")
        for ports in (inputs, outputs):
            different = {name for name in ports if name.startswith(pair)} ^ wanted.keys()
            if different:
                raise Refused(f"The cache {min(different)} is missing from some ports of the decoder.")
            for name, length in wanted.items():
                shape = tensors[ports[name]].shape
                axis = 2 if name.startswith("kv_cache_k_") else 3
                if shape is None or len(shape) != 4 or shape[axis] != length:
                    raise Refused(f"The cache {name} of {signature} needs {length} slots.")
        # A kernel follows its attributes even when the body and ports agree.
        names = {inputs[name]: name for name in wanted}
        for op in sub.operators:
            if graph.name(op) != "odml.cache_update":
                continue
            attrs = flexbuffers.Loads(bytes(op.builtinOptions2.compositeAttributes))
            if len(op.outputs) != 2 or len(op.inputs) < 5:
                raise Refused(f"The cache write in {signature} needs two caches.")
            key, value = (names.get(i, "") for i in op.inputs[3:5])
            if not key.startswith(pair[0]) or value != pair[1] + key[len(pair[0]):]:
                raise Refused(f"The cache write in {signature} needs matching key and value ports.")
            for old, new in zip(op.inputs[3:5], op.outputs):
                name = names.get(old)
                if not name or new != outputs[name]:
                    raise Refused(f"The cache write in {signature} does not connect matching ports.")
                rows = int(tensors[inputs["input_pos"]].shape[0]) + (blocks.get(name, 0) if signature == "verify" else 0)
                if (attrs.get("cache_size") != wanted[name] or attrs.get("is_ring_buffer")
                        or any(tensors[i].shape[2] != rows for i in op.inputs[:2])):
                    raise Refused(f"The write to {name} in {signature} needs {rows} rows and {wanted[name]} slots.")
    return Layout(wanted, blocks)


def slots_first(cache, slots, name="", file=None):
    """The same cache with its slots as the first dimension, whatever the order in the file."""
    decoder = getattr(file, "decoder", None)
    known = decoder.cache_layout.lengths if decoder is not None else {}
    if "verify" in getattr(decoder, "signatures", {}) and cache.ndim == 4 and name.startswith(("kv_cache_k_", "kv_cache_v_")):
        axis = 2 if name.startswith("kv_cache_k_") else 3
        if cache.shape[axis] > slots and cache.shape[axis] != known.get(name):
            raise Refused(f"The reserve of {name} disagrees with the draft block.")
    length = known.get(name, slots)
    # The runtime can replace the context of an open decoder.
    if length != slots and length == decoder.slots() and (getattr(file, "kv_scales", None) or "verify" not in decoder.signatures):
        length = slots
    slots = length
    axes = [axis for axis, n in enumerate(cache.shape) if n == slots]
    if name in known or len(axes) > 1 and getattr(file, "made_here", False):
        axes = [i for i, part in enumerate("kv", 2) if cache.ndim == 4 and i in axes and name.startswith(f"kv_cache_{part}_")]
    if len(axes) != 1:
        raise Refused(f"a cache of the shape {list(cache.shape)}: these checks can not tell its {slots} slots from the rest.")
    return np.moveaxis(cache, axes[0], 0)
