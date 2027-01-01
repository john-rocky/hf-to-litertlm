"""One symmetric step per key or value cache. Only the GPU stores the byte with an offset of 128."""
import re
from dataclasses import replace

import numpy as np

from .errors import Refused

PORTS = ("kv_cache_k_", "kv_cache_v_")
DESCRIPTION = "fast.py KV balance "
WRITE, ATTEND, PRODUCT = "odml.cache_update", "odml.sdpa_transposed", "odml.runtime_bmm"


def quarters(n):
    """2 ** (n / 4) with the same bits on every processor."""
    n = np.asarray(n)
    return np.ldexp(np.array([1, 1.18920711500272, 1.41421356237310, 1.68179283050743], "f4")[n % 4], n // 4)


def codes(x, step):
    return np.clip(np.rint(x / step), -128, 127).astype(np.int8)


def rounded(x, step):
    # The unsigned bytes of the GPU and the signed bytes of the graph give the same numbers.
    byte = np.clip(np.rint(x / step) + 128, 0, 255)
    return (byte - 128) * step


def rounded_pair(steps, k, v):
    return rounded(k, steps[0]), rounded(v, steps[1])


def scale(tensor):
    q = tensor.quantization
    if (tensor.type != "INT8" or not q or q.vector(2)[1] != 1 or q.number(6) or
            q.vector(3)[1] != 1 or q.numbers(3, "<i8")[0] or q.number(4, "B")):
        raise Refused("Each INT8 cache needs one scale and a zero point of zero.")
    step = float(q.numbers(2, "<f4")[0])
    if not np.isfinite(step) or step <= 0:
        raise Refused("Each INT8 cache needs a finite positive scale.")
    return step


def same(x, y):
    if x.shape != y.shape or x.type != y.type or x.type == "INT8" and scale(x) != scale(y):
        raise Refused("The shape, type or scale of an INT8 cache differs inside its operator.")


def checked(call, ports):
    """Match the two ends of each port to its update, including a last layer that only writes."""
    def names(mapping):
        return {name: t for name, t in mapping.items() if name.startswith(PORTS)}

    old, new = names(call.inputs), names(call.outputs)
    if old.keys() != ports.keys() or new.keys() != ports.keys():
        raise Refused(f"{call.name} has a different set of INT8 caches.")
    for name in old:
        same(old[name], ports[name])
        same(new[name], ports[name])
    writes, readers = set(), {v: k for k, v in new.items()}
    caches = set(old.values()) | set(readers)
    for op in call.graph.operators:
        if not caches.intersection(op.inputs):
            continue
        if op.kind not in (WRITE, ATTEND, PRODUCT) or op.body is None:
            raise Refused(f"{op.kind} cannot read this INT8 cache.")
        body = call.graph.model.graph(op.body)
        for outer, inner in ((op.inputs, body.inputs), (op.outputs, body.outputs)):
            if len(outer) != len(inner):
                raise Refused("An INT8 cache operator has a different number of ports inside.")
            for x, y in zip(outer, inner):
                same(x, y)
        if op.kind == WRITE:
            a = op.attributes
            if (len(op.inputs) != 7 or len(op.outputs) != 2 or a.get("is_ring_buffer")
                    or [a.get(k, n) for k, n in zip(("k_cache_ts_idx", "v_cache_ts_idx", "k_update_ts_idx", "v_update_ts_idx"), (2, 3, 2, 2))] != [2, 3, 2, 2]):
                raise Refused("An INT8 cache needs an ordinary update with keys first.")
            dims = tuple(a.get(name) for name in ("kv_cache_batch_size", "cache_size", "head_size"))
            j, slots, d = dims
            if (op.outputs[0].shape != (1, j, slots, d) or op.outputs[1].shape != (1, j, d, slots)
                    or op.inputs[0].shape != op.inputs[1].shape
                    or any(t.type not in ("FLOAT16", "FLOAT32") for t in op.inputs[:2])):
                raise Refused("The dimensions of an INT8 update disagree with its cache.")
            layer = readers.get(op.outputs[0], "").rsplit("_", 1)[-1]
            for i, part in enumerate("kv"):
                name = f"kv_cache_{part}_{layer}"
                step = a.get("scale_" + part)
                if (name in writes or old.get(name) is not op.inputs[3+i] or new.get(name) is not op.outputs[i]
                        or not isinstance(step, float) or step != scale(op.outputs[i])):
                    raise Refused(f"{call.name} has a wrong port or scale for {name}.")
                writes.add(name)
            updates = [s for s in body.operators if s.kind == "DYNAMIC_UPDATE_SLICE"]
            if len(updates) != 2 or sum(s.kind == "QUANTIZE" for s in body.operators) != 2:
                raise Refused("An INT8 cache update must quantize both new rows.")
            for s in updates:
                if scale(s.inputs[0]) != scale(s.inputs[1]) or scale(s.outputs[0]) != scale(s.inputs[0]):
                    raise Refused("An INT8 cache slice changes its scale.")
            check_padding(body)
        else:
            parts = "kv" if op.kind == ATTEND else "v" if op.attributes.get("is_src") else "k"
            args = op.inputs[1:1+len(parts)]
            if (len(args) != len(parts) or any(not readers.get(t, "").startswith(f"kv_cache_{p}_") for t, p in zip(args, parts))
                    or len({readers[t].rsplit("_", 1)[1] for t in args}) != 1
                    or "scale" in op.attributes and op.attributes["scale"] != scale(args[0])):
                raise Refused("An attention reads the wrong INT8 cache or scale.")
            if any(not any(s.kind == "DEQUANTIZE" and s.inputs[0] is t for s in body.operators) for t in body.inputs[1:1+len(parts)]):
                raise Refused("An attention does not unpack its INT8 cache.")
    if writes != old.keys():
        raise Refused(f"{call.name} does not update every INT8 cache.")


def check_padding(body):
    """The extra slots and the live prefix must use the step of the stored bytes."""
    for op in body.operators:
        if op.kind in ("SLICE", "RESHAPE", "TRANSPOSE", "SQUEEZE", "EXPAND_DIMS"):  # these copy bytes
            rows = op.inputs[:1]
        elif op.kind == "SELECT_V2":
            rows = op.inputs[1:]
        elif op.kind == "CONCATENATION":
            rows = op.inputs
        else:
            continue
        tensors = [*rows, *op.outputs]
        if any(t.type == "INT8" for t in tensors) and len({scale(t) for t in tensors}) != 1:
            raise Refused("An INT8 cache changes its scale in a padded write.")


def scales(model):
    calls = [model.signature(n) for n in model.signature_names if n in ("decode", "verify") or n.startswith("prefill")]
    if not any(t.type == "INT8" for call in calls for side in (call.inputs, call.outputs) for n, t in side.items() if n.startswith(PORTS)):
        return {}
    ports = {n: t for n, t in calls[0].inputs.items() if n.startswith(PORTS)}
    keys, values = ({name[len(prefix):] for name in ports if name.startswith(prefix)} for prefix in PORTS)
    if keys != values or not all(re.fullmatch("0|[1-9][0-9]{0,3}", index) for index in keys):
        raise Refused("An INT8 cache needs a key and a value port per attention layer.")
    for call in calls:
        checked(call, ports)
    return {int(i): tuple(scale(ports[p + i]) for p in PORTS) for i in sorted(keys, key=int)}


def configuration(model, c):
    steps = scales(model)
    if not steps:
        return c
    description = model.table.text(3)
    return replace(c, kv_scales=tuple(steps.get(i, ()) for i in range(c.layers)),
                   kv_balance=description if description.startswith(DESCRIPTION) else "")
