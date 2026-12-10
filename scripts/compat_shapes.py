"""Predicates for the graph-observable part of pinned failure measurements."""

import hashlib
import json
import struct
from functools import partial
from math import prod

from litert_compat.probe.gen import build_probe_graph
from litert_compat.probe.signatures import signature_from_entry

from compat_rows import ROWS


def runtime_const(n):
    return len(n.inputs) == 2 and n.inputs[0].runtime and n.inputs[1].constant


def table_add(n, layout):
    if not runtime_const(n):
        return False
    a, b = n.inputs
    if not a.fixed or a.rank != 2:
        return False
    if layout == "4096":
        return a.shape == b.shape == (4096, 256)
    return b.shape == ((1,) + a.shape if layout == "mixed" else a.shape)


def scalar_broadcast(n):
    return (len(n.inputs) == 2 and any(t.runtime and t.rank == 0 for t in n.inputs)
            and any(t.rank is not None and t.rank > 0 for t in n.inputs))


def nonfinal_pad(n):
    a, padding = n.inputs
    if (a.rank != 3 or padding.shape != (3, 2) or padding.dtype != "int32"
            or not padding.constant or not padding.small_data or len(padding.small_data) != 24):
        return False
    values = struct.unpack("<6i", padding.small_data)
    return any(v > 0 for v in values[:4]) and values[4:] == (0, 0)


def select_rejected(n):
    cond, left, right = n.inputs
    out, = n.outputs
    return (cond.dtype not in ("bool", "float32", "float16") or
            any(t.fixed and out.fixed and t.shape != out.shape and not (t.constant and t.rank == 0)
                for t in (left, right)))


def update_too_large(n):
    array, update = n.inputs[:2]
    return (array.fixed and update.fixed and array.rank == update.rank
            and any(y > x for x, y in zip(array.shape, update.shape)))


def dim1(n):
    a, b = n.inputs
    return (a.fixed and b.fixed and a.rank == b.rank and a.rank >= 2
            and a.shape[:1] + a.shape[2:] == b.shape[:1] + b.shape[2:]
            and min(a.shape[1], b.shape[1]) == 1 < max(a.shape[1], b.shape[1]))


def channelwise(t):
    return t.constant and t.rank == 2 and t.scales > 1 and t.quant_axis == 0 and t.shape[0] == t.scales


def drq_fc(n):
    a, w = n.inputs[:2]
    y, = n.outputs
    return (a.runtime and a.dtype == y.dtype == "float32" and a.scales == y.scales == 0
            and w.dtype == "int8" and channelwise(w))


def int16_fc(n):
    a, w = n.inputs[:2]
    y, = n.outputs
    return (a.runtime and a.dtype == w.dtype == y.dtype == "int16" and a.scales and y.scales
            and channelwise(w) and all(b.dtype == "int32" for b in n.inputs[2:]))


def dequant_weight(n):
    w, = n.inputs
    return w.constant and w.dtype == "int8" and w.rank == 2 and n.outputs[0].dtype == "float32"


def weight_only_fc(n):
    a, w = n.inputs[:2]
    p = n.producers.get(w.index)
    return (a.dtype == "float32" and w.shape in ((2048, 7680), (2048, 2048))
            and p and p.node.op == "DEQUANTIZE" and dequant_weight(p))


def dequant_feeds_fc(n):
    y, = n.outputs
    if not dequant_weight(n) or y.shape != (4096, 4096):
        return False
    return any(c.node.op == "FULLY_CONNECTED" and c.inputs[1].index == y.index
               and c.inputs[0].runtime and c.inputs[0].dtype == "float32" and c.inputs[0].fixed
               and prod(c.inputs[0].shape) == 4096 for c in n.consumers[y.index])


def concat24(n):
    shape = n.outputs[0].shape
    return (shape in ((24, 8, 56, 128), (24, 1024, 8)) and len(n.inputs) == 24
            and all(t.runtime and t.dtype == "float32" and t.shape == (1, *shape[1:]) for t in n.inputs))


def expanded_axis(n, rank, axis, copies=None):
    a, y = n.inputs[0], n.outputs[0]
    return (a.fixed and y.fixed and a.rank == y.rank == rank
            and a.shape[axis] == 1 and y.shape[axis] > 1 and (copies is None or y.shape[axis] == copies)
            and all(x == z for i, (x, z) in enumerate(zip(a.shape, y.shape)) if i != axis))


def attention_bmm(n):
    return (all(t.runtime and t.rank == 3 for t in n.inputs) and n.outputs[0].rank == 3
            and (n.feeds("SOFTMAX") or any(t.index in n.producers and n.producers[t.index].node.op == "SOFTMAX"
                                          for t in n.inputs)))



def concat_bytes(n):
    # Largest passing / smallest failing measurements bracket the threshold.
    return any(t.fixed and t.dtype == "int16" and prod(t.shape) * 2 >= 1081344
               and t.index in n.producers and n.producers[t.index].node.op == "CONCATENATION"
               for t in n.inputs)


def metal_bmm(n):
    y, = n.outputs
    if not (y.fixed and y.rank in (3, 4) and all(t.runtime and t.rank == y.rank for t in n.inputs)):
        return False
    if y.rank == 4 and y.shape[0] != 1:
        return False
    batch, m, width = y.shape[-3:]
    return (width == 40 and 1 <= m % 64 <= 61 and 1 <= n.inputs[0].shape[-1] <= 256
            and all(t.fixed and t.shape[:-2] == y.shape[:-2] for t in n.inputs)
            and n.inputs[0].shape[-2] == m and n.inputs[1].shape[-2:] == (n.inputs[0].shape[-1], width)
            and (3 <= batch <= 64 or (batch == 2 and m == 207)))


def channel_mul(n, rotary):
    if not runtime_const(n):
        return False
    a, b = n.inputs
    if not a.fixed or not b.fixed or b.rank != 3 or n.outputs[0].rank != 3:
        return False
    if rotary:
        return a.rank == 3 and a.shape[0] > 1 and b.shape == (a.shape[0], 1, a.shape[-1])
    return a.rank == 2 and b.shape == (1, 1, a.shape[-1])


def rank5(n):
    return any(t.rank is not None and t.rank >= 5 for t in n.inputs + n.outputs)


def probe_matches(n, spec):
    op, = spec.ops
    if n.node.op_version != op.version or n.options != op.builtin_options:
        return False
    if (len(n.inputs), len(n.outputs)) != (len(op.inputs), len(op.outputs)):
        return False
    for t, i in zip(n.inputs + n.outputs, op.inputs + op.outputs):
        ref = spec.tensors[i]
        if t.shape != ref.shape or t.dtype != ref.dtype:
            return False
        if ref.data is None:
            if not t.runtime:
                return False
        elif not t.constant:
            return False
        elif ref.dtype == "int32" and ref.name not in ("bias",) and t.small_data != ref.data:
            return False  # permutation, shape, pads, begin/size must also agree
        quant = ref.quantization
        if t.scales != (len(quant.scale) if quant else 0) or (quant and t.quant_axis != quant.quantized_dimension):
            return False
    return True


# Each predicate addresses a particular failure condition, including operand
# roles. Dtype checks below use the data operand, which may differ from output.
PREDICATES = {
    "scalar": scalar_broadcast,
    "dim1": dim1,
    "rank2_table": partial(table_add, layout="rank2"),
    "mixed_table": partial(table_add, layout="mixed"),
    "sam_table": partial(table_add, layout="4096"),
    "rank5": rank5,
    "input5": lambda n: (n.inputs[0].rank or 0) >= 5,
    "output5": partial(expanded_axis, rank=5, axis=2),
    "input6": lambda n: n.inputs[0].rank == 6,
    "int64": lambda n: any(t.dtype == "int64" for t in (n.inputs[:1] + n.outputs)),
    "argmax64": lambda n: n.outputs[0].dtype == "int64" and n.outputs[0].rank == 0,
    "const_comparison": lambda n: any(t.constant for t in n.inputs),
    "const_only": lambda n: all(t.constant for t in n.inputs),
    "odml": lambda n: n.composite == "odml.softmax",
    "external_embedding": lambda n: (n.inputs[1].storage == "external" and n.inputs[1].dtype == "float32"
                                     and n.inputs[1].rank is not None and n.inputs[1].rank >= 2),
    "fp16_embedding": lambda n: n.inputs[1].constant and n.inputs[1].dtype == "float16" and not n.inputs[1].scales,
    "pad2": lambda n: n.inputs[0].rank == 2 and n.inputs[1].shape == (2, 2),
    "nonfinal_pad": nonfinal_pad,
    "select": select_rejected,
    "topk": lambda n: n.inputs[0].fixed and n.inputs[0].rank and n.inputs[0].shape[-1] % 4 != 0,
    "broadcast4": partial(expanded_axis, rank=4, axis=3, copies=2),
    "broadcast": lambda n: True,  # row explicitly reports unconditional refusal
    "rank0": lambda n: any(t.runtime and t.rank == 0 for t in n.inputs),
    "head_fc": lambda n: drq_fc(n) and n.inputs[1].shape[0] in (161, 128802),
    "frame_fc": lambda n: drq_fc(n) and n.inputs[0].shape == (63, 1024),
    "residual_fc": lambda n: drq_fc(n) and n.inputs[0].rank == 3 and n.inputs[0].shape[0] == 1 and n.feeds("ADD"),
    "drq_fc": drq_fc,
    "int16_fc": int16_fc,
    "weight_only_fc": weight_only_fc,
    "dequant_fc": dequant_feeds_fc,
    "concat_bytes": concat_bytes,
    "channel_mul": partial(channel_mul, rotary=False),
    "rotary_mul": partial(channel_mul, rotary=True),
    "bmm40": metal_bmm,
    "const_bmm": lambda n: n.inputs[0].constant and n.inputs[1].runtime,
    "bmm3": attention_bmm,
    "slice_size": update_too_large,
    "size_input": lambda n: n.inputs[1].runtime,
    "flag7_bmm": lambda n: (n.inputs[0].runtime and n.inputs[1].constant
                            and n.inputs[0].shape == (8, 4, 128) and n.inputs[1].shape == (8, 128, 119)
                            and n.outputs[0].shape == (8, 4, 119)),
    "concat24": concat24,
    "pos677": lambda n: runtime_const(n) and n.inputs[0].shape == n.inputs[1].shape == (1, 677, 384),
    "layerscale": lambda n: (runtime_const(n) and n.inputs[1].shape == (384,)
                             and n.inputs[0].fixed and n.inputs[0].shape[-1:] == (384,) and n.feeds("ADD")),
}


def failure_rule(backend, version, row):
    source = row.get("evidence", {}).get("source_model")
    if (row.get("provenance") == "measured" and not row.get("conditions")
            and set(row.get("constraints", {})) == {"rank", "dynamic_shape"}
            and (source or "").startswith("probe:" + row["op"] + "__")):
        sig = signature_from_entry(backend, row)
        if source == "probe:" + sig.fixture_id:
            probe = build_probe_graph(sig)
            shapes = ", ".join(f"{probe.tensors[i].dtype}{list(probe.tensors[i].shape)}" for i in probe.ops[0].inputs)
            return partial(probe_matches, spec=probe), f"probe operands {shapes}"
    # Local --tables may contain different prose even at the same version.
    key = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:16]
    name, description = ROWS.get((backend, version, row["op"], key), (None, "no reviewed graph predicate"))
    if name is None:
        return None, description
    predicate = PREDICATES[name]
    dtypes = row.get("dtypes")
    if name in {"int64", "argmax64", "external_embedding", "fp16_embedding", "head_fc",
                "frame_fc", "residual_fc", "drq_fc", "int16_fc", "dequant_fc", "weight_only_fc"} or not dtypes:
        return predicate, description

    def typed(n):
        data = n.inputs[1] if n.node.op in ("SELECT", "SELECT_V2") else n.inputs[0]
        if n.node.op in ("ADD", "MUL", "DIV", "BATCH_MATMUL"):
            return all(t.dtype in dtypes for t in n.inputs + n.outputs) and predicate(n)
        return data.dtype in dtypes and predicate(n)
    return typed, description
