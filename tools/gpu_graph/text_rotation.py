# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ['numpy==2.5.5', 'flatbuffers==26.12.11', 'protobuf==7.37.1', 'litert-lm-builder==0.21.0', 'ai-edge-litert==2.5.0']
# ///
"""text_rotation.py OLD.litertlm NEW.litertlm [--tokens] [--sums32]: the last change in the graphs of two published WeVisOne files. The weights stay the same.

WeVisOne turns the queries and keys of a token by three positions. The older files take 240 off the position of every text token behind slot 270 of the
cache, as the model wants it after a picture, also in a conversation without one. The new graph notes in its cache whether a picture was read. Without
a picture, the position of a text token is its slot; after a picture, the positions are the old ones. The three positions of a reply token are equal, so
one GPU operator splits the row of the attention matrix into query, key and value and turns query and key.

  --tokens   the reply graph takes the token itself and reads the token table, which otherwise lies in a graph of its own
  --sums32   for the 4B: the file asks a GPU for 16-bit floats with the sums of matrix products in 32 bits, which needs LiteRT-LM 0.21.0

In a clone of this repository, with uv (https://docs.astral.sh/uv/), these commands write the published files byte for byte, unless the environment
variable SOURCE_DATE_EPOCH is set. The files to start from are on the same pages, huggingface.co/litert-community/WeVisOne-VL-2B and WeVisOne-VL-4B. The
script takes no other file.

  WeVisOne-VL-2B_int8_mac_gpu_longtext_v0200.litertlm (sha256 d4922aa4...), from WeVisOne-VL-2B_int8_mac_gpu_v0200.litertlm (e9a0e007...):
    uv run tools/gpu_graph/text_rotation.py WeVisOne-VL-2B_int8_mac_gpu_v0200.litertlm new_2b.litertlm --tokens

  WeVisOne-VL-4B_int4_mac_gpu_v0210.litertlm (e25e1403...), from WeVisOne-VL-4B_int4.litertlm (6ae2e63e...):
    uv run tools/fast/fast.py file WeVisOne-VL-4B_int4.litertlm joined.litertlm --no-test
    uv run tools/gpu_graph/text_rotation.py joined.litertlm new_4b.litertlm --tokens --sums32

Exit code: 0 written and checked, 1 this file is not taken or a check failed, 2 wrong arguments.
"""

import argparse
import copy
import os
import struct
import sys
import tempfile
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from litert_lm_builder import tflite_schema_py_generated as tfl
from litert_lm_builder.runtime.proto import executor_metadata_pb2 as pb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fast"))

from fast import graph, operators, pack, regraph
from fast.check_file import File, TYPE
from fast.check_kernels import _Part
from fast.check_run import Program, _Copy, attributes
from fast.container import Container, Source, Table
from fast.errors import Refused, Unusable

THETA = 5_000_000.0
QKV = "odml.qkv_norm_rope"
PREFILL_SIZES = (1, 4, 16, 64, 256, 1024)
IMAGE_STATE = "kv_cache_r_seen"
SPARE_STATE = "kv_cache_r_spare"
STATE_SHAPE = [1, 1, 4, 4]
PRECISION_KEY = "prefer_activation_type"
SUMS32 = "fp16_fp32_accum"
DECODER = "tf_lite_prefill_decode"

INPUTS = {  # bytes of the file: SHA-256 of all that stands behind its header. The header may hold notes about the making of the file.
    2859581440: "47dc227f983e1d4a724ea2c96d71bd61e8dbdc2b5d28cf1774539af83da3c36a",
    3493040128: "8ae9f5ae7bbece8ba8b204017f4eb9c8a01a962b770a70db52a0f304ec3b80d9",
}


class Refusal(ValueError):
    """A problem that can be described to the caller in one sentence."""


def require(ok, reason):
    if not ok:
        raise Refusal(reason)


def runner(program, ops, outputs):
    part = _Part(program, ops, outputs)
    machine = Interpreter(model_content=_Copy(part, 0).serialize(), num_threads=1)
    run = machine.get_signature_runner("run")
    names = {i: f"t{i}" for i in part.needs(0)}

    def invoke(values):
        result = run(**{name: values[i] for i, name in names.items()})
        return [result[f"t{i}"] for i in outputs]

    return invoke


def embedding(file):
    (e,) = [g for g in file.helpers if g.model_type == "tf_lite_embedder"]
    s = e.subgraph("embedder")
    require(
        [e.name(o) for o in s.operators] == ["MAXIMUM", "RESHAPE", "EMBEDDING_LOOKUP", "RESHAPE", "PAD"],
        "Expected the text embedder to pad one table lookup.",
    )
    (x,) = s.inputs
    for op in s.operators:
        require(op.inputs[0] == x, "The embedder chain has changed.")
        (x,) = op.outputs
    require(list(s.outputs) == [x], "Unexpected embedder output.")
    table = s.tensors[s.operators[2].inputs[1]]
    matrix = e.matrix(s, s.operators[2])
    n, h = matrix.rows, matrix.columns
    for j, want in [(0, [0]), (1, [1]), (3, [1, 1, h]), (4, [0, 0, 0, 0, 0, 3 * h + 4])]:
        require(
            np.array_equal(e.constant(s.tensors[s.operators[j].inputs[1]]), want),
            f"Unexpected constant on embedder operator {j}.",
        )
    require(
        n == 152680
        and h in (2048, 2560)
        and table.type == TYPE.INT8
        and matrix.scales.shape == (n, 1)
        and (matrix.scales > 0).all()
        and list(s.tensors[x].shape) == [1, 1, 4 * h + 4],
        "Unknown text table format.",
    )
    return e, table, matrix


def check_original_rotation(file):
    g = file.decoder
    _, _, matrix = embedding(file)
    h = matrix.columns
    s = g.subgraph("decode")
    inputs, outputs = g.ports("decode")
    width, count = 4 * h + 4, g.slots()
    require(
        "embeddings" in inputs
        and "input_pos" in inputs
        and "logits" in outputs
        and list(s.tensors[inputs["embeddings"]].shape) == [1, 1, width]
        and list(s.tensors[outputs["logits"]].shape) == [1, 1, matrix.rows],
        "Text table and decode ports disagree.",
    )
    ops = s.operators
    indices = [i for i, o in enumerate(ops) if g.name(o) == "COS"]
    require(len(indices) == 1, "Expected exactly one cosine in decode.")
    i = indices[0]
    require(
        [g.name(o) for o in ops[i - 6 : i + 2]]
        == ["MUL", "MUL", "ADD", "MUL", "ADD", "CONCATENATION", "COS", "SIN"],
        "Missing three-channel phase.",
    )
    a, b, c, d, f, cat, cos, sin = ops[i - 6 : i + 2]
    require(
        list(c.inputs) == [a.outputs[0], b.outputs[0]]
        and list(f.inputs) == [c.outputs[0], d.outputs[0]]
        and list(cat.inputs) == [f.outputs[0]] * 2
        and cat.builtinOptions.axis == 2
        and list(cos.inputs) == list(sin.inputs) == list(cat.outputs),
        "Phase channels do not feed both halves of sine and cosine.",
    )
    terms = [a, b, d]
    waves = np.stack([g.constant(s.tensors[o.inputs[1]]) for o in terms])
    require(
        waves.shape == (3, 64) and (np.count_nonzero(waves, axis=0) == 1).all(),
        "Frequencies are not a partition of 64 pairs.",
    )
    freq = waves.sum(0)
    ideal = THETA ** (-np.arange(64) / 64.0)
    rel = np.abs(freq / ideal - 1)
    require(rel.max() < 1.5e-7, "Frequencies differ from theta 5000000.")
    # Run the original position operators with text embeddings.
    axes = [o.inputs[0] for o in terms]
    slices = [o for o in ops if inputs["embeddings"] in o.inputs]
    require(
        len(slices) == 5
        and all(g.name(o) == "SLICE" and o.inputs[0] == inputs["embeddings"] for o in slices),
        "Unexpected reader of the wide vector.",
    )
    for op, start, size in zip(slices, [0, 4 * h, h, 2 * h, 3 * h], [h, 1, h, h, h], strict=True):
        require(
            np.array_equal(g.constant(s.tensors[op.inputs[1]]), [0, 0, start])
            and np.array_equal(g.constant(s.tensors[op.inputs[2]]), [1, 1, size]),
            "Unexpected vector or flag slice.",
        )
    first = ops.index(slices[1]) - 1
    require(
        ops[first].inputs[0] == inputs["input_pos"]
        and all(
            g.name(o) in {"RESHAPE", "SLICE", "CAST", "SUB", "RELU", "MUL", "ADD", "CONCATENATION"}
            for o in ops[first:i]
        ),
        "Unknown operator in the position calculation.",
    )
    run = runner(Program(g, "decode"), ops[first:i], [*axes, cat.outputs[0]])
    expected = np.arange(count, dtype="i4")
    expected[271:] -= 240
    data = {inputs["embeddings"]: np.zeros((1, 1, width), "f4")}
    for p, want in enumerate(expected):
        data[inputs["input_pos"]] = np.array([p], "i4")
        *xyz, angle = run(data)
        require(
            all(v.item() == want for v in xyz)
            and np.array_equal(angle.flatten(), np.tile(freq * float(want), 2)),
            f"Text position or phase mismatch at {p}.",
        )
    ulps = np.abs(freq.view("i4") - ideal.astype("f4").view("i4"))
    require(ulps.max() <= 1, "Stored frequency is over one float32 step from rounded theta.")
    return freq, slices, i


def add_state_metadata(data, names):
    meta = pb.ExecutorMetadata.FromString(bytes(data))
    buffers = meta.llm_executor_metadata.state_buffers
    require({s.prefill_input_name for s in buffers} == names, "The model has unexpected cache metadata.")
    for name in (IMAGE_STATE, SPARE_STATE):
        buffers.add(prefill_input_name=name, prefill_output_name=name,
                    decode_input_name=name, decode_output_name=name,
                    type=pb.StateBuffer.TYPE_LINEAR_ATTENTION)
    return meta.SerializeToString()


def update_image_state(b, sig, hit):
    """Store the image bit in the first row of the cache.

    A hit writes 1 to row 0. A miss writes zero to row 1 and preserves row 0.
    The cache update writes a second tensor that has no readers.
    """
    old, spare = (b.tensor(STATE_SHAPE, name=name) for name in (IMAGE_STATE, SPARE_STATE))
    x = b.reshape(hit, [1, 1, 1, 1])
    row = b.concat([x, b.constant([0]*3, [1, 1, 1, 3])], 3)
    idx = b.cast(b.subtract(b.number(1, [1, 1, 1, 1]), x), TYPE.INT32)
    live = b.concat([idx, b.constant([2, 2, 1, 0, 0, 0], [1, 1, 1, 6], TYPE.INT32)], 3)
    at = b.reshape(idx, [1])
    ka = b.concat([b.integers([0, 0]), at, b.integers([0])], 0)
    va = b.concat([b.integers([0, 0, 0]), at], 0)
    other = b.multiply(row, b.number(0.5))
    new, scratch = operators.cache_update(b, row, other, live, old, spare, ka, va)
    for name, before, after in ((IMAGE_STATE, old, new), (SPARE_STATE, spare, scratch)):
        b.sub.tensors[after].name = "out_" + name
        for field, t in [("inputs", before), ("outputs", after)]:
            ports = getattr(sig, field)
            ports.append(graph.filled(tfl.TensorMapT(), name=name.encode(), tensorIndex=t))
            ports.sort(key=lambda p: p.name)
            setattr(b.sub, field, np.append(getattr(b.sub, field), np.int32(t)))
    return b.slice(new, [0]*4, [1]*4)


def positive_difference(b, x, y):
    return b.op(graph.OP.SUB, [x, y], b.shapes[x],
                options=graph.filled(tfl.SubOptionsT(), fusedActivationFunction=1))


def decode_position(b, sig, raw):
    slot = b.cast(b.reshape(raw, [1, 1]))
    seen = b.reshape(update_image_state(b, sig, b.multiply(slot, b.number(0))), [1, 1])
    # The difference of two ramps is 1 from slot 271 onward.
    over = b.subtract(slot, b.number(270))
    gate = b.subtract(b.each(graph.OP.RELU, over), positive_difference(b, over, b.number(1)))
    shift = b.multiply(b.multiply(gate, b.number(240)), seen)
    return b.cast(b.subtract(slot, shift), TYPE.INT32)


def add_prefill_state(g, b, sig, name, h):
    n = int(name.split('_')[1])
    inputs, _ = g.ports(name)
    s = b.sub
    ops = s.operators
    flags = [i for i, o in enumerate(ops) if g.name(o) == 'SLICE'
             and o.inputs[0] == inputs['embeddings']
             and np.array_equal(g.constant(s.tensors[o.inputs[1]]), [0, 0, 4*h])]
    require(len(flags) == 1, f"Missing flag in {name}.")
    j = flags[0]
    part = ops[j:j+9]
    require([g.name(o) for o in part] ==
            ['SLICE', 'CAST', 'RESHAPE', 'SUB', 'RELU', 'SUB', 'SUB', 'MUL', 'SUB'],
            f"Unknown position arithmetic in {name}.")
    flag, cast, slot, over, ramp, tail, gate, shift, text = part
    require(b.shapes[flag.outputs[0]] == [1, n, 1]
            and g.constant(s.tensors[over.inputs[1]]).item() == 270
            and g.constant(s.tensors[shift.inputs[1]]).item() == 240
            and list(text.inputs) == [slot.outputs[0], shift.outputs[0]]
            and shift.inputs[0] == gate.outputs[0], f"Unknown shift in {name}.")
    s.operators = ops[:j+8]
    hit = flag.outputs[0]
    if n > 1:
        # The runtime pads unused rows with token 0. Its image flag is zero.
        total = b.linear(b.reshape(hit, [1, 1, n]), b.constant(np.ones(n), [1, n]))
        hit = b.subtract(total, positive_difference(b, total, b.number(1)))
    seen = b.reshape(update_image_state(b, sig, hit), [1, 1, 1])
    text.inputs = np.array([slot.outputs[0], b.multiply(shift.outputs[0], seen)], 'i4')
    s.operators.extend(ops[j+8:])


def attach(builder, sub, index):
    b = graph.Graph(builder, sub, index)
    b.shapes = [list(t.shape) if t.shape is not None else [] for t in sub.tensors]
    b.types = [t.type for t in sub.tensors]
    return b


def check_turn(g, s, seq, x, cos, sin):
    """Match both the arithmetic and the order of the half-head slices."""
    require(
        [g.name(o) for o in seq] == ["MUL", "SLICE", "SLICE", "MUL", "CONCATENATION", "MUL", "ADD"],
        "Missing a seven-operator rotation.",
    )
    m, left, right, neg, join, other, out = seq
    shape = list(s.tensors[x].shape)
    require(shape[0] == shape[2] == 1 and shape[3] == 128, "Unexpected head shape.")
    for o, offset in [(left, 0), (right, 64)]:
        require(
            o.inputs[0] == x
            and np.array_equal(g.constant(s.tensors[o.inputs[1]]), [0, 0, 0, offset])
            and np.array_equal(g.constant(s.tensors[o.inputs[2]]), shape[:3] + [64]),
            "Unexpected half-head slice.",
        )
    require(
        list(m.inputs) == [x, cos]
        and neg.inputs[0] == right.outputs[0]
        and g.constant(s.tensors[neg.inputs[1]]).item() == -1
        and list(join.inputs) == [neg.outputs[0], left.outputs[0]]
        and join.builtinOptions.axis == 3
        and list(other.inputs) == [join.outputs[0], sin]
        and list(out.inputs) == [m.outputs[0], other.outputs[0]]
        and not any(getattr(o.builtinOptions, "fusedActivationFunction", 0) for o in seq),
        "Rotation order, sign or activation differs.",
    )
    return out.outputs[0]


def body_indices(g):
    return [
        o.builtinOptions2.decompositionSubgraphIndex
        for o in g.subgraph("decode").operators
        if g.name(o) == QKV
    ]


def fingerprint(g, nb, ne, nc, ng, ns):
    """Hash the original buffers, weight descriptors and graphs outside the edit."""
    m = g.model
    skip = {g.signatures["decode"].subgraphIndex, *body_indices(g)}

    def digest(items):
        h = sha256()
        for x in items:
            h.update(pack.packed(x))
        return h.hexdigest()

    skip.update(sig.subgraphIndex for sig in g.signatures.values())
    result = {
        key + " weights": digest(
            t for t in g.subgraph(key).tensors if t.externalBuffer or 0 < t.buffer < nb
        )
        for key in g.signatures if key != "decode"
    }
    result["other graphs"] = digest(s for i, s in enumerate(m.subgraphs[:ns]) if i not in skip)
    result["original buffers"] = digest(m.buffers[:nb])
    result["external weights"] = digest(m.externalBuffers[:ne] + m.externalBufferGroups[:ng])
    result["codes and metadata"] = digest(m.operatorCodes[:nc] + list(m.metadata or []))
    sub = g.subgraph("decode")
    external = {x.id for x in m.externalBuffers[:ne]}

    def weight(t):
        # A blockwise int4 matrix names its scales by a local tensor number.
        # Compaction changes the number. Use the original scale buffer index.
        if not regraph.scale_tensors(t):
            return t
        canonical = copy.deepcopy(t)
        for obj, field, index in regraph.scale_tensors(canonical):
            scale = sub.tensors[index]
            require(scale.buffer > 0 and not scale.externalBuffer, "Expected inline block scales.")
            setattr(obj, field, scale.buffer)
        return canonical

    result["decode weights"] = digest(
        weight(t)
        for t in sub.tensors
        if t.externalBuffer in external
        or (0 < t.buffer < nb and t.type in (0, 1) and t.shape is not None and np.prod(t.shape) >= 128)
    )
    return result


def edit(file, tokens):
    g = file.decoder
    m, s = g.model, g.subgraph("decode")
    ports, _ = g.ports("decode")
    require(
        set(g.signatures) == {"decode", *(f"prefill_{n}" for n in PREFILL_SIZES)},
        "The model has unexpected signatures.",
    )
    qids = body_indices(g)
    freq, slices, i = check_original_rotation(file)
    h = int(s.tensors[slices[0].outputs[0]].shape[-1])
    layers, heads = {2048: (28, 16), 2560: (36, 32)}[h]
    require(len(set(qids)) == len(qids) == layers and g.slots() == 2048, "Unexpected layer or context count.")
    require(
        len(ports) == 4 + 2 * layers
        and {"embeddings", "input_pos", "mask", "param_tensor"} <= ports.keys()
        and all(f"kv_cache_{kind}_{j}" in ports for kind in "kv" for j in range(layers)),
        "Unknown decode inputs.",
    )
    uses = Counter(
        o.builtinOptions2.decompositionSubgraphIndex
        for sub in m.subgraphs
        for o in sub.operators
        if o.builtinOptions2
    )
    require(all(uses[j] == 1 for j in qids), "A rotation body is shared.")
    require(not any(b.offset for b in m.buffers), "Unexpected out-of-line decoder constants.")
    builder = graph.Model()
    builder.schema = m
    builder.codes = {(c.builtinCode, c.version): j for j, c in enumerate(m.operatorCodes)}
    sig = g.signatures["decode"]
    b = attach(builder, s, sig.subgraphIndex)
    ops, s.operators = s.operators, []
    raw = ports["input_pos"]
    pos = decode_position(b, sig, raw)
    # Preserve the signature order when assigning new buffer indices.
    for key, port in g.signatures.items():
        if key != "decode":
            add_prefill_state(g, attach(builder, g.subgraph(key), port.subgraphIndex), port, key, h)
    alias = {}
    if tokens:
        e, table, matrix = embedding(file)
        x = ports["embeddings"]
        (port,) = [p for p in sig.inputs if p.tensorIndex == x]
        port.name = b"tokens"
        sig.inputs.sort(key=lambda t: t.name)
        s.tensors[x] = graph.filled(
            tfl.TensorT(),
            name=b"tokens",
            type=TYPE.INT32,
            hasRank=True,
            shape=np.array([1, 1], "i4"),
            quantization=tfl.QuantizationParametersT(),
        )
        b.shapes[x], b.types[x] = [1, 1], TYPE.INT32
        ext = copy.copy(e.external[table.externalBuffer])
        ext.group, ext.id = len(m.externalBufferGroups), max(g.external) + 1
        m.externalBufferGroups.append(
            graph.filled(tfl.ExternalBufferGroupT(), name=b"tflite_weights:tf_lite_embedder")
        )
        m.externalBuffers.append(ext)
        t = b.tensor([matrix.rows, h], TYPE.INT8, "embed")
        s.tensors[t].externalBuffer = ext.id
        s.tensors[t].quantization = table.quantization
        row = b.op(graph.OP.EMBEDDING_LOOKUP, [b.reshape(x, [1]), t], [1, h])
        alias[slices[0].outputs[0]] = b.reshape(row, [1, 1, h])
    # Match the reshapes and slices that feed the original position operators.
    start = ops.index(slices[0]) - 1
    require(
        [g.name(o) for o in ops[start : start + 4]] == ["RESHAPE", "SLICE", "RESHAPE", "SLICE"]
        and ops[start].inputs[0] == raw
        and ops[start + 2].inputs[0] == raw
        and [g.name(o) for o in ops[i + 2 : i + 4]] == ["RESHAPE", "RESHAPE"]
        and all(
            ops[i + 2 + j].inputs[0] == ops[i + j].outputs[0]
            and np.array_equal(g.constant(s.tensors[ops[i + 2 + j].inputs[1]]), [1, 1, 1, 128])
            for j in (0, 1)
        ),
        "Unexpected position or wave layout.",
    )
    cos, sin = (o.outputs[0] for o in ops[i + 2 : i + 4])
    require(all(b.shapes[t] == [1, 1, 1, 128] for t in [cos, sin]), "Unexpected wave shape.")
    gone = set(range(start, i + 4))
    if not tokens:
        gone.remove(start + 1)
    for o in slices[2:]:
        j = ops.index(o)
        add = ops[j + 1]
        require(
            g.name(add) == "ADD"
            and add.inputs[1] == o.outputs[0]
            and not add.builtinOptions.fusedActivationFunction,
            "Unexpected picture residual.",
        )
        alias[add.outputs[0]] = add.inputs[0]
        gone.update([j, j + 1])
    config = SimpleNamespace(turned=128, tables=False, frequencies=freq.tolist(), frequency_layers=())
    readers = Counter(t for op in ops for t in op.inputs)
    for j, o in enumerate(ops):
        if g.name(o) != QKV:
            continue
        a = attributes(o)
        require(
            a["proportion"] == 0
            and a["min_timescale"] == 1
            and a["head_dim"] == 128
            and a["num_heads"] == heads
            and a["num_kv_heads"] == 8
            and not a["has_v_norm"]
            and o.inputs[1] == ops[start].outputs[0],
            "Unknown QKV attributes or positions.",
        )
        index = o.builtinOptions2.decompositionSubgraphIndex
        sub = m.subgraphs[index]
        require(
            [g.name(p) for p in sub.operators]
            == [
                "RESHAPE",
                "SLICE",
                "SLICE",
                "SLICE",
                "RESHAPE",
                "odml.rms_norm",
                "RESHAPE",
                "odml.rms_norm",
                "RESHAPE",
            ]
            and list(sub.outputs) == [sub.operators[k].outputs[0] for k in (5, 7, 8)],
            "Unknown QKV decomposition.",
        )
        inner = attach(builder, sub, index)
        for k in range(2):
            lo = j + 1 + 7 * k
            x = o.outputs[k]
            y = check_turn(g, s, ops[lo : lo + 7], x, cos, sin)
            require(readers[x] == 3 and x not in s.outputs, "An unrotated head has another reader.")
            alias[y] = x
            sub.outputs = sub.outputs.copy()
            sub.outputs[k] = operators.turn(inner, sub.outputs[k], sub.inputs[1], config)
        gone.update(range(j + 1, j + 15))
        o.inputs = o.inputs.copy()
        o.inputs[1] = pos
        a.update(max_timescale=THETA, proportion=1.0)
        o.builtinOptions2.compositeAttributes = np.frombuffer(graph.encoded(a), "u1")
    removed = {x for j in gone for x in ops[j].outputs}
    for j, o in enumerate(ops):
        if j in gone:
            continue
        o.inputs = np.asarray([alias.get(x, x) for x in o.inputs], "i4")
        require(not removed.intersection(o.inputs), "A removed value has another reader.")
        s.operators.append(o)
    require(not removed.intersection(s.outputs), "A removed value is a graph output.")
    # Renumber the remaining decode tensors. Buffer and subgraph indices stay fixed.
    live = regraph.Uses(m).tensors[sig.subgraphIndex]
    places = regraph.renumbered(len(s.tensors), set(range(len(s.tensors))) - live)
    regraph._renumber_graph(s, places, range(len(m.buffers)), range(len(m.subgraphs)))
    for p in sig.inputs + sig.outputs:
        p.tensorIndex = places[p.tensorIndex]


def repeated_inputs(g):
    return Counter(
        (key, g.name(op))
        for key in g.signatures
        for op in g.subgraph(key).operators
        if len({i for i in op.inputs if i >= 0}) < sum(i >= 0 for i in op.inputs)
    )


def position_runner(program, results):
    """Run only the operators that feed the requested positions and state."""
    needed = set(results)
    selected = []
    for op in reversed(program.sub.operators):
        if needed.intersection(op.outputs):
            selected.append(op)
            needed.update(op.inputs)
    return runner(program, selected[::-1], results)


def verify_decode(out, original, tokens):
    g = out.decoder
    program = Program(g, "decode")
    joined = [op for op in program.sub.operators if g.name(op) == QKV]
    require(len(joined) == len(body_indices(original.decoder)), "The written model lost a QKV layer.")
    pos = joined[0].inputs[1]
    require(
        all(op.inputs[1] == pos and attributes(op)["max_timescale"] == THETA
            and attributes(op)["proportion"] == 1 for op in joined),
        "The written decode rotation has unexpected inputs or attributes.",
    )
    run = position_runner(program, [pos, program.outputs[IMAGE_STATE]])
    inputs = program.inputs
    for bit in (0, 1):
        previous = np.zeros(STATE_SHAPE, "f4")
        previous.flat[0] = bit
        data = {inputs[IMAGE_STATE]: previous, inputs[SPARE_STATE]: np.zeros_like(previous)}
        for slot in range(g.slots()):
            data[inputs["input_pos"]] = np.array([slot], "i4")
            actual, updated = run(data)
            require(
                actual.item() == slot - 240 * bit * (slot >= 271)
                and np.array_equal(updated, previous),
                f"The written decode position or image state differs at slot {slot}.",
            )
    if tokens:
        _, _, old = embedding(original)
        (lookup,) = [op for op in program.sub.operators if g.name(op) == "EMBEDDING_LOOKUP"]
        new = g.matrix(program.sub, lookup)
        require(
            np.array_equal(new.codes, old.codes) and np.array_equal(new.scales, old.scales),
            "The written token table differs from the original.",
        )


def set_sums32(path):
    """Point the decoder's precision note to a string in the header padding."""
    with path.open("r+b") as f:
        page = bytearray(f.read(pack.PAGE))
        end, = struct.unpack_from("<Q", page, 24)
        require(page[:8] == b"LITERTLM" and 32 < end <= len(page), "The header has an invalid length.")
        root = Table.root(Source(bytes(page[:end])), 32)
        (section,) = [
            section for section in root.table(1).tables(0)
            if any(note.text(0) == "model_type" and note.table(2).text(0) == DECODER
                   for note in section.tables(0))
            and section.number(3, "B") == pack.KIND.TFLiteModel
        ]
        (note,) = [note for note in section.tables(0) if note.text(0) == PRECISION_KEY]
        value = note.table(2)
        require(value.text(0) in ("fp16", "fp32"), "The decoder has an unexpected activation type.")
        pointer = value._field(0)
        begin = (end + 3) & ~3
        word = SUMS32.encode("ascii")
        text = struct.pack("<I", len(word)) + word + b"\0"
        last = (begin + len(text) + 7) & ~7
        require(last <= len(page) and not any(page[end:last]), "The header has no room for the activation type.")
        page[begin:begin + len(text)] = text
        struct.pack_into("<I", page, pointer, begin - pointer)
        struct.pack_into("<Q", page, 24, last)
        f.seek(0)
        f.write(page)


def verify_sections(old, new, replacements, sums32):
    require(old.version == new.version, "The format version of the written file changed.")
    for a, b in zip(old.sections, new.sections, strict=True):
        original = sha256(old.data(a)).hexdigest()
        require(a.items.get("sha256", original) == original, "An original section checksum differs.")
        if a.begin in replacements:
            expected = sha256(replacements[a.begin]).hexdigest()
        else:
            expected = original
        notes = {**a.items, "sha256": expected}
        if sums32 and a.kind == "TFLiteModel" and a.model_type == DECODER:
            notes[PRECISION_KEY] = SUMS32
        require(
            a.kind == b.kind and b.items == notes and sha256(new.data(b)).hexdigest() == expected,
            f"The written {a.kind} section differs from the expected bytes.",
        )


def digest_behind_header(path):
    with path.open("rb") as f:
        f.seek(pack.PAGE)
        return file_digest(f, "sha256").hexdigest()


def rewrite(src, dst, tokens, sums32):
    require(not os.path.lexists(dst), "The output path already exists.")
    require(src.is_file(), "The input path must name a local file.")
    expected = INPUTS.get(src.stat().st_size)
    require(expected and digest_behind_header(src) == expected, "This is not one of the two files that the script takes; --help names them.")
    file, container = File(src), Container(src)
    g = file.decoder
    model = g.model
    sizes = [len(items) for items in (
        model.buffers, model.externalBuffers, model.operatorCodes,
        model.externalBufferGroups, model.subgraphs,
    )]
    before, doubled = fingerprint(g, *sizes), repeated_inputs(g)
    if sums32:
        require(
            any(s.kind == "TFLiteModel" and s.model_type == DECODER
                and s.items.get(PRECISION_KEY) in ("fp16", "fp32")
                for s in container.sections),
            "The decoder has no supported activation type to change.",
        )
    (section,) = [s for s in container.sections if s.kind == "ExecutorMetadataProto"]
    names = {name for name in g.ports("decode")[0] if name.startswith("kv_cache_")}
    metadata = add_state_metadata(container.data(section), names)
    edit(file, tokens)
    replacements = {section.begin: metadata, g.begin: pack.packed(model, b"TFL3")}

    def pieces(section):
        if section.begin in replacements:
            yield replacements[section.begin]
        else:
            yield container.data(section)

    parts = [(s.kind, s.items, lambda s=s: pieces(s)) for s in container.sections]
    with tempfile.TemporaryDirectory(prefix=".text_rotation-", dir=dst.parent) as folder:
        temp = Path(folder) / "model.litertlm"
        # the published file has no notes about its making in the header
        pack.write_sections(temp, parts, {name: value for name, value in container.system.items() if name not in pack.MADE}, container.version)
        if sums32:
            set_sums32(temp)
        verify_sections(container, Container(temp), replacements, sums32)
        out = File(temp)
        require(fingerprint(out.decoder, *sizes) == before, "An original weight, buffer or unrelated graph changed.")
        require(not repeated_inputs(out.decoder) - doubled, "A new operator reads one tensor twice.")
        verify_decode(out, File(src), tokens)
        digest = pack.digest_of(temp)
        try:
            os.link(temp, dst)
        except FileExistsError:
            raise Refusal("The output path already exists.") from None
    return digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", metavar="OLD", type=Path)
    parser.add_argument("new", metavar="NEW", type=Path, help="a name that is not there yet")
    parser.add_argument("--tokens", action="store_true")
    parser.add_argument("--sums32", action="store_true")
    args = parser.parse_args(argv)
    try:
        digest = rewrite(args.old, args.new, args.tokens, args.sums32)
    except (Refusal, Refused, Unusable, OSError) as why:
        print(why, file=sys.stderr)
        return 1
    print(f"written {args.new}, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
