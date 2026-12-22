"""Fuse the projections of MiniCPM5-2B_int4_v0200.litertlm and put the fitted weights into the new graph.

Every layer gets one fully connected operator for query, key and value followed by odml.qkv_norm_rope, and one for gate
and up followed by odml.swiglu. The caches, the attention, the norms, the int8 token embedding, the metadata and the tokenizer
stay as they are. The int4 codes and block scales come from the published MiniCPM5-2B_int4_gptq_v0200.litertlm.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import litertlm_section_swap as swap
import numpy as np
from flatbuffers.flexbuffers import Loads

from codes import LAYERS, open_graph, tables
from graph import Graph, encode, fb, mapped

T = fb.TensorType
SOURCE, FITTED, RESULT = "v0200.litertlm", "published.litertlm", "result.litertlm"
EXPECTED = {
    "LlmMetadataProto": "91d7f267b4a044a06512851e70b830fe9faa27d594dc9f30d19308ada1d698d4",
    "ExecutorMetadataProto": "d09429dc07b6dede2496718234b22935299834e28b5220f84eaf83986e64274a",
    "HF_Tokenizer_Zlib": "61a39298f9decdb79edb2ed38eead3cee1b30e6803d932f7e4db24b714339f9b",
    "TFLiteModel": "5c8c11467a624278c4735146c1429e3af2209ff7eed831eb116e7e919b5c6acd",
    "TFLiteWeights": "5e08db58c0b663fc4e58ebd32110a96c876072738ff3aa1485389878c981aa6a",
}
NAMES = {v: k for k, v in vars(fb.BuiltinOperator).items() if isinstance(v, int)}
NORM_WEIGHTS = dict(q=3264., k=36928.)  # composites.py


def name(m, op):
    code = m.operatorCodes[op.opcodeIndex]
    return op.builtinOptions2.name.decode() if op.builtinOptions2 else NAMES[max(code.deprecatedBuiltinCode, code.builtinCode)]


def ints(values):
    return np.array(values, dtype="<i4")


def append(seq, obj):
    seq.append(obj)
    return len(seq)-1


def buffer(m, values):
    buf = fb.BufferT()
    buf.data = values.view("u1")
    return append(m.buffers, buf)


def opcode(m, code):
    known = [encode(c) for c in m.operatorCodes]
    return known.index(encode(code)) if encode(code) in known else append(m.operatorCodes, code)


def tensor(root, label, shape, dtype=T.FLOAT32, buf=0):
    t = fb.TensorT()
    t.type, t.name, t.shape, t.buffer, t.hasRank = dtype, label.encode(), ints(shape), buf, True
    return append(root.tensors, t)


def composite(m, root, donor, template, inputs, outputs, label):
    """Copy a composite operator with a private copy of its CPU body."""
    op = deepcopy(template)
    op.opcodeIndex = opcode(m, donor.m.operatorCodes[op.opcodeIndex])
    op.inputs, op.outputs = ints(inputs), ints(outputs)
    attr = op.builtinOptions2
    body = deepcopy(donor.m.subgraphs[attr.decompositionSubgraphIndex])
    body.name = label.encode()
    for t in body.tensors:
        raw = donor.payload(t)
        t.buffer = buffer(m, np.frombuffer(raw, "u1")) if raw else 0
    for child in body.operators:
        assert not child.builtinOptions2
        child.opcodeIndex = opcode(m, donor.m.operatorCodes[child.opcodeIndex])
    for i, j in zip([*inputs, *outputs], [*body.inputs, *body.outputs], strict=True):
        t, u = root.tensors[i], body.tensors[j]
        assert t.type == u.type and np.array_equal(t.shape, u.shape), (label, t.shape, u.shape)
    attr.decompositionSubgraphIndex = append(m.subgraphs, body)
    return op


def fuse_matrix(g, root, ops, label):
    """Give the first operator the rows of all of them.

    The matrices already lie side by side in the weight section, in reverse order. put_codes then writes the fitted codes over
    them.
    """
    assert all(list(o.inputs[::2]) == [ops[0].inputs[0], -1] for o in ops)
    weights = [root.tensors[o.inputs[1]] for o in ops]
    scales = [root.tensors[t.quantization.details.scales] for t in weights]
    ranges = [g.ext[t.externalBuffer] for t in weights]
    for prev, cur in zip(ranges, ranges[1:]):
        assert cur.offset + cur.length == prev.offset
    rows = sum(int(t.shape[0]) for t in weights)
    ranges[0].offset, ranges[0].length = ranges[-1].offset, sum(e.length for e in ranges)
    weights[0].shape, scales[0].shape = ints([rows, 2048]), ints([rows, 64])
    weights[0].name, scales[0].name = label.encode(), (label+"/scales").encode()
    for s in scales[1:]:
        g.m.buffers[s.buffer] = fb.BufferT()
    fc = deepcopy(ops[0])
    fc.outputs = ints([tensor(root, label+"/out", [*root.tensors[fc.outputs[0]].shape[:-1], rows])])
    return fc


def compact(root, sig, ops):
    """Drop the operators and tensors that nothing reads any more."""
    live, kept = set(root.outputs), []
    for op in reversed(ops):
        if live.intersection(op.outputs):
            kept.append(op)
            live.update(i for i in op.inputs if i >= 0)
    live.update(root.inputs)
    live.update(root.tensors[i].quantization.details.scales for i in list(live) if root.tensors[i].type == T.INT4)
    ids = {old: new for new, old in enumerate(sorted(live))}
    ids[-1] = -1
    root.operators = kept[::-1]
    for obj in [root, *root.operators]:
        obj.inputs, obj.outputs = ints([ids[i] for i in obj.inputs]), ints([ids[i] for i in obj.outputs])
    for item in sig.inputs + sig.outputs:
        item.tensorIndex = ids[item.tensorIndex]
    root.tensors = [root.tensors[i] for i in sorted(live)]
    for t in root.tensors:
        if t.type == T.INT4:
            t.quantization.details.scales = ids[t.quantization.details.scales]


def frequencies(g, key):
    """The inverse frequencies of the rotary position embedding in the source graph."""
    sub = g.m.subgraphs[g.sigs[key].subgraphIndex]
    prod = {j: op for op in sub.operators for j in op.outputs}
    cos, = [op for op in sub.operators if name(g.m, op) == "COS"]
    mul = prod[prod[cos.inputs[0]].inputs[0]]
    assert name(g.m, mul) == "MUL"
    return np.frombuffer(g.payload(sub.tensors[mul.inputs[1]]), "<f4")


def rewrite(g, qkv_ops, swiglu_ops, key):
    m, sig = g.m, g.sigs[key]
    root = m.subgraphs[sig.subgraphIndex]
    qkv_op, = qkv_ops.m.subgraphs[qkv_ops.sigs[key].subgraphIndex].operators
    swiglu_op = [op for op in swiglu_ops.m.subgraphs[swiglu_ops.sigs[key].subgraphIndex].operators
                 if name(swiglu_ops.m, op) == "odml.swiglu"][0]
    body = qkv_ops.m.subgraphs[qkv_op.builtinOptions2.decompositionSubgraphIndex]
    freq, = [t for t in body.tensors if t.type == T.FLOAT32 and list(t.shape) == [1, 1, 64] and qkv_ops.payload(t)]
    wanted = frequencies(g, key)
    steps = np.abs(np.frombuffer(qkv_ops.payload(freq), "<i4").astype("i8")-wanted.view("<i4"))
    print(key, "inverse frequencies replaced by the source graph's:", np.count_nonzero(steps), "of 64 differ, by at most",
          steps.max(), "float32 step")
    assert steps.max() <= 1
    freq.buffer = buffer(qkv_ops.m, wanted)

    norm = [tensor(root, f"{key}/neutral_norm_{k}", [128], T.FLOAT32, buffer(m, np.full(128, w, "<f4")))
            for k, w in NORM_WEIGHTS.items()]
    pos = next(t.tensorIndex for t in sig.inputs if t.name == b"input_pos")
    n = int(root.tensors[pos].shape[0])
    positions = tensor(root, key+"/positions", [1, n], T.INT32)
    shape = tensor(root, key+"/position_shape", [2], T.INT32, buffer(m, ints([1, n])))
    code = fb.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = fb.BuiltinOperator.RESHAPE
    code.version = 1
    reshape = fb.OperatorT()
    reshape.opcodeIndex = opcode(m, code)
    reshape.inputs, reshape.outputs = ints([pos, shape]), ints([positions])
    reshape.builtinOptionsType, reshape.builtinOptions = fb.BuiltinOptions.ReshapeOptions, fb.ReshapeOptionsT()
    reshape.builtinOptions.newShape = ints([1, n])

    by_name = {}
    for op in root.operators:
        by_name.setdefault(name(m, op), []).append(op)
    prod = {j: op for op in root.operators for j in op.outputs}
    fc, changes = by_name["FULLY_CONNECTED"], {}
    assert len(fc) == 7*LAYERS+1
    for i in range(LAYERS):
        label = f"{key}/layer_{i}"
        q, k, v, _, gate, up, down = fc[7*i:7*i+7]
        both = fuse_matrix(g, root, [q, k, v], label+"/qkv")
        # The new operator writes what the attention reads as query and what the cache takes as key and value.
        outs = [int(by_name["odml.sdpa_transposed"][i].inputs[0]), *map(int, by_name["odml.cache_update"][i].inputs[:2])]
        for j in outs:
            changes[prod[j]] = []
        changes[q] = [both, composite(m, root, qkv_ops, qkv_op, [both.outputs[0], positions, *norm], outs,
                                      label+"/qkv_norm_rope")]
        changes[k] = changes[v] = []
        both = fuse_matrix(g, root, [gate, up], label+"/gate_up")
        changes[gate], changes[up] = [both], []
        product = down.inputs[0]
        changes[prod[product]] = [composite(m, root, swiglu_ops, swiglu_op, both.outputs, [product], label+"/swiglu")]
    compact(root, sig, [reshape, *(new for op in root.operators for new in changes.get(op, [op]))])
    print(key, dict(Counter(name(m, op) for op in root.operators)))


def put_codes(g, fitted):
    """Write the fitted codes and scales to the places where every signature of the new graph reads them."""
    blob, places = bytearray(g.blob), {}
    for (t, s), (u, v) in zip(tables(g), tables(fitted), strict=True):
        assert np.array_equal(t.shape, u.shape)
        e, raw = g.ext[t.externalBuffer], fitted.payload(u)
        assert e.length == len(raw)
        blob[e.offset:e.offset+e.length] = raw
        g.m.buffers[s.buffer].data = np.frombuffer(fitted.payload(v), "u1")
        places[e.offset] = s.buffer
    for key in g.sigs:
        assert {g.ext[t.externalBuffer].offset: s.buffer for t, s in tables(g, key)} == places
    return blob


def pack():
    header = swap.read_header(SOURCE)
    lb = swap.lbm
    convert = lb.Metadata.from_key_value_pair
    builder = lb.LitertLmFileBuilder()
    builder._system_metadata = [m for m in map(convert, header.systemMetadata.entries)
                                if m.key not in ("uuid", "creation_timestamp")]
    for part, new in zip(header.sectionMetadata.objects, [None, None, None, "graph.tflite", "weights.bin"], strict=True):
        items = [m for m in map(convert, part.items) if m.key != "sha256"]
        writer = swap.file_writer(new) if new else swap.range_writer(SOURCE, part.beginOffset, part.endOffset)
        builder._sections.append(lb._SectionObject(metadata=items, data_type=part.dataType, data_writer=writer))
    with open(RESULT, "x+b") as out:
        builder.build(out, weights_in_model_graph=True)


def main():
    g, fitted = open_graph(SOURCE), open_graph(FITTED)
    qkv_ops, swiglu_ops = Graph(mapped("qkv.tflite")), Graph(mapped("swiglu/model.tflite"))
    qkv_op = qkv_ops.m.subgraphs[qkv_ops.sigs["decode"].subgraphIndex].operators[0]
    assert Loads(bytes(qkv_op.builtinOptions2.compositeAttributes)) == {
        "num_heads": 16, "num_kv_heads": 2, "head_dim": 128, "min_timescale": 1., "max_timescale": 5e6,
        "proportion": 1., "epsilon": NORM_WEIGHTS["k"]**2, "has_v_norm": False}
    for key in g.sigs:
        rewrite(g, qkv_ops, swiglu_ops, key)
    used = {t.externalBuffer for s in g.m.subgraphs for t in s.tensors if t.externalBuffer}
    g.m.externalBuffers = [e for e in g.m.externalBuffers if e.id in used]
    new = {e.id: (1 << 31)+i for i, e in enumerate(g.m.externalBuffers)}
    for obj in g.m.externalBuffers:
        obj.id = new[obj.id]
    for root in g.m.subgraphs:
        for t in root.tensors:
            if t.externalBuffer:
                t.externalBuffer = new[t.externalBuffer]
    g.ext = {e.id: e for e in g.m.externalBuffers}
    Path("weights.bin").write_bytes(put_codes(g, fitted))
    Path("graph.tflite").write_bytes(encode(g.m, b"TFL3"))
    pack()
    rows, _ = swap.table(RESULT)
    assert [r["type"] for r in rows] == list(EXPECTED)
    for r in rows:
        print(r["type"], "expected", EXPECTED[r["type"]], " actual", r["sha256"])
    for r in rows:
        assert r["sha256"] == r["items"]["sha256"] == EXPECTED[r["type"]]


if __name__ == "__main__":
    main()
