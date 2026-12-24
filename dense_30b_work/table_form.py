"""Rewrite the K2 Horizon 0.9B decode attention that reads YaRN tables.

    table_form.py FILE.litertlm [--check] [--keep OLD | --back OLD]

Rotate the query and key before splitting the attention projection. Use the
original slices, reshapes and query scale in the CPU decomposition.

The script checks its inputs and preserves the weights, prefill and metadata.
It changes the graph and its header digest in place. Use --check to preview."""
import argparse
import collections
import copy
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "gpu_graph"))
import decode_form as D
from decode_form import BO, H, OP, S, TT, DoesNotFit, Graph, composite, differ


def need(yes, what):
    if not yes:
        raise DoesNotFit(what)


# ------------------------------------------------------------------------------------------------------- helpers
def tensor(self, name, kind, shape, const=None):
    """As in decode_form.py, also for files that write a plain tensor without an empty quantization record."""
    x = copy.deepcopy(self.seed)
    x.name, x.type, x.shape, x.buffer = name.encode(), kind, np.array(shape, "<i4"), 0
    assert x.shapeSignature is None and x.externalBuffer == 0 and (x.quantization is None or x.quantization.scale is None)
    if const is not None:
        x.buffer = D.shared_buffer(self.model, np.asarray(const, {TT.FLOAT32: "<f4", TT.INT32: "<i4"}[kind]))
        assert int(np.prod(shape)) == np.asarray(const).size
    self.sg.tensors.append(x)
    return len(self.sg.tensors) - 1


D.Graph.tensor = tensor


def add_code(model, builtin, version):
    """The operator code `builtin`, added at the end if the file has none."""
    for i, c in enumerate(model.operatorCodes):
        if max(c.builtinCode, c.deprecatedBuiltinCode) == builtin and not c.customCode:
            return i
    c = S.OperatorCodeT()
    c.builtinCode, c.deprecatedBuiltinCode, c.version = builtin, min(builtin, 127), version
    model.operatorCodes.append(c)
    return len(model.operatorCodes) - 1


def body_split(model, name, width, heads, kv, dim, scale):
    """x [1, 1, width], position, weight of q, weight of k (the last three are not read) -> q, k, v, each [1, heads, 1, dim]. What a CPU runs."""
    b = D.Body(model, name, [(TT.FLOAT32, [1, 1, width]), (TT.INT32, [1]), (TT.FLOAT32, [dim]), (TT.FLOAT32, [dim])])
    x, outs = b.sg.inputs[0], []
    for first, count in ((0, heads), (heads, kv), (heads + kv, kv)):
        outs.append(b.reshape(b.slice(x, (0, 0, first * dim), (1, 1, count * dim)), 1, count, 1, dim))
    outs[0] = b.mul(outs[0], b.scalar(scale), [1, heads, 1, dim])
    b.sg.outputs = outs
    return b.index


# ------------------------------------------------------------------------------------------------------- what is there
def layers_of(g):
    """One record for every attention: its matrix, vector and heads, the tables, the scale of q, what q, k and v are at the end, and the operators that go."""
    sg, out = g.sg, []

    def number(op):
        return next(i for i, o in enumerate(sg.operators) if o is op)

    def maker(t, kind, what):
        op = sg.operators[g.made[t]] if t in g.made else None
        need(op is not None and g.kind(op) == kind, f"{'an input' if op is None else g.kind(op)} where {what}")
        return op

    def one(op):
        need(all(len(g.readers[t]) == 1 and t not in sg.outputs for t in op.outputs), "a part of the chain is read elsewhere")
        return op

    def value(t, what):
        x = sg.tensors[t]
        need(bool(x.buffer or x.externalBuffer), f"{what} is not a constant")
        return g.const(t)

    def split(t):
        """[1, heads, 1, dim] <- RESHAPE <- SLICE <- vector"""
        a = maker(t, "RESHAPE", "the heads are laid out")
        b = one(maker(a.inputs[0], "SLICE", "the vector is split"))
        vector, begin, size = b.inputs[0], value(b.inputs[1], "a slice").tolist(), value(b.inputs[2], "a slice").tolist()
        need(begin == [0, 0, begin[-1]] and size == [1, 1, size[-1]] and len(g.shape(vector)) == 3, "the split is not along the vector")
        return vector, begin[-1], size[-1], [a, b]

    for sdpa in [op for op in sg.operators if g.kind(op) == "odml.sdpa_transposed"]:
        cache = maker(sdpa.inputs[1], "odml.cache_update", "the cache is written")
        need(list(cache.outputs) == list(sdpa.inputs[1:3]), "an attention that does not read its layer's cache")
        scaled = one(maker(sdpa.inputs[0], "MUL", "the query is scaled"))
        factor = value(scaled.inputs[1], "the query's scale")
        need(factor.size == 1 and scaled.builtinOptions.fusedActivationFunction == 0, "the query's scale is not one number")
        scale, turns, vectors, drop = float(factor.reshape(-1)[0]), [], [], [scaled]
        for t in (scaled.inputs[0], cache.inputs[0]):
            add = one(maker(t, "ADD", "the two halves of the rotation meet"))
            left, right = one(maker(add.inputs[0], "MUL", "x is multiplied by cos")), one(maker(add.inputs[1], "MUL", "the swapped x is multiplied by sin"))
            (x, cos), (swapped, sin) = left.inputs, right.inputs
            cat = one(maker(swapped, "CONCATENATION", "the halves are swapped"))
            need(len(cat.inputs) == 2 and cat.builtinOptions.axis == 3, "not a swap of two halves")
            minus = one(maker(cat.inputs[0], "MUL", "one half changes its sign"))
            need(value(minus.inputs[1], "the sign").reshape(-1).tolist() == [-1.0], "one half is not multiplied by -1")
            high, low = one(maker(minus.inputs[0], "SLICE", "the upper half is taken")), one(maker(cat.inputs[1], "SLICE", "the lower half is taken"))
            shape = g.shape(x)
            need(len(shape) == 4 and shape[0] == shape[2] == 1 and shape[3] % 2 == 0, "heads of an unexpected shape")
            dim, half = shape[3], shape[3] // 2
            for op, first in ((high, half), (low, 0)):
                need(op.inputs[0] == x and value(op.inputs[1], "a slice").tolist() == [0, 0, 0, first] and value(op.inputs[2], "a slice").tolist() == [1, shape[1], 1, half],
                     "the halves are not those of x")
            need(all(op.builtinOptions.fusedActivationFunction == 0 for op in (add, left, right, minus, cat)), "an activation inside the rotation")
            need(sorted(g.readers[x]) == sorted(number(op) for op in (left, high, low)) and x not in sg.outputs, "the heads are read elsewhere")
            need(g.shape(cos) == g.shape(sin) == [1, 1, dim], "cos and sin are not one vector for a token")
            turns.append((cos, sin))
            vectors.append((*split(x), shape[1], dim))
            drop += [add, left, right, cat, minus, high, low]
        v = cache.inputs[1]
        one(maker(v, "RESHAPE", "the values are laid out"))
        need(len(g.shape(v)) == 4, "values of an unexpected shape")
        vectors.append((*split(v), g.shape(v)[1], g.shape(v)[3]))
        (vector, b0, s0, o0, heads, dim), (r1, b1, s1, o1, kv, d1), (r2, b2, s2, o2, kv2, d2) = vectors
        need(vector == r1 == r2 and dim == d1 == d2 and kv == kv2 and g.shape(v) == [1, kv, 1, dim]
             and (b0, s0, b1, s1, b2, s2) == (0, heads * dim, heads * dim, kv * dim, (heads + kv) * dim, kv * dim)
             and g.shape(vector) == [1, 1, (heads + 2 * kv) * dim], "the vector is not query, key and values one after the other")
        need(sorted(g.readers[vector]) == sorted(number(o[1]) for o in (o0, o1, o2)) and vector not in sg.outputs, "the vector is read elsewhere")
        need(turns[0] == turns[1], "q and k are turned by different tables")
        need(scale > 0 and np.frexp(scale)[0] == 0.5, f"the query's scale {scale} is not a power of two")
        need(D.sums_rightly(dim), f"heads of {dim} values: the GPU operator would lose some of them")
        out.append(dict(matrix=maker(vector, "FULLY_CONNECTED", "the vector is made"), vector=vector, same=(heads, kv, dim, scale, *turns[0]),
                        outs=[scaled.outputs[0], cache.inputs[0], v], drop=drop + o0 + o1 + o2))
    need(out, "no attention operator in decode")
    need(len({x["same"] for x in out}) == 1, "the layers differ")
    return out


# ------------------------------------------------------------------------------------------------------- what comes in its place
def turn_and_split(g, log):
    model, sg = g.model, g.sg
    layers = layers_of(g)
    heads, kv, dim, scale, cos, sin = layers[0]["same"]
    position = next(t.tensorIndex for s in model.signatureDefs if s.signatureKey == b"decode" for t in s.inputs if t.name == b"input_pos")
    need(g.shape(position) == [1] and sg.tensors[position].type == TT.INT32, "no token position of shape [1]")
    count, half, code = heads + 2 * kv, dim // 2, add_code(model, OP.GATHER, 1)
    vector = [1, 1, count * dim]
    channel, head = np.tile(np.arange(dim), count), np.repeat(np.arange(count), dim)
    turned = head < heads + kv  # q and k; the values are not turned
    ints = lambda name, x: g.tensor(name, TT.INT32, [len(x)], x.astype("<i4"))
    floats = lambda name, x: g.tensor(name, TT.FLOAT32, vector, x.astype("<f4"))
    lay, swap = ints("decode_turn_channel", channel), ints("decode_turn_swap", head * dim + (channel + half) % dim)
    on, off, sign = floats("decode_turn_on", turned), floats("decode_turn_off", ~turned), floats("decode_turn_sign", np.where(channel < half, -1.0, 1.0) * turned)
    gain, gain_q = D.gain(scale)
    qw, kw = (g.tensor(f"decode_split_{n}", TT.FLOAT32, [dim], np.full(dim, x, "<f4")) for n, x in (("q", gain_q), ("k", gain)))

    def gather(x, index, name):
        op = S.OperatorT()
        op.opcodeIndex, op.inputs, op.outputs = code, [x, index], [g.tensor(name, TT.FLOAT32, vector)]
        op.builtinOptionsType, op.builtinOptions = BO.GatherOptions, S.GatherOptionsT()
        op.builtinOptions.axis, op.builtinOptions.batchDims = 2, 0
        return op

    def mul(x, y, name):
        return g.op(OP.MUL, [x, y], [g.tensor(name, TT.FLOAT32, vector)], BO.MulOptions, S.MulOptionsT())

    def add(x, y, name):
        return g.op(OP.ADD, [x, y], [g.tensor(name, TT.FLOAT32, vector)], BO.AddOptions, D.plain(S.AddOptionsT()))

    # once a token
    a = gather(cos, lay, "decode_turn_cos")
    b = mul(a.outputs[0], on, "decode_turn_cos_on")
    c = add(b.outputs[0], off, "decode_turn_C")
    d = gather(sin, lay, "decode_turn_sin")
    e = mul(d.outputs[0], sign, "decode_turn_S")
    tables, big_c, big_s = [a, b, c, d, e], c.outputs[0], e.outputs[0]
    after = sg.operators[max(g.made[cos], g.made[sin])]

    put, drop, ops = {id(x["matrix"]): (n, x) for n, x in enumerate(layers)}, {id(op) for x in layers for op in x["drop"]}, []
    for op in sg.operators:
        if id(op) in drop:
            continue
        ops.append(op)
        if op is after:
            ops += tables
        if id(op) in put:
            n, x = put[id(op)]
            a = mul(x["vector"], big_c, f"decode_turned_a_{n}")
            b = gather(x["vector"], swap, f"decode_turned_b_{n}")
            c = mul(b.outputs[0], big_s, f"decode_turned_c_{n}")
            d = add(a.outputs[0], c.outputs[0], f"decode_turned_{n}")
            attrs = dict(num_heads=heads, num_kv_heads=kv, head_dim=dim, min_timescale=1.0, max_timescale=10000.0, proportion=0.0, epsilon=gain * gain, has_v_norm=False)
            body = body_split(model, f"odml.qkv_norm_rope.impl_{n}", vector[-1], heads, kv, dim, scale)
            ops += [a, b, c, d, composite(g, "odml.qkv_norm_rope", attrs, [d.outputs[0], position, qw, kw], x["outs"], body)]
    log["minus"] = len(drop) - 5 * len(layers) - len(tables)
    log["found"] = dict(layers=len(layers), heads=heads, key_heads=kv, head_dim=dim, scale=scale, weight=gain)
    sg.operators = ops
    g.refresh()


def rebuild(raw, far):
    """The new graph and what was done. raw = the graph's bytes, far(offset, size) = data behind the graph in its section."""
    bad = D.unknown_fields(raw)
    assert not bad, f"the graph has fields that this ai-edge-litert does not know: {bad}"
    old, model = D.parse(raw), D.parse(raw)
    model.reserved, model.far = {x.buffer for x in model.metadata or []}, far
    index = next((s.subgraphIndex for s in model.signatureDefs or [] if s.signatureKey == b"decode"), None)
    need(index is not None, "there is no decode graph")
    g, log = Graph(model, index), {}
    kinds = collections.Counter(g.kind(op) for op in g.sg.operators)
    need(not kinds["odml.qkv_norm_rope"], "decode has odml.qkv_norm_rope already")
    bodies = [[op.builtinOptions2.decompositionSubgraphIndex for op in sg.operators if op.builtinOptions2 is not None] for sg in model.subgraphs]
    need(bodies[index], "no composite operators in decode")
    first_body = min(bodies[index])
    need(sorted(bodies[index]) == list(range(first_body, len(model.subgraphs))) and not any(bodies[len(model.signatureDefs):]),
         "the bodies of decode are not the last subgraphs")
    need(all(max(b) < first_body for i, b in enumerate(bodies) if b and i != index), "a prompt graph uses a body of decode")
    turn_and_split(g, log)
    dead, gone = D.clean(g, first_body)
    after = collections.Counter(g.kind(op) for op in g.sg.operators)

    # what must stay equal
    assert sum(after.values()) == sum(kinds.values()) - log["minus"], after
    for i in range(first_body):
        if i != index:
            assert not differ(old.subgraphs[i], model.subgraphs[i]), f"subgraph {i} changed"
    for what in ("metadata", "externalBuffers", "externalBufferGroups", "description", "version"):
        assert not differ(getattr(old, what), getattr(model, what)), what
    assert not differ(old.operatorCodes, model.operatorCodes[:len(old.operatorCodes)]), "an operator code changed"
    assert not differ(old.buffers, model.buffers[:len(old.buffers)]), "an old buffer changed"
    for a, b in zip(old.signatureDefs, model.signatureDefs, strict=True):
        assert (a.signatureKey, a.subgraphIndex) == (b.signatureKey, b.subgraphIndex)
        for side in ("inputs", "outputs"):
            for x, y in zip(getattr(a, side), getattr(b, side), strict=True):
                s, t = old.subgraphs[a.subgraphIndex].tensors[x.tensorIndex], model.subgraphs[a.subgraphIndex].tensors[y.tensorIndex]
                assert x.name == y.name and not differ(s, t), (a.signatureKey, x.name)
    assert D.weights_of(old, index) == D.weights_of(model, index), "a matrix of decode reads other weights"
    ext = [sorted(t.externalBuffer for t in m.subgraphs[index].tensors if t.externalBuffer) for m in (old, model)]
    assert ext[0] == ext[1], "other weights than before"
    for i in [index] + list(range(first_body, len(model.subgraphs))):
        D.ordered(model, i)
    del model.reserved, model.far
    new = D.pack(model)
    assert not differ(model, D.parse(new)), "the written graph reads back differently"
    return new, dict(operators=[sum(kinds.values()), sum(after.values())], **log["found"], kinds=dict(after.most_common()), subgraphs=[len(old.subgraphs), len(model.subgraphs)],
                     dead_tensors=dead, dead_bodies=gone, buffers=[len(old.buffers), len(model.buffers)])


# ------------------------------------------------------------------------------------------------------- the file
def unusable(path):
    """Why nothing can be done with this file, in one sentence, or None."""
    if not os.path.isfile(path):
        return "there is no such file"
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(32)
        if head[:8] != b"LITERTLM"[:len(head[:8])] or not head:
            return "it is not a LiteRT-LM file"
        end = struct.unpack_from("<Q", head, 24)[0] if len(head) == 32 else 32
        if size >= end >= 32 and len(head) == 32:
            md = H.LiteRTLMMetaData.GetRootAs(f.read(end - 32), 0).SectionMetadata()
            end = max(md.Objects(i).EndOffset() for i in range(md.ObjectsLength()))
    return f"it is cut off: it has {size:,} bytes and should have at least {end:,}" if size < end else None


def stop(path, why):
    print(f"NOT DONE {path}: {why}. Nothing written.")
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--check", action="store_true", help="do everything but write")
    ap.add_argument("--keep", metavar="OLD", help="keep the old graph in this file")
    ap.add_argument("--back", metavar="OLD", help="put a kept graph back, nothing else")
    a = ap.parse_args()
    why = unusable(a.file)
    if why:
        stop(a.file, why)
    if a.keep and os.path.exists(a.keep):
        stop(a.file, f"--keep names a file that is there already, {a.keep}")
    if a.back and not os.path.isfile(a.back):
        stop(a.file, f"--back names no file, {a.back}")
    if not a.check:
        D.undo(a.file)
    if a.back:
        try:
            D.back(a.file, a.back)
        except AssertionError as e:
            if not str(e):
                raise
            stop(a.file, str(e))
        print(f"THE OLD GRAPH IS BACK in {a.file}")
        return
    place = D.text_graph(a.file)
    raw, was = D.read(a.file, place["begin"], place["front"]), D.digest(a.file, place)
    if place["sha"] not in (None, was):
        stop(a.file, "its text graph does not have the sha256 that its header names, so the file is damaged")
    try:
        new, found = rebuild(raw, lambda at, n: D.read(a.file, place["begin"] + at, n))
        need(len(new) <= len(raw), f"the new graph takes {len(new)} bytes, its place in the file has {len(raw)}")
    except DoesNotFit as e:
        print(f"DOES NOT FIT {a.file}: {e}. Nothing written.")
        sys.exit(3)
    padded = new + b"\0" * (len(raw) - len(new))
    sha = D.digest(a.file, place, padded)
    print(json.dumps(dict(found, graph_bytes=[len(raw), len(new)], section_bytes=place["length"], old_sha256=was, sha256=sha), indent=1))
    if a.check:
        print(f"CHECK OK {a.file}: nothing written")
        return
    D.replace(a.file, place, raw, padded, sha, a.keep)
    print(f"WRITTEN {a.file}")


if __name__ == "__main__":
    main()
