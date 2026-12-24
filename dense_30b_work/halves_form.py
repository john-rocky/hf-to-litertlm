"""Split the Granite 4.2 30B gate, up and down projections across all graphs.

    halves_form.py FILE.litertlm [--steps gate,down] [--check] [--keep OLD | --back OLD]

Each half uses the part of the original weight buffer that it needs.
The script checks the new graph and changes its header digest in place.
Use --check to preview."""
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
from decode_form import BO, H, OP, S, TT, DoesNotFit, Graph, differ

STEPS = ("gate", "down")
SIZES = {"gate": [(4096, 65536)], "down": [(32768, 4096)]}  # Matrix input and output widths.


def need(yes, what):
    if not yes:
        raise DoesNotFit(what)


# ------------------------------------------------------------------------------------------------------- helpers
def add_code(model, builtin, version):
    """The operator code `builtin`, added at the end if the file has none."""
    for i, c in enumerate(model.operatorCodes):
        if max(c.builtinCode, c.deprecatedBuiltinCode) == builtin and not c.customCode:
            return i
    c = S.OperatorCodeT()
    c.builtinCode, c.deprecatedBuiltinCode, c.version = builtin, min(builtin, 127), version
    model.operatorCodes.append(c)
    return len(model.operatorCodes) - 1


def operator(model, builtin, inputs, outputs, options_type=0, options=None):
    op = S.OperatorT()
    op.opcodeIndex, op.inputs, op.outputs, op.builtinOptionsType, op.builtinOptions = add_code(model, builtin, 1), list(inputs), list(outputs), options_type, options
    return op


class Halves:
    """The second halves of the weights and scales: every graph that uses a matrix gets the same ones."""

    def __init__(self, model):
        self.model, self.ext, self.buf = model, {}, {}
        self.by_id = {x.id: x for x in model.externalBuffers or []}

    def weights(self, i):
        """The external buffer i becomes its first half; returns the number of the second."""
        if i not in self.ext:
            x = self.by_id[i]
            need(x.length % 2 == 0 and (x.length // 2) % 64 == 0, "a matrix whose half does not begin at a multiple of 64 bytes")
            y = copy.deepcopy(x)
            y.id = max(self.by_id) + 1
            x.length //= 2
            y.offset, y.length = x.offset + x.length, x.length
            self.model.externalBuffers.append(y)
            self.by_id[y.id] = y
            self.ext[i] = y.id
        return self.ext[i]

    def scales(self, i):
        """The same for the buffer i of the graph, which holds scales, inside the graph or behind it."""
        if i not in self.buf:
            x, y = self.model.buffers[i], S.BufferT()
            if x.offset > 1:
                need(x.size % 2 == 0 and (x.size // 2) % 16 == 0 and x.data is None, "scales whose half does not begin at a multiple of 16 bytes")
                x.size //= 2
                y.offset, y.size = x.offset + x.size, x.size
            else:
                n = len(x.data)
                need(n % 2 == 0, "scales that have no half")
                x.data, y.data = x.data[:n // 2].copy(), x.data[n // 2:].copy()
            self.model.buffers.append(y)
            self.buf[i] = len(self.model.buffers) - 1
        return self.buf[i]


def halve(g, w, halves):
    """The matrix w of this graph becomes its first half; returns the tensor of the second."""
    sg, x = g.sg, g.sg.tensors[w]
    d = x.quantization.details
    s = sg.tensors[d.scales]
    out, inp = g.shape(w)
    need(g.shape(d.scales) == [out, inp // d.blockSize] and s.type == TT.FLOAT16 and s.buffer and not s.externalBuffer, "scales of an unexpected form")
    second, more = copy.deepcopy(x), copy.deepcopy(s)
    second.externalBuffer, more.buffer = halves.weights(x.externalBuffer), halves.scales(s.buffer)
    second.name, more.name = x.name[-40:] + b"_2", s.name[-40:] + b"_2"
    for t in (x, second):
        t.shape = np.array([out // 2, inp], "<i4")
    for t in (s, more):
        t.shape = np.array([out // 2, inp // d.blockSize], "<i4")
    sg.tensors += [second, more]
    second.quantization.details.scales = len(sg.tensors) - 1
    return len(sg.tensors) - 2


def value(g, like, name, width):
    """A new tensor like the tensor `like`, with another last dimension."""
    x = copy.deepcopy(g.sg.tensors[like])
    x.name, x.shape = name.encode(), np.array(g.shape(like)[:-1] + [width], "<i4")
    assert not x.buffer and not x.externalBuffer and x.shapeSignature is None
    g.sg.tensors.append(x)
    return len(g.sg.tensors) - 1


def matrices(g, inputs, outputs):
    """[(place in the graph, operator)] of the 4-bit matrices of this size."""
    out = []
    for i, op in enumerate(g.sg.operators):
        if g.kind(op) != "FULLY_CONNECTED":
            continue
        w = g.sg.tensors[op.inputs[1]]
        if g.shape(op.inputs[1]) == [outputs, inputs]:
            need(w.type == TT.INT4 and w.externalBuffer and w.quantization is not None and w.quantization.details is not None and w.quantization.details.blockSize,
                 "a matrix of this size without 4-bit weights in blocks")
            need((len(op.inputs) < 3 or op.inputs[2] < 0) and op.builtinOptions.fusedActivationFunction == 0, "a matrix of this size with a bias or an activation")
            need(op.outputs[0] not in g.sg.outputs and len(g.readers[op.outputs[0]]) == 1, "the vector of such a matrix is read elsewhere")
            out.append((i, op))
    return out


# ------------------------------------------------------------------------------------------------------- the steps
def step_gate(g, size, halves):
    """FULLY_CONNECTED [.., 2 n] > odml.swiglu   becomes   two FULLY_CONNECTED [.., n], gate * logistic(gate) * up"""
    model, sg, found, put, drop = g.model, g.sg, matrices(g, *size), {}, set()
    for n, (i, fc) in enumerate(found):
        vector, x = fc.outputs[0], fc.inputs[0]
        act = g.reader(vector)
        need(g.kind(act) == "odml.swiglu", f"{g.kind(act)} behind the matrix for gate and up")
        half, y = size[1] // 2, act.outputs[0]
        body = Graph(model, act.builtinOptions2.decompositionSubgraphIndex)
        ops = body.sg.operators
        need([body.kind(o) for o in ops] == ["SLICE", "SLICE", "LOGISTIC", "MUL", "MUL"], "odml.swiglu has another body")
        one, two, log, m1, m2 = ops
        begin = [body.const(o.inputs[1]).tolist() for o in (one, two)]
        flat = [0] * (len(g.shape(vector)) - 1)
        need(sorted(begin) == [flat + [0], flat + [half]] and all(body.const(o.inputs[2]).tolist() == g.shape(y) and o.inputs[0] == body.sg.inputs[0] for o in (one, two)),
             "odml.swiglu does not take the two halves")
        a, b, s, p = one.outputs[0], two.outputs[0], log.outputs[0], m1.outputs[0]
        need(list(log.inputs) == [a] and list(m1.inputs) == [a, s] and list(m2.inputs) == [p, b] and list(body.sg.outputs) == [m2.outputs[0]]
             and m1.builtinOptions.fusedActivationFunction == m2.builtinOptions.fusedActivationFunction == 0, "odml.swiglu computes something else")
        second = halve(g, fc.inputs[1], halves)
        sg.tensors[vector].shape = np.array(g.shape(y), "<i4")          # the old vector is the first half now
        other, sig, prod = (value(g, y, f"halves_{k}_{n}", half) for k in ("second", "logistic", "product"))
        gate, up = (vector, other) if begin[0] == flat + [0] else (other, vector)
        fc2 = copy.deepcopy(fc)
        fc2.inputs, fc2.outputs = [x, second] + list(fc.inputs[2:]), [other]
        put[id(fc)] = [fc, fc2]
        put[id(act)] = [operator(model, OP.LOGISTIC, [gate], [sig]), operator(model, OP.MUL, [gate, sig], [prod], BO.MulOptions, S.MulOptionsT()),
                        operator(model, OP.MUL, [prod, up], [y], BO.MulOptions, S.MulOptionsT())]
        drop.add(id(act))
    sg.operators = [o for op in sg.operators for o in put.get(id(op), [op])]
    g.refresh()
    return len(found), 3 * len(found)


def step_down(g, size, halves):
    """FULLY_CONNECTED [.., n]   becomes   two FULLY_CONNECTED [.., n / 2] and a CONCATENATION"""
    model, sg, found, put = g.model, g.sg, matrices(g, *size), {}
    for n, (i, fc) in enumerate(found):
        vector, half = fc.outputs[0], size[1] // 2
        second = halve(g, fc.inputs[1], halves)
        a, b = (value(g, vector, f"halves_{k}_{n}", half) for k in ("low", "high"))
        fc1, fc2, join = copy.deepcopy(fc), copy.deepcopy(fc), S.ConcatenationOptionsT()
        fc1.outputs, fc2.inputs, fc2.outputs = [a], [fc.inputs[0], second] + list(fc.inputs[2:]), [b]
        join.axis = len(g.shape(vector)) - 1
        put[id(fc)] = [fc1, fc2, operator(model, OP.CONCATENATION, [a, b], [vector], BO.ConcatenationOptions, join)]
    sg.operators = [o for op in sg.operators for o in put.get(id(op), [op])]
    g.refresh()
    return len(found), 2 * len(found)


def drop_bodies(model, graphs):
    """The bodies of operators that are gone go too; returns old number -> new number."""
    used, todo = set(range(graphs)), list(range(graphs))
    while todo:
        for op in model.subgraphs[todo.pop()].operators:
            if op.builtinOptions2 is not None and op.builtinOptions2.decompositionSubgraphIndex not in used:
                used.add(op.builtinOptions2.decompositionSubgraphIndex)
                todo.append(op.builtinOptions2.decompositionSubgraphIndex)
    new = {i: n for n, i in enumerate(sorted(used))}
    model.subgraphs = [model.subgraphs[i] for i in sorted(used)]
    for sg in model.subgraphs:
        for op in sg.operators:
            if op.builtinOptions2 is not None:
                op.builtinOptions2.decompositionSubgraphIndex = new[op.builtinOptions2.decompositionSubgraphIndex]
    return new


# ------------------------------------------------------------------------------------------------------- the whole graph
def pieces(model, sg):
    """Every matrix of a graph as the places of its vectors in the file: [(offset, length)] of weights and scales, halves joined."""
    ext = {x.id: x for x in model.externalBuffers or []}
    out = collections.defaultdict(int)
    for op in sg.operators:
        for t in op.inputs:
            x = sg.tensors[t] if t >= 0 else None
            if x is None or x.quantization is None or x.quantization.details is None:
                continue
            e, s = ext[x.externalBuffer], sg.tensors[x.quantization.details.scales]
            out[("weights", e.group, e.offset, e.offset + e.length)] += 1
            b = model.buffers[s.buffer]
            if b.offset > 1:
                out[("scales", 0, b.offset, b.offset + b.size)] += 1
    joined = collections.Counter()
    todo = sorted(out.items(), key=lambda kv: kv[0])
    while todo:
        (kind, group, a, b), n = todo.pop(0)
        joined[kind, group, a, b] += n
    return joined


def covers(old, new, cut):
    """The matrices of `new` are those of `old`, except that the ones in `cut` stand there as two halves that meet."""
    want = collections.Counter()
    for (kind, group, a, b), n in old.items():
        if (kind, group, a) in cut:
            m = (a + b) // 2
            want[kind, group, a, m] += n
            want[kind, group, m, b] += n
        else:
            want[kind, group, a, b] += n
    return want == new


def rebuild(raw, steps, far):
    """The new graph and what was done. raw = the graph's bytes, far(offset, size) = data behind the graph in its section."""
    bad = D.unknown_fields(raw)
    assert not bad, f"the graph has fields that this ai-edge-litert does not know: {bad}"
    old, model = D.parse(raw), D.parse(raw)
    model.reserved, model.far = {x.buffer for x in model.metadata or []}, far
    index = [s.subgraphIndex for s in model.signatureDefs or []]
    need(sorted(index) == list(range(len(index))) and any(s.signatureKey == b"decode" for s in model.signatureDefs or []), "the graphs are not the first subgraphs")
    decode = next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey == b"decode")
    halves, done, more = Halves(model), collections.Counter(), collections.Counter()
    size = {s: next((x for x in SIZES[s] if matrices(Graph(model, decode), *x)), None) for s in STEPS}
    steps = steps or [s for s in STEPS if size[s]]
    need(steps, "no matrix of a size that is taken here, so this is another model or the steps are done")
    for step in steps:
        need(size[step], f"no matrix for the step {step}, so this is another model or the step is done")
        for i in index:
            done[step, i], plus = (step_gate if step == "gate" else step_down)(Graph(model, i), size[step], halves)
            more[i] += plus
        n, last = {done[step, i] for i in index if i != decode}, done[step, decode]
        need(n <= {last, last - 1} and len(n) == 1, f"the prompt graphs have {sorted(n)} matrices for the step {step}, decode has {last}")
    bodies = drop_bodies(model, len(index))

    # what must stay equal
    for what in ("metadata", "externalBufferGroups", "description", "version", "signatureDefs"):
        assert not differ(getattr(old, what), getattr(model, what)), what
    assert not differ(old.operatorCodes, model.operatorCodes[:len(old.operatorCodes)]), "an operator code changed"
    cut = set()
    for x, y in zip(old.externalBuffers, model.externalBuffers):
        if x.id in halves.ext:
            cut.add(("weights", x.group, x.offset))
            z = halves.by_id[halves.ext[x.id]]
            assert (y.id, y.group, y.offset, y.length) == (x.id, x.group, x.offset, x.length // 2) and (z.group, z.offset, z.length) == (x.group, y.offset + y.length, y.length)
        else:
            assert not differ(x, y), "an external buffer changed"
    for i, (x, y) in enumerate(zip(old.buffers, model.buffers)):
        if i in halves.buf:
            z = model.buffers[halves.buf[i]]
            if x.offset > 1:
                cut.add(("scales", 0, x.offset))
                assert (y.offset, y.size, z.offset, z.size) == (x.offset, x.size // 2, x.offset + x.size // 2, x.size // 2)
            else:
                assert np.array_equal(np.concatenate([y.data, z.data]), x.data)
        else:
            assert not differ(x, y), "a buffer changed"
    for i in index:
        a, b = old.subgraphs[i], model.subgraphs[i]
        ga, gb = Graph(old, i), Graph(model, i)
        assert (list(a.inputs), list(a.outputs), a.name) == (list(b.inputs), list(b.outputs), b.name)
        assert len(b.operators) == len(a.operators) + more[i], (i, len(a.operators), len(b.operators))
        for t in list(a.inputs) + list(a.outputs):
            assert not differ(a.tensors[t], b.tensors[t]), "an input or output changed"
        assert covers(pieces(old, a), pieces(model, b), cut), f"graph {i} reads other weights"
        # the operators that no step touched stand there unchanged and in their old order
        rest = lambda g, was: [(g.kind(o), list(o.inputs), list(o.outputs), bodies.get(o.builtinOptions2.decompositionSubgraphIndex) if was and o.builtinOptions2 is not None
                               else o.builtinOptions2 and o.builtinOptions2.decompositionSubgraphIndex) for o in g.sg.operators]
        left, right = rest(ga, True), collections.deque(rest(gb, False))
        touched = 0
        for o in left:
            if right and o == right[0]:
                right.popleft()
                continue
            touched += 1
            while right and o != right[0] and any(t >= len(a.tensors) for t in right[0][1] + right[0][2]):
                right.popleft()  # an operator with a new tensor
        assert not right and touched == done["gate", i] + done["down", i], (i, touched, len(right))  # odml.swiglu; the matrix whose vector is made of two now
        for o in b.operators:
            if gb.kind(o) == "FULLY_CONNECTED":
                assert gb.shape(o.inputs[1]) == [gb.shape(o.outputs[0])[-1], gb.shape(o.inputs[0])[-1]], "a matrix that does not fit its vector"
    for i, sg in enumerate(old.subgraphs):
        if i >= len(index) and i in bodies:
            same = copy.deepcopy(sg)
            for o in same.operators:
                if o.builtinOptions2 is not None:
                    o.builtinOptions2.decompositionSubgraphIndex = bodies[o.builtinOptions2.decompositionSubgraphIndex]
            assert not differ(same, model.subgraphs[bodies[i]]), f"the body {sg.name} changed"
    for i in range(len(model.subgraphs)):
        D.ordered(model, i)
    whole = [t for i, sg in enumerate(model.subgraphs) for t in sg.tensors
             if t.externalBuffer in halves.ext and int(np.prod(t.shape)) // 2 != halves.by_id[t.externalBuffer].length]
    assert not whole, "a tensor still takes a halved buffer for the whole matrix"
    del model.reserved, model.far
    new = D.pack(model)
    assert not differ(model, D.parse(new)), "the written graph reads back differently"
    return new, dict(matrices={k: [done[k, i] for i in index] for k in steps}, operators=[[len(old.subgraphs[i].operators), len(model.subgraphs[i].operators)] for i in index],
                     subgraphs=[len(old.subgraphs), len(model.subgraphs)], external_buffers=[len(old.externalBuffers), len(model.externalBuffers)],
                     buffers=[len(old.buffers), len(model.buffers)])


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
    ap.add_argument("--steps", help="gate, down or both (default: those that the file has a matrix for)")
    ap.add_argument("--check", action="store_true", help="do everything but write")
    ap.add_argument("--keep", metavar="OLD", help="keep the old graph in this file")
    ap.add_argument("--back", metavar="OLD", help="put a kept graph back, nothing else")
    a = ap.parse_args()
    steps = a.steps.split(",") if a.steps is not None else []
    if not set(steps) <= set(STEPS) or len(set(steps)) != len(steps):
        ap.error(f"--steps takes {', '.join(STEPS)}, each once")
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
        new, found = rebuild(raw, steps, lambda at, n: D.read(a.file, place["begin"] + at, n))
        need(len(new) <= len(raw), f"the new graph takes {len(new)} bytes, its place in the file has {len(raw)}")
    except DoesNotFit as e:
        print(f"DOES NOT FIT {a.file}: {e}. Nothing written.")
        sys.exit(3)
    padded = new + b"\0" * (len(raw) - len(new))
    sha = D.digest(a.file, place, padded)
    print(json.dumps(dict(found, graph_bytes=[len(raw), len(new)], section_bytes=place["length"], old_sha256=was, sha256=sha)))
    if a.check:
        print(f"CHECK OK {a.file}: nothing written")
        return
    D.replace(a.file, place, raw, padded, sha, a.keep)
    print(f"STEPS {','.join(found['matrices'])} WRITTEN {a.file}")


if __name__ == "__main__":
    main()
