"""moe_form.py FILE.litertlm [--steps qkv,order,pick,dummies] [--check] [--keep OLD | --back OLD]: fewer GPU operations in the decode graph of a finished
LiteRT-LM file with routed experts (North Mini Code 1.0, K2 Horizon MoVA 36B-A4B), same weights.

Only the `decode` graph changes. The weights, the prompt graphs and the inputs and outputs of `decode` stay as they are; the script checks that before it writes.
It touches neither the tokenizer nor the metadata. The file keeps its length; the sha256 of the graph's section in the header is written anew. --keep OLD keeps the
old graph in a small file and --back OLD puts it back, byte for byte. --check does everything but write.

    qkv      The row of the attention matrix is split, reshaped, turned (odml.rope) and scaled by five to nine operators. LiteRT's GPU delegate has one
             operator for the chain, odml.qkv_norm_rope. It always divides a head by sqrt(mean(x^2) + epsilon); these models have no such norm, so epsilon
             = GAIN^2 makes the divisor GAIN whatever the values are, and the weights GAIN (k) and GAIN * scale (q) undo it. Layers that turn nothing get
             proportion 0. Where the values come from routed experts (K2 MoVA), the operator's third output is not read. A CPU runs the operator's body,
             and that is the old chain itself.
    order    The delegate joins a product or a sum to the kernel before it only if that kernel wrote the later of the two inputs. The gate of K2's
             attention output, and North Mini's sum "input + attention", move in front of the slow operator. Nothing is computed differently.
    pick     K2 takes the scores of the chosen experts out with 1 - min(|id - e|, 1) over all experts and a sum. In `decode` there is one token, so one
             GATHER does it. The prompt graphs keep the old way: there every token has its own ids. The top-k's other output, the best values, had no
             reader, and the delegate copies such an output out at the end of every step; now it is multiplied by 0 and added to the weights.
    dummies  K2's value experts are one matrix each; the `moe` operator wants three, so two are a constant and an identity, all their scales are 1. One scale a
             row is enough for them, instead of one for 32 inputs.

A step refuses (exit 3, nothing written) what does not look as expected, or what is done already. Exit 2: the file or an argument can not be used. Needs numpy, flatbuffers, ai-edge-litert, litert-lm-builder and decode_form.py beside it.
"""
import argparse
import collections
import copy
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_form as D
from decode_form import BO, H, OP, S, TT, DoesNotFit, Graph, composite, differ

STEPS = ("qkv", "order", "pick", "dummies")


def need(yes, what):
    if not yes:
        raise DoesNotFit(what)


# ------------------------------------------------------------------------------------------------------- helpers
def tensor(self, name, kind, shape, const=None):
    """As in decode_form.py; these files write a plain tensor without an empty quantization record."""
    x = copy.deepcopy(self.seed)
    x.name, x.type, x.shape, x.buffer = name.encode(), kind, np.array(shape, "<i4"), 0
    assert x.shapeSignature is None and x.externalBuffer == 0 and (x.quantization is None or x.quantization.scale is None)
    if const is not None:
        x.buffer = D.shared_buffer(self.model, np.asarray(const, {TT.FLOAT32: "<f4", TT.INT32: "<i4"}[kind]))
        assert int(np.prod(shape)) == np.asarray(const).size
    self.sg.tensors.append(x)
    return len(self.sg.tensors) - 1


D.Graph.tensor = tensor


def is_const(g, t):
    x = g.sg.tensors[t]
    return bool(x.buffer or x.externalBuffer)


def add_code(model, builtin, version):
    """The operator code `builtin`, added at the end if the file has none."""
    for i, c in enumerate(model.operatorCodes):
        if max(c.builtinCode, c.deprecatedBuiltinCode) == builtin and not c.customCode:
            return i
    c = S.OperatorCodeT()
    c.builtinCode, c.deprecatedBuiltinCode, c.version = builtin, min(builtin, 127), version
    model.operatorCodes.append(c)
    return len(model.operatorCodes) - 1


def moe_ops(g):
    return [op for op in g.sg.operators if g.kind(op) == "CUSTOM" and g.model.operatorCodes[op.opcodeIndex].customCode == b"moe"]


# ------------------------------------------------------------------------------------------------------- step qkv
def attention_rows(g):
    """[dict] layer by layer: the matrix's row, the operators to drop, q / k / v tensors behind the chain, turn, scale, position."""
    sg, layers = g.sg, []
    for sdpa in [op for op in sg.operators if g.kind(op) == "odml.sdpa_transposed"]:
        drop, turn, position, scale = [], [], [], 1.0
        cache = sg.operators[g.made[sdpa.inputs[1]]]
        need(g.kind(cache) == "odml.cache_update" and list(cache.outputs) == list(sdpa.inputs[1:3]), "an attention that does not read its layer's cache")
        rows, outs = [], [sdpa.inputs[0], cache.inputs[0], cache.inputs[1]]
        for part, t in enumerate(outs):
            chain = []
            op = sg.operators[g.made[t]]
            if part == 0:
                need(g.kind(op) == "MUL" and is_const(g, op.inputs[1]), "the query is not scaled by a constant")
                c = g.const(op.inputs[1])
                need(c.size == 1 and op.builtinOptions.fusedActivationFunction == 0, "the query's scale is not one number")
                scale = float(c[0])
                chain.append(op)
                op = sg.operators[g.made[op.inputs[0]]]
            if g.kind(op) == "odml.rope":
                need(part < 2, "the values are turned")
                a = g.attrs(op)
                need(sorted(a) == ["max_timescale", "min_timescale", "proportion"] and a["proportion"] == 1.0, f"a rotation the operator can not do: {a}")
                turn.append((part, a, op.builtinOptions2.decompositionSubgraphIndex))
                position.append(op.inputs[1])
                chain.append(op)
                op = sg.operators[g.made[op.inputs[0]]]
            need(g.kind(op) == "RESHAPE", f"{g.kind(op)} where the heads are laid out")
            chain.append(op)
            shape = g.shape(op.outputs[0])
            op = sg.operators[g.made[op.inputs[0]]]
            need(g.kind(op) == "SLICE", f"{g.kind(op)} where the row is split")
            row = op.inputs[0]
            begin, size = g.const(op.inputs[1]).tolist(), g.const(op.inputs[2]).tolist()
            need(begin[:-1] == [0] * (len(begin) - 1) and size[:-1] == g.shape(row)[:-1], "the split is not along the row")
            chain.append(op)
            rows.append(dict(row=row, begin=begin[-1], size=size[-1], shape=shape, chain=chain))
        q, k, v = rows
        heads, kv, dim = q["shape"][1], k["shape"][1], q["shape"][3]
        need(q["shape"] == [1, heads, 1, dim] and k["shape"] == v["shape"] == [1, kv, 1, dim], "heads of an unexpected shape")
        need(q["row"] == k["row"] and (q["begin"], q["size"]) == (0, heads * dim) and (k["begin"], k["size"]) == (heads * dim, kv * dim),
             "query and key are not the first parts of one row")
        fc = sg.operators[g.made[q["row"]]]
        need(g.kind(fc) == "FULLY_CONNECTED", "the row is not a matrix's output")
        own_v = v["row"] == q["row"]
        if own_v:
            need((v["begin"], v["size"]) == ((heads + kv) * dim, kv * dim), "the values are not the third part of the row")
        need(g.shape(q["row"])[-1] >= (heads + 2 * kv) * dim, "the row is shorter than query, key and values")
        need([p for p, _, _ in turn] in ([0, 1], []) and len({str(a) for _, a, _ in turn}) <= 1 and len(set(position)) <= 1, "query and key are not turned alike")
        need(D.sums_rightly(dim), f"heads of {dim} values: the GPU operator would lose some of them")
        for x in rows[:3 if own_v else 2]:
            for op in x["chain"]:
                need(len(g.readers[op.outputs[0]]) == 1 and op.outputs[0] not in sg.outputs, "a part of the chain is read elsewhere")
                drop.append(op)
        layers.append(dict(fc=fc, row=q["row"], drop=drop, outs=outs, own_v=own_v, heads=heads, kv=kv, dim=dim, scale=scale, position=position[0] if position else None,
                           turn=turn[0][1] if turn else None, body=turn[0][2] if turn else None, sdpa=sdpa))
    need(layers, "no attention operator in decode")
    return layers


def body_chain(model, name, width, heads, kv, dim, scale, turn, rope_body):
    """x [1, 1, width], position, q weight, k weight (both not read) -> q, k, v, each [1, heads, 1, dim]: the operators that the composite replaces."""
    b = D.Body(model, name, [(TT.FLOAT32, [1, 1, width]), (TT.INT32, [1, 1]), (TT.FLOAT32, [dim]), (TT.FLOAT32, [dim])])
    x, position, _, _ = b.sg.inputs
    half = dim // 2
    if turn:
        old = Graph(model, rope_body)
        freq = [old.const(t) for t in range(len(old.sg.tensors)) if old.shape(t)[-1:] == [half] and old.sg.tensors[t].buffer and old.sg.tensors[t].type == TT.FLOAT32]
        want = (turn["max_timescale"] / turn["min_timescale"]) ** (-np.arange(half) * 2 / dim) / turn["min_timescale"]
        assert len(freq) == 1 and np.allclose(freq[0], want, rtol=1e-6, atol=0)
        o = S.CastOptionsT()
        o.inDataType, o.outDataType = TT.INT32, TT.FLOAT32
        at = b.put(OP.CAST, [b.reshape(position, 1, 1, 1, 1)], [1, 1, 1, 1], BO.CastOptions, o)
        angle = b.mul(at, b.tensor("frequencies", TT.FLOAT32, [1, 1, 1, half], freq[0]), [1, 1, 1, half])
        cos, sin = b.put(OP.COS, [angle], [1, 1, 1, half]), b.put(OP.SIN, [angle], [1, 1, 1, half])
    outs = []
    for part, (first, count) in enumerate(((0, heads), (heads, kv), (heads + kv, kv))):
        y = b.reshape(b.slice(x, (0, 0, first * dim), (1, 1, count * dim)), 1, count, 1, dim)
        if turn and part < 2:
            shape = [1, count, 1, half]
            left, right = b.slice(y, (0, 0, 0, 0), shape), b.slice(y, (0, 0, 0, half), shape)
            new_left = b.put(OP.SUB, [b.mul(left, cos, shape), b.mul(right, sin, shape)], shape, BO.SubOptions, D.plain(S.SubOptionsT()))
            new_right = b.add(b.mul(right, cos, shape), b.mul(left, sin, shape), shape)
            o = S.ConcatenationOptionsT()
            o.axis = 3
            y = b.put(OP.CONCATENATION, [new_left, new_right], [1, count, 1, dim], BO.ConcatenationOptions, o)
        if part == 0:
            y = b.mul(y, b.scalar(scale), [1, count, 1, dim])
        outs.append(y)
    b.sg.outputs = outs
    return b.index


def step_qkv(g, log):
    model, sg = g.model, g.sg
    layers = attention_rows(g)
    position = next((x["position"] for x in layers if x["position"] is not None), None)
    need(position is not None and g.shape(position) == [1, 1] and sg.tensors[position].type == TT.INT32, "no token position of shape [1, 1]")
    need(all(x["position"] in (None, position) for x in layers), "layers with different positions")
    turned = [x["turn"] for x in layers if x["turn"]]
    scale, dim = layers[0]["scale"], layers[0]["dim"]
    need(all((x["scale"], x["dim"]) == (scale, dim) for x in layers) and all(t == turned[0] for t in turned), "the layers differ")
    k_weight, q_weight = D.gain(scale)
    eps = k_weight * k_weight
    qw = g.tensor("decode_qkv_q_weight", TT.FLOAT32, [dim], np.full(dim, q_weight, "<f4"))
    kw = g.tensor("decode_qkv_k_weight", TT.FLOAT32, [dim], np.full(dim, k_weight, "<f4"))
    put = {id(x["fc"]): x for x in layers}
    drop = {id(op) for x in layers for op in x["drop"]}
    ops = []
    for op in sg.operators:
        if id(op) in drop:
            continue
        ops.append(op)
        x = put.get(id(op))
        if x is None:
            continue
        outs = list(x["outs"])
        if not x["own_v"]:
            outs[2] = g.tensor(f"decode_qkv_not_read_{len(log['bodies'])}", TT.FLOAT32, [1, x["kv"], 1, dim])
        t = x["turn"] or turned[0]
        attrs = dict(num_heads=x["heads"], num_kv_heads=x["kv"], head_dim=dim, min_timescale=t["min_timescale"], max_timescale=t["max_timescale"],
                     proportion=1.0 if x["turn"] else 0.0, epsilon=eps, has_v_norm=False)
        body = body_chain(model, f"odml.qkv_norm_rope.impl_{len(log['bodies'])}", g.shape(x["row"])[-1], x["heads"], x["kv"], dim, scale, x["turn"], x["body"])
        log["bodies"].append(body)
        ops.append(composite(g, "odml.qkv_norm_rope", attrs, [x["row"], position, qw, kw], outs, body))
    # the matrix has to stand before every reader of the operator's outputs; it does, the chain stood behind it
    sg.operators = ops
    g.refresh()
    log["minus"] += len(drop) - len(layers)
    log["qkv"] = dict(layers=len(layers), turned=len(turned), values_from_experts=sum(not x["own_v"] for x in layers), heads=layers[0]["heads"],
                      key_heads=layers[0]["kv"], head_dim=dim, scale_of_q=scale, q_weight=q_weight, k_weight=k_weight)


# ------------------------------------------------------------------------------------------------------- step order
LIGHT = {"RESHAPE", "SLICE", "ADD", "SUB", "MUL", "DIV", "ABS", "RELU", "EXP", "LOG", "LOGISTIC", "TANH", "CAST"}


def step_order(g, log):
    """For a sum or product of two whole rows, one of them straight from a slow operator: what the other one needs moves in front of that operator."""
    sg, moved, done = g.sg, 0, collections.Counter()
    slow = {"CUSTOM", "odml.sdpa_transposed", "FULLY_CONNECTED"}
    for op in list(sg.operators):
        if g.kind(op) not in ("ADD", "MUL") or len(op.inputs) != 2 or any(is_const(g, t) for t in op.inputs):
            continue
        if not all(g.shape(t) == g.shape(op.outputs[0]) for t in op.inputs):
            continue
        at = {id(o): i for i, o in enumerate(sg.operators)}
        sides = []
        for t in op.inputs:
            if t not in g.made:
                break
            o = sg.operators[g.made[t]]
            alone = len(g.readers[t]) == 1
            if g.kind(o) == "RESHAPE" and alone and o.inputs[0] in g.made:
                o, alone = sg.operators[g.made[o.inputs[0]]], len(g.readers[o.inputs[0]]) == 1
            sides.append((o, alone and g.kind(o) in slow))
        if len(sides) != 2 or sides[0][1] == sides[1][1]:
            continue
        side = 0 if sides[0][1] else 1
        head, other = sides[side][0], op.inputs[1 - side]
        # everything the other side needs that stands behind the slow operator
        todo, chain = [other], []
        while todo:
            t = todo.pop()
            o = sg.operators[g.made[t]] if t in g.made else None
            if o is not None and at[id(o)] > at[id(head)] and all(o is not c for c in chain):
                chain.append(o)
                todo += [x for x in o.inputs if x >= 0]
        if not chain or any(g.kind(o) not in LIGHT for o in chain):
            continue
        assert head not in chain
        chain.sort(key=lambda o: at[id(o)])
        ids = {id(o) for o in chain}
        rest = [o for o in sg.operators if id(o) not in ids]
        i = next(i for i, o in enumerate(rest) if o is head)
        sg.operators = rest[:i] + chain + rest[i:]
        g.refresh()
        moved += len(chain)
        done[f"{g.kind(op)} behind {g.kind(head).replace('CUSTOM', 'moe')}"] += 1
    need(moved, "nothing to move")
    log["order"] = dict(done, moved=moved)


# ------------------------------------------------------------------------------------------------------- step pick
def step_pick(g, log):
    """scores [1, 1, 1, E], ids [1, K]: RESHAPE CAST SUB ABS SUB RELU MUL SUM -> RESHAPE GATHER. The best values, which nobody reads, come in times 0."""
    model, sg, count = g.model, g.sg, 0
    routers = [op for op in moe_ops(g) if g.kind(sg.operators[g.made[sg.operators[g.made[op.inputs[1]]].inputs[0]]]) == "DIV"]
    need(routers, "no experts whose weights are normalized over the chosen")
    code = add_code(model, OP.GATHER, 1)
    for op in routers:
        back = sg.operators[g.made[op.inputs[1]]]
        div = sg.operators[g.made[back.inputs[0]]]
        need(g.kind(back) == "RESHAPE" and len(g.readers[back.outputs[0]]) == 1 and len(g.readers[div.outputs[0]]) == 1, "the weights are read elsewhere")
        picked, total = div.inputs
        total = sg.operators[g.made[total]]
        need(g.kind(total) == "SUM" and total.inputs[0] == picked and g.const(total.inputs[1]).tolist() == [2] and total.builtinOptions.keepDims, "not a sum over the chosen")
        chain, o = [], sg.operators[g.made[picked]]
        for kind in ("SUM", "MUL", "RELU", "SUB", "ABS", "SUB", "CAST", "RESHAPE"):
            need(g.kind(o) == kind, f"{g.kind(o)} where a {kind} picks the scores")
            chain.append(o)
            if kind == "SUM":
                need(g.const(o.inputs[1]).tolist() == [3] and o.builtinOptions.keepDims, "not a sum over the experts")
            if kind == "MUL":
                scores = o.inputs[1]
            if kind == "SUB" and len(chain) == 4:
                need(is_const(g, o.inputs[0]) and g.const(o.inputs[0]).tolist() == [1.0], "not 1 - |id - e|")
                o = sg.operators[g.made[o.inputs[1]]]
                continue
            if kind == "SUB":
                e = g.const(o.inputs[1])
                need(np.array_equal(e, np.arange(e.size, dtype=np.float32)), "not id - e")
            t = o.inputs[0]
            if kind != "RESHAPE":
                o = sg.operators[g.made[t]]
        ids = chain[-1].inputs[0]
        for x in chain[1:]:
            need(len(g.readers[x.outputs[0]]) == 1, "a part of the chain is read elsewhere")
        E, K = e.size, g.shape(ids)[-1]
        need(g.shape(ids) == [1, K] and g.shape(picked) == [1, 1, K, 1] and g.shape(scores) == [1, 1, 1, E] and len(g.readers[picked]) == 2, "scores or ids of an unexpected shape")
        top = sg.operators[g.made[ids]]
        need(g.kind(top) == "TOPK_V2" and top.outputs[1] == ids, "the ids are not those of a top-k")
        best = top.outputs[0]
        need(not g.readers[best] and best not in sg.outputs and g.shape(best) == [1, K], "the best values of the top-k are read")
        n = count
        flat = g.tensor(f"decode_ids_{n}", TT.INT32, [K])
        pick = g.tensor(f"decode_picked_{n}", TT.FLOAT32, [1, 1, 1, K])
        s1 = g.tensor(f"decode_picked_sum_{n}", TT.FLOAT32, [1, 1, 1, 1])
        d = g.tensor(f"decode_divided_{n}", TT.FLOAT32, [1, 1, 1, K])
        z = g.tensor(f"decode_nothing_{n}", TT.FLOAT32, [1, K])
        w = g.tensor(f"decode_weights_{n}", TT.FLOAT32, [1, 1, 1, K])
        zero = g.tensor(f"decode_zero_{n}", TT.FLOAT32, [1], [0.0])
        a = S.OperatorT()
        a.opcodeIndex, a.inputs, a.outputs = code, [scores, flat], [pick]
        a.builtinOptionsType, a.builtinOptions = BO.GatherOptions, S.GatherOptionsT()
        a.builtinOptions.axis, a.builtinOptions.batchDims = 3, 0
        new = [g.op(OP.RESHAPE, [ids, g.tensor(f"decode_ids_shape_{n}", TT.INT32, [1], [K])], [flat]), a,
               g.op(OP.SUM, [pick, g.tensor(f"decode_sum_axis_{n}", TT.INT32, [1], [3])], [s1], BO.ReducerOptions, copy.deepcopy(total.builtinOptions)),
               g.op(OP.MUL, [best, zero], [z], BO.MulOptions, S.MulOptionsT()),
               g.op(OP.DIV, [pick, s1], [d], BO.DivOptions, copy.deepcopy(div.builtinOptions)),
               g.op(OP.ADD, [d, z], [w], BO.AddOptions, D.plain(S.AddOptionsT()))]
        gone = {id(x) for x in chain + [total, div]}
        i = next(i for i, x in enumerate(sg.operators) if x is div)
        back.inputs[0] = w
        ops = []
        for j, x in enumerate(sg.operators):
            if j == i:
                ops += new
            if id(x) not in gone:
                ops.append(x)
        sg.operators = ops
        g.refresh()
        log["minus"] += len(gone) - len(new)
        count += 1
    log["pick"] = dict(routers=count)


# ------------------------------------------------------------------------------------------------------- step dummies
def step_dummies(g, log):
    """Weights of `moe` whose scales are all 1: one scale a row."""
    model, sg = g.model, g.sg

    def ones(t, size):
        b = model.buffers[t.buffer]
        raw = model.far(b.offset, min(size, b.size)) if b.data is None else np.asarray(b.data, np.uint8).tobytes()[:size]
        return set(np.frombuffer(raw, "<f2").tolist()) == {1.0}

    done, already, before, after = {}, 0, 0, 0
    for op in moe_ops(g):
        for i in (3, 5, 7):
            w, s = op.inputs[i], op.inputs[i + 1]
            if w not in done:
                O, E, one, blocks = g.shape(s)
                size = O * E * blocks * 2
                t = sg.tensors[s]
                if t.type != TT.FLOAT16 or not ones(t, 4096) or not ones(t, size):
                    continue
                if blocks == 1:
                    already += 1
                    continue
                new = g.tensor(f"decode_one_scale_a_row_{len(done)}", TT.FLOAT32, [O, E, 1, 1])
                x = sg.tensors[new]
                data = S.BufferT()
                data.data = np.frombuffer(np.ones(O * E, "<f2").tobytes(), np.uint8).copy()
                model.buffers.append(data)
                x.type, x.buffer = TT.FLOAT16, len(model.buffers) - 1
                q = sg.tensors[w].quantization.details
                width = g.shape(w)[3]
                need(q.blockSize * blocks == width and [int(v) for v in q.blockShape] == [1, 1, 1, q.blockSize], "blocks of an unexpected shape")
                q.scales, q.blockSize, q.blockShape = new, width, np.array([1, 1, 1, width], np.int32)
                done[w] = new
                before, after = before + size, after + O * E * 2
            op.inputs[i + 1] = done[w]
    need(done, "one scale a row already" if already else "no matrices whose scales are all 1")
    g.refresh()
    log["dummies"] = dict(matrices=len(done), scale_bytes=[before, after])


# ------------------------------------------------------------------------------------------------------- the edit
def inputs_from_file(model, index):
    """What the matrices of a subgraph read from the file: [(kind, buffers of the weights, their type and shape)], without the scales of shared dummies."""
    g, out = Graph(model, index), []
    for op in g.sg.operators:
        if g.kind(op) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP", "CUSTOM"):
            for i, t in enumerate(op.inputs):
                x = g.sg.tensors[t] if t >= 0 else None
                if x is not None and x.buffer and not (g.kind(op) == "CUSTOM" and i in (6, 8)):
                    b, q = model.buffers[x.buffer], x.quantization
                    out.append((g.kind(op), i, x.buffer if b.data is None else np.asarray(b.data, np.uint8).tobytes(), x.type, tuple(g.shape(t)),
                                None if q is None or q.scale is None else np.asarray(q.scale).tobytes()))
    return sorted(out, key=str)


def rebuild(raw, steps, far):
    """The new graph and what was done. raw = the graph's bytes, far(offset, size) = data behind the graph in its section."""
    bad = D.unknown_fields(raw)
    assert not bad, f"the graph has fields that this ai-edge-litert does not know: {bad}"
    old, model = D.parse(raw), D.parse(raw)
    model.reserved, model.far = {x.buffer for x in model.metadata or []}, far
    index = next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey == b"decode")
    g = Graph(model, index)
    kinds = collections.Counter(g.kind(op) for op in g.sg.operators)
    need(kinds["CUSTOM"] and len(moe_ops(g)) == kinds["CUSTOM"], "no moe operators in decode")
    need(not (kinds["odml.qkv_norm_rope"] and "qkv" in steps), "decode has odml.qkv_norm_rope already")
    bodies = [[op.builtinOptions2.decompositionSubgraphIndex for op in sg.operators if op.builtinOptions2 is not None] for sg in model.subgraphs]
    first_body = min(bodies[index])
    need(sorted(bodies[index]) == list(range(first_body, len(model.subgraphs))) and not any(bodies[len(model.signatureDefs):]), "the bodies of decode are not the last subgraphs")
    need(all(max(b) < first_body for i, b in enumerate(bodies) if b and i != index), "a prompt graph uses a body of decode")
    log = dict(bodies=[], minus=0)
    order = {t: i for i, t in enumerate(g.sg.inputs + g.sg.outputs)}
    for name in STEPS:
        if name in steps:
            {"qkv": lambda: step_qkv(g, log), "order": lambda: step_order(g, log), "pick": lambda: step_pick(g, log), "dummies": lambda: step_dummies(g, log)}[name]()
    assert order == {t: i for i, t in enumerate(g.sg.inputs + g.sg.outputs)}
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
    assert inputs_from_file(old, index) == inputs_from_file(model, index), "a matrix of decode reads other weights"
    for i in [index] + list(range(first_body, len(model.subgraphs))):
        D.ordered(model, i)
    del model.reserved, model.far
    new = D.pack(model)
    assert not differ(model, D.parse(new)), "the written graph reads back differently"
    row = dict(steps=[s for s in STEPS if s in steps], operators=[sum(kinds.values()), sum(after.values())], **{k: v for k, v in log.items() if k not in ("bodies", "minus")},
               kinds=dict(after.most_common()), subgraphs=[len(old.subgraphs), len(model.subgraphs)], dead_tensors=dead, dead_bodies=gone, buffers=[len(old.buffers), len(model.buffers)])
    return new, row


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
    ap.add_argument("--steps", default="qkv,order", help="comma list of " + ", ".join(STEPS) + " (default: qkv,order)")
    ap.add_argument("--check", action="store_true", help="do everything but write")
    ap.add_argument("--keep", metavar="OLD", help="keep the old graph in this file")
    ap.add_argument("--back", metavar="OLD", help="put a kept graph back, nothing else")
    a = ap.parse_args()
    steps = a.steps.split(",")
    if not set(steps) <= set(STEPS):
        ap.error(f"unknown step in {a.steps!r}; there are {', '.join(STEPS)}")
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
        new, row = rebuild(raw, steps, lambda at, n: D.read(a.file, place["begin"] + at, n))
        if len(new) > len(raw):
            raise DoesNotFit(f"the new graph takes {len(new)} bytes, its place in the file has {len(raw)}")
    except DoesNotFit as e:
        print(f"DOES NOT FIT {a.file}: {e}. Nothing written.")
        sys.exit(3)
    padded = new + b"\0" * (len(raw) - len(new))
    sha = D.digest(a.file, place, padded)
    row.update(graph_bytes=[len(raw), len(new)], tables_behind_it=place["length"] - len(raw), section_bytes=place["length"], old_sha256=was, sha256=sha)
    print(json.dumps(row, indent=1))
    if a.check:
        print(f"CHECK OK {a.file}: nothing written")
        return
    D.replace(a.file, place, raw, padded, sha, a.keep)
    print(f"STEPS {','.join(row['steps'])} WRITTEN {a.file}")


if __name__ == "__main__":
    main()
