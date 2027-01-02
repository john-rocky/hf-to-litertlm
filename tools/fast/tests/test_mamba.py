"""Small Mamba files with plain operators or composite updates."""
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_file
from tiny_file import OP, TYPE

from fast import decoder, mamba, mamba_lengths, mamba_step, pass_graph, precision
from fast.check_file import File
from fast.check_kernels import compare_kernels
from fast.check_logits import Comparison
from fast.check_run import sum_product
from fast.check_short import low_scores
from fast.check_weights import compare_weights
from fast.errors import Refused
from fast.lengths import Unsure, short_cache
from fast.plans import plan_for
from fast.record import Config
from fast.read_lm import read
from fast.rewrite import Rewrite

H, P, S, N = 2, 16, 32, 64
W, C = H * P, H * P + 2 * S


class Mamba(tiny_file._Decoder):
    def build(self, signature):
        self.fault = self.s["fault"] if signature == self.s["damage"] else ""
        self.parallel = self.s["parallel"]
        rng = np.random.default_rng(125)
        weights = self.model.weights
        for i in range(2):
            for key, rows, cols in (("joined", W+C+H, N), ("mo" if self.parallel else "o", N, W)):
                weights[f"{i}.{key}"] = (rng.integers(-80, 80, (rows, cols), dtype="i1"), rng.uniform(.001, .003, (rows, 1)).astype("f4"))
            for key, n in (("taps", 4*C), ("bias", C), ("time", H), ("skip", H), ("gain", W), ("rate", H)):
                weights[f"{i}.{key}"] = rng.uniform(.1, 1, n).astype("f4") * (-1 if key in ("time", "rate") else 1)
        t = self.t
        g = self.g = tiny_file._Graph(self.model, signature)
        self.inputs, self.outputs = {}, {}
        outside = self.s["vectors"]  # the table of the tokens stands in a section of its own
        x = self.port("embeddings", [1, t, N]) if outside else self.port("tokens", [1, t], TYPE.INT32)
        self.positions = self.port("input_pos", [t], TYPE.INT32)
        self.mask = self.port("mask", [1, 1, t, self.s["cache"]])
        if self.parallel:
            self.angles()
        if t > 1:
            if outside:  # a place holds a token if its position lies behind the one before
                row = g.reshape(self.positions, 1, t)
                size = [1, t-1]
                real = g.add(OP.GREATER, [g.slice(row, [0, 1], [1, t-1]), g.slice(row, [0, 0], [1, t-1])], [1, t-1], TYPE.BOOL)
            else:
                size = [1, t]
                real = g.add(OP.NOT_EQUAL, [x, g.ints(self.s.get("pad", 0))], size, TYPE.BOOL)
            real = g.add(OP.CAST, [real], size, options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32)
            real = g.concat([g.floats(1, [1, 1]), real], 1) if outside else real
            total = g.add(OP.SUM, [real, g.ints(1)], [1], options="ReducerOptions")
            self.count = g.add(OP.CAST, [total], [1], TYPE.INT32, "CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32)
            self.real = g.reshape(real, 1, t, 1)
        x = x if outside else g.look_up(x, t, N)
        for i in range(self.s["layers"]):
            p = f"{i}."
            y = self.norm(x, p+"in_norm")
            if i < 2:
                change = g.product(self.mixed(y, i), p+("mo" if self.parallel else "o"))
            if self.parallel or i >= 2:
                a = g.product(self.attention(y, i), p+"o")
                change = g.plus(change, a) if self.parallel else a
            x = g.plus(x, change)
            y = self.norm(x, p+"post_norm")
            gate = g.product(y, p+"gate")
            if self.s.get("scaled"):
                gate = g.mul(gate, g.floats(.375, []))
            y = g.product(g.mul(self.silu(gate), g.product(y, p+"up")), p+"down")
            if signature == "decode" and self.s.get("extra_flag") and not i:
                flag = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.ints(65)], [1, 1], TYPE.BOOL)
                y = g.mul(y, g.reshape(g.add(OP.CAST, [flag], [1, 1]), 1, 1, 1))
            if self.s.get("scaled"):
                y = g.mul(y, g.floats(.25, []))
            x = g.plus(x, y)
        if self.tokens is None:
            self.outputs["logits"] = g.product(self.norm(x, "norm"), "head")
        g.sign(signature, self.inputs, self.outputs)

    def turned(self, x):
        return super().turned(x) if self.parallel else x

    def silu(self, x):
        return self.g.mul(x, self.g.add(OP.LOGISTIC, [x], self.g.shapes[x]))

    def mixed(self, x, i):
        g, t, p = self.g, self.t, f"{i}."
        w = lambda name: self.model.weights[p+name]
        joined = g.product(x, p+"joined")
        part = lambda a, n: g.slice(joined, [0, 0, a], [1, t, n])
        z, rows, time = part(0, W), part(W, C), part(W+C, H)
        conv, matrix = (f"kv_cache_m{k}_{i}" for k in "cr")
        history = self.port(conv, [1, C, 4])
        all_rows = g.concat([history, g.transpose(rows, 0, 2, 1)], 2)
        taps = w("taps").reshape(4, C)
        if self.fault == "reverse":
            taps = taps[::-1]
        if t == 1:
            current = g.slice(all_rows, [0, 0, 1], [1, C, 4])
            self.outputs[conv] = current
            y = g.mul(current, g.floats(taps.T, [1, C, 4]))
            y = g.add(OP.SUM, [y, g.ints(2)], [1, C], options="ReducerOptions")
            y = g.reshape(y, 1, 1, C)
        else:
            start = -1 if self.fault == "shift" else 0
            at = g.add(OP.ADD, [self.count, g.ints(*range(start, start+4))], [4], TYPE.INT32, "AddOptions")
            self.outputs[conv] = g.add(OP.GATHER, [all_rows, at], [1, C, 4], options="GatherOptions", axis=2)
            values = g.reshape(g.transpose(all_rows, 0, 2, 1), 1, t+4, 1, C)
            args = [values, g.floats(taps, [1, 4, 1, C]), g.floats(np.zeros(C), [C])]
            y = g.add(OP.DEPTHWISE_CONV_2D, args, [1, t+1, 1, C], options="DepthwiseConv2DOptions",
                      padding=1, strideW=1, strideH=1, depthMultiplier=1)
            y = g.reshape(g.slice(y, [0, 1, 0, 0], [1, t, 1, C]), 1, t, C)
        mixed = self.silu(g.plus(y, g.floats(w("bias"), [C])))
        if self.fault != "missing bias" or i:
            time = g.plus(time, g.floats(w("time"), [H]))
        dt = g.add(OP.LOG, [g.plus(g.add(OP.EXP, [time], [1, t, H]), g.floats(1, []))], [1, t, H])
        if t > 1 and self.fault != "padding":
            dt = g.mul(dt, self.real)
        rate = w("rate")
        decay = g.mul(dt, g.floats(rate[::-1] if self.fault == "rate" else rate, [H]))
        keep = g.add(OP.EXP, [decay], [1, t, H])
        state = self.port(matrix, [1, H, P, S])
        skip = g.floats(w("skip"), [1, H, 1])
        if t > 1 and self.s.get("chunks"):
            y, self.outputs[matrix] = self.chunk(mixed, dt, decay, state, skip)
            return self.norm(g.mul(y, self.silu(z)), p+"gain")
        answers, gates = [], []
        for j in range(t):
            one = lambda a, start, n: g.slice(a, [0, j, start], [1, 1, n])
            u, gate = one(mixed, 0, W), one(z, 0, W)
            if self.fault == "u z":
                u, gate = gate, u
            gates.append(gate)
            b, q = (g.reshape(one(mixed, at, S), 1, 1, 1, S) for at in (W, W+S))
            if self.fault == "B C":
                b, q = q, b
            value = g.reshape(u, 1, H, P, 1)
            delta = g.mul(g.reshape(one(dt, 0, H), 1, H, 1, 1), g.mul(b, value))
            state = g.plus(g.mul(state, g.reshape(one(keep, 0, H), 1, H, 1, 1)), delta)
            y = g.add(OP.SUM, [g.mul(q, state), g.ints(3)], [1, H, P], options="ReducerOptions")
            if self.fault != "missing D":
                y = g.plus(y, g.mul(g.reshape(u, 1, H, P), skip))
            answers.append(g.reshape(y, 1, 1, W))
        self.outputs[f"kv_cache_mr_{1-i}" if self.fault == "states" else matrix] = state
        join = lambda seq: g.concat(seq, 1) if t > 1 else seq[0]
        y = g.mul(join(answers), self.silu(join(gates)))
        if self.fault == "groups":
            grouped = g.reshape(y, 1, t, 2, W//2)
            mean = g.add(OP.MEAN, [g.mul(grouped, grouped), g.ints(3)], [1, t, 2, 1], options="ReducerOptions", keepDims=True)
            inv = g.add(OP.RSQRT, [g.plus(mean, g.floats(self.s["eps"], []))], [1, t, 2, 1])
            return g.mul(g.reshape(g.mul(grouped, inv), 1, t, W), g.floats(w("gain"), [W]))
        return self.norm(y, p+"gain") if self.s["gain"] else y

    def chunk(self, mixed, dt, decay, state, skip):
        """A triangular sum in one padded chunk, with and without batch products."""
        g, t, length = self.g, self.t, 32
        products = self.s["chunks"] == "products"

        def extend(a):
            shape = g.shapes[a]
            pads = [[0, 0], [0, length-t]] + [[0, 0]] * (len(shape)-2)
            if products:
                extra = np.zeros([1, length-t, *shape[2:]])
                if self.fault == "extension":
                    extra[0, -1] = 1
                return g.concat([a, g.floats(extra, extra.shape)], 1)
            pad = g.tensor([len(shape), 2], TYPE.INT32, data=np.array(pads, "i4").tobytes())
            return g.add(OP.PAD, [a, pad], [1, length, *shape[2:]])

        def times(a, b):
            m, n = g.shapes[a][1:3]
            r = g.shapes[b][2]
            if products:
                return g.add(OP.BATCH_MATMUL, [a, b], [H, m, r], options="BatchMatMulOptions")
            values = g.mul(g.reshape(a, H, m, n, 1), g.reshape(b, H, 1, n, r))
            return g.add(OP.SUM, [values, g.ints(2)], [H, m, r], options="ReducerOptions")

        u = g.reshape(g.slice(mixed, [0, 0, 0], [1, t, W]), 1, t, H, P)
        values = extend(g.mul(u, g.reshape(dt, 1, t, H, 1)))
        values = g.reshape(g.transpose(values, 0, 2, 1, 3), H, length, P)
        b, q = (extend(g.slice(mixed, [0, 0, i], [1, t, S])) for i in (W, W+S))
        fade = g.reshape(g.transpose(extend(decay), 0, 2, 1), H, length)
        total = g.add(OP.CUMSUM, [fade, g.ints(1)], [H, length], options="CumsumOptions")
        last = g.slice(total, [0, length-1], [H, 1])
        exp = lambda x: g.add(OP.EXP, [x], g.shapes[x])
        diff = g.add(OP.SUB, [g.reshape(total, H, length, 1), g.reshape(total, H, 1, length)], [H, length, length], options="SubOptions")
        lower = np.tri(length, dtype=bool)
        if self.fault == "triangle":
            lower[-1, -1] = False
        triangle = g.tensor([length, length], TYPE.BOOL, data=lower.tobytes())
        mask = g.add(OP.SELECT_V2, [triangle, g.floats(1, []), g.floats(0, [])], [length, length])
        q, b = (g.concat([v] * H, 0) for v in (q, b))
        attention = g.mul(g.mul(exp(diff), mask), times(q, g.transpose(b, 0, 2, 1)))
        initial = g.transpose(g.reshape(state, H, P, S), 0, 2, 1)
        past = g.mul(times(q, initial), g.reshape(exp(total), H, length, 1))
        y = g.plus(past, times(attention, values))
        y = g.slice(g.transpose(y, 1, 0, 2), [0, 0, 0], [t, H, P])
        direct = g.mul(g.reshape(u, t, H, P), skip)
        rest = g.add(OP.SUB, [last, total], [H, length], options="SubOptions")
        incoming = times(g.transpose(values, 0, 2, 1), g.mul(b, g.reshape(exp(rest), H, length, 1)))
        out = g.plus(g.reshape(incoming, 1, H, P, S), g.mul(state, g.reshape(exp(last), 1, H, 1, 1)))
        return g.reshape(g.plus(y, direct), 1, t, W), out


sdpa = decoder.sdpa


def prefix(g, q, k, v, mask, live, causal, field=2):
    shape = g.shapes[q]
    if shape[2] != 1:
        return sdpa(g, q, k, v, mask, live, causal)
    h, j, slots = shape[1], *g.shapes[k][1:3]

    def body(b, query, keys, values, params):
        last = b.slice(params, [0, 0, 0, field], [1] * 4)
        size = [1, 1, 1, slots]
        allowed = b.op(OP.LESS, [b.constant(np.arange(slots), size, TYPE.INT32), last], size, TYPE.BOOL)
        scores = b.product(b.reshape(query, [1, j, h // j, shape[-1]]), keys)
        prob = b.softmax(b.select(allowed, b.reshape(scores, [1, h, 1, slots]), b.number(-1e30)))
        return [b.reshape(b.product(b.reshape(prob, [1, j, h // j, slots]), values), shape)]

    attrs = dict(from_cache_update=True, is_causal=False, k_ts_idx=2, v_ts_idx=3)
    return g.composite("odml.sdpa_transposed", [q, k, v, live], [shape], attrs, body)[0]


def delta_body(g, name, inputs, shapes, attributes, body, shared=pass_graph.shared):
    def separate_state(b, *args):
        y, state = body(b, *args)
        # As in delta_block.update, LiteRT needs a final write after the last read.
        return y, b.add(state, b.number(0))

    return shared(g, name, inputs, shapes, attributes, separate_state)


def falcon_layer(call, index, x, last, decode_pad=None, prompt_pad=0):
    """The old graph counts token flags and transposes dt before making both gates."""
    from fast.graph import tfl

    g, t, name = call.g, call.t, f"{index}."
    if index == 0:
        g.model.bodies = getattr(g.model, "bodies", {})
        call.real = (None, None)
        if t > 1 or call.decode and decode_pad is not None:
            pad = decode_pad if call.decode else prompt_pad
            flag = g.op(OP.NOT_EQUAL, [call.inputs["tokens"], g.constant(pad, np.shape(pad), TYPE.INT32)], [1, t], TYPE.BOOL)
            real = g.cast(flag)
            call.real = g.reshape(real, [1, t, 1]), None
        if t > 1:
            keep = tfl.ReducerOptionsT()
            keep.keepDims = True
            total = g.op(OP.SUM, [real, g.integers([1])], [1, 1], options=keep)
            call.real = call.real[0], g.cast(g.reshape(total, [1]), TYPE.INT32)
    mask, count = call.real
    row = call.linear(x, name + "shared", W + C + H + call.c.joined)
    z, channels, time, call.qkv = mamba_step.split(g, row, [W, C, H, call.c.joined])
    conv, state = call.c.states(index)
    mixed, new = mamba_step.convolve(g, channels, call.port(conv, [1, 3, C]), name, count)
    call.result(conv, new)
    u, k, q = mamba_step.split(g, mixed, [W, S, S])
    time = g.add(time, g.weight(name + "dt_bias", [H]))
    dt = g.each(OP.LOG, g.add(g.each(OP.EXP, time), g.number(1)))
    step = g.transpose(g.multiply(dt, mask) if mask is not None else dt, [0, 2, 1])
    up, down = mamba_step.scales(g)
    fade = g.multiply(step, g.weight(name + "rate", [1, H, 1]))
    take = g.multiply(step, down)
    q, k = (g.reshape(a, [1, 1, t, S]) for a in (q, k))
    values = g.transpose(g.reshape(u, [1, t, H, P]), [0, 2, 1, 3])
    previous = call.port(state, [1, H, S, P])
    with mock.patch.object(pass_graph, "shared", delta_body):
        y, new = pass_graph.delta(g, [q, k, g.multiply(values, up), take, fade, previous])
    call.result(state, new)
    if not last:
        y = g.add(y, g.multiply(values, g.weight(name + "skip", [1, H, 1, 1])))
        y = g.reshape(g.transpose(y, [0, 2, 1, 3]), [1, t, W])
        y = g.multiply(y, mamba_step.activated(g, z, "silu"))
        return mamba_step.rms_norm(g, y, g.weight(name + "out_norm", [W]), call.c)


class TestMamba(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / f"{n}.litertlm" for n in ("old", "new"))

    def write(self, fault="", parallel=False, gain=True, cache=64, **more):
        with mock.patch.object(tiny_file, "_Decoder", Mamba):
            t = 19 if more.get("chunks") else 5
            tiny_file.write_tiny_file(self.old, layers=2 if parallel else 3, hidden=N, cache=cache, prompts=(t, 2, 1),
                                      damage=f"prefill_{t}", fault=fault, parallel=parallel, gain=gain, **more)

    def shared(self, overlap=0, clamp=False, rest=False):
        product = tiny_file._Graph.product
        start = W + C + H

        def together(g, x, name):
            if name.endswith(".joined"):
                p = name.split(".")[0] + "."
                weights = g.model.weights
                parts = [weights[p + key] for key in ("joined", "q", "k", "v")]
                weights[name] = tuple(np.concatenate(a) for a in zip(*parts))
                row = product(g, x, name)
                shape = g.shapes[row]
                tail = g.slice(row, [0, 0, start - overlap], [*shape[:2], shape[2] - start])
                if rest:
                    g.sub.operators[-1].inputs[2] = g.ints(*shape[:2], -1)
                g.pieces = {}
                at = 0
                for key, (codes, _) in zip("qkv", parts[1:]):
                    g.pieces[p + key] = g.slice(tail, [0, 0, at], [*shape[:2], len(codes)])
                    at += len(codes)
                return row
            if name in getattr(g, "pieces", {}):
                y = g.pieces[name]
                if clamp and name.endswith(".q"):
                    shape = g.shapes[y]
                    y = g.add(OP.MINIMUM, [y, g.floats(80, [])], shape)
                    y = g.add(OP.LOG, [g.add(OP.EXP, [y], shape)], shape)
                return y
            return product(g, x, name)

        with mock.patch.object(tiny_file._Graph, "product", together):
            self.write(parallel=True, bits=8)

    def test_shared_projection(self):
        self.shared()
        start = W + C + H
        plan = Rewrite(self.old, [mamba.FORM])
        self.assertEqual(plan.old.matrices["0.mamba"].shape, (start, N))
        self.assertEqual(plan.old.matrices["0.q"].runs[0][0], start)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        self.assertLess(read(self.new).prove(), 1e-11)
        self.shared(overlap=1)
        with self.assertRaises(Refused):
            read(self.old)

    def test_state_buffers(self):
        from fast.check_conditions import compare_conditions
        from fast.metadata import ExecutorMetadata

        self.shared()
        plan = Rewrite(self.old, [mamba.FORM])
        plan.write(self.new)
        file = File(self.new)
        data, = [v for (k, _), v in file.others().items() if k == "ExecutorMetadataProto"]
        buffers = ExecutorMetadata.FromString(data.tobytes()).llm_executor_metadata.state_buffers
        names = {n for n in file.decoder.ports("decode")[0] if n.startswith("kv_cache_")}
        self.assertEqual({b.decode_input_name for b in buffers}, names)
        with mock.patch.object(file, "others", return_value={}):
            self.assertIn("Mamba states", compare_conditions(None, file).sentence)

    def test_shared_clamp(self):
        self.shared(clamp=True)
        with self.assertRaisesRegex(Refused, "operator MINIMUM"):
            read(self.old).prove()

    def test_shared_rest(self):
        self.shared(rest=True)
        self.assertLess(read(self.old).prove(), 1e-11)
        self.shared(rest=True, overlap=1)
        with self.assertRaises(Refused):
            read(self.old)

    def test_token_mask(self):
        from fast.container import Source
        from fast.old_graph import Model

        model = tiny_file._Model({})
        g = tiny_file._Graph(model, "prefill_4")
        tokens = g.input([1, 4], TYPE.INT32)
        zero = g.tensor([], TYPE.INT32, data=bytes(4))
        flags = g.add(OP.NOT_EQUAL, [tokens, zero], [1, 4], TYPE.BOOL)
        real = g.add(OP.CAST, [flags], [1, 4])
        total = g.add(OP.SUM, [real, g.ints(1)], [1, 1])
        count = g.add(OP.CAST, [g.reshape(total, 1)], [1], TYPE.INT32)
        mask = g.reshape(real, 1, 4, 1)
        dt = g.mul(g.input([1, 4, H]), mask)
        gate = g.mul(g.transpose(dt, 0, 2, 1), g.floats(1, []))
        g.sign("prefill_4", {"tokens": tokens}, {"gate": gate, "count": count})
        call = Model(Source(model.serialize())).signature("prefill_4")
        makers = {x: o for o in call.graph.operators for x in o.outputs}
        update = mock.Mock(kind="gated_delta_update", inputs=[None] * 3 + [call.outputs["gate"]] * 2)
        mamba.check_mask(call, makers, call.outputs["count"], update)
        makers[call.graph.tensors[mask]].inputs[0] = call.graph.tensors[flags]
        with self.assertRaisesRegex(Refused, "same token mask"):
            mamba.check_mask(call, makers, call.outputs["count"], update)

    def falcon(self, decode_pad=None, extra=None, prompt_pad=0, cache=64):
        from fast import pack

        linear = decoder.Call.linear

        def product(call, x, name, *args, **kwargs):
            if name.endswith(".qkv"):
                return call.qkv
            y = linear(call, x, name, *args, **kwargs)
            if extra is not None and not call.decode and name == "0.down":
                g = call.g
                flag = g.op(OP.NOT_EQUAL, [call.inputs["tokens"], g.integers([extra])], [1, call.t], TYPE.BOOL)
                return g.multiply(y, g.reshape(g.cast(flag), [1, call.t, 1]))
            return y

        self.write(parallel=True, bits=8, cache=cache)
        plan = Rewrite(self.old, [mamba.FORM, "attention.one_operator"], lengths=(16, 5, 2, 1))
        c = plan.old.config
        with (mock.patch.object(mamba_step, "layer", partial(falcon_layer, decode_pad=decode_pad, prompt_pad=prompt_pad)),
              mock.patch.object(decoder.Call, "linear", product), mock.patch.object(decoder, "sdpa", prefix),
              mock.patch.object(decoder, "live_range", lambda g, live: live)):
            plan.graph = decoder.write_graph(c, plan._graph_form(), plan.lengths)
        with mock.patch.dict(pack.JOINED, shared=("mamba", "q", "k", "v")):
            pack.write_sections(self.new, plan._parts())
        self.new.replace(self.old)

    def test_falcon_file(self):
        from test_command_forms import cli

        self.falcon(cache=256)
        report = self.new.with_suffix(".json")
        text = cli("file", self.old, self.new, "--form", mamba.FORM, "--no-gpu", "--threads", 1, "--json", report)
        self.assertTrue(self.new.is_file(), text)
        checks = {line["name"]: line for line in json.loads(report.read_text())["test"]["checks"]}
        for check in ("weights", "kernels", "logits", "control", "limits", "answers"):
            self.assertTrue(checks[check]["passed"], text)
        answers = checks["answers"]
        self.assertEqual(answers["backend"], "cpu")
        self.assertEqual(answers["left_out"], [])
        self.assertGreaterEqual(answers["asked_new"], 7)
        self.assertIn("live end", text)

    def test_falcon_token_numbers(self):
        for change in (dict(decode_pad=65), dict(extra=65), dict(extra=0)):
            with self.subTest(change=change):
                self.falcon(**change)
                with self.assertRaisesRegex(Refused, "token"):
                    read(self.old).prove()

    def test_padding_vector(self):
        self.falcon(prompt_pad=[0])
        self.assertLess(read(self.old).prove(), 1e-11)

    def test_one_token_gates(self):
        self.falcon(decode_pad=0)
        old = read(self.old)
        old.prove()
        call = old.decode
        update = next(o for o in call.graph.operators if o.kind == "gated_delta_update")
        makers = {t: o for o in call.graph.operators for t in o.outputs}
        update.inputs[4] = makers[update.inputs[4]].inputs[0]
        with self.assertRaisesRegex(Refused, "mask"):
            mamba.ports(call, old.config)

    def test_zero_inside_prompt(self):
        from fast.simulate import random, run

        self.falcon()
        plan = Rewrite(self.old, [mamba.FORM])
        plan.write(self.new)
        new = read(self.new)

        def state(file, middle):
            call = file.model.signature("prefill_5")
            given = {"tokens": [[10, 11, middle, 12, 13]], "input_pos": np.arange(5),
                     "param_tensor": [0, 5, 5, 0, 0, 0, 0], "mask": np.tri(5, 64, dtype=bool)}
            inputs = {p: np.asarray(given[n]).reshape(p.shape) if n in given else random(n, p.shape) for n, p in call.inputs.items()}
            results = run(call.graph, [inputs[p] for p in call.graph.inputs], file.stand_ins()[1])
            return results[call.graph.outputs.index(call.outputs["kv_cache_mr_0"])]

        np.testing.assert_allclose(state(plan.old, 65), state(new, 65), rtol=0, atol=1e-11)
        self.assertGreater(np.abs(state(plan.old, 0) - state(new, 0)).max(), 1e-5)
        facts = " ".join(plan.facts())
        self.assertIn("token 0", facts)
        self.assertIn("inside a prompt", facts)
        self.assertIn("pad_token", facts)

    def test_plain_token_number(self):
        self.write(extra_flag=True)
        with self.assertRaisesRegex(Refused, "token"):
            read(self.old).prove()
        self.write(pad=65)
        plan = Rewrite(self.old, [mamba.FORM])
        self.assertIn("token 65", " ".join(plan.facts()))

    def test_live_end(self):
        from fast.check_limits import attention_mask
        from fast.container import Source
        from fast.old_graph import Model
        from fast.prove_new import prove_model, stand_in_by_name

        self.write(parallel=True)
        plan = Rewrite(self.old, [mamba.FORM, "attention.one_operator"])
        c, weights = plan.old.config, plan.old.stand_ins()[0]
        op = mock.Mock(inputs=[0, 1, 2, 3])
        params = np.array([3, 4, 5, 0, 0, 0, 0], "i4").reshape(1, 1, 1, 7)
        mask = attention_mask(op, {1: np.empty((1, 2, 64, 16)), 3: params})
        np.testing.assert_array_equal(mask, (np.arange(64) < 5).reshape(1, 1, 1, 64))
        for field in (2, 0):
            with mock.patch.object(decoder, "sdpa", partial(prefix, field=field)), mock.patch.object(decoder, "live_range", lambda g, live: live):
                data = Source(decoder.write_graph(c, plan._graph_form(), (4, 1)))
            graph = lambda sizes: Model(data, sizes=sizes)
            self.assertEqual(mamba.prefix_mask(graph({}).signature("decode"), c), field == 2)
            if field == 2:
                self.assertLess(prove_model(graph, c, weights, stand_in_by_name(weights), old=True), 1e-11)
            with self.assertRaises(Refused):
                prove_model(graph, c, weights, stand_in_by_name(weights))

    def test_chunks(self):
        for spelling in ("products", "sums"):
            self.write(chunks=spelling)
            read(self.old).prove()
            self.write("triangle", chunks=spelling)
            with self.assertRaises(Refused):
                read(self.old).prove()
        self.write("extension", chunks="products")
        with self.assertRaises(Refused):
            read(self.old).prove()

    def test_final_decay_before_shortening(self):
        cut = tiny_file._Graph.slice

        def early(g, x, begin, size):
            if g.sub.name == b"prefill_19" and begin == [0, 31]:
                begin = [0, 12]
            return cut(g, x, begin, size)

        with mock.patch.object(tiny_file._Graph, "slice", early):
            self.write(chunks="products")
        with self.assertRaises(Refused):
            read(self.old).prove()

    def test_broadcast_adds_a_head_axis(self):
        concat = tiny_file._Graph.concat

        def broadcast(g, parts, axis):
            if g.sub.name == b"prefill_19" and axis == 0 and parts[0] == parts[1]:
                x = g.reshape(parts[0], 32, S)
                return g.add(OP.BROADCAST_TO, [x, g.ints(H, 32, S)], [H, 32, S])
            return concat(g, parts, axis)

        with mock.patch.object(tiny_file._Graph, "concat", broadcast):
            self.write(chunks="products")
        read(self.old).prove()

    def test_time_beside_an_axis_of_its_length(self):
        """4 chunks of 32 heads are 128 rows, and a chunk has 128 places too."""
        lengths = ((128, 3), (512, 12))
        for shape, full, short, right in (((128, 128), (1, 32, 512), (1, 32, 12), (128, 3)), ((1, 32, 512), (128, 128), (128, 3), (1, 32, 12)),
                                          ((128, 128, 1), (128, 128), (128, 3), (128, 3, 1)),
                                          ((4, 128, 128), (512, 128), (12, 128), (4, 3, 128))):
            self.assertEqual(mamba_lengths.reshaped(shape, full, short, lengths), right)

    def test_cache_as_long_as_a_row_of_all_heads(self):
        """32 heads of 128 numbers are 4,096, and so are the places of many a cache: then only the run of the graph can tell the two apart."""
        self.write()
        c = replace(read(self.old).config, mamba_heads=32, mamba_width=128, state_size=256, cache=4096)
        self.assertIsInstance(short_cache(c, 16)[4096], Unsure)
        self.assertNotIsInstance(short_cache(replace(c, mamba_heads=24), 16)[4096], Unsure)

    def test_table_outside(self):
        self.write(chunks="products", vectors=True)
        plan = Rewrite(self.old, [mamba.FORM])
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        self.assertEqual(plan.old.config.prefill_input, "embeddings")
        self.write("padding", vectors=True)
        with self.assertRaises(Refused):
            read(self.old).prove()

    def test_form_and_dimensions(self):
        self.write()
        with self.assertRaisesRegex(Refused, "mamba.step"):
            Rewrite(self.old)
        plan = plan_for(self.old, preview=True)
        cfg = plan.old.config
        self.assertEqual(Config.from_dict(cfg.as_dict()), cfg)
        self.assertEqual(plan.form["decode"]["mamba"], "step")
        for changes in (dict(conv_layers=(1, 0)), dict(groups=3), dict(mamba_width=80), dict(parallel_attention=True)):
            with self.assertRaises(ValueError):
                replace(cfg, **changes)
        with mock.patch.multiple(sys.modules[__name__], P=80, W=H*80, C=H*80+2*S):
            self.write()
            with self.assertRaisesRegex(Refused, "P = 80"):
                read(self.old)

    def test_accumulation_needs_16_bit_tensors(self):
        self.write()
        for in_place in (False, True):
            with self.subTest(in_place=in_place):
                with self.assertRaisesRegex(Refused, rf"mamba.step requires 32-bit activations. Remove --form {precision.ACCUM}"):
                    plan_for(self.old, [mamba.FORM, precision.ACCUM], in_place=in_place)

    def test_one_head(self):
        with mock.patch.multiple(sys.modules[__name__], H=1, W=P, C=P+2*S):
            self.write()
            plan = Rewrite(self.old, [mamba.FORM])
            self.assertEqual(plan.old.config.mamba_heads, 1)

    def test_large_time_step(self):
        mixed = Mamba.mixed

        def large(layer, x, i):
            layer.model.weights[f"{i}.time"][0] = 84
            return mixed(layer, x, i)

        with mock.patch.object(Mamba, "mixed", large):
            self.write()
        Rewrite(self.old, [mamba.FORM]).write(self.new)
        line = Comparison(File(self.old), File(self.new), 1).run()[0]
        self.assertTrue(line.passed, line)

    def test_kernel_inputs(self):
        self.write()
        plan = Rewrite(self.old, [mamba.FORM])
        c, call = plan.old.config, plan.new.signature("decode")
        ops = call.graph.operators
        step = next(o for o in ops if o.kind == "odml.short_conv_step")
        update = next(o for o in ops if o.kind == "custom operator gated_delta_update")
        mamba.ports(call, c)
        with mock.patch.dict(call.inputs), self.assertRaisesRegex(Refused, "in-place"):
            call.inputs.pop("param_tensor")
            mamba.ports(call, c)
        for obj, field, wrong in ((step, "attributes", mamba.CONV | {"use_silu": False}),
                                  (update, "attributes", {"mode": 1}),
                                  (update.inputs[0], "shape", (1, 2, S, 1)),
                                  (update.inputs[5], "type", "FLOAT16"),
                                  (step.inputs[1], "shape", (1, 4, C))):
            with mock.patch.object(obj, field, wrong), self.assertRaises(Refused):
                mamba.ports(call, c)

    def test_cache_start_in_a_partial_prompt(self):
        from fast import decoder, rewrite

        write = decoder.cache_update

        def shifted(g, k, v, live, *args, **kwargs):
            if g.sub.name == "prefill_5":
                end = g.slice(live, [0, 0, 0, 1], [1, 1, 1, 1])
                first = g.subtract(end, g.constant([5], [1, 1, 1, 1], TYPE.INT32))
                live = g.concat([first, g.slice(live, [0, 0, 0, 1], [1, 1, 1, 6])], 3)
            return write(g, k, v, live, *args, **kwargs)

        self.write()
        with mock.patch.object(decoder, "cache_update", shifted):
            with self.assertRaisesRegex(Refused, "live range"):
                Rewrite(self.old, [mamba.FORM])
            with mock.patch.object(rewrite, "prove_graph", return_value=0.0):
                Rewrite(self.old, [mamba.FORM]).write(self.new)
        pair = Comparison(File(self.old), File(self.new), 1)
        line = compare_kernels(pair.programs[pair.new].values(), 1)
        self.assertFalse(line.passed)
        self.assertIn("slots", line.sentence)

    def test_update_mask_order(self):
        from fast import convolutions, rewrite

        flags = convolutions.real_tokens

        def exchanged(g, mask, t):
            real, count = flags(g, mask, t)
            if t == 5:
                real = g.gather(real, g.integers([0, 1, 2, 4, 3]), 1)
            return real, count

        self.write()
        with mock.patch.object(convolutions, "real_tokens", exchanged):
            with self.assertRaisesRegex(Refused, "mask"):
                Rewrite(self.old, [mamba.FORM])
            with mock.patch.object(rewrite, "prove_graph", return_value=0.0):
                Rewrite(self.old, [mamba.FORM]).write(self.new)
        pair = Comparison(File(self.old), File(self.new), 1)
        line = compare_kernels(pair.programs[pair.new].values(), 1)
        self.assertFalse(line.passed)
        self.assertIn("mask", line.sentence)

    def test_lost_head_in_half(self):
        from fast import padded

        self.write()
        c = replace(read(self.old).config, mamba_heads=8)
        _, want = padded.Slots(c, None).history(0)
        want[-1] *= .2
        got = want.copy()
        got[-1] = 0
        self.assertGreater(padded._apart(got, want), padded.HALF)

    def test_deep_rows_keep_their_line(self):
        from fast import padded, parallel

        with mock.patch.object(padded, "DEEP", 0), mock.patch.object(parallel, "workers", return_value=1), \
                mock.patch.object(padded, "_apart", wraps=padded._apart) as calls:
            self.write(products=True)
            plan = Rewrite(self.old, [mamba.FORM])
            plan.write(self.new)
        self.assertEqual({bool(call.args[2]) for call in calls.call_args_list if len(call.args) > 2}, {False})

    def test_large_sum(self):
        rng = np.random.default_rng(45)
        a = rng.normal(size=(1, 2, 7, 1, 3, 16))
        b = rng.normal(size=(1, 2, 1, 7, 3, 16))
        for i in (1, 2, 3, 4, 5):
            np.testing.assert_allclose(sum_product(a, b, i), (a * b).sum(i))

    def test_write(self):
        for parallel, gain in ((False, True), (True, False), (True, True)):
            with self.subTest(parallel=parallel, gain=gain):
                self.write(parallel=parallel, gain=gain, scaled=parallel and gain)
                products = ["decode:attention.two_products"] if parallel else []
                plan = Rewrite(self.old, [mamba.FORM, *products])
                self.assertEqual(plan.after["odml.runtime_bmm"], 4 if parallel else 0)
                self.assertEqual(plan.after["odml.short_conv_step"], 2)
                self.assertEqual(plan.after["custom operator gated_delta_update"], 2)
                self.assertEqual(plan.after["odml.swiglu"], plan.old.config.layers)  # also where the gate has a factor
                self.new = self.new.with_name(f"new-{parallel}-{gain}.litertlm")
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                old, new = File(self.old), File(self.new)
                line = compare_weights(old, new, 1)
                self.assertTrue(line.passed, line)
                comparison = Comparison(old, new, 1)
                line = compare_kernels(comparison.programs[new].values(), 1)
                self.assertTrue(line.passed, line)
                for line in comparison.run():
                    self.assertTrue(line.passed, line)
                line = low_scores(comparison)
                self.assertTrue(line.passed, line)
                wrong = self.new.with_name("wrong.litertlm")
                raw = bytearray(self.new.read_bytes())
                raw[read(self.new).matrices["0.mamba"].at] ^= 1
                wrong.write_bytes(raw)
                self.assertFalse(compare_weights(old, File(wrong), 1).passed)

    def test_faults(self):
        for fault in ("reverse", "shift", "B C", "u z", "rate", "states", "missing bias", "missing D", "padding", "groups"):
            with self.subTest(fault=fault):
                self.write(fault)
                with self.assertRaises(Refused):
                    Rewrite(self.old, [mamba.FORM])
