"""Exercise the score's consumers in both readers and at the command boundary."""
import sys
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from io import StringIO
from itertools import batched, cycle
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import gate, pack, precision, quantize
from fast.check_file import File, dense_gates
from fast.check_logits import Comparison
from fast.check_pair import edited_pair
from fast.check_weights import compare_weights
from fast.container import Container
from fast.decoder import Call
from fast.errors import Refused
from fast.experts import branches
from fast.graph import Graph, INT32, OP
from fast.model_report import matrix_bytes
from fast.plans import plan_for
from fast.read_lm import read
from tests import choice_model
from tests.test_original import Folder, run_model, write_original


def reshape(g, x):
    shape = g.shapes[x]
    return g.op(OP.RESHAPE, [x, g.integers(shape)], shape)


def indirect(call, x, prefix):
    g = call.g
    rows = 4 if call.form.gate == "four_rows" else 1
    score = reshape(g, g.linear(x, g.weight(prefix + "shared_gate", [rows, call.c.hidden])))
    if rows == 4:
        # Give the cut its own offset so a fault here cannot change another slice.
        shape = [1, call.t, 1]
        with patch.dict(g.model.stored, clear=True):
            zero = g.constant([0, 0, 0], [3], INT32, shared=False)
        score = reshape(g, g.op(OP.SLICE, [score, zero, g.integers(shape)], shape))
    return reshape(g, g.each(OP.LOGISTIC, score))


def copy_file(source, target, data, notes=None):
    # Refresh hashes so the gate is the only reason for a refusal.
    c = Container(source)
    parts = []
    for s in c.sections:
        items = dict(s.items)
        if notes and s.kind == "TFLiteModel":
            items.update(notes)
        parts.append((s.number, items, lambda s=s: [memoryview(data)[s.begin:s.end]]))
    pack.write_sections(target, parts, c.system, c.version)


def packed(folder, cases, prompt_logits=False):
    # The small timing writer normally leaves the dense weights outside the banks.
    c = choice_model.config()
    c = replace(c, mixture=replace(c.mixture, inside=1))
    rng = np.random.default_rng(22)
    tables = choice_model.Tables.tables

    def append(self, name, bank):
        dense = choice_model.matrix(name, rng.normal(0., .03, bank.each).astype("f4"), folder)
        return tables(self, name, bank, dense)

    with patch.object(choice_model.Tables, "tables", append):
        choice_model.write(folder, c, cases, prompt_logits=prompt_logits)


class Half(quantize.Kept):
    bits = 16

    def codes(self, start, count):
        return self.weights.rows(start, count).astype("<f2").tobytes()


class Channels(quantize.Kept):
    def __init__(self, weights):
        super().__init__(weights)
        self.shape = (4, self.shape[1])

    def codes(self, start, count):
        return super().codes(0, 1) * count


def layouts(inside, rows):
    if rows == 1:
        yield "plain", "", False, False
    for late in (False, True):
        for rest in (False, True):
            yield "", "", late, rest
    edges = ("shares", "indices", "chosen", "pieces", "routed", "appended") if inside else ("addend", "factor", "result")
    for edge in (*edges, "product", "moe", "score", "sigmoid"):
        for step in ("cast", "reshape", "times"):
            yield edge, step, False, False


def layout(path, inside, rows, cases):
    # Each signature and layer can exercise a different edge with the same weights.
    pending = cycle(cases)
    used = {}

    def wrap(g, t, where, case):
        edge, step, _, _ = case
        if where != edge:
            return t
        if step == "cast":
            return g.cast(t, g.types[t])
        if step == "times":
            return g.multiply(t, g.constant([1], [], g.types[t]))
        return g.op(OP.RESHAPE, [t, g.integers(g.shapes[t])], g.shapes[t], g.types[t])

    def project(call, x, prefix):
        g = call.g
        case = used[g.sub.name, int(prefix.split(".")[0])] = next(pending)
        edge, _, late, rest = case
        score = g.linear(wrap(g, x, "product", case), g.weight(prefix + "shared_gate", [rows, call.c.hidden]))
        score = wrap(g, score, "score", case)
        if edge == "plain":
            return g.each(OP.LOGISTIC, score)
        if edge == "channels":
            return g.reshape(g.each(OP.LOGISTIC, score), [1, call.t, 1, 4])
        if late:
            score = g.each(OP.LOGISTIC, wrap(g, score, "sigmoid", case))
        shape = [1, call.t, 1]
        size = [-1, -1, 1 if rows == 4 else -1] if rest else shape
        with patch.dict(g.model.stored, clear=True):
            zero = g.constant([0, 0, 0], [3], INT32, shared=False)
        score = g.op(OP.SLICE, [score, zero, g.integers(size)], shape)
        return score if late else g.each(OP.LOGISTIC, wrap(g, score, "sigmoid", case))

    finish = Graph.whole_on_a_gpu

    def insert(g):
        # The tool itself never writes a CAST of a constant expert number.
        finish(g)
        made = {t: op for op in g.sub.operators for t in op.outputs}
        layer = 0
        for op in list(g.sub.operators):
            if g.model.schema.operatorCodes[op.opcodeIndex].customCode != b"moe":
                continue

            case = used[g.sub.name, layer]
            layer += 1

            def before(reader, i, where):
                t = reader.inputs[i]
                u = wrap(g, t, where, case)
                if u != t:
                    reader.inputs[i] = u
                    g.sub.operators.insert(g.sub.operators.index(reader), g.sub.operators.pop())

            before(op, 0, "moe")
            if inside:
                for i, labels in enumerate((("shares", "routed", "appended"), ("indices", "chosen", "pieces")), 1):
                    join = made[op.inputs[i]]
                    before(join, 0, labels[1])
                    before(join, 1, labels[2])
                    before(op, i, labels[0])
            else:
                add = next(o for o in g.sub.operators if op.outputs[0] in o.inputs)
                mul = made[add.inputs[0]]
                before(add, 1, "result")
                before(add, 0, "addend")
                before(mul, 1, "factor")
                if case[0] == "channels":
                    x, y = mul.inputs
                    shape = g.shapes[x]
                    grouped = [*shape[:-1], shape[-1] // 4, 4]
                    start = len(g.sub.operators)
                    add.inputs[0] = g.reshape(g.multiply(g.reshape(x, grouped), y), shape)
                    i = g.sub.operators.index(mul)
                    g.sub.operators[:] = g.sub.operators[:i] + g.sub.operators[start:] + g.sub.operators[i + 1:start]

    kept = {"half": Half, "channels": Channels}.get(cases[0][0], quantize.Kept)
    forms = ["experts.with_dense"] * inside + ["gate.one_row"] * (rows == 1)
    with patch.object(Call, "dense_gate", project), patch.object(Graph, "whole_on_a_gpu", insert), patch.object(quantize, "Kept", kept):
        if inside:
            packed(path.parent, {path.name: forms}, prompt_logits=True)
        else:
            choice_model.write(path.parent, choice_model.config(), {path.name: forms}, prompt_logits=True)
    return used


class Paths(Folder):
    def test_table(self):
        for inside in (False, True):
            for rows in (1, 4):
                for number, cases in enumerate(batched(layouts(inside, rows), 8)):
                    with self.subTest(inside=inside, rows=rows, layouts=cases):
                        path = self.folder / f"table-{inside}-{rows}-{number}.litertlm"
                        used = layout(path, inside, rows, cases)
                        self.assertEqual(set(used.values()), set(cases))
                        old = self.answers(path)
                        graph = File(path).decoder
                        for name in graph.signatures:
                            sub = graph.subgraph(name)
                            paths = dense_gates(graph, sub)
                            self.assertEqual(len(paths), 2)
                            if rows == 4:
                                for layer, route in enumerate(paths.values()):
                                    with self.subTest(name=name, layer=layer, case=used[name, layer]):
                                        self.faults(old, graph, name, layer, route)
                        path.unlink()

    def answers(self, path, readable=True):
        plan_for(str(path), in_place=True)
        if readable:
            old = read(path)
            self.assertEqual(old.config.gated_shared, (0, 1))
            return old
        with self.assertRaises(Refused):
            read(path)
        graph = File(path).decoder
        self.assertFalse(dense_gates(graph, graph.subgraph("decode")))

    def faults(self, old, graph, name, layer, route):
        # Change only this signature's view, even when all signatures share a buffer.
        call = old.model.signature(name)
        ops = call.graph.layer_ops
        mixtures = [op for op in ops if op.kind == "custom operator moe"]
        sub = graph.subgraph(name)
        cut = next(o for o in route.steps if graph.name(o) == "SLICE")
        for row, i in ((None, route.steps[0].inputs[1]), (1, cut.inputs[1]), (3, cut.inputs[1])):
            tensor = call.graph.tensors[i]
            buffer = graph.model.buffers[sub.tensors[i].buffer]
            with self.subTest(row=row), patch.object(buffer, "data", buffer.data.copy()):
                values = graph.constant(sub.tensors[i])
                if row is None:
                    values.reshape(4, -1)[2, 14] = 3
                else:
                    values[2] = row
                message = ("first score" if row else "three rows of zeros") + f".*dense gate in layer {layer} of {name}"
                with patch.object(tensor, "values", return_value=values.reshape(tensor.shape)):
                    with self.assertRaisesRegex(gate.Fault, message):
                        branches(call)
                    with self.assertRaisesRegex(gate.Fault, message):
                        gate.paths(ops, mixtures, name, call.outputs, guard=True)
                with self.assertRaisesRegex(gate.Fault, message):
                    dense_gates(graph, sub)

    def test_special(self):
        for edge, rows in (("half", 1), ("channels", 4)):
            with self.subTest(edge=edge):
                path = self.folder / f"{edge}.litertlm"
                layout(path, False, rows, [(edge, "", False, False)])
                old = self.answers(path, readable=edge == "half")
                if edge == "half":
                    self.assertEqual(old.matrices["0.shared_gate"].bits, 16)
                    old.prove()
                    new = self.folder / "padded.litertlm"
                    plan_for(str(path)).write(new)
                    line = compare_weights(File(path), File(new), 1)
                    self.assertTrue(line.passed, line.sentence)

    def test_skip(self):
        c = replace(choice_model.config(), gated_shared=())
        path = self.folder / "skip.litertlm"
        choice_model.write(self.folder, c, {path.name: []})
        old = read(path)
        with patch.object(gate.Model, "signature", side_effect=AssertionError):
            gate.validate(old.container, old.section)

    def damage(self, source, target, row):
        old = read(source)
        part = old.experts.parts["prefill_16"][0]
        cut = next(o for o in part.gate_steps if o.kind == "SLICE")
        data = bytearray(source.read_bytes())
        w = np.frombuffer(data, "<f4", 4 * 64, old.matrices["0.shared_gate"].at).reshape(4, 64)
        if row:
            # Even a bitwise comparison of all outputs cannot catch this selection.
            w[0] = w[row]
            np.frombuffer(data, "<i4", 3, cut.inputs[1].place[0])[2] = row
        else:
            w[2, 14] = 3
        copy_file(source, target, data)

    def refusals(self, main, commands, out, row):
        for args in commands:
            with self.subTest(args=args, row=row):
                text = StringIO()
                with patch.object(sys, "argv", ["fast.py", *map(str, args)]), redirect_stdout(text), redirect_stderr(text):
                    code = main()
                self.assertEqual(code, 1 if args[0] == "test" else 3, text.getvalue())
                self.assertIn("dense gate in layer 0 of", text.getvalue())
                self.assertIn("first score" if row else "three rows of zeros", text.getvalue())
                if row:
                    self.assertIn("prefill_16", text.getvalue())
                self.assertFalse(out.exists())

    def test_wrapped(self):
        main = run_path(str(Path(__file__).parents[1] / "fast.py"))["main"]
        target = self.folder / "out.litertlm"
        bad = self.folder / "bad.litertlm"
        for edge in ("indices", "shares"):
            for step in ("cast", "reshape"):
                path = self.folder / f"{edge}-{step}.litertlm"
                layout(path, True, 4, [(edge, step, True, True)])
                for row in (None, 1, 3):
                    self.damage(path, bad, row)
                    commands = [("file", bad, target, "--no-test", "--no-gpu"), ("file", bad, target, "--in-place", "--no-test", "--no-gpu"),
                                ("look", bad), ("replace", bad, bad, target), ("test", bad, bad, "--no-gpu", "--threads", 1)]
                    with self.subTest(edge=edge, step=step):
                        self.refusals(main, commands, target, row)
                    bad.unlink()

    def test_layouts(self):
        with patch.object(Call, "dense_gate", indirect):
            choice_model.write(self.folder, choice_model.config(), {"one.litertlm": ["gate.one_row"], "four.litertlm": []})
            packed(self.folder, {"inside.litertlm": ["experts.with_dense", "gate.one_row"], "packed.litertlm": ["experts.with_dense"]})
        for tag in ("one", "four", "inside", "packed"):
            path = self.folder / f"{tag}.litertlm"
            old = read(path)
            self.assertEqual(old.config.gated_shared, (0, 1))
            self.assertEqual(old.experts.parts["decode"][0].inside, int(tag in ("inside", "packed")))
            old.prove()
            graph = File(path).decoder
            self.assertEqual(len(dense_gates(graph, graph.subgraph("decode"))), 2)
        for one, four in (("one", "four"), ("inside", "packed")):
            a, b = (File(self.folder / f"{n}.litertlm") for n in (one, four))
            line = compare_weights(a, b, 1)
            self.assertTrue(line.passed, line.sentence)

    def test_router(self):
        linear = Graph.linear

        def sliced(g, x, weight, bias=-1):
            y = linear(g, x, weight, bias)
            return g.slice(y, [0, 0, 0], g.shapes[y]) if g.shapes[weight] == [4, 64] else y

        c = choice_model.config()
        c = replace(c, gated_shared=(), mixture=replace(c.mixture, experts=4, chosen=2, shares="sigmoid", total=1.))
        with patch.object(Graph, "linear", sliced), patch.object(quantize, "KEPT", (*quantize.KEPT, "expert_router")):
            choice_model.write(self.folder, c, {"router.litertlm": [], "also.litertlm": ["gate.one_row"]})
        path = self.folder / "router.litertlm"
        self.assertEqual(path.read_bytes(), (self.folder / "also.litertlm").read_bytes())
        old = read(path)
        self.assertTrue(old)
        self.assertTrue(gate.validate(old.container, old.section))
        self.assertFalse(old.config.gated_shared)
        self.assertEqual(old.matrices["0.expert_router"].bits, 32)
        old.prove()
        graph = File(path).decoder
        self.assertFalse(dense_gates(graph, graph.subgraph("decode")))

    def test_entries(self):
        with patch.object(Call, "dense_gate", indirect):
            packed(self.folder, {"before.litertlm": ["gate.one_row", "experts.with_dense"], "good.litertlm": ["experts.with_dense"]}, prompt_logits=True)
        good, before, bad, out = (self.folder / f"{n}.litertlm" for n in ("good", "before", "bad", "out"))
        edited, broken = (self.folder / f"{n}.litertlm" for n in ("edited", "broken"))
        plan_for(str(good), in_place=True).write(edited)
        self.assertIsNotNone(edited_pair(good, edited))
        self.assertIsNone(edited_pair(before, good))

        main = run_path(str(Path(__file__).parents[1] / "fast.py"))["main"]
        for row in (None, 1):
            self.damage(good, bad, row)
            self.damage(edited, broken, row)
            commands = [
                ("test", before, bad, "--no-gpu"), ("test", bad, broken, "--no-gpu"), ("test", bad, good, "--no-gpu"),
                ("file", bad, out, "--no-test", "--no-gpu"), ("file", bad, out, "--in-place", "--no-test", "--no-gpu"),
                ("replace", bad, bad, out), ("replace", good, bad, out), ("look", bad)]
            self.refusals(main, commands, out, row)
            bad.unlink()
            broken.unlink()

    def test_own_input(self):
        packed(self.folder, {"good.litertlm": ["experts.with_dense"]})
        path = self.folder / "good.litertlm"
        for fault in ("residual", "scaled"):
            old, new = File(path), File(path)
            graph = new.decoder
            sub = graph.subgraph("decode")
            fc = next(iter(dense_gates(graph, sub).values())).steps[0]
            if fault == "residual":
                made = {i: o for o in sub.operators for i in o.outputs}
                fc.inputs = list(fc.inputs)
                fc.inputs[0] = made[fc.inputs[0]].inputs[0]
            else:
                t = sub.tensors[fc.inputs[1]]
                b = graph.model.buffers[t.buffer]
                b.data = b.data.copy()
                graph.constant(t)[:64] *= 1.001
            weights = compare_weights(old, new, 1)
            check = Comparison(old, new, 1)
            logits, _ = check.run()
            print(fault, "weights", weights.sentence, "logits", logits.sentence, flush=True)
            self.assertFalse(weights.passed)
            self.assertFalse(logits.passed)
            self.assertGreater(max(q.gaps.get("gate_0", 0.) for q in check.questions), 1.e-4)

    def test_last_layer(self):
        c = replace(choice_model.config(), expert_layers=(1,), shared_layers=(1,), gated_shared=(1,))
        choice_model.write(self.folder, c, {"last.litertlm": []})
        report = plan_for(str(self.folder / "last.litertlm")).report()
        self.assertEqual(report["form_before"]["decode"]["gate"], "four_rows")
        self.assertNotIn("gate", report["form_before"]["prompt"])
        self.assertEqual(report["gates"], {"decode": "four_rows", "prefill_1": None, "prefill_16": None, "prefill_64": None})

    def test_shared_buffer(self):
        m = SimpleNamespace(shape=(1, 64), bits=32, scale_bits=0, identity=1, section=SimpleNamespace(begin=8))
        weights = {"0.shared_gate": m, "1.shared_gate": m}
        self.assertEqual(matrix_bytes(weights, True, set(), None), 4 * 64 * 4 + pack.ALIGN)
        self.assertEqual(matrix_bytes(weights, False, set(), None), 64 * 4 + pack.ALIGN)

    def test_precision(self):
        write_original(self.folder, "llama")
        plain, full, rewritten = (self.folder / f"{n}.litertlm" for n in ("plain", "full", "rewritten"))
        code, text = run_model(self.folder, plain, "--bits", 8, "--threads", 1, "--context", 128)
        self.assertEqual(code, 0, text)
        self.assertIsNone(File(plain).activation_note)
        copy_file(plain, full, plain.read_bytes(), {precision.NOTE: "fp32"})
        plan_for(str(full), [precision.FORM]).write(rewritten)
        self.assertEqual(File(rewritten).activation_note, "fp16")
