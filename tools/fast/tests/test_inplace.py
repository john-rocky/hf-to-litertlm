"""An edit in place on a small random model with a layer that no tool knows: the right edit passes, and every wrong one is refused.
No download; the whole takes about a minute.

    python -m unittest tests.test_inplace        or        python tests/test_inplace.py"""
import copy
import hashlib
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402

from fast import fields, forms, inplace, precision, run_inplace  # noqa: E402
from fast.check_file import Line  # noqa: E402
from fast.check_inplace import Claim  # noqa: E402
from fast.container import HEADER_AT, MAGIC, Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.fields import open_graph  # noqa: E402
from fast.inplace import NothingToEdit, find_decoder, plan_edits, plan_of_pair  # noqa: E402
from fast.pack import PAGE, VERSION, head, oldest_runtime  # noqa: E402
from fast.regraph import read_tables, take_out, written
from fast.run_inplace import whole_graph  # noqa: E402

OP, TYPE = tfl.BuiltinOperator, tfl.TensorType
LAYER = b"nobody.has_seen_this"


class OddDecoder(tiny_file._Decoder):
    """The plain decoder, and behind it one layer of an unknown kind that keeps a state. Its prompt graphs give scores as well, from a
    matrix that `decode` does not read."""

    end = "plain"  # what stands in front of the scores of a prompt: "plain", or "custom" for an operator that no library has

    def build(self, signature):
        weights = self.model.weights
        if "prompt_head" not in weights:
            codes, scales = weights["head"]
            weights["prompt_head"] = codes[::-1].copy(), scales[::-1].copy()
            weights["last"] = weights["0.o"][0][:, :48].copy(), weights["0.o"][1].copy()
        with mock.patch.object(tiny_file._Graph, "sign", lambda *_: None):
            super().build(signature)
        g, width = self.g, self.s["hidden"]
        operators = g.sub.operators
        hidden = int(operators[-3 if self.tokens is None else -1].outputs[0])  # `decode` has made its scores already: norm and product
        state = self.port("kv_cache_c_0", [1, 1, width])
        y, self.outputs["kv_cache_c_0"] = self.unknown_layer(hidden, state)
        y = g.plus(hidden, g.product(y, "last"))
        if self.end == "custom" and self.tokens:
            y = g.add(OP.CUSTOM, [y], g.shapes[y])
            next(c for c in self.model.schema.operatorCodes if c.builtinCode == OP.CUSTOM).customCode = b"somebodys_own"
        self.outputs["logits"] = g.product(g.norm(y, "norm", self.s["eps"]), "prompt_head" if self.tokens else "head")
        g.sign(signature, self.inputs, self.outputs)

    def unknown_layer(self, x, state):
        g, t, width = self.g, self.t, self.s["hidden"]
        body = tiny_file._Graph(self.model, f"unknown_{t}_{len(self.model.schema.subgraphs)}")
        a, b = body.input([1, t, width]), body.input([1, 1, width])
        new = body.plus(body.mul(b, body.floats(0.5, [])), body.slice(a, [0, t - 1, 0], [1, 1, width]))
        body.sub.outputs = [body.plus(a, new), new]
        y = g.add(OP.STABLEHLO_COMPOSITE, [x, state], [1, t, width])
        op, new_state = g.sub.operators[-1], g.tensor([1, 1, width])
        op.outputs.append(new_state)
        op.builtinOptions2Type, op.builtinOptions2 = tfl.BuiltinOptions2.StableHLOCompositeOptions, tfl.StableHLOCompositeOptionsT()
        op.builtinOptions2.name, op.builtinOptions2.decompositionSubgraphIndex, op.builtinOptions2.version = LAYER, body.number, 7
        op.builtinOptions2.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({"width": width})), "u1")
        return y, new_state


def write_sections(path, sections, system):
    with open(path, "wb") as f:
        table, begin = [], PAGE
        for kind, notes, data in sections:
            f.seek(begin)
            digest = hashlib.sha256()
            for piece in data if isinstance(data, list) else [data]:
                f.write(piece)
                digest.update(piece)
            table.append((kind, notes | {"sha256": digest.hexdigest()}, begin, f.tell()))
            begin = -(-f.tell() // PAGE) * PAGE
        data = head(system, table)
        f.seek(0)
        f.write(MAGIC + struct.pack("<4IQ", *VERSION, 0, HEADER_AT + len(data)) + data)


def weights_inside(old, new, change=lambda model: None, notes={}):
    """The same file with its matrices in the section of the graph, as older converters write it, and with a change to its tables."""
    container = Container(old)
    model, places = whole_graph(container)
    for b in model.buffers:
        if b.offset:
            b.data, b.offset, b.size = np.zeros(0, "u1"), 0, 0
    change(model)
    places += [None] * (len(model.buffers) - len(places))
    sections = []
    for s in container.sections:
        if s.kind != "TFLiteWeights":
            data = written(model, places) if s.kind == "TFLiteModel" else container.data(s)
            items = {k: v for k, v in s.items.items() if k != "sha256"} | (notes if s.kind == "TFLiteModel" else {})
            sections.append((s.number, items, data))
    write_sections(new, sections, container.system)


def no_angles(model):
    """The small model computes its angles itself. For a check that never runs the graph, other operators can stand there."""
    for c in model.operatorCodes:
        if c.builtinCode in (OP.SIN, OP.COS):
            c.builtinCode = c.deprecatedBuiltinCode = OP.ABS


def scale(where, name=b"0.v"):
    """A change that also makes one scale of one row of a matrix a hundredth larger, in one graph."""

    def change(model, claims):
        take_out(model, claims)
        g = next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey.decode() == where)
        q = next(t.quantization for t in g.tensors if t.name == name)
        q.scale = q.scale.copy()
        q.scale[3] *= 1.01

    return change


def with_graph(where, damage):
    """A change that does something more to a graph than it claims."""

    def change(model, claims):
        take_out(model, claims)
        damage(model, next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey.decode() == where))

    return change


def last_operator_gone(model, g):
    g.operators = g.operators[:-1]


def other_attribute(model, g):
    next(o for o in g.operators if o.builtinOptions2 is not None).builtinOptions2.version += 1


def other_body(model, g):
    options = [o.builtinOptions2 for o in g.operators if o.builtinOptions2 is not None and o.builtinOptions2.name == LAYER][0]
    body = model.subgraphs[options.decompositionSubgraphIndex]
    body.operators[0].inputs = np.array(body.operators[0].inputs)[::-1].copy()


def two_swapped(model, g):
    g.operators[0], g.operators[1] = g.operators[1], g.operators[0]


def outputs_swapped(model, g):
    g.outputs = np.array(g.outputs)[::-1].copy()


def other_name(model, g):
    g.tensors[5].name = b"another"


def constant_left(model, g):
    b = tfl.BufferT()
    b.data = np.zeros(4, "u1")
    model.buffers.append(b)


class Names(unittest.TestCase):
    def test_what_the_ledger_makes_a_default_does_not_wait_to_be_asked(self):
        defaults = {e["id"] for e in forms.load()["forms"] if e["status"] == "default"}
        for edit in inplace.EDITS:
            with self.subTest(edit.name):
                self.assertEqual(edit.asked, bool(edit.form) and edit.form not in defaults)


class EditInPlace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.at = Path(cls.folder.name)
        tiny_file.write_tiny_file(cls.at / "plain.litertlm", cache=64, prompts=(16, 4))
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            tiny_file.write_tiny_file(cls.at / "apart.litertlm", cache=64, prompts=(16, 4))
            with mock.patch.object(OddDecoder, "end", "custom"):
                tiny_file.write_tiny_file(cls.at / "custom.litertlm", cache=64, prompts=(16, 4))
        weights_inside(cls.at / "apart.litertlm", cls.at / "inside.litertlm")

    def edited(self, name):
        plan = plan_edits(Container(self.at / f"{name}.litertlm"))
        new = self.at / f"{name}.{self.id().rsplit('.')[-1]}.litertlm"
        write_sections(new, plan.sections, plan.container.system)
        return plan, new

    def test_unnamed_tensors(self):
        from fast.check_file import File

        def unnamed(model):
            for sub in model.subgraphs:
                for t in sub.tensors:
                    t.name = None

        weights_inside(self.at / "apart.litertlm", self.at / "unnamed.litertlm", unnamed)
        plan, new = self.edited("unnamed")
        self.assertTrue(plan.check(new)["passed"])
        graph = File(new).decoder
        sub = graph.subgraph("decode")
        op = next(o for o in sub.operators if graph.name(o) == "FULLY_CONNECTED")
        self.assertEqual(graph.matrix(sub, op).label, f"tensor {op.inputs[1]}")
        # A constant can be shared. Change the first one the comparison reads.
        shape = graph.subgraph(next(iter(graph.signatures))).tensors[1]
        self.assertIsNone(shape.name)
        data = graph.stored(shape)
        after = Container(new)
        sections = []
        for s in after.sections:
            part = bytearray(after.data(s))
            if s.begin == graph.begin:
                part[data.ctypes.data - graph.file.bytes.ctypes.data - s.begin] ^= 1
            sections.append((s.number, s.items, part))
        wrong = self.at / "changed_constant.litertlm"
        write_sections(wrong, sections, after.system)
        with self.assertRaisesRegex(Refused, r"numbers of tensor 1\b"):
            plan.check(wrong)

    def test_cut(self):
        for name in ("inside", "apart"):
            with self.subTest(name):
                plan, new = self.edited(name)
                self.assertTrue(plan.check(new)["passed"])
                for tokens in (16, 4):
                    n = plan.operators[f"prefill_{tokens}"]
                    self.assertEqual(n["before"] - n["after"], 4)  # the product, the sum, the norm, the scores
                self.assertEqual(plan.operators["decode"]["before"], plan.operators["decode"]["after"])
                self.assertEqual(plan.report["outputs_without_reader"], [{"operator": LAYER.decode(), "output": 0, "outputs": 2}])
                self.assertEqual(plan.report["outputs_that_are_no_caches"], [])
                # The matrix that only the prompts read is gone, with 258 x 48 numbers; the one of `decode` is there.
                self.assertGreater(plan.report["bytes_saved"], 258 * 48)
                names = {bytes(t.name) for g in read_tables(open_graph(Container(new), find_decoder(Container(new)))).subgraphs for t in g.tensors}
                self.assertNotIn(b"prompt_head", names)
                self.assertLessEqual({b"head", b"last"}, names)
                with self.assertRaises(NothingToEdit):
                    plan_edits(Container(new))

    def test_same_bytes_every_time(self):
        digests = {hashlib.sha256(self.edited("inside")[1].read_bytes()).digest() for _ in range(2)}
        self.assertEqual(len(digests), 1)

    def test_nothing_to_cut(self):
        with self.assertRaises(NothingToEdit):
            plan_edits(Container(self.at / "plain.litertlm"))

    def test_operator_with_unknown_effect_stays(self):
        """An operator of somebody's own may do more than compute its output, so it stays, with all that it needs."""
        plan, new = self.edited("custom")
        self.assertEqual(plan.operators["prefill_16"]["before"] - plan.operators["prefill_16"]["after"], 2)  # the norm and the scores
        self.assertTrue(plan.check(new)["passed"])

    @unittest.skipUnless(importlib.util.find_spec("ai_edge_litert"), "needs ai-edge-litert")
    def test_same_states(self):
        from fast.run_inplace import same_states

        for name in ("inside", "apart"):
            plan, new = self.edited(name)
            result = same_states(self.at / f"{name}.litertlm", new, 2)
            self.assertEqual((result["graphs"], result["outputs_compared"]), (["prefill_16", "prefill_4", "decode"], 16))
        self.wrong_scale_in_file(new)
        with self.assertRaisesRegex(Refused, "other numbers"):
            same_states(self.at / "apart.litertlm", new, 2)

    @unittest.skipUnless(importlib.util.find_spec("ai_edge_litert"), "needs ai-edge-litert")
    def test_a_scale_in_one_graph(self):
        """The comparison of the states runs every graph with its own scales: a wrong one shows in the very graph that has it."""
        from fast.run_inplace import same_states

        for where in ("prefill_16", "prefill_4", "decode"):
            wrong = inplace.EDITS[0]._replace(change=scale(where))
            with self.subTest(where), mock.patch.object(inplace, "EDITS", [wrong]), mock.patch.object(inplace.Plan, "_prove", lambda *_: None):
                plan = plan_edits(Container(self.at / "apart.litertlm"))
                new = self.at / f"apart.scale.{where}.litertlm"
                write_sections(new, plan.sections, plan.container.system)
                with self.assertRaisesRegex(Refused, f"The new graph {where} gives other numbers"):
                    same_states(self.at / "apart.litertlm", new, 2)

    def wrong_scale_in_file(self, path):
        """Makes one scale of a matrix in the first layer a hundredth larger, in the finished file."""
        g = open_graph(Container(path), find_decoder(Container(path))).model
        t = next(g.Subgraphs(0).Tensors(i) for i in range(g.Subgraphs(0).TensorsLength()) if g.Subgraphs(0).Tensors(i).Name() == b"0.v")
        old = t.Quantization().ScaleAsNumpy().tobytes()
        new = (np.frombuffer(old, "<f4") * np.float32(1.01)).tobytes()
        data = path.read_bytes()
        self.assertGreaterEqual(data.count(old), 1)
        path.write_bytes(data.replace(old, new))

    def test_wrong_edits(self):
        right = inplace.EDITS[0]
        for where in ("decode", "prefill_16"):
            for damage in (last_operator_gone, other_attribute, other_body, two_swapped, outputs_swapped, other_name, constant_left):
                with self.subTest(damage.__name__, where=where), mock.patch.object(inplace, "EDITS", [right._replace(change=with_graph(where, damage))]):
                    with self.assertRaisesRegex(Refused, "not the old one"):
                        plan_edits(Container(self.at / "inside.litertlm")).sections
            with self.subTest("scale", where=where), mock.patch.object(inplace, "EDITS", [right._replace(change=scale(where))]):
                with self.assertRaisesRegex(Refused, "not the old one"):
                    plan_edits(Container(self.at / "apart.litertlm")).sections

    def test_one_operator_too_many(self):
        """The edit takes the last operator that stays as well, and says so."""
        found = inplace.without_reader

        def too_many(graph, wanted):
            gone = found(graph, wanted)
            return gone | {max(set(range(graph.count)) - gone)}

        with mock.patch.object(inplace, "without_reader", too_many), self.assertRaisesRegex(Refused, "was cut"):
            plan_edits(Container(self.at / "inside.litertlm")).sections

    def test_a_state_is_no_score(self):
        """The edit closes a state together with the scores, cuts what makes it, and says so."""

        def find(skim):
            call, closed = skim.signatures["prefill_16"], ("logits", "kv_cache_c_0")
            gone = inplace.without_reader(call.graph, {t for port, t in call.outputs if port not in closed})
            return {"prefill_16": Claim(gone=frozenset(gone), closed=closed)}

        with mock.patch.object(inplace, "EDITS", [inplace.EDITS[0]._replace(find=find)]), self.assertRaisesRegex(Refused, "only the scores"):
            plan_edits(Container(self.at / "inside.litertlm")).sections

    def test_a_state_that_is_not_given_back(self):
        """A prompt graph may write a state where it lies and name no output for it. Then no output shows what the cut would lose."""

        def not_given_back(name):
            def change(model):
                for s in model.signatureDefs:
                    for port in s.inputs + s.outputs:
                        port.name = name if port.name == b"kv_cache_c_0" else port.name
                    if s.signatureKey.startswith(b"prefill") or name != b"kv_cache_c_0":  # then not even `decode` tells that it is a state
                        port = next(o for o in s.outputs if o.name == name)
                        s.outputs.remove(port)
                        g = model.subgraphs[s.subgraphIndex]
                        g.outputs = np.array([t for t in g.outputs if t != port.tensorIndex], "<i4")

            return change

        for name in (b"kv_cache_c_0", b"rnn_state_0", b"memory"):
            weights_inside(self.at / "apart.litertlm", new := self.at / f"in_place.{name.decode()}.litertlm", not_given_back(name))
            with self.subTest(name), self.assertRaisesRegex(Refused, f"does not give back its input {name.decode()}, and"):
                plan_edits(Container(new))

    def test_a_state_in_another_shape(self):
        """The same where the state is reshaped first, by an operator that stays: 0 -> 1 in another shape -> 2, and the scores 4 from 2 and 3."""
        operators = [SimpleNamespace(inputs=i, outputs=o) for i, o in (([0, 5], [1]), ([1, 3], [2]), ([2, 3, -1], [4]))]
        graph = SimpleNamespace(operators=operators, shape=lambda t: [[1, 8], [2, 4], [2, 4], [1, 99], [1, 300], [2]][t])

        def lost(gone, name="kv_cache_c_0", outputs=(("logits", 4),)):
            return inplace.written_in_place(SimpleNamespace(graph=graph, inputs=[(name, 0), ("tokens", 3)], outputs=list(outputs)), gone)

        self.assertEqual(lost({1, 2}), "kv_cache_c_0")
        self.assertEqual(lost({2}), "kv_cache_c_0")
        self.assertEqual(lost({1, 2}, "memory"), "memory")
        self.assertIsNone(lost({1, 2}, "mask"))  # the runtime fills it for every call
        self.assertIsNone(lost({1, 2}, outputs=(("kv_cache_c_0", 2), ("logits", 4))))
        self.assertIsNone(lost(set()))

    def test_prompt_graphs_that_did_not_run(self):
        """The line names them. More in test_prompt_graphs.py."""
        path = self.at / "apart.litertlm"  # its prompt graphs take 16 and 4 tokens
        states = mock.Mock(side_effect=run_inplace.NoSuchOperator("The caches were not compared"))
        for prompts, graphs in (([3, 9], ["prefill_16"]), ([3, 35], [])):
            answers = mock.Mock(return_value={"what": "answers", "prompts": prompts, "passed": True})
            with self.subTest(prompts=prompts), mock.patch.object(run_inplace, "same_states", states), mock.patch.object(run_inplace, "same_answers", answers):
                line = run_inplace.run_both(path, path)["answers"]
                self.assertEqual((line["graphs_not_called"], "call prefill_16 on a CPU" in line["what"]), (graphs, bool(graphs)))

    def test_an_edit_that_adds(self):
        """An operator is cut and another takes its place, and nothing shows that it computes the same. See test_folded.py for those that do."""

        def find(skim):
            i = max(i for i, op in enumerate(skim.signatures["decode"].graph.operators) if op.name == "ADD")
            return {"decode": Claim(gone=frozenset({i}), added=frozenset({i}))}

        edit = inplace.EDITS[0]._replace(name="same", find=find, change=lambda model, claims: None, allowed=lambda old, claims: None)
        with mock.patch.object(inplace, "EDITS", [edit]), self.assertRaisesRegex(Refused, "nothing shows"):
            plan_edits(Container(self.at / "plain.litertlm")).sections

    def test_mixture_of_experts(self):
        """The one operator with a name of its own that may go: the runtime brings it along, and it keeps nothing."""

        def renamed(model):
            next(c for c in model.operatorCodes if c.customCode == b"somebodys_own").customCode = b"moe"

        weights_inside(self.at / "custom.litertlm", new := self.at / "moe.litertlm", renamed)
        plan, before = plan_edits(Container(new)), plan_edits(Container(self.at / "custom.litertlm"))
        cut = lambda p: p.operators["prefill_16"]["before"] - p.operators["prefill_16"]["after"]
        self.assertEqual((cut(before), cut(plan)), (2, 5))
        self.assertTrue(plan.report["not_counted"])
        plan.sections  # the proof looks at the operator itself

    def test_unknown_field(self):
        """A field of a newer format would be lost in the copy."""
        known = fields.schema

        def older(kind):
            count, names = known(kind)
            return (3, names) if kind == "Tensor" else (count, names)

        with mock.patch.object(fields, "schema", older), self.assertRaisesRegex(Refused, "does not know"):
            plan_edits(Container(self.at / "inside.litertlm")).sections

    def test_16_bits(self):
        """One note of the header changes, and nothing else; in a file whose prompts end at the caches already it is the only edit."""
        for name, cut in (("apart", True), ("plain", False)):
            with self.subTest(name):
                weights_inside(self.at / f"{name}.litertlm", old := self.at / f"{name}.fp32.litertlm", no_angles, {precision.NOTE: "fp32"})
                if cut:
                    scores, bits, asked = plan_edits(Container(old)).facts
                    self.assertRegex(scores, r"of all 16 tokens \(logits \[1, 16, \d+\], in decode \[1, 1, \d+\]\).* \d+ % of the multiplications \(with a cache of 64 tokens\)")
                    self.assertEqual(bits, precision.FACT)
                    self.assertIn("with --form products.fp16:", asked)
                else:
                    with self.assertRaisesRegex(NothingToEdit, precision.FACT):  # a fact, and no advice
                        plan_edits(Container(old))
                plan = plan_edits(Container(old), [precision.FORM])
                self.assertIn("Score the answers", plan.edits[-1]["warning"])
                self.assertEqual(len(plan.edits), 1 + cut)
                new = self.at / f"{name}.fp16.litertlm"
                write_sections(new, plan.sections, plan.container.system)
                self.assertTrue(plan.check(new)["passed"])
                self.assertEqual(find_decoder(Container(new)).items[precision.NOTE], "fp16")
                self.assertEqual(plan_of_pair(old, new).edits, plan.edits)
                self.assertTrue(plan_of_pair(old, new).check(new)["passed"])
                plan.notes = {}  # a note that changes without being asked for
                with self.assertRaisesRegex(Refused, "not described as in the old one"):
                    plan.check(new)

    def test_checked_only_on_a_gpu(self):
        """What a CPU can not show is not checked by a CPU, nor by a software driver for a GPU."""
        plain = plan_edits(Container(self.at / "apart.litertlm"))
        weights_inside(self.at / "apart.litertlm", old := self.at / "gpu.fp32.litertlm", no_angles, {precision.NOTE: "fp32"})
        plan = plan_edits(Container(old), [precision.FORM])
        both = {"states": {}, "answers": {}, "passed": True}
        with mock.patch("fast.run_inplace.run_both", lambda *_: dict(both)):
            for p, adapter, checked in ((plain, None, True), (plan, None, False), (plan, False, False), (plan, True, True)):
                with mock.patch("fast.check_answers.compare_answers", lambda *_: Line(True, "right", {"gpu": adapter})):
                    self.assertEqual(p.run("new", 1, gpu=adapter is not None)["checked"], checked)
            with mock.patch("fast.check_answers.compare_answers", lambda *_: Line(False, "nothing but !!!", {"gpu": True})):
                with self.assertRaisesRegex(Refused, "nothing but !!!"):
                    plan.run("new", 1, gpu=True)

    def test_gpu_only(self):
        import json
        import runpy
        from fast import check, check_answers

        old = self.at / "gpu_only.litertlm"
        weights_inside(self.at / "apart.litertlm", old, notes={"backend_constraint": "GPU"})
        parser = runpy.run_path(str(HERE.parent / "fast.py"))["arguments"]()
        self.enterContext(mock.patch.object(run_inplace, "same_answers", side_effect=AssertionError("CPU answers")))
        states = self.enterContext(mock.patch.object(run_inplace, "same_states", return_value={"passed": True, "what": "same"}))

        def ask(path, context, backend, threads, tasks, graphs):
            self.assertEqual(backend, "gpu")
            score = -1.0 if Path(path) == old else value
            return {"task": (True, "yes"), "chances": (True, [score])}, None, {"name": "GPU", "software": software}

        self.enterContext(mock.patch.object(check_answers, "_ask", ask))
        self.enterContext(mock.patch("fast.check_opens.check_opens", return_value=Line(None, "no GPU here", {})))
        for i, (option, software, value, code, suffix) in enumerate((
            ([], False, -1., 1, ".unchecked"), (["--no-gpu"], False, -1., 0, ""), (["--gpu"], True, -1., 1, ".unchecked"),
            (["--gpu"], False, -1., 0, ""), (["--gpu"], False, -2., 1, ".failed"),
        )):
            gpu, skipped = option == ["--gpu"], option == ["--no-gpu"]
            new = self.at / f"on_gpu{i}.litertlm"
            report = new.with_suffix(".json")
            a = parser.parse_args(["file", str(old), str(new), "--in-place", *option, "--json", str(report)])
            with self.subTest(option=option, software=software, value=value):
                states.reset_mock()
                self.assertEqual(a.run(a), code)
                states.assert_called_once()
                path = new.with_suffix(suffix + ".litertlm")
                self.assertTrue(path.exists())
                result = check.test_report(old, path, gpu=gpu, no_gpu=skipped, tell=lambda _: None)
                self.assertEqual(states.call_count, 2)
                self.assertEqual((result["exit"], result["finished"]), (code, suffix != ".unchecked"))
                if suffix == ".unchecked":
                    for test in (json.loads(report.read_text())["test"], result):
                        self.assertEqual(test | check.GPU_PENDING, test)

    def test_accumulation_in_place(self):
        from test_file import fast
        from fast.plans import plan_for

        plain = self.at / "plain-for-accumulation.litertlm"
        tiny_file.write_tiny_file(plain, cache=2048, prompts=(256, 16))
        source = self.at / "fast-for-accumulation.litertlm"
        plan_for(plain).write(source)
        base = Container(source)
        decoder = find_decoder(base)
        for i, note in enumerate(("fp32", "fp16", None)):
            with self.subTest(note=note):
                old = self.at / f"accumulation-{i}.litertlm"
                new = self.at / f"sums-{i}.litertlm"
                parts = [(s.number, s.items | ({precision.NOTE: note} if s is decoder and note else {}), base.data(s)) for s in base.sections]
                write_sections(old, parts, base.system)
                run = ("--no-test",) if note else ()
                code, text = fast("file", old, new, "--in-place", "--form", precision.ACCUM, "--threads", 1, *run)
                unchecked = new.with_suffix(".unchecked.litertlm")
                self.assertEqual((code, unchecked.exists(), new.exists()), (1, True, False), text)
                self.assertIn("unchecked GPU verification is incomplete", text)
                self.assertIn("runtime   LiteRT-LM 0.21.0 or later", text)
                container = Container(unchecked)
                self.assertEqual(oldest_runtime(container), "0.21.0")
                self.assertEqual(find_decoder(container).items[precision.NOTE], "fp16_fp32_accum")
                pair = plan_of_pair(old, unchecked)
                self.assertTrue(pair.check(unchecked)["passed"])
                self.assertFalse(pair.lifts)
                self.assertTrue(pair.needs_gpu)
        code, text = fast("test", old, unchecked, "--threads", 1)
        self.assertEqual(code, 1, text)
        self.assertIn("CPU checks cannot verify this edit on a GPU", text)
        self.assertIn("--gpu", text)

    def test_no_16_bits(self):
        def large(model):
            no_angles(model)
            g = next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey == b"decode")
            op = next(o for o in g.operators if model.operatorCodes[o.opcodeIndex].builtinCode == OP.ADD)
            t, b = copy.copy(g.tensors[op.inputs[0]]), tfl.BufferT()
            b.data = np.frombuffer(np.float32(-1e30).tobytes(), "u1")
            model.buffers.append(b)
            t.name, t.shape, t.shapeSignature, t.buffer = b"hidden", np.array([1], "i4"), None, len(model.buffers) - 1
            g.tensors.append(t)
            op.inputs = np.array([op.inputs[0], len(g.tensors) - 1], "i4")

        def float_positions(model):
            no_angles(model)
            for o in (o for g in model.subgraphs for o in g.operators if o.builtinOptions2 is not None and o.builtinOptions2.name == LAYER):
                o.builtinOptions2.name = b"odml.rope"  # its second input is a state, in floats

        cases = [(None, no_angles, "does not ask for 32-bit"), ("fp16", no_angles, "already"), ("fp32_fp16", no_angles, "mixture")]
        cases += [("fp32", large, "-1e.30 .* becomes infinite"), ("fp32", float_positions, "into floats before"), ("fp32", lambda model: None, "computes angles itself")]
        for note, change, sentence in cases:
            with self.subTest(sentence):
                new = self.at / "no_half.litertlm"
                weights_inside(self.at / "apart.litertlm", new, change, {precision.NOTE: note} if note else {})
                with self.assertRaisesRegex(Refused, sentence):
                    plan_edits(Container(new), [precision.FORM])
                if note in ("fp32", "fp32_fp16"):
                    with self.assertRaisesRegex(Refused, sentence):
                        plan_edits(Container(new), [precision.ACCUM])
                self.assertEqual(precision.FACT in plan_edits(Container(new)).facts, note == "fp32")

    def test_what_a_copy_would_break(self):
        """Two things that name a place or an operator by its number, which an edit changes."""

        def note(model):
            m = tfl.MetadataT()
            m.name, m.buffer = b"model_control_dependencies", len(model.buffers)
            model.buffers.append(tfl.BufferT())
            model.buffers[-1].data = np.ones(4, "u1")
            model.metadata = [*(model.metadata or []), m]

        def options(model):
            op = model.subgraphs[0].operators[0]
            op.largeCustomOptionsOffset, op.largeCustomOptionsSize = 4096, 16

        for change, sentence in ((note, "model_control_dependencies"), (options, "behind the tables")):
            with self.subTest(sentence):
                weights_inside(self.at / "custom.litertlm", new := self.at / "odd.litertlm", change)
                with self.assertRaisesRegex(Refused, sentence):
                    plan_edits(Container(new)).sections

    def test_damaged_file(self):
        """A byte that changes after writing is seen, in the graph and in the weights."""
        plan, new = self.edited("apart")
        good = new.read_bytes()
        for section in Container(new).sections[-2:]:
            data = bytearray(good)
            data[(section.begin + section.end) // 2] ^= 1
            new.write_bytes(data)
            with self.assertRaises(Exception) as caught:
                plan.check(new)
            self.assertIn("sha256", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
