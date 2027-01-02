"""products.fp16 for a file whose graph stays as it is: which products, the proof, and what a broken file looks like."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_file import fast
from test_inplace import OddDecoder, weights_inside
from test_linear import HIDDEN, SpelledOut
from test_precision import changed, small

from fast import check_half, half_places, largest, plans, precision, regraph
from fast.check_file import File
from fast.container import Container
from fast.errors import Refused, Unusable
from fast.inplace import find_decoder, plan_edits, plan_of_pair
from fast.old_graph import Model
from fast.pack import write_sections
from fast.sixteen_read import vocabulary
from fast.skim import Skim

F16, F32 = half_places.HALF, half_places.FLOAT
CAST, PRODUCT = half_places.OP.CAST, half_places.OP.FULLY_CONNECTED


def skim(path):
    container = Container(path)
    return Skim(Model(container.source, find_decoder(container).begin))


def every(value, **more):
    """A reading in which all values are the same, but for the matrices in `more`, which go by the end of their name."""
    def read(path, threads, *, opened=None):
        found = largest.products(skim(path))
        return {key: (value, next((v for end, v in more.items() if m.name.endswith(end.replace("_", "."))), value)) for key, m in found.items()}, 7, set()

    return patch.object(largest, "read", read)


class HalfPlaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.source, cls.old, cls.new = (str(cls.folder / f"{n}.litertlm") for n in ("source", "old", "new"))
        tiny_file.write_tiny_file(cls.source, cache=256, prompts=(64,))
        weights_inside(cls.source, cls.old, lambda _: None, {precision.NOTE: "fp32"})
        cls.plan = cls.written(cls.old, cls.new, None)

    @staticmethod
    def written(old, new, reading):
        with reading or patch.object(half_places, "ROOM", half_places.ROOM):
            plan = plan_edits(Container(old), [half_places.FORM], threads=2)
        write_sections(new, [(k, n, lambda d=d: d if isinstance(d, list) else [d]) for k, n, d in plan.sections], plan.container.system)
        return plan

    def products(self, path, name="decode"):
        """[(name of the matrix, whether its product runs in 16 bits)]"""
        g = skim(path).signatures[name].graph
        return [(g._tensors[op.inputs[1]].text(3), g.kind(op.inputs[0]) == F16) for op in g.operators if op.code == largest.PRODUCT]

    def test_the_whole_way(self):
        """The decoder itself is run for the values. All products but the one with the scores change, and without the CASTs the graph is the old one."""
        choice = self.plan.choice
        self.assertTrue(0 < choice.top < half_places.LINE and choice.tokens > 256 and not choice.large and not choice.small)
        for name in ("decode", "prefill_64"):
            found = self.products(self.new, name)
            self.assertEqual([n for n, half in found if not half], [n for n, _ in found if n.endswith("head")])
            self.assertFalse(any(half for _, half in self.products(self.old, name)))
        self.assertTrue(self.plan.check(self.new)["passed"])
        self.assertTrue(plan_of_pair(self.old, self.new).check(self.new)["passed"])
        items = find_decoder(Container(self.new)).items
        self.assertEqual({k: items.get(k) for k in (precision.NOTE, *half_places.HEADER)}, {precision.NOTE: "fp32", **half_places.HEADER})
        file = File(self.new)
        self.assertIsNone(check_half.fault(file))
        kinds = lambda f: [[(f.decoder.name(op), *map(int, op.inputs), *map(int, op.outputs)) for op in sub.operators] for sub in f.decoder.model.subgraphs]
        self.assertEqual(kinds(check_half.for_cpu(file)), kinds(File(self.old)))

    def test_the_probe_reads_the_file_that_was_opened(self):
        old, other, held = (self.folder / f"{name}.litertlm" for name in ("before-probe", "other", "held"))
        old.write_bytes(Path(self.old).read_bytes())
        other.write_bytes(Path(self.old).read_bytes())
        from fast import check_stopped

        run = check_stopped.run_checked

        def replaced(*args, **kwargs):
            old.rename(held)
            other.rename(old)
            try:
                return run(*args, **kwargs)
            finally:
                old.rename(other)
                held.rename(old)

        box = Container(old)
        with patch.object(check_stopped, "run_checked", replaced), self.assertRaisesRegex(Refused, "file changed"):
            plan_edits(box, [half_places.FORM], threads=1)

    def test_values_decide_by_kind(self):
        """One matrix over the line keeps the same matrix of every layer in 32 bits, and nothing else."""
        for value, stays in ((26201., False), (26202., True), (float("inf"), True), (float("nan"), True)):
            with self.subTest(value=value):
                plan = self.written(self.old, new := str(self.folder / f"{value}.litertlm"), every(1., **{"1_down": value}))
                wide = [n for n, half in self.products(new) if not half]
                self.assertEqual(sorted(n.rpartition(".")[2] for n in wide), ["down", "down", "head"] if stays else ["head"], wide)
                self.assertEqual(len(plan.choice.large), stays)
                self.assertTrue(plan_of_pair(self.old, new).check(new)["passed"])

    def test_offered_where_a_scale_allows_it(self):
        """A file on this machine is asked for its scales before the form is offered. Of a file behind an address only the header is known."""
        def low(model):
            for g in model.subgraphs:
                for t in g.tensors:
                    if t.quantization is not None and t.quantization.scale is not None:
                        t.quantization.scale = t.quantization.scale * 2.0**-20

        weights_inside(self.source, path := str(self.folder / "low.litertlm"), low, {precision.NOTE: "fp32"})
        for file, here in ((self.old, True), (path, False)):
            container = Container(file)
            self.assertEqual(half_places.possible(skim(file), container, find_decoder(container)), here)
            self.assertTrue(half_places.possible(skim(file)))

    def test_not_offered_for_linear_attention(self):
        s = skim(self.old)
        self.assertTrue(half_places.possible(s))
        s.signatures["decode"].graph.operators.append(SimpleNamespace(name="custom operator gated_delta_update", code="CUSTOM", inputs=[], outputs=[]))
        self.assertFalse(half_places.possible(s))

    def test_scales_decide_by_matrix(self):
        """`small` gives one row of one matrix a scale of 2^-16, and a row of zeros a smaller one."""
        small(source := str(self.folder / "s.litertlm"))
        changed(source, old := str(self.folder / "so.litertlm"), lambda *_: False, "fp32")
        plan = self.written(old, new := str(self.folder / "sn.litertlm"), every(1.))
        self.assertEqual(plan.choice.small, 1)
        wide = [n for n, half in self.products(new) if not half]
        self.assertEqual(len(wide), 2, wide)  # that one and the one with the scores
        self.assertIn("a scale below 2^-14", " ".join(plan.facts))

    def test_a_value_goes_by_shape(self):
        m = lambda name, *shape: largest.Matrix(name, shape, 9, {})
        found = {0: m("layers.0.down", 8, 4), 1: m("block.1.down_proj", 8, 4), 2: m("layers.0.up", 4, 8)}
        peaks = {0: (1., 2.), 1: (1., 40000.), 2: (3., 4.)}
        self.assertEqual(half_places.over_the_line(found, peaks), {(8, 4): 40000.})
        self.assertEqual(half_places.over_the_line(found, peaks | {2: (float("nan"), 4.)})[4, 8], float("inf"))

    def graph(self, model, name):
        return next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey.decode() == name)

    def product(self, model, name, end):
        """(the graph, the number of the operator) of the product with a matrix."""
        g = self.graph(model, name)
        return g, next(i for i, op in enumerate(g.operators) if model.operatorCodes[op.opcodeIndex].builtinCode == PRODUCT and g.tensors[op.inputs[1]].name.decode().endswith(end))

    def old_file(self, name, change):
        weights_inside(self.source, path := str(self.folder / f"{name}.litertlm"), change, {precision.NOTE: "fp32"})
        return path

    def test_a_value_of_one_graph(self):
        """A bias in `decode` alone is read there, and so is what is no number."""
        for value in (80000., float("nan")):
            def bias(model):
                g, i = self.product(model, "decode", "0.down")
                size = int(g.tensors[g.operators[i].outputs[0]].shape[-1])
                model.buffers.append(half_places.filled(half_places.tfl.BufferT(), data=np.array([value] + [0.] * (size - 1), "<f4").view("u1")))
                g.tensors.append(half_places.filled(half_places.tfl.TensorT(), shape=np.array([size], "<i4"), type=F32, buffer=len(model.buffers) - 1, name=b"bias", hasRank=True))
                g.operators[i].inputs = np.array([*g.operators[i].inputs[:2], len(g.tensors) - 1], "<i4")

            with self.subTest(value):
                old = self.old_file(f"bias_{value}", bias)
                self.assertIn("decode", largest.used_graphs(s := skim(old), largest.products(s))[2])
                found = largest.products(skim(old))
                peaks, *_ = largest.read(old, 2)
                top = {found[key].name.partition(".")[2]: max(v, key=lambda x: float("inf") if x != x else x) for key, v in peaks.items() if found[key].name.startswith("0.")}
                self.assertTrue(top["down"] != top["down"] if value != value else top["down"] > 79000, top)

    def test_a_graph_with_its_own_scales(self):
        def high(model, kind):
            g, i = self.product(model, "prefill_8", "0.down")
            q = g.tensors[g.operators[i].inputs[1]].quantization
            q.scale = q.scale.copy()
            q.scale[0] = 1000
            return True

        tiny_file.write_tiny_file(source := self.folder / "both.litertlm", cache=256, prompts=(64, 8))
        changed(source, old := self.folder / "high.litertlm", high, "fp32")
        plan = plan_edits(Container(old), [half_places.FORM], threads=1)
        self.assertTrue(any(value > precision.LARGEST for value, _, _ in plan.choice.large))

    def test_scales_of_one_graph(self):
        def low(model):
            g, i = self.product(model, "decode", "0.down")
            q = g.tensors[g.operators[i].inputs[1]].quantization
            q.scale = np.where(np.arange(len(q.scale)) == 1, np.float32(2.0**-16), q.scale)

        old = self.old_file("low", low)
        plan = self.written(old, new := str(self.folder / "lown.litertlm"), every(1.))
        self.assertEqual(plan.choice.small, 1)
        with patch.object(half_places, "small_scales", lambda *_: set()):  # somebody else's file, written without this rule
            self.written(old, wrong := str(self.folder / "lowx.litertlm"), every(1.))
        self.assertTrue(plan_of_pair(old, new).check(new)["passed"])
        self.assertIsNone(check_half.fault(File(new)))
        self.assertIn("a scale below", check_half.fault(File(wrong)).sentence)
        # The same feature matrix can have as many rows as the vocabulary.
        s = skim(wrong)
        call = s.signatures["decode"]
        g, logits = call.graph, dict(call.outputs)["logits"]
        shape = g.shape
        rows = next(shape(op.inputs[1])[0] for op in g.operators if op.code == largest.PRODUCT and g._tensors[op.inputs[1]].text(3) == "0.down")
        g.shape = lambda t: [1, rows] if t == logits else shape(t)
        container = Container(wrong)
        self.assertIn("a scale below", half_places.broken(container, find_decoder(container), s) or "")
        code, words = fast("test", old, wrong)
        self.assertNotEqual(code, 0, words)
        self.assertIn("a scale below", words)

    def test_choice_by_rank(self):
        from fast import choice, graph
        from fast.container import Source

        model = graph.Model()
        g = model.graph("decode")
        x = g.tensor([1, 1, 4])
        scores = g.linear(x, g.constant(np.ones((9, 4)), [9, 4]))
        _, ids = choice.by_rank(g, g.softmax(scores), 9, 8)
        model.signature(g, {"x": x}, {"experts": ids})
        s = Skim(Model(Source(model.serialize())))
        self.assertEqual(largest.choosers(s, s.signatures["decode"]), {0})

    def test_choice_through_composites(self):
        def op(name, inputs, output, body=None):
            return SimpleNamespace(code=name if body is None else "STABLEHLO_COMPOSITE", name=name, inputs=inputs, outputs=[output], body=body)

        def scores(name, inputs):
            ops = [op(largest.PRODUCT, [0, 1], 3), op(largest.PRODUCT, [0, 2], 4), op("ADD", [4, 1], 5),
                   op(name, inputs, 6, 0), op("TOPK_V2", [6, 1], 7)]
            call = SimpleNamespace(graph=SimpleNamespace(operators=ops), outputs=[("choice", 7)])
            return largest.choosers(None, call)

        for name in ("odml.rms_norm", "another.norm"):
            with self.subTest(name=name):
                self.assertEqual(scores(name, [3, 5]), {0, 1})
        for name in ("odml.sdpa_transposed", "odml.sparse_sdpa_transposed", "odml.sdpa", "odml.scaled_dot_product_attention",
                     "odml.runtime_bmm", "odml.fused_sdpa_cache_update"):
            with self.subTest(name=name):
                self.assertFalse(scores(name, [3, 1, 2]))

    def test_scores_stay_in_32_bits(self):
        """The head, and a router: a product whose result goes into the choice of the largest."""
        s = skim(self.old)
        g = s.signatures["decode"].graph
        self.assertEqual([g._tensors[g.operators[i].inputs[1]].text(3) for i in largest.choosers(s, s.signatures["decode"])], ["head"])

        def router(model):
            codes, tfl = model.operatorCodes, half_places.tfl
            codes.append(half_places.filled(tfl.OperatorCodeT(), builtinCode=half_places.OP.ABS, deprecatedBuiltinCode=half_places.OP.ABS, version=1))
            codes.append(half_places.filled(tfl.OperatorCodeT(), builtinCode=half_places.OP.TOPK_V2, deprecatedBuiltinCode=half_places.OP.TOPK_V2, version=1))
            model.buffers.append(half_places.filled(tfl.BufferT(), data=np.array([2], "<i4").view("u1")))
            for name in ("decode", "prefill_64"):  # in this file each graph has a copy of its matrices
                g, i = self.product(model, name, "1.up")
                tensor = lambda shape, kind, buffer=0: g.tensors.append(half_places.filled(tfl.TensorT(), shape=np.array(shape, "<i4"), type=kind, buffer=buffer, name=b"k", hasRank=True)) or len(g.tensors) - 1
                y = int(g.operators[i].outputs[0])
                rows = [*map(int, g.tensors[y].shape[:-1]), 2]
                op = half_places.filled(tfl.OperatorT(), opcodeIndex=len(codes) - 1, inputs=np.array([y, tensor([1], tfl.TensorType.INT32, len(model.buffers) - 1)], "<i4"),
                                        outputs=np.array([tensor(rows, F32), tensor(rows, tfl.TensorType.INT32)], "<i4"))
                g.operators.insert(i + 1, op)
                if read:  # somebody needs the choice
                    g.operators.insert(i + 2, half_places.filled(tfl.OperatorT(), opcodeIndex=len(codes) - 2, inputs=op.outputs[:1], outputs=np.array([tensor(rows, F32)], "<i4")))

        def normed(model):  # a norm stands between the router and the choice
            router(model)
            tfl, codes = half_places.tfl, model.operatorCodes
            codes.append(half_places.filled(tfl.OperatorCodeT(), builtinCode=half_places.OP.STABLEHLO_COMPOSITE, deprecatedBuiltinCode=127, version=1))
            body = next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey == b"decode")
            for name in ("decode", "prefill_64"):
                g, i = self.product(model, name, "1.up")
                y = int(g.operators[i].outputs[0])
                g.tensors.append(copy.copy(g.tensors[y]))
                options = half_places.filled(tfl.StableHLOCompositeOptionsT(), name=b"odml.rms_norm", decompositionSubgraphIndex=body)
                g.operators.insert(i + 1, half_places.filled(tfl.OperatorT(), opcodeIndex=len(codes) - 1, inputs=np.array([y], "<i4"), outputs=np.array([len(g.tensors) - 1], "<i4"),
                                                             builtinOptions2Type=tfl.BuiltinOptions2.StableHLOCompositeOptions, builtinOptions2=options))
                topk = next(op for op in g.operators[i + 2:] if op.opcodeIndex == len(codes) - 2)
                topk.inputs = np.array([len(g.tensors) - 1, topk.inputs[1]], "<i4")

        read = False
        self.assertEqual(len(largest.products(skim(self.old_file("unread", router)))), len(largest.products(s)))
        read = True
        names = lambda path: {m.name for m in largest.products(skim(path)).values()}
        self.assertEqual(names(self.old) - names(old := self.old_file("router", router)), {"1.up"})
        self.assertEqual(names(self.old) - names(self.old_file("normed", normed)), {"1.up"})
        with patch.object(largest, "choosers", lambda *_: set()):
            self.written(old, wrong := str(self.folder / "routerx.litertlm"), every(1.))
        self.assertIn("scores tokens or experts", check_half.fault(File(wrong)).sentence)
        self.assertEqual(len(largest._products(skim(self.old))[1]), 1)  # the head of the one graph that has it

    def test_beside_joined_operators(self):
        """Another edit joins products in the same graph, so the order of the rest is another one. One of the matrices is read twice."""
        source, old, new = (str(self.folder / f"joined_{n}.litertlm") for n in ("source", "old", "new"))
        with patch.object(tiny_file, "_Decoder", SpelledOut):
            tiny_file.write_tiny_file(source, hidden=HIDDEN, cache=2048, prompts=(256, 16))
        weights_inside(source, old, lambda _: None, {precision.NOTE: "fp32"})
        with every(0., **{"0_out": 1.}):
            plan = plan_edits(Container(old), ["linear_attention.block", half_places.FORM], threads=2)
        write_sections(new, [(k, n, lambda d=d: d if isinstance(d, list) else [d]) for k, n, d in plan.sections], plan.container.system)
        self.assertEqual({n for n, half in self.products(new) if half}, {"0.out"})
        self.assertTrue(plan_of_pair(old, new).check(new)["passed"])

    def test_a_product_behind_a_product(self):
        """The result of the first is the input of the second, and the buffer of a computed value may have any number if it is empty."""
        def two(model):
            for name in ("decode", "prefill_64"):
                g, i = self.product(model, name, "0.down")
                _, q = self.product(model, name, "0.q")
                y = int(g.operators[i].outputs[0])
                g.tensors.append(z := copy.copy(g.tensors[y]))
                z.name = b"z"
                for op in g.operators[i + 1:]:
                    op.inputs = np.where(np.array(op.inputs) == y, len(g.tensors) - 1, op.inputs).astype("<i4")
                second = copy.copy(g.operators[q])
                second.inputs, second.outputs = np.array([y, g.operators[q].inputs[1], -1], "<i4"), np.array([len(g.tensors) - 1], "<i4")
                g.operators.insert(i + 1, second)
                model.buffers.append(half_places.tfl.BufferT())
                g.tensors[y].buffer = len(model.buffers) - 1

        old = self.old_file("two", two)
        plan = self.written(old, new := str(self.folder / "twon.litertlm"), every(1.))
        self.assertTrue(plan.check(new)["passed"])
        self.assertTrue(plan_of_pair(old, new).check(new)["passed"])
        file = File(new)
        self.assertIsNone(check_half.fault(file))
        kinds = lambda f: [[f.decoder.name(op) for op in sub.operators] for sub in f.decoder.model.subgraphs]
        self.assertEqual(kinds(check_half.for_cpu(file)), kinds(File(old)))

    def test_no_model_is_left_behind(self):
        """The folder belongs to the process that waits, so it goes when the reader is stopped."""
        seen = []

        def stopped(_, call, **more):
            seen.append(Path(call[-1]))
            self.assertTrue(seen[0].is_dir())
            raise KeyboardInterrupt

        with patch("fast.check_stopped.run_checked", stopped), self.assertRaises(KeyboardInterrupt):
            largest.read(self.old, 1)
        self.assertFalse(seen[0].exists())

    def test_with_the_cut_prompt(self):
        """Products behind the last cache of a prompt graph go away, and none of them gets a CAST."""
        with patch.object(tiny_file, "_Decoder", OddDecoder):
            tiny_file.write_tiny_file(source := str(self.folder / "c.litertlm"), cache=256, prompts=(64,))
        weights_inside(source, old := str(self.folder / "co.litertlm"), lambda _: None, {precision.NOTE: "fp32"})
        plan = self.written(old, new := str(self.folder / "cn.litertlm"), every(1.))
        self.assertEqual([e["name"] for e in plan.edits], ["prompt_end", "half_products"])
        self.assertLess(len(self.products(new, "prefill_64")), len(self.products(old, "prefill_64")))
        self.assertTrue(plan_of_pair(old, new).check(new)["passed"])

    def test_broken_files(self):
        def first(model, kind, skip=0):
            g = next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey == b"decode")
            return g, [op for op in g.operators if model.operatorCodes[op.opcodeIndex].builtinCode == kind]

        def other_source(model, _):  # a product reads the cast of another tensor
            g, ops = first(model, PRODUCT)
            half = [op for op in ops if g.tensors[op.inputs[0]].type == F16]
            other = next(op for op in half if op.inputs[0] != half[0].inputs[0] and (g.tensors[op.inputs[0]].shape == g.tensors[half[0].inputs[0]].shape).all())
            a, b = np.array(half[0].inputs), np.array(other.inputs)
            a[0], b[0] = b[0], a[0]
            half[0].inputs, other.inputs = a, b
            return True

        def other_result(model, _):  # two results change places
            g, ops = first(model, CAST)
            back = [op for op in ops if g.tensors[op.inputs[0]].type == F16]
            a = back[0]
            b = next(op for op in back[1:] if (g.tensors[op.inputs[0]].shape == g.tensors[a.inputs[0]].shape).all())
            a.inputs, b.inputs = b.inputs, a.inputs
            return True

        def integer_cast(model, _):  # the cast says another type than its result has
            g, ops = first(model, CAST)
            next(op for op in ops if g.tensors[op.inputs[0]].type == F16).builtinOptions.outDataType = F16
            return True

        def one_back(model, _):  # a result stays in 16 bits for the operator behind it
            g, ops = first(model, CAST)
            op = next(op for op in ops if g.tensors[op.inputs[0]].type == F16)
            g.tensors[op.outputs[0]].type = F16
            return True

        def scale(model, _):
            g, ops = first(model, PRODUCT)
            q = g.tensors[ops[0].inputs[1]].quantization
            q.scale = np.array(q.scale) * np.float32(1.01)
            return True

        def unknown_version(model, _):
            next(c for c in model.operatorCodes if c.builtinCode == CAST).version = 999
            return True

        def no_cast(model, _):  # the header stays, and the products do not
            for g in model.subgraphs:
                for x in g.tensors:
                    x.type = F32 if x.type == F16 else x.type
            return True

        def two_makers(model, _):
            g, ops = first(model, CAST)
            g.operators.insert(g.operators.index(ops[0]), copy.copy(ops[0]))
            return True

        def two_results(model, _):  # a cast with a second result that somebody reads
            g, ops = first(model, CAST)
            op = next(op for op in ops if g.tensors[op.inputs[0]].type == F16)
            g.tensors.append(copy.copy(g.tensors[op.outputs[0]]))
            op.outputs = np.array([op.outputs[0], len(g.tensors) - 1], "<i4")
            return True

        for fault in (no_cast, two_makers, two_results):
            with self.subTest(fault.__name__):
                changed(self.new, wrong := str(self.folder / f"alone_{fault.__name__}.litertlm"), fault)
                self.assertFalse(check_half.fault(File(wrong)).passed)

        for fault in (other_source, other_result, integer_cast, one_back, scale, unknown_version, two_makers):
            with self.subTest(fault.__name__):
                changed(self.new, wrong := str(self.folder / f"{fault.__name__}.litertlm"), fault)
                with self.assertRaises(Refused):
                    self.plan.check(wrong)
                try:
                    told = plan_of_pair(self.old, wrong).check(wrong)["passed"]
                except Refused:
                    told = False
                self.assertFalse(told)

    def test_the_header_belongs_to_it(self):
        """The same graph without the note would be taken for a file that a CPU may run."""
        c = Container(self.new)
        for gone in (precision.NOTE, *half_places.HEADER):
            parts = [(s.number, {k: v for k, v in s.items.items() if k not in ("sha256", gone)}, lambda s=s: [c.data(s)]) for s in c.sections]
            write_sections(wrong := str(self.folder / f"no_{gone}.litertlm"), parts, c.system, c.version)
            with self.subTest(gone), self.assertRaises(Refused):
                self.plan.check(wrong)

    def test_refusals(self):
        for forms in ([half_places.FORM, precision.FORM], [half_places.FORM, precision.ACCUM]):
            with self.subTest(forms), every(1.), self.assertRaises(Refused):
                plan_edits(Container(self.old), forms)
        with every(1.), self.assertRaisesRegex(Refused, "in 16 bits already"):
            plan_edits(Container(self.new), [half_places.FORM])
        with every(1.), self.assertRaisesRegex(Unusable, "omit --path cpu"):
            plan_edits(Container(self.old), [half_places.FORM], path="cpu")
        weights_inside(self.source, plain := str(self.folder / "plain.litertlm"))
        with every(1.), self.assertRaisesRegex(Refused, "asks a GPU for 32-bit numbers"):
            plan_edits(Container(plain), [half_places.FORM])
        with every(40000.), self.assertRaisesRegex(Refused, "too large"):
            plan_edits(Container(self.old), [half_places.FORM])

    def test_the_graphs_that_are_read(self):
        """Whole texts go through the long prompt graph and beginnings through the short one. Each is put first in its copy, and that changes no value."""
        tiny_file.write_tiny_file(path := str(self.folder / "two.litertlm"), cache=256, prompts=(64, 16))
        self.assertEqual(largest.used_graphs(s := skim(path), largest.products(s)), ("prefill_64", "prefill_16", {"prefill_64": 64, "prefill_16": 16, "decode": 1}, set()))
        whole, short, used, _ = largest.used_graphs(s := skim(self.old), found := largest.products(s))  # here a matrix is in `decode` alone
        self.assertEqual((whole, short, used), ("prefill_64", "prefill_64", {"prefill_64": 64, "decode": 1}))
        self.assertTrue(any(m.places.keys() == {"decode"} for m in found.values()))
        told, calls, now, run, put_first, written = [], [], {}, largest.run, largest.put_first, regraph.written

        def moved(model, name):
            now.update(first=next(s.signatureKey.decode() for s in model.signatureDefs if s.subgraphIndex == 0), name=name)
            put_first(model, name)

        def both(model, places):  # the same graphs in their old order, too
            put_first(model, now["first"])
            (self.folder / f"{now['name']}.tflite").write_bytes(b"".join(written(model, places)))
            put_first(model, now["name"])
            return written(model, places)

        def compared(interpreter, into, inputs):
            states = {n: interpreter.tensor(i)().copy() for n, i in into.items() if n not in inputs}
            run(interpreter, into, inputs)
            outputs = interpreter.get_signature_runner(now["name"]).get_output_details()
            calls.append((now["name"], len(told), inputs | states, {n: interpreter.get_tensor(d["index"]) for n, d in outputs.items()}))

        with patch.object(largest, "put_first", moved), patch.object(regraph, "written", both), patch.object(largest, "run", compared):
            largest.measure(path, 1, self.folder, told.append)
        self.assertTrue(all(min(row[-2:]) > 0 for row in told[-1]["peaks"]))
        self.assertEqual(sum(inputs["tokens"].size for *_, inputs, _ in calls), told[-1]["tokens"])
        from ai_edge_litert.interpreter import Interpreter

        for name in ("prefill_64", "prefill_16", "decode"):
            runner = Interpreter(model_path=str(self.folder / f"{name}.tflite"), num_threads=1).get_signature_runner(name)
            before = None, {}
            for _, text, inputs, got in (x for x in calls if x[0] == name):
                for n in before[1].keys() & inputs.keys() if before[0] == text else ():  # the state is the one that the call before it gave
                    np.testing.assert_array_equal(inputs[n], before[1][n])
                wanted = runner(**inputs)
                self.assertEqual(wanted.keys(), got.keys())
                self.assertIn(largest.OUTPUT, wanted)
                for n, value in wanted.items():
                    np.testing.assert_allclose(got[n], value, rtol=.02, atol=0 if n == largest.OUTPUT else .01 * np.abs(value).max(), err_msg=f"{name} {n}")
                before = text, got

    def read(self, path):
        """(the lines of a reading in this process, {(name, shape): (into, out of)})"""
        told, found = [], largest.products(skim(path))
        largest.measure(path, 2, self.folder, told.append)
        return told, {(found[tuple(key)].name, found[tuple(key)].shape): (x, y) for *key, x, y in told[-1]["peaks"]}

    def test_every_prompt_graph_is_read(self):
        """The matrices are the same in all graphs, and one graph scales them in its own way."""
        tiny_file.write_tiny_file(source := str(self.folder / "three.litertlm"), cache=256, prompts=(128, 64, 16))

        def one_store(model):  # `weights_inside` gives every graph its own copy of a matrix
            first = {}
            for t in (t for g in model.subgraphs for t in g.tensors if t.type in largest.WEIGHTS and t.buffer):
                t.buffer = first.setdefault(t.name, t.buffer)

        def scales(model):
            one_store(model)
            g, i = self.product(model, "prefill_64", "0.down")
            t = int(g.operators[i].inputs[1])
            g.tensors[t] = copy.copy(g.tensors[t])
            g.tensors[t].quantization = copy.copy(g.tensors[t].quantization)
            g.tensors[t].quantization.scale = np.asarray(g.tensors[t].quantization.scale) * 8

        def before(model):  # a stored factor in front of it
            one_store(model)
            g = self.graph(model, "prefill_64")
            stored = [t for op in g.operators if model.operatorCodes[op.opcodeIndex].builtinCode == half_places.OP.MUL for t in op.inputs
                      if g.tensors[t].type == F32 and model.buffers[g.tensors[t].buffer].data is not None and len(model.buffers[g.tensors[t].buffer].data)]
            data = np.array(model.buffers[g.tensors[stored[0]].buffer].data, "u1").view("<f4") * 8
            model.buffers.append(half_places.filled(half_places.tfl.BufferT(), data=data.view("u1")))
            g.tensors[stored[0]] = copy.copy(g.tensors[stored[0]])
            g.tensors[stored[0]].buffer = len(model.buffers) - 1

        peaks = {}
        for name, change in (("none", one_store), ("scales", scales), ("before", before)):
            with self.subTest(name):
                weights_inside(source, path := str(self.folder / f"three_{name}.litertlm"), change, {precision.NOTE: "fp32"})
                whole, short, graphs, hidden = largest.used_graphs(s := skim(path), largest.products(s))
                self.assertEqual((whole, short, list(graphs), hidden), ("prefill_128", "prefill_16", ["prefill_128", "prefill_64", "prefill_16", "decode"], set()))
                peaks[name] = self.read(path)[1]
        key = next(k for k in peaks["none"] if k[0].endswith("0.down"))
        self.assertGreater(peaks["scales"][key][1], 4 * peaks["none"][key][1])

    def test_a_graph_that_is_not_read(self):
        """Its matrices are told, and their products stay in 32 bits."""
        def renamed(model):
            next(s for s in model.signatureDefs if s.signatureKey == b"prefill_64").signatureKey = b"verify_64"

        found = largest.products(s := skim(self.old_file("verify", renamed)))
        *_, used, hidden = largest.used_graphs(s, found)
        self.assertEqual((list(used), hidden), (["decode"], {key for key, m in found.items() if "verify_64" in m.places}))
        self.assertTrue(hidden)

    def test_a_prompt_graph_of_one_token(self):
        """It takes the whole texts all the same."""
        tiny_file.write_tiny_file(path := str(self.folder / "one.litertlm"), cache=64, prompts=(1,))
        self.assertEqual(largest.used_graphs(s := skim(path), largest.products(s))[0], "prefill_1")
        self.assertEqual(max(line["read"] for line in self.read(path)[0] if "read" in line), 64)

    def test_the_end_of_a_text(self):
        """`decode` reads what the calls of the prompt graph leave over, and no token is lost where one text ends and the next begins."""
        tiny_file.write_tiny_file(path := str(self.folder / "end.litertlm"), cache=192, prompts=(128, 16))
        told = self.read(path)[0]
        self.assertEqual(max(line["read"] for line in told if "read" in line), 192)
        vocab, cut, _ = vocabulary(Container(path))
        self.assertEqual(len(vocab.beginning), 1)
        pairs = json.loads(Path(largest.__file__).with_name("sample_text.json").read_text("utf8"))
        text = cut("\n\n".join("\n".join(pair) for pair in pairs))[:largest.TOKENS]
        for slots in (128, 192):
            long, _ = largest.texts(Container(path), slots)
            self.assertTrue(all(ids[:1] == vocab.beginning and len(ids) <= slots for ids in long[2:]))
            self.assertEqual([i for ids in long[2:] for i in ids[1:]], text)

    def test_every_token_is_read_and_no_position_past_the_last(self):
        seen, run = set(), largest.run

        def told(interpreter, into, inputs):
            seen.update(zip(inputs["input_pos"].reshape(-1).tolist(), inputs["tokens"].reshape(-1).tolist(), strict=True))
            run(interpreter, into, inputs)

        for slots, prompts in ((60, (32,)), (48, (1,)), (8, (4,)), (1, (1,))):
            with self.subTest(slots=slots), patch.object(largest, "run", told):
                seen.clear()
                tiny_file.write_tiny_file(path := str(self.folder / f"{slots}.litertlm"), cache=slots, prompts=prompts, layers=1)
                self.read(path)
                texts = [ids[:slots] for some in largest.texts(Container(path), slots) for ids in some]
                self.assertFalse({(i, x) for ids in texts for i, x in enumerate(ids)} - seen)
                self.assertEqual(max(at for at, _ in seen), slots - 1)

    def test_the_number_of_threads_arrives(self):
        with patch.object(largest, "read", wraps=largest.read) as read:
            plans.plan_for(self.old, [half_places.FORM], in_place=True, threads=3)
        self.assertEqual(read.call_args.args[1:], (3,))

    def test_the_command(self):
        """It says what it read and what no GPU has shown yet. Then `test` recognises the pair."""
        new, report = self.folder / "fast.litertlm", self.folder / "report.json"
        code, words = fast("file", self.old, new, "--in-place", "--form", half_places.FORM, "--no-gpu", "--json", report)
        self.assertEqual(code, 0, words)
        self.assertTrue(new.exists(), words)
        for part in ("largest value", "No GPU has run this file", "--gpu"):
            self.assertIn(part, words)
        self.assertNotIn("The CPU checked a copy", words)
        self.assertEqual(json.loads(report.read_text())["edits"][0]["name"], "half_products")
        code, words = fast("test", self.old, new)
        self.assertEqual(code, 0, words)
        self.assertIn("numbers   ok", words)
        self.assertIn("No GPU has run this file", words)

    def test_a_decoder_that_could_be_written_anew(self):
        """The writer of whole graphs has this form for experts only, so the edit in place takes over, without --in-place."""
        new = self.folder / "route.litertlm"
        code, words = fast("file", self.old, new, "--form", half_places.FORM, "--no-test")
        self.assertEqual(code, 0, words)
        self.assertEqual(find_decoder(Container(str(new))).items.get("product_casts"), "in_place")
        code, words = fast("file", self.old, self.folder / "cpu.litertlm", "--form", half_places.FORM, "--path", "cpu", "--no-test")
        self.assertEqual(code, 2, words)
        self.assertIn("omit --path cpu", words)


if __name__ == "__main__":
    unittest.main()
