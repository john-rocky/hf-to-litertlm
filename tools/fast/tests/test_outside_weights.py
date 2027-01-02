"""The matrices of a picture or sound graph in a section of their own: in new files, and moved there in finished ones."""
import contextlib
import io
import json
import runpy
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from fast import check, check_media, media, outside_weights, pack
from fast.check_file import File
from fast.check_weights import compare_weights
from fast.container import KIND, Container
from fast.check_stopped import NotFinished
from fast.errors import Refused
from fast.fields import open_graph
from fast.graph import FLOAT32, OP, Graph as GraphMaker, Model, tfl
from tests.test_file import HERE, fast
from tests.test_lighton import lighton
from tests.test_original import Folder, run_model

FORM = "--form", "weights.outside"
INT8 = tfl.TensorType.INT8
EYE = "tf_lite_vision_encoder"
WIDE, ROWS = 80, 64


def stored(g, values, scale=None):
    """A matrix of 8 bits with one scale for each row, and the DEQUANTIZE that widens it, under the names that the tool gives them."""
    with mock.patch.dict("fast.graph.NUMPY", {INT8: "i1"}):
        t = g.constant(values, list(values.shape), INT8)
    q = g.sub.tensors[t].quantization = tfl.QuantizationParametersT()
    q.scale, q.zeroPoint, q.quantizedDimension = np.linspace(.01, .02, len(values), dtype="f4") if scale is None else scale, np.zeros(len(values), "i8"), 0
    wide = g.op(OP.DEQUANTIZE, [t], list(values.shape), version=5)
    g.sub.tensors[t].name, g.sub.tensors[wide].name = "matrix", "matrix_as_32_bits"
    return t, wide


@mock.patch.object(GraphMaker, "whole_on_a_gpu")  # the tool adds such a DEQUANTIZE after this check
def graph(path, _made=None, *, also=False, rows=ROWS):
    """Two sizes that share three matrices: one of 8 bits that is widened, one of 32 bits, and one that is too small to move."""
    random, model = np.random.default_rng(1), Model()
    codes, floats, small = random.integers(-127, 128, (rows, WIDE)), random.normal(size=(WIDE, rows)).astype("f4"), random.normal(size=(8, WIDE)).astype("f4")
    for n in (2, 3):
        g = model.graph(f"size_{n}")
        x = g.tensor([1, n, WIDE], FLOAT32, "images")
        _, wide = stored(g, codes)
        y = g.linear(g.linear(x, wide), g.constant(floats, [WIDE, rows]))
        if also:  # a second reader that is no product needs the numbers inside
            y = g.op(OP.ADD, [y, g.slice(g.reshape(wide, [1, rows, WIDE]), [0, 0, 0], [1, 1, WIDE])], [1, n, WIDE])
        model.signature(g, {"images": x}, {"features": g.linear(y, g.constant(small, [8, WIDE]))})
    path.write_bytes(model.serialize())
    return path


@mock.patch.object(GraphMaker, "whole_on_a_gpu")
def small(path, _made=None, *, change=None, scale=None, width=WIDE, rows=ROWS, lowest=-127):
    """One product with a widened matrix. `change` gets the graph, both tensors of the matrix and the result before the graph is written."""
    model = Model()
    g = model.graph("size_2")
    x = g.tensor([1, 2, width], FLOAT32, "images")
    values = np.random.default_rng(2).integers(-127, 128, (rows, width))
    values[0, 0] = lowest
    bits, wide = stored(g, values, scale)
    y = g.linear(x, wide)
    outputs = {"features": y}
    if change:
        outputs |= change(g, bits, wide, y) or {}
    model.signature(g, {"images": x}, outputs)
    path.write_bytes(model.serialize())
    return path


def changed(path, edit):
    """The graph again after `edit` changed its tables."""
    graph = outside_weights.open_file(path)
    model = outside_weights.read_tables(graph)
    edit(model)
    path.write_bytes(b"".join(outside_weights.written(model, list(graph.inside))))
    return path


def run(content):
    engine = Interpreter(model_content=content, num_threads=1)
    return [engine.get_signature_runner(f"size_{n}")(images=np.random.default_rng(n).normal(size=(1, n, WIDE)).astype("f4"))["features"] for n in (2, 3)]


class Graphs(Folder):
    def file(self, path, name=EYE):
        out = path.with_suffix(".litertlm")
        parts = outside_weights.sections(name, {}, path, outside_weights.apart(outside_weights.open_file(path)))
        pack.write_sections(out, [part[:3] for part in parts], None)
        self.assertEqual([s.end - s.begin for s in Container(out).sections], [part[3] for part in parts])
        return Container(out)

    def moved(self, path):
        box = self.file(path)
        self.size = next((s.end - s.begin for s in box.sections if s.kind == "TFLiteWeights"), None)
        return open_graph(box, next(s for s in box.sections if s.kind == "TFLiteModel"))

    def kinds(self, graph):
        m = graph.model
        return [max(m.OperatorCodes(o.OpcodeIndex()).BuiltinCode(), m.OperatorCodes(o.OpcodeIndex()).DeprecatedBuiltinCode())
                for i in range(m.SubgraphsLength()) for o in map(m.Subgraphs(i).Operators, range(m.Subgraphs(i).OperatorsLength()))]

    def test_apart_and_joined(self):
        path = graph(self.folder / "eye.tflite")
        old, new = outside_weights.open_file(path), self.moved(path)
        outside_weights.check(old, new, self.size)
        self.assertEqual(sorted(p.count for p in new.outside.values()), [ROWS*WIDE, 4*ROWS*WIDE])  # each once, for both sizes
        self.assertTrue(all(not p.at % pack.ALIGN for p in new.outside.values()))
        self.assertEqual((self.kinds(old).count(OP.DEQUANTIZE), self.kinds(new).count(OP.DEQUANTIZE)), (2, 0))
        before = run(path.read_bytes())
        for a, b in zip(before, run(outside_weights.joined(new, exact=True))):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(before, run(outside_weights.joined(new))):  # a CPU rounds the other factor here
            self.assertLess(np.linalg.norm(a - b) / np.linalg.norm(a), .02)
        self.assertIsNone(outside_weights.apart(new))

    def test_another_reader(self):
        path = graph(self.folder / "eye.tflite", also=True)
        new = self.moved(path)
        outside_weights.check(outside_weights.open_file(path), new, self.size)
        self.assertEqual([p.count for p in new.outside.values()], [4*ROWS*WIDE])
        self.assertEqual(self.kinds(new).count(OP.DEQUANTIZE), 2)
        for a, b in zip(run(path.read_bytes()), run(outside_weights.joined(new))):
            np.testing.assert_array_equal(a, b)

    def test_what_a_product_can_not_read(self):
        """The matrix stays, where a kernel would refuse its 8 bits or add them up beyond 32, or where something else asks for the 32 bits."""
        scale = np.full(ROWS, .1, "f4")
        tiny = scale.copy()
        tiny[-1] = 1e-39

        def options(model):
            product(model).builtinOptions.weightsFormat = tfl.FullyConnectedOptionsWeightsFormat.SHUFFLED4x16INT8

        def product(model):
            return next(op for op in model.subgraphs[0].operators if outside_weights.kind(model, op) == OP.FULLY_CONNECTED)

        def asymmetric(model):
            product(model).builtinOptions.asymmetricQuantizeInputs = True

        def bare(model):
            product(model).builtinOptions, product(model).builtinOptionsType = None, 0

        def by_number(model):
            note = tfl.MetadataT()
            note.name, note.buffer = outside_weights.BY_NUMBER, 0
            model.metadata = [note]

        def variable(model):
            model.subgraphs[0].tensors[1].isVariable = True

        def signature(model):
            port = tfl.TensorMapT()
            port.name, port.tensorIndex = "matrix", 2
            model.signatureDefs[0].outputs.append(port)

        self.assertEqual(outside_weights.COLUMNS, 66311)
        cases = {"good": ({"scale": scale}, None, True), "scale": ({"scale": tiny}, None, False), "no scale": ({"scale": scale * 0}, None, False),
                 "columns": ({"width": outside_weights.COLUMNS + 1, "rows": 2}, None, False), "most columns": ({"width": outside_weights.COLUMNS, "rows": 2}, None, True),
                 "lowest": ({"lowest": -128}, None, False), "asymmetric": ({}, asymmetric, False), "bare": ({}, bare, False), "by number": ({}, by_number, False),
                 "options": ({}, options, False), "variable": ({}, variable, False), "signature": ({}, signature, False),
                 "output": ({"change": lambda g, bits, wide, y: {"matrix": wide}}, None, False),
                 "two steps": ({"change": lambda g, bits, wide, y: {"more": g.op(OP.DEQUANTIZE, [bits], [ROWS, WIDE], version=5)}}, None, False)}
        for name, (how, edit, moves) in cases.items():
            with self.subTest(name):
                path = small(self.folder / f"{name}.tflite", **how)
                if edit:
                    changed(path, edit)
                part = outside_weights.apart(outside_weights.open_file(path))
                self.assertEqual(part is not None, moves)

    def test_a_widened_matrix_that_nobody_reads(self):
        """It neither leaves the graph nor keeps the matrix inside for the product: the numbers stay where a step reads them."""
        path = small(self.folder / "eye.tflite")

        def twice(model):
            sub = model.subgraphs[0]
            sub.tensors.append(sub.tensors[2])
            step = tfl.OperatorT()
            step.opcodeIndex, step.inputs, step.outputs = sub.operators[0].opcodeIndex, [1], [len(sub.tensors) - 1]
            sub.operators.insert(0, step)

        self.assertIsNone(outside_weights.apart(outside_weights.open_file(changed(path, twice))))

    def test_products_of_others(self):
        """Products that read 8 bits already in the old graph are no products of this tool, and stay as they are when the exact graph is built."""
        path = small(self.folder / "eye.tflite")

        def direct(model):
            sub = model.subgraphs[0]
            sub.operators[1].inputs, sub.operators = [0, 1, -1], sub.operators[1:]
            sub.tensors[1].name = None

        new = self.moved(changed(path, direct))
        outside_weights.check(outside_weights.open_file(path), new, self.size)
        before, after = (Interpreter(model_content=c, num_threads=1).get_signature_runner()(images=np.ones((1, 2, WIDE), "f4"))["features"]
                         for c in (path.read_bytes(), outside_weights.joined(new, exact=True)))
        np.testing.assert_array_equal(before, after)
        self.assertFalse(outside_weights.apart(outside_weights.open_file(path)).rounds)

    def test_nothing_to_move(self):
        path = graph(self.folder / "eye.tflite", rows=4)
        self.assertIsNone(outside_weights.apart(outside_weights.open_file(path)))
        box = self.file(path)
        self.assertEqual([s.kind for s in box.sections], ["TFLiteModel"])
        self.assertEqual(bytes(box.data(box.sections[0])), path.read_bytes())

    def test_faults(self):
        path = graph(self.folder / "eye.tflite")
        old, good = outside_weights.open_file(path), path.with_suffix(".litertlm")
        self.file(path)
        weights = next(s for s in Container(good).sections if s.kind == "TFLiteWeights")
        whole = good.read_bytes()

        def refused(change, sentence):
            data = bytearray(whole)
            change(data)
            bad = self.folder / "bad.litertlm"
            bad.write_bytes(data)
            box = Container(bad)
            with self.assertRaisesRegex(Refused, sentence):
                outside_weights.check(old, open_graph(box, next(s for s in box.sections if s.kind == "TFLiteModel")), weights.end - weights.begin)

        def one_number(data):
            data[weights.begin + 77] ^= 1

        refused(one_number, "A constant")
        scale = np.linspace(.01, .02, ROWS, dtype="f4").tobytes()

        def one_scale(data):
            at = data.index(scale)
            data[at:at + 4] = np.float32(.5).tobytes()

        refused(one_scale, "is not the old graph")
        # The first product of a size reads the matrix of the other kind.
        real = outside_weights.read_directly

        def crossed(model, wide):
            result = real(model, wide)
            first, second = [op for op in model.subgraphs[0].operators if outside_weights.kind(model, op) == OP.FULLY_CONNECTED][:2]
            first.inputs, second.inputs = [first.inputs[0], second.inputs[1], -1], [second.inputs[0], first.inputs[1], -1]
            return result

        good.unlink()
        with mock.patch.object(outside_weights, "read_directly", crossed):
            crossed_graph = self.moved(path)
        with self.assertRaisesRegex(Refused, "is not the old graph"):
            outside_weights.check(old, crossed_graph, self.size)

    def test_where_it_lies(self):
        """The finished file is asked for the place that was planned. The graph that the runtime always computes on a CPU keeps what a CPU would round."""
        path, adapter = graph(self.folder / "eye.tflite"), "tf_lite_vision_adapter"
        self.file(path)
        part, file = outside_weights.apart(outside_weights.open_file(path)), path.with_suffix(".litertlm")
        places = outside_weights.check_file(file, {EYE: path}, {EYE: part})
        self.assertEqual(places, {EYE: {"graph_bytes": part.graph_size, "weights_bytes": part.size, "cpu_rounds_more": True}})
        with self.assertRaisesRegex(Refused, "matrices inside"):
            outside_weights.check_file(file, {EYE: path}, {EYE: None})
        with self.assertRaisesRegex(Refused, "matrices outside"):
            outside_weights.check_file(file, {EYE: path}, {EYE: part._replace(size=part.size + 1)})
        file.unlink()
        pack.write_sections(file, [p[:3] for p in outside_weights.sections(EYE, {}, path, None)], None)
        self.assertEqual(outside_weights.check_file(file, {EYE: path}, {EYE: None})[EYE]["weights_bytes"], 0)
        with self.assertRaisesRegex(Refused, "matrices outside"):
            outside_weights.check_file(file, {EYE: path}, {EYE: part})
        file.unlink()
        pack.write_sections(file, [(p[0], {"model_type": name}, p[2]) for name in (EYE, adapter) for p in outside_weights.sections(name, {}, path, None)], None)
        moved = outside_weights.Moved(Container(file))
        self.assertEqual([s.model_type for s in moved.parts], [EYE])
        self.assertIn("always computes it on a CPU", " ".join(moved.reasons))
        for kind in ("fp16", "float16", "fp16_fp32_accum", "fp32"):
            file.unlink()
            pack.write_sections(file, [(p[0], {"model_type": EYE, "prefer_activation_type": kind}, p[2]) for p in outside_weights.sections(EYE, {}, path, None)], None)
            moved = outside_weights.Moved(Container(file))
            self.assertEqual((len(moved.parts), "16-bit numbers" in " ".join(moved.reasons)), (1, False) if kind == "fp32" else (0, True))
        given = media.Media.__new__(media.Media)
        given.graphs = {EYE: path, adapter: path}
        outside = lambda **how: [name for name, found in given.parts(SimpleNamespace(**how)).items() if found]
        self.assertEqual(outside(), [EYE])
        self.assertEqual(outside(path="webgpu"), [EYE])
        self.assertEqual(outside(path="cpu"), [])
        self.assertEqual(outside(picture_weights="inside"), [])
        self.assertEqual(outside(path="cpu", picture_weights="outside"), [EYE, adapter])
        for kind in ("fp16", "fp16_fp32_accum"):
            given.constraints = {EYE: {"prefer_activation_type": kind}}
            self.assertEqual(outside(), [])
            with self.assertRaisesRegex(Refused, "Leave out --picture-weights outside"):
                outside(picture_weights="outside")

    def test_faults_of_the_tables(self):
        """What the numbers alone do not show: a place inside besides the one outside, another step, other notes, a hole between the matrices."""
        path = graph(self.folder / "eye.tflite")
        old, part = outside_weights.open_file(path), None
        real = outside_weights.written

        def both(model):
            next(t for t in model.subgraphs[0].tensors if t.externalBuffer).buffer = 3

        def newer(model):
            next(c for c in model.operatorCodes if c.builtinCode == OP.DEQUANTIZE).version = 1000

        def hole(model):
            model.externalBuffers[-1].offset += pack.ALIGN

        def unread(model):
            for t in model.subgraphs[0].tensors + model.subgraphs[1].tensors:
                if t.externalBuffer == pack.FIRST_ID:
                    t.externalBuffer = pack.FIRST_ID + 1

        def note(model):
            m = tfl.MetadataT()
            m.name, m.buffer = "note", 0
            model.metadata = [m]

        def packed(model):
            model.externalBuffers[0].packing = "zip"

        def output(model):
            port = tfl.TensorMapT()
            port.name, port.tensorIndex = "matrix", next(i for i, t in enumerate(model.subgraphs[0].tensors) if t.externalBuffer)
            model.signatureDefs[0].outputs.append(port)

        for edit in (both, newer, hole, unread, note, packed, output):
            def faulty(model, places, **more):
                edit(model)
                return real(model, places, **more)

            with self.subTest(edit.__name__), mock.patch.object(outside_weights, "written", faulty):
                part = outside_weights.apart(outside_weights.open_file(path))
                out = self.folder / f"{edit.__name__}.litertlm"
                pack.write_sections(out, [("TFLiteModel", {"model_type": EYE}, part.graph), ("TFLiteWeights", {"model_type": EYE}, part.weights)], None)
                box = Container(out)
                with self.assertRaises(Refused):
                    outside_weights.check(old, open_graph(box, box.sections[0]), part.size)
        outside_weights.check(old, self.moved(path), self.size)
        with self.assertRaisesRegex(Refused, "not laid out as planned"):
            outside_weights.check(old, old, self.size)

    def test_fp16_note_on_cpu_adapter(self):
        path, adapter = graph(self.folder / "adapter.tflite", also=True), "tf_lite_vision_adapter"
        notes = {"prefer_activation_type": "fp16", "backend_constraint": "cpu"}
        given = media.Media.__new__(media.Media)
        given.graphs, given.constraints = {adapter: path}, {adapter: notes}
        self.assertIsNotNone(given.parts(SimpleNamespace(picture_weights="outside"))[adapter])
        source, new = self.folder / "source.litertlm", self.folder / "moved.litertlm"
        parts = outside_weights.sections(adapter, notes, path, None)
        pack.write_sections(source, [p[:3] for p in parts], None)
        plan = outside_weights.Moved(Container(source))
        self.assertEqual([s.model_type for s in plan.parts], [adapter])
        plan.write(new)
        self.assertTrue(plan.compare(new)["same"])
        box = Container(new)
        joined = outside_weights.joined(open_graph(box, box.sections[0]))
        for a, b in zip(run(path.read_bytes()), run(joined)):
            np.testing.assert_array_equal(a, b)

    def test_half_precision_read_by_a_product(self):
        """A product can not read 16 bits. So the check refuses that form, although each product still gets the right numbers."""
        path = small(self.folder / "eye.tflite")

        def halves(model):
            model.subgraphs[0].tensors[1].type = tfl.TensorType.FLOAT16

        changed(path, halves)
        self.assertIsNone(outside_weights.apart(outside_weights.open_file(path)))
        with mock.patch.object(outside_weights, "is_stored", lambda t: True):
            new = self.moved(path)
        self.assertEqual(self.kinds(new).count(OP.DEQUANTIZE), 0)
        with self.assertRaisesRegex(Refused, "is not the old graph"):
            outside_weights.check(outside_weights.open_file(path), new, self.size)


def inside(source, path):
    """The same file as this tool wrote it before: the matrices inside, and widened for each product."""
    c, parts = Container(source), []
    graphs = {s.model_type for s in c.sections if outside_weights.is_media(s)}
    for s in c.sections:
        if s.kind != "TFLiteWeights" or s.model_type not in graphs:
            notes = {k: v for k, v in s.items.items() if k != "sha256"}
            parts.append((s.number, notes, lambda s=s: [outside_weights.joined(open_graph(c, s), exact=True) if outside_weights.is_media(s) else c.data(s)]))
    pack.write_sections(path, parts, c.system, c.version)
    return path


class Files(Folder):
    def media_paths(self, audio=False):
        from tiny_file import write_tiny_file

        base, old, new = (self.folder / f"{name}.litertlm" for name in ("base", "old", "new"))
        write_tiny_file(base)
        box = Container(base)
        parts = [(s.number, s.items, lambda s=s: [box.data(s)]) for s in box.sections]
        parts.extend(p[:3] for p in outside_weights.sections(EYE, {}, graph(self.folder / "eye.tflite"), None))
        if audio:
            path = graph(self.folder / "sound.tflite", rows=4)
            parts.extend(p[:3] for p in outside_weights.sections("tf_lite_audio_encoder_hw", {}, path, None))
        pack.write_sections(old, parts, box.system, box.version)
        return old, new

    def test_only_moved_media_are_checked(self):
        from tests.test_command_forms import cli

        old, new = self.media_paths(audio=True)

        def replies(module, path, threads, *kinds):
            if "audio" in kinds:
                return None, "no CPU audio kernel"
            self.assertIn("image", kinds)
            return ["cat" if Path(path) == old else "dog"], None

        with mock.patch("fast.check_original.in_own_process", side_effect=replies):
            self.assertIn("About one image", cli("file", old, new, *FORM, "--threads", 1, "--no-gpu"))
            self.assertTrue(check._media(old, new, 1).passed)
        self.assertEqual(outside_weights.kinds(old, new), {"image": True})

    def test_gpu_media_retry_when_cpu_cannot_open_old(self):
        from fast.check_file import Line
        from tests.test_command_forms import cli

        old, new = self.media_paths()
        outside_weights.Moved(Container(old)).write(new)
        gpu_paths = []

        def replies(module, path, threads, *kinds):
            if kinds[0] != "gpu":
                return None, "no CPU picture kernel"
            self.assertEqual(kinds[1:], ("image",))
            gpu_paths.append(Path(path))
            return ["cat"], None

        answers = [("answers", Line(True, "Same.", {"gpu": True, "adapter": {"name": "Card"}}))]
        with (mock.patch("fast.check_original.in_own_process", side_effect=replies),
              mock.patch.object(check, "run_lines", return_value=[]), mock.patch.object(check, "_answer_lines", return_value=answers)):
            self.assertIn("no CPU picture kernel", cli("test", old, new, "--threads", 1, "--no-gpu", code=1))
            self.assertEqual(gpu_paths, [])
            told = cli("test", old, new, "--threads", 1, "--gpu")
        self.assertIn("On the GPU backend both files", told)
        self.assertEqual(gpu_paths, [old, new])

    def test_media_crash_stays_a_failure(self):
        for fault in ("signal 11", "unsupported op (exit -11)", "unknown error", "unimplemented tokenizer", "failed to allocate tensors"):
            ok = ["cat"], None
            with self.subTest(fault=fault), mock.patch("fast.check_original.in_own_process", side_effect=[ok, (None, fault), ok, ok]) as run:
                with self.assertRaises(Refused):
                    check_media.compare("old", "new", 1, {"image": True}, gpu=True)
                self.assertEqual(run.call_count, 2)

    def test_cpu_graph_refusals(self):
        self.enterContext(mock.patch("fast.stop_list.returned", return_value=str.__eq__))
        for fault in ("CPU does not support this operator", "unsupported op", "kernel not supported on CPU"):
            ok = ["cat"], None
            with self.subTest(fault=fault), mock.patch("fast.check_original.in_own_process", side_effect=[ok, (None, fault), ok, ok]) as run:
                self.assertIn("GPU", check_media.compare("old", "new", 1, {"image": True}, gpu=True))
                self.assertEqual([call.args[3] for call in run.call_args_list], ["cpu", "cpu", "gpu", "gpu"])

    def test_media_backend_in_summary(self):
        from fast.check_file import Line

        old, new = self.media_paths()
        outside_weights.Moved(Container(old)).write(new)
        answers = [("answers", Line(True, "Same.", {"gpu": True, "adapter": {"name": "Card"}}))]
        ok = ["cat"], None
        for backend, replies in (("CPU", [ok, ok]), ("GPU", [(None, "no CPU picture kernel"), ok, ok])):
            with (self.subTest(backend=backend), mock.patch("fast.check_original.in_own_process", side_effect=replies),
                  mock.patch.object(check, "run_lines", return_value=[]), mock.patch.object(check, "_answer_lines", return_value=answers)):
                report = check.test_report(old, new, gpu=True, tell=lambda _: None)
                self.assertEqual(report["exit"], 0)
                for text in (report["verdict"], " ".join(report["coverage"]["lines"])):
                    self.assertIn("image on " + backend, text)

    def test_media_on_a_software_adapter(self):
        from fast.check_file import Line

        old, new = self.media_paths()
        outside_weights.Moved(Container(old)).write(new)
        cpu = SimpleNamespace(returncode=1, stdout="", stderr="no CPU picture kernel")
        soft = SimpleNamespace(returncode=0, stdout='["cat"]', stderr="Selected adapter: llvmpipe, arch=x, adapterType=CPU / Software")
        card = SimpleNamespace(returncode=0, stdout='["cat"]', stderr="Selected adapter: Card, arch=y, adapterType=Discrete GPU")
        answers = [("answers", Line(True, "Same.", {"gpu": False}))]
        for before, after in ((soft, soft), (soft, card), (card, soft)):
            with (mock.patch("fast.check_original.run_checked", side_effect=[cpu, before, after]),
                  mock.patch.object(check, "run_lines", return_value=[]), mock.patch.object(check, "_answer_lines", return_value=answers)):
                report = check.test_report(old, new, gpu=True, tell=lambda _: None)
            self.assertTrue(report["passed"], report)
            media = next(row for row in report["checks"] if row["name"] == "media")
            self.assertEqual(media["old_adapter"]["software"], before is soft)
            self.assertEqual(media["adapter"]["software"], after is soft)
            self.assertIn("software on CPU", report["verdict"])
            self.assertIn("llvmpipe", media["sentence"])

    def test_only_new_needs_a_gpu(self):
        from fast.check_file import Line
        from tests.test_command_forms import cli

        old, new = self.media_paths()
        outside_weights.Moved(Container(old)).write(new)
        calls = []

        def replies(module, path, threads, backend, kind):
            calls.append((Path(path), backend))
            if backend == "gpu":
                return ["cat"], None
            return (["dog"], None) if Path(path) == old else (None, "no CPU picture kernel")

        answers = [("answers", Line(True, "Same.", {"gpu": True, "adapter": {"name": "Card"}}))]
        with (mock.patch("fast.check_original.in_own_process", side_effect=replies),
              mock.patch.object(check, "run_lines", return_value=[]), mock.patch.object(check, "_answer_lines", return_value=answers)):
            told = cli("test", old, new, "--threads", 1, "--gpu")
        self.assertIn("On the GPU backend both files", told)
        self.assertEqual(calls, [(old, "cpu"), (new, "cpu"), (old, "gpu"), (new, "gpu")])

    def test_moved_encoder_needs_a_gpu(self):
        from fast.names import test_command, waiting_name
        from tests.test_command_forms import cli

        old, new = self.media_paths()
        for side in ("old", "new"):
            with self.subTest(side=side):
                path = new.with_name(side + "-moved.litertlm")
                replies = [(["cat"], None)] if side == "new" else []
                with mock.patch("fast.check_original.in_own_process", side_effect=[*replies, (None, "no CPU picture kernel")]):
                    told = cli("file", old, path, *FORM, "--no-gpu", code=1)
                self.assertTrue(Path(waiting_name(path)).is_file())
                self.assertIn(test_command(old, waiting_name(path), gpu=True), told)
                self.assertNotIn("your own pictures", told)

    def test_media_retry_after_stop(self):
        from tests.test_command_forms import cli

        lighton(self.folder)
        made = self.folder / "made.litertlm"
        code, text = run_model(self.folder, made, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", 12, "--no-gpu")
        self.assertEqual(code, 0, text)
        old, new = self.folder / "old.litertlm", self.folder / "new.litertlm"
        inside(made, old)
        with mock.patch.object(check_media, "compare", side_effect=NotFinished("the check was stopped")):
            told = cli("file", old, new, *FORM, "--no-gpu", code=1)
        retry = new.with_name("new.unchecked.litertlm")
        self.assertTrue(retry.is_file())
        self.assertIn(f"test {old} {retry}", told)
        self.assertRegex(cli("test", old, retry, "--threads", 1, "--no-gpu"), "media +ok +On a CPU")

    def test_finished_file(self):
        lighton(self.folder)
        made, new, report = self.folder / "made.litertlm", self.folder / "new.litertlm", self.folder / "report.json"
        code, text = run_model(self.folder, made, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", "6,12")
        self.assertEqual(code, 0, text)
        self.assertEqual([s.model_type for s in Container(made).sections if s.kind == "TFLiteWeights"][-1], EYE)
        old = inside(made, self.folder / "old.litertlm")
        code, text = fast("file", old, new, *FORM, "--threads", 1, "--json", report)
        self.assertEqual(code, 0, text)
        self.assertIn("answers   On a CPU both files", text)
        data = json.loads(report.read_text())
        self.assertEqual((data["rewrite"], data["changed"], data["cpu_rounds_more"]), ("weights", True, ["image"]))
        self.assertEqual(data["needs"]["output_bytes"], new.stat().st_size)
        self.assertEqual(Container(new).system["graph_made_with"], Container(made).system["made_with"])
        self.assertGreater(data["moved_bytes"][EYE], 0)
        self.assertEqual(data["output"]["path"], str(new))
        self.assertIn("A CPU now rounds the other factor", text)
        self.assertEqual(outside_weights.kinds(old, new), {"image": True})
        self.assertEqual(outside_weights.kinds(old, old), {})
        code, text = fast("test", old, new, "--threads", 2)
        self.assertEqual(code, 0, text)
        self.assertRegex(text, "media +ok +On a CPU both files")
        self.assertTrue(compare_weights(File(old), File(new), 1).passed)
        code, text = fast("test", new, old, "--threads", 2)  # the other way round
        self.assertEqual(code, 0, text)
        self.assertRegex(text, "media +ok +On a CPU both files")
        code, text = fast("file", new, self.folder / "again.litertlm", *FORM)
        self.assertEqual(code, 0, text)
        self.assertIn("keeps its weights outside already.", text)
        self.assertIn("Nothing was written.", text)
        for more, said in ((("--form", "tokenizer.line_ends"), "alone"), (("--path", "cpu"), "alone"), (("--gpu",), "without --gpu")):
            code, text = fast("file", old, self.folder / "both.litertlm", *FORM, *more)
            self.assertNotEqual(code, 0)
            self.assertIn(said, text)
        # In this process, so that the patch of the comparison holds.
        arguments = runpy.run_path(str(HERE.parent / "fast.py"))["arguments"]
        with mock.patch("fast.check_media.compare", side_effect=NotFinished("OLD gives no answer.", again=False)), contextlib.redirect_stdout(io.StringIO()) as out:
            result = check.test_report(old, new, no_gpu=True)
            self.assertEqual((result["exit"], result["finished"], result["passed"]), (1, False, False))
            self.assertEqual(result["checks"][-1]["name"], "media")
            self.assertNotIn("replace", out.getvalue())
            a = arguments().parse_args([str(x) for x in ("file", old, self.folder / "unread.litertlm", *FORM, "--no-gpu")])
            code, text = a.run(a), out.getvalue()
        self.assertNotEqual(code, 0, text)
        self.assertNotIn("Passed.", text)
        self.assertFalse((self.folder / "unread.litertlm").exists())
        self.assertTrue((self.folder / "unread.unchecked.litertlm").exists())

    def test_wrong_copies(self):
        lighton(self.folder)
        made = self.folder / "made.litertlm"
        self.assertEqual(run_model(self.folder, made, "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--picture-cells", 12)[0], 0)
        old = inside(made, self.folder / "old.litertlm")
        new = self.folder / "new.litertlm"
        with mock.patch.object(outside_weights, "LEAST", 64):
            plan = outside_weights.Moved(Container(old))
            plan.write(new)
            self.assertTrue(plan.compare(new)["same"])
            self.assertEqual(plan.output_bytes(), new.stat().st_size)

            def rewritten(edit, name):
                """A file with right hashes after `edit` changed [number, notes, data] of its sections."""
                c = Container(new)
                parts = [[s.number, {k: v for k, v in s.items.items() if k != "sha256"}, bytes(c.data(s)), s.model_type] for s in c.sections]
                edit(parts)
                path = self.folder / f"{name}.litertlm"
                pack.write_sections(path, [(number, notes, lambda data=data: [data]) for number, notes, data, _ in parts], c.system, c.version)
                return path

            of = lambda parts, eye: next(p for p in reversed(parts) if p[0] == KIND.TFLiteWeights and (p[3] == EYE) == eye)

            def one_bit(parts):
                part = of(parts, False)
                part[2] = part[2][:5] + bytes([part[2][5] ^ 1]) + part[2][6:]

            def note(parts):
                of(parts, True)[1]["more"] = "1"

            def longer(parts):
                of(parts, True)[2] += bytes(64)

            def unmoved(parts):  # the old graph, and weights that it does not read
                parts[next(i for i, p in enumerate(parts) if p[0] == KIND.TFLiteModel and p[3] == EYE)][2] = bytes(plan.container.data(next(iter(plan.parts))))

            for edit, sentence in ((one_bit, "TFLiteWeights changed"), (note, "are missing"), (longer, "are missing"), (unmoved, "not laid out as planned")):
                with self.subTest(edit.__name__), self.assertRaisesRegex(Refused, sentence):
                    plan.compare(rewritten(edit, edit.__name__))

            c = Container(new)
            pack.write_sections(self.folder / "bare.litertlm", [(s.number, {k: v for k, v in s.items.items() if k != "sha256"}, lambda s=s: [c.data(s)]) for s in c.sections],
                                c.system, c.version, keep_notes=[2])
            with self.assertRaisesRegex(Refused, "no sha256"):
                plan.compare(self.folder / "bare.litertlm")

            def older(source, name, version=(1, 8, 0), twice=False):
                box, path = Container(source), self.folder / name
                parts = [(s.number, {k: v for k, v in s.items.items() if k != "sha256"}, lambda s=s: [box.data(s)]) for s in box.sections if s.kind != "TFLiteWeights" or not twice]
                if twice:
                    parts += [p for s, p in zip([s for s in box.sections if s.kind != "TFLiteWeights"], list(parts)) if s.model_type == EYE]
                pack.write_sections(path, parts, {"made_from": "owner/model@r1", "made_with": "model --prompt-lengths 16"}, version)
                return Container(path)

            plan = outside_weights.Moved(older(old, "older.litertlm"))
            plan.write(self.folder / "newer.litertlm", {"made_from": "older.litertlm"})
            self.assertTrue(plan.compare(self.folder / "newer.litertlm")["same"])
            box = Container(self.folder / "newer.litertlm")
            self.assertEqual(tuple(box.version), pack.VERSION)
            self.assertEqual([box.system[k] for k in ("made_from", "old_made_from", "graph_made_with")], ["older.litertlm", "owner/model@r1", "model --prompt-lengths 16"])
            with self.assertRaisesRegex(Refused, "two graphs"):
                outside_weights.Moved(older(old, "double.litertlm", twice=True))

    def test_replies(self):
        """A reply may change only for the kind whose products a CPU now rounds. An empty one never takes the place of a reply."""
        self.enterContext(mock.patch("fast.stop_list.returned", return_value=str.__eq__))

        def ask(before, after, rounds=()):
            with mock.patch("fast.check_original.in_own_process", side_effect=[before, after]):
                return check_media.compare("old", "new", 1, {kind: kind in rounds for kind in ("image", "audio")})

        old = ["cat", "meow"]
        self.assertEqual(ask((old, None), (old, None)).count("say the same"), 2)
        self.assertIn("'dog'", ask((old, None), (["dog", "meow"], None), ["image"]))
        self.assertIn("'dog'", ask((["cat", ""], None), (["dog", " "], None), ["image"]))
        self.assertIn("both say nothing", ask((["cat", ""], None), (["cat", ""], None)))
        for after, rounds, said in ((["dog", "meow"], [], "one image"), (["cat", "launch"], ["image"], "one audio"), ([" ", "meow"], ["image"], "says nothing about one image"),
                                    (["cat"], ["image"], "missing")):
            with self.subTest(after=after), self.assertRaisesRegex(Refused, said):
                ask((old, None), (after, None), rounds)
        with self.assertRaisesRegex(NotFinished, "no runtime has read the new file"):
            ask((None, "no room"), None)
        with self.assertRaisesRegex(Refused, "the new file does not"):
            ask((old, None), (None, "no room"))

    def test_both_directions(self):
        """One graph moved outside and the other one inside: the test asks about both, and each may have its rounding."""
        pairs = {("old", "new"): {"image": False}, ("new", "old"): {"audio": True}}
        with mock.patch("fast.outside_weights.kinds", side_effect=lambda *pair: dict(pairs[pair])), mock.patch("fast.check_media.compare", return_value="Fine.") as ask:
            line = check._media("old", "new", 1)
        self.assertEqual(ask.call_args.args, ("old", "new", 1, {"image": False, "audio": True}))
        self.assertEqual(line.details, {"rounded": {"image": False, "audio": True}})

    def test_samples(self):
        path = self.folder / "a.wav"
        path.write_bytes(check_media.sound())
        with wave.open(str(path)) as f:
            self.assertEqual((f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()), (1, 2, 16000, 16000))
            self.assertEqual(len(set(np.frombuffer(f.readframes(16000), "<i2"))), 2)
        import struct
        import zlib
        data = check_media.picture(32)
        self.assertEqual(struct.unpack(">2I", data[16:24]), (32, 32))
        at = data.index(b"IDAT")
        self.assertEqual(len(zlib.decompress(data[at + 4:at + 4 + struct.unpack(">I", data[at - 4:at])[0]])), 32*(1 + 3*32))

