"""The optional INT4 output matrix, on the small decoder and a graph with an extra operator."""
import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_original import write_original
from test_int2 import write as write_int2
from test_front import wide_vectors, with_picture
from test_tied_table import packed_weights, tied

from fast import find_model, head4, read_hf
from fast.check_answers import CHANCES, NUMBERS, compare_answers
from fast.check_file import File, Line
from fast.container import Container
from fast.embedder import EMBEDDER, equal
from fast.fields import open_graph
from fast.new_file import named_by_result, waiting_name
from fast.pack import PAGE, head as header, write_sections
from fast.plans import plan_for, test_written
from fast.read_lm import read
from fast.regraph import read_tables, written

CLI = HERE.parent / "fast.py"
ROWS = tiny_file.VOCABULARY


def command(*args, code=0, stdout=False):
    if args[0] in ("file", "test") and "--gpu" not in args:
        args = (*args, "--no-gpu")
    done = subprocess.run([sys.executable, "-B", CLI, *args], capture_output=True, text=True)
    if done.returncode != code:
        raise AssertionError(f"{done.returncode} instead of {code}\n{done.stdout}\n{done.stderr}")
    return done.stdout if stdout else (done.stderr or done.stdout)


def with_new_sums(path):
    """Name the sums that the sections have now, so that a test is about the numbers and not about a broken download."""
    c = Container(path)
    table = [(s.number, s.items | ({"sha256": hashlib.sha256(bytes(c.data(s))).hexdigest()} if "sha256" in s.items else {}), s.begin, s.end) for s in c.sections]
    with path.open("r+b") as stream:
        stream.seek(32)
        stream.write(header(c.system, table).ljust(PAGE - 32, b"\0"))


def move_scales(model, places):
    """Keep the scale bytes but put them behind the FlatBuffer tables."""
    sub = model.subgraphs[0]
    table = next(t for t in sub.tensors if t.type == tiny_file.TYPE.INT4)
    scale = sub.tensors[table.quantization.details.scales]
    buffer = model.buffers[scale.buffer]
    assert places[scale.buffer] is not None
    buffer.data, buffer.offset, buffer.size = None, 2, 2


class Extra(tiny_file._Decoder):
    """A decoder with one extra operator and scores at the ends of the prompt graphs."""

    def norm(self, x, name):
        if name == "0.in_norm":
            x = self.g.add(tiny_file.OP.ABS, [x], self.g.shapes[x])
        return super().norm(x, name)

    def build(self, signature):
        with mock.patch.object(tiny_file._Graph, "sign"):
            super().build(signature)
        if self.tokens:
            x = self.g.sub.operators[-1].outputs[0]
            self.outputs["logits"] = self.g.product(self.norm(x, "norm"), "head")
        self.g.sign(signature, self.inputs, self.outputs)


class Head(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = d = Path(temp.name)
        self.old, self.new, self.report = d / "old.litertlm", d / "new.litertlm", d / "report.json"
        self.options = ["--form", "head.int4", "--original", d]

    def make(self, tie=True, vectors=False, one=False, inline=False, extra=False):
        with packed_weights(deduplicate=one, inline=inline):
            with mock.patch.object(tiny_file, "_Decoder", Extra if extra else tiny_file._Decoder):
                with tied() if tie else mock.patch.object(tiny_file, "VOCABULARY", ROWS):
                    tiny_file.write_tiny_file(self.old, hidden=64, vectors=vectors, cache=2048 if extra else 512)
        m, _, tables = head4.locate(Container(self.old))
        if vectors and tie and not inline:
            self.assertEqual(m.at == next(iter(tables.values())).at, one)
        self.original(m, tie)

    def original(self, m, tie):
        codes = np.frombuffer(m.codes(0, ROWS), "i1").reshape(m.shape)
        scales = np.frombuffer(m.scales(0, ROWS), "<f4")[:, None]
        self.name = "model.embed_tokens.weight" if tie else "lm_head.weight"
        self.values = (codes + np.float32(0.2)) * scales
        write_original(self.folder, "llama", {self.name: self.values}, vocab_size=ROWS, hidden_size=m.shape[1], tie_word_embeddings=tie)

    def convert(self, full=False):
        more = [] if full else ["--no-test"]
        command("file", *self.options, self.old, self.new, "--json", self.report, "--threads", "2", *more)
        report = json.loads(self.report.read_text())
        self.assertLessEqual(report["same_weights"]["head"]["furthest_in_steps"], 0.5)
        head, _, tables = head4.locate(Container(self.new))
        self.assertEqual((head.bits, head.block, head.scale_bits), (4, 32, 16))
        self.assertTrue(tables)
        if report["head"]["tied"]:
            self.assertEqual({m.at for m in tables.values()}, {head.at})
        if full:
            checks = {x["name"]: x for x in report["test"]["checks"]}
            numbers = "states" if report["rewrite"] == "in_place" else "logits"
            self.assertTrue(all(checks[k]["passed"] for k in ("weights", numbers, "answers")))
            self.assertIn("apart", checks["answers"])
            self.assertIn("old_right", checks["answers"])
        return report

    def test_unnamed_output_matrix(self):
        serialize = tiny_file._Model.serialize

        def unnamed(model):
            for sub in model.schema.subgraphs:
                for tensor in sub.tensors:
                    tensor.name = None
            return serialize(model)

        with mock.patch.object(tiny_file._Model, "serialize", unnamed):
            self.make(tie=False)
        self.convert()

    def test_one_block_output(self):
        tiny_file.write_tiny_file(self.old, hidden=32, layers=1)
        head = head4.locate(Container(self.old))[0]
        self.original(head, False)
        command("file", *self.options, self.old, self.new, "--json", self.report, "--threads", "1", "--no-test")
        m = head4.locate(Container(self.new))[0]
        self.assertEqual((m.bits, m.block, m.scale_bits), (4, 0, 32))
        report = json.loads(self.report.read_text())
        self.assertEqual(report["weights"]["head"], "4 bits, a scale a row")
        self.assertLessEqual(report["same_weights"]["head"]["furthest_in_steps"], 0.5)

    def test_gpu_only(self):
        from test_inplace import weights_inside

        self.make()
        old = self.folder / "gpu.litertlm"
        weights_inside(self.old, old, notes={"backend_constraint": "gpu"})
        command("file", *self.options, old, self.new, "--threads", "2", "--no-test")
        result = json.loads(command("test", *self.options, old, self.new, "--threads", "2", "--json", stdout=True))
        self.assertIsNone(result["checks"][-1]["passed"])
        self.assertTrue(result["passed"] and result["gpu_skipped"])
        self.assertIn("No GPU has run", result["verdict"])

    def test_retry_with_spaces_uses_the_written_file_name(self):
        old = self.folder / "old file's.litertlm"
        original = self.folder / "original weights"
        reference = self.folder / "temporary reference.litertlm"
        change = SimpleNamespace(original=original, reference=reference)
        new = self.folder / "new file.litertlm"
        waiting = Path(waiting_name(new))
        for passed in (True, None):  # no check has failed, and only a GPU can tell the rest
            with self.subTest(passed=passed):
                line = Line(passed, "CPU result", {"finished": passed is not None})
                report, output = {}, {}
                waiting.touch()
                with (mock.patch("fast.check_file.File", return_value=SimpleNamespace(sections=(), only_on_a_gpu=False, passes=None, activation_note=None, mamba_fault=lambda: None, decoder=SimpleNamespace(signatures={}))),
                      mock.patch.object(head4, "checks_for", return_value=(lambda *_, **__: [("answers", line)], True)),
                      mock.patch("builtins.print") as printed, named_by_result(new, output)):
                    output["passed"] = test_written(old, waiting, new, False, 1, report, change)
                current = new.with_name("new file.unchecked.litertlm")
                self.assertEqual(output["path"], str(current))
                self.assertTrue(current.is_file())
                self.assertEqual((report["test"]["finished"], report["test"]["needs_gpu"]), (False, True))
                verdict = report["test"]["verdict"]
                self.assertNotIn(verdict, [call.args[0] for call in printed.call_args_list])  # the writer says it behind the name
                self.assertEqual(shlex.split(verdict.split("run ", 1)[1]), [
                    "uv", "run", "fast.py", "test", "--form", "head.int4", "--original", str(original), str(old), str(current), "--gpu",
                ])

    def test_half_embedder(self):
        from test_half_matrices import matrix

        with mock.patch.object(tiny_file._Graph, "matrix", matrix), tied():
            tiny_file.write_tiny_file(self.old, hidden=64, vectors=True)
        m = head4.locate(Container(self.old))[0]
        values = np.frombuffer(m.codes(0, ROWS), "<f2").astype("f4").reshape(m.shape)
        write_original(self.folder, "llama", {"model.embed_tokens.weight": values}, vocab_size=ROWS, tie_word_embeddings=True)
        self.assertTrue(self.convert(full=True)["head"]["tied"])

    def test_kept_table(self):
        """The output matrix alone: the token table keeps its numbers wherever it lies, and the test sees by itself which way was taken."""
        self.options.append("--keep-table")
        for vectors, one, inline, extra in ((True, True, False, False), (True, False, False, False), (True, False, True, False), (False, False, False, False), (False, False, True, False), (False, False, False, True), (True, True, False, True)):
            with self.subTest(vectors=vectors, one=one, inline=inline, extra=extra):
                self.new.unlink(missing_ok=True), self.report.unlink(missing_ok=True)
                self.make(vectors=vectors, one=one, inline=inline, extra=extra)
                report = self.convert(full=True)
                self.assertEqual((report["head"]["tied"], report["head"]["table_kept"], report["rewrite"]), (False, True, "in_place" if extra else "whole"))
                before, after = (next(iter(head4.locate(Container(p))[2].values())) for p in (self.old, self.new))
                self.assertEqual((after.bits, after.block), (before.bits, before.block))
                self.assertTrue(head4.matches(before, after))
                data = bytearray(self.new.read_bytes())
                data[after.at + 5] ^= 1
                bad = self.folder / "wrong-table.litertlm"
                bad.write_bytes(data)
                with_new_sums(bad)
                line = json.loads(command("test", *self.options[:-1], self.old, bad, "--json", code=1))["checks"][0]
                self.assertEqual((line["name"], line["passed"]), ("weights", False))
                # The second one where the two files have the same graphs, so that the edit is checked in place.
                self.assertRegex(line["sentence"], "token table is not the one of the old file|tables of the token vectors: they are not those of the old file")

    def test_two_buffers(self):
        self.make(vectors=True)
        self.assertTrue(self.convert()["head"]["tied"])

    def test_one_buffer(self):
        self.make(vectors=True, one=True)
        self.assertTrue(self.convert()["head"]["tied"])

    def test_inline(self):
        self.make(inline=True)
        self.convert()

    def edit_embedder(self, source, name, edit):
        container = Container(source)
        section = next(s for s in container.sections if s.kind == "TFLiteModel" and s.model_type == EMBEDDER)
        graph = open_graph(container, section)
        model, places = read_tables(graph), list(graph.inside)
        edit(model, places)
        parts = [(s.number, s.items, lambda s=s: written(model, places) if s is section else [container.data(s)])
                 for s in container.sections]
        path = self.folder / (name + ".litertlm")
        write_sections(path, parts, container.system, container.version)
        return path

    def test_picture_embedder(self):
        with tied(), mock.patch.multiple(tiny_file, _Decoder=with_picture(), _embedder=wide_vectors):
            tiny_file.write_tiny_file(self.old, hidden=64, layers=3, vectors=True)
        self.original(head4.locate(Container(self.old))[0], True)
        report = self.convert(full=True)
        self.assertEqual(report["bits"]["embed"], 4)
        self.assertIn("4 bits", report["weights"]["embed"])
        self.assertIn("tied token table", report["same_weights"]["compared_with"])
        self.assertTrue(next(line for line in report["test"]["checks"] if line["name"] == "pictures")["passed"])

        def with_a_spare_group(model, places):  # a name of outside buffers that no buffer has any more, as in LFM3-VL-2B
            move_scales(model, places)
            group = tiny_file.tfl.ExternalBufferGroupT()
            group.name = b"tflite_weights"
            model.externalBufferGroups = [*(model.externalBufferGroups or []), group]

        repacked = self.edit_embedder(self.new, "repacked", with_a_spare_group)
        result = json.loads(command("test", *self.options, self.old, repacked, "--json", "--threads", "2", stdout=True))
        self.assertTrue(result["passed"])

        def constant(model, places):
            sub = model.subgraphs[0]
            concat = next(op for op in sub.operators if model.operatorCodes[op.opcodeIndex].builtinCode == tiny_file.OP.CONCATENATION)
            index = sub.tensors[concat.inputs[1]].buffer
            data = model.buffers[index].data.copy()
            data[0] ^= 1
            model.buffers[index].data, places[index] = data, None

        def option(model, _):
            concat = next(op for op in model.subgraphs[0].operators if model.operatorCodes[op.opcodeIndex].builtinCode == tiny_file.OP.CONCATENATION)
            concat.builtinOptions.fusedActivationFunction = tiny_file.tfl.ActivationFunctionType.RELU

        def signature(model, _):
            model.signatureDefs[0].signatureKey = b"other_embedder"

        def metadata(model, _):
            entry = tiny_file.tfl.MetadataT()
            entry.name, entry.buffer = b"extra note", 0
            model.metadata = [*(model.metadata or []), entry]

        for edit in (constant, option, signature, metadata):
            with self.subTest(edit=edit.__name__):
                bad = self.edit_embedder(self.new, edit.__name__, edit)
                result = json.loads(command("test", *self.options, self.old, bad, "--json", "--threads", "2", code=1))
                line = result["checks"][0]
                self.assertEqual((line["name"], line["passed"]), ("weights", False))
                self.assertIn(f"The graph {EMBEDDER}", line["sentence"])

    def test_in_place_embedder(self):
        self.make(extra=True, vectors=True)
        report = self.convert(full=True)
        self.assertEqual(report["rewrite"], "in_place")
        self.assertEqual(report["bits"]["embed"], 4)
        repacked = self.edit_embedder(self.new, "repacked", move_scales)
        result = json.loads(command("test", *self.options, self.old, repacked, "--json", "--threads", "2", stdout=True))
        checks = {x["name"]: x for x in result["checks"]}
        self.assertTrue(checks["states"]["passed"])
        self.assertIn("new output matrix and its tied token table", checks["states"]["sentence"])
        self.assertIn("every cache and state", checks["states"]["sentence"])

    def test_ordinary_embedder_still_compares_bytes(self):
        self.make(vectors=True)
        command("file", self.old, self.new, "--no-test", "--threads", "2")
        container = Container(self.new)
        section = next(s for s in container.sections if s.kind == "TFLiteModel" and s.model_type == EMBEDDER)
        graph = open_graph(container, section)
        at, _ = graph.places.table.tables(7)[0].vector(2)
        data = bytearray(self.new.read_bytes())
        data[at] ^= 1
        bad = self.folder / "wrong-byte.litertlm"
        bad.write_bytes(data)
        result = json.loads(command("test", self.old, bad, "--json", "--threads", "2", code=1))
        line = result["checks"][0]
        self.assertEqual((line["name"], line["passed"]), ("weights", False))
        self.assertIn(f"the graph {EMBEDDER}: it is not the old file's", line["sentence"])

    def test_separate_table(self):
        # Use a .litertlm 1.8.0 container with separate token-table and output-matrix storage.
        self.make(vectors=True, inline=True)
        old = Container(self.old)
        self.old = self.folder / "separate.litertlm"
        parts = [(s.number, s.items, lambda s=s: [old.data(s)]) for s in old.sections]
        write_sections(self.old, parts, old.system, (1, 8, 0))
        command("file", *self.options, self.old, self.new, "--json", self.report, "--threads", "2")
        report = json.loads(self.report.read_text())
        self.assertTrue(report["head"]["tied"])
        self.assertTrue(report["test"]["passed"])
        head, _, tables = head4.locate(Container(self.new))
        table = next(m for (section, _, _), m in tables.items() if section.model_type == EMBEDDER)
        self.assertEqual(head.bits, 4)
        self.assertTrue(equal(head, table))
        self.assertNotEqual(head.at, table.at)
        self.assertNotEqual(head.scales_at, table.scales_at)
        for kind, at in (("scale", table.scales_at), ("code", table.at)):
            with self.subTest(kind=kind):
                data = bytearray(self.new.read_bytes())
                data[at] ^= 1
                bad = self.folder / f"wrong-{kind}.litertlm"
                bad.write_bytes(data)
                text = command("test", *self.options, self.old, bad, "--json", code=1)
                line = json.loads(text)["checks"][0]
                self.assertEqual((line["name"], line["passed"]), ("weights", False))
                self.assertIn("one INT4 output matrix with the same scales", line["sentence"])

    def test_int2_layers(self):
        write_int2(self.old, block=True, head8=True)
        weights = read(self.old).matrices
        self.assertEqual((weights["0.q"].bits, weights["head"].bits), (2, 8))
        self.original(weights["head"], False)
        text = command("file", *self.options, self.old, self.new, code=3)
        self.assertIn("head.int4 cannot use an input with INT2 tensors", text)
        self.assertIn("omit both --form head.int4 and --original", text)
        self.assertFalse(self.new.exists())

    def test_untied_and_unchanged_rest(self):
        self.make(tie=False)
        self.assertFalse(self.convert()["head"]["tied"])
        other = self.folder / "ordinary.litertlm"
        plan_for(self.old).write(other)
        before, after = read(other), read(self.new)
        self.assertEqual(before.matrices.keys(), after.matrices.keys())
        for name, matrix in before.matrices.items():
            if name != "head":
                self.assertTrue(equal(matrix, after.matrices[name]), name)
        for a, b in zip(before.container.sections, after.container.sections, strict=True):
            if a.kind not in ("TFLiteModel", "TFLiteWeights"):
                self.assertEqual(before.container.data(a), after.container.data(b))

    def test_wrong_original_counts_every_miss_before_writing(self):
        self.make()
        self.values[[0, 140, -1], 3] = 200
        write_original(self.folder, "llama", {self.name: self.values}, vocab_size=ROWS, tie_word_embeddings=True)
        text = command("file", *self.options, self.old, self.new, "--json", self.report, code=3)
        self.assertIn("3 of 16,512", text)
        self.assertFalse(self.new.exists() or self.report.exists())

    def test_corrupt_row_and_scale(self):
        self.make()
        self.convert(full=True)
        m = head4.locate(Container(self.new))[0]
        for at in (m.at + 17 * 32, m.scales_at + 13):
            data = bytearray(self.new.read_bytes())
            data[at] ^= 1
            bad = self.folder / f"bad-{at}.litertlm"
            bad.write_bytes(data)
            text = command("test", *self.options, self.old, bad, "--json", code=1)
            line = json.loads(text)["checks"][0]
            self.assertEqual((line["name"], line["passed"]), ("weights", False))

    def test_in_place(self):
        self.make(extra=True)
        report = self.convert(full=True)
        self.assertEqual(report["rewrite"], "in_place")
        self.assertIn("prompt_end", [e["name"] for e in report["edits"]])

        other = self.folder / "ordinary.litertlm"
        plan_for(self.old).write(other)

        def untouched(path):
            graph = File(path).decoder
            result = {}
            for name in graph.signatures:
                sub = graph.subgraph(name)
                for i, op in enumerate(sub.operators):
                    if graph.name(op) != "FULLY_CONNECTED":
                        continue
                    m = graph.matrix(sub, op)
                    if m.rows != ROWS:
                        result[name, i] = m.codes.tobytes(), m.scales.tobytes()
            return result

        self.assertTrue(untouched(other))
        self.assertEqual(untouched(self.new), untouched(other))

    def test_short_scoring_context(self):
        from fast.errors import Refused

        tiny_file.write_tiny_file(self.old, cache=128)
        with self.assertRaisesRegex(Refused, "needs a nonempty tokenized prompt and its full continuation within 128 tokens"):
            compare_answers(self.old, self.old, 128, "cpu", 2, changed=True)

    def test_missing_projection(self):
        product = tiny_file._Graph.product

        def no_head(graph, x, name):
            return x if name == "head" else product(graph, x, name)

        with mock.patch.object(tiny_file._Graph, "product", no_head):
            tiny_file.write_tiny_file(self.old, hidden=64)
        self.assertIn("no stored output matrix", command("look", *self.options, self.old, code=3))

    def test_look_and_refusals(self):
        self.make()
        self.assertTrue(json.loads(command("look", *self.options, self.old, "--json"))["head"]["tied"])
        self.assertIn("--original", command("look", *self.options[:2], self.old, code=2))
        self.assertIn("head.int4", command("look", *self.options[2:], self.old, code=2))
        self.assertIn("--keep-table needs", command("look", "--keep-table", self.old, code=2))
        told = json.loads(command("look", *self.options, "--keep-table", self.old, "--json"))
        self.assertIn("so the file holds both", " ".join(told["reasons"]))
        self.assertEqual((told["head"]["tied"], told["head"]["table_kept"], told["bits"]["head"], told["bits"]["embed"]), (False, True, 4, 8))
        tiny_file.write_tiny_file(self.new, bits=4, hidden=64)
        self.assertIn("already INT4", command("look", *self.options, self.new, code=3))

    def test_head_stops_at_its_own_end(self):
        from fast.errors import Unusable

        self.make(tie=False)
        path = self.folder / read_hf.ONE
        raw = path.read_bytes()
        n = int.from_bytes(raw[:8], "little")
        header, data = json.loads(raw[8 : 8 + n]), raw[8 + n :]
        header[self.name]["data_offsets"][1] -= 4
        header["other"] = dict(dtype="F32", shape=[1], data_offsets=[len(data) - 4, len(data)])
        text = json.dumps(header).encode()
        path.write_bytes(len(text).to_bytes(8, "little") + text + data)
        with self.assertRaisesRegex(Unusable, "byte range"):
            read_hf.read_head(find_model.find_model(self.folder, head=True), self.values.shape)

    def test_only_the_requested_shard(self):
        self.make()
        d = self.folder
        config = {"text_config": {"vocab_size": ROWS, "hidden_size": 64}, "tie_word_embeddings": True}
        (d / "config.json").write_text(json.dumps(config))
        name = "model.language_model.embed_tokens.weight"
        path = d / "part.safetensors"
        index = {name: path.name, "lm_head.weight": "unused.safetensors"}
        (d / read_hf.INDEX).write_text(json.dumps({"weight_map": index}))
        raw = (d / read_hf.ONE).read_bytes()
        (d / read_hf.ONE).unlink()
        length = int.from_bytes(raw[:8], "little")
        data = json.dumps({name: json.loads(raw[8 : 8 + length])[self.name]}).encode()
        shard = len(data).to_bytes(8, "little") + data + raw[8 + length :]
        source = find_model.Source(d, "owner/model", "revision", sizes=dict.fromkeys([read_hf.INDEX, *index.values()], len(raw)) | {path.name: len(shard)})

        def fetch(repo, revision, files):
            self.assertEqual(files, [path.name])
            path.write_bytes(shard)

        with mock.patch.object(find_model, "ask_server", return_value=source), mock.patch.object(find_model, "download", fetch):
            weight = read_hf.read_head(find_model.find_model("owner/model"), self.values.shape)
            self.assertTrue(np.array_equal(weight.rows(0, ROWS), self.values))
            self.assertEqual(source.read, [path.name])

    def test_second_look_preserves_scores_and_counts(self):
        def ask(path, context, backend, threads, tasks, graphs):
            if isinstance(tasks, dict):
                return {"number": (True, [-1.0, -2.0])}, None, None
            reply = {"number": (path == "old", "123" if path == "old" else "124"), NUMBERS: {"number": ("repeat", "123")}}
            return reply | {"chances": (True, [-1.0])}, None, None

        with mock.patch("fast.check_answers._ask", ask):
            line = compare_answers("old", "new", 512, "cpu", 2, changed=True)
        self.assertFalse(line.passed)
        self.assertEqual(line.details["tasks"][0]["apart"], 0.0)
        self.assertEqual((line.details["old_right"], line.details["new_right"]), (1, 0))

    def test_ask_both_even_if_the_new_file_gets_everything_right(self):
        def ask(path, context, backend, threads, tasks, graphs):
            self.assertIn(CHANCES, tasks)
            return {"question": (path == "old", ""), "chances": (True, [1.0 if path == "old" else 2.0])}, None, None

        with mock.patch("fast.check_answers._ask", ask):
            for old, new, passed in (("old", "new", False), ("new", "old", True)):
                line = compare_answers(old, new, 512, "cpu", 2, changed=True)
                self.assertEqual(line.passed, passed)
                self.assertEqual(line.details["apart"], 1.0)


if __name__ == "__main__":
    unittest.main()
