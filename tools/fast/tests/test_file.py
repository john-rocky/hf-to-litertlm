"""The commands `look` and `file` on small random models: what they write, what they refuse, and what they leave behind.

    python -m unittest tests.test_file        or        python tests/test_file.py"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import behind_the_header, write_tiny_file  # noqa: E402

from fast import pack  # noqa: E402
from fast.container import KIND, Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.forms import OLDEST_RUNTIME  # noqa: E402
from fast.pack import write_sections  # noqa: E402
from fast.rewrite import Rewrite  # noqa: E402


def fast(*arguments):
    """(exit code, everything that was printed)"""
    if arguments[0] in ("file", "test") and "--gpu" not in arguments and "--no-gpu" not in arguments:
        arguments = (*arguments, "--no-gpu")
    command = [sys.executable, "-B", str(HERE.parent / "fast.py"), *map(str, arguments)]
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return done.returncode, done.stdout


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.old, self.new, self.report = (self.folder / name for name in ("old.litertlm", "new.litertlm", "report.json"))

    def left(self):
        return sorted(path.name for path in self.folder.iterdir())

    def write(self, *arguments):
        """`file` from self.old to self.new: exit code, text, report."""
        code, text = fast("file", self.old, self.new, "--json", self.report, "--threads", 2, *arguments)
        return code, text, json.loads(self.report.read_text())


class Written(Folder):
    def test_a_link_of_the_hub_cache(self):
        """The cache of the hub holds a file under a name without a suffix, and a link with the right name points to it."""
        blob, link = self.folder / "0123456789abcdef", self.folder / "linked.litertlm"
        write_tiny_file(self.old)
        self.old.rename(blob)
        try:
            link.symlink_to(blob)
        except OSError:
            self.skipTest("no links on this disk")
        code, said = fast("file", link, self.new)
        self.assertEqual((code, self.new.exists()), (0, True), said)

    def test_new_file(self):
        for bits in (8, 4):
            with self.subTest(bits=bits):
                write_tiny_file(self.old, bits)
                before = hashlib.sha256(self.old.read_bytes()).hexdigest()
                code, text, report = self.write()
                self.assertEqual((code, report["rewrite"], report["exit"]), (0, "whole", 0), text)
                self.assertTrue(report["same_weights"]["same"] and report["test"]["passed"], text)
                self.assertEqual(report["output"]["sha256"], hashlib.sha256(self.new.read_bytes()).hexdigest())
                self.assertEqual(before, hashlib.sha256(self.old.read_bytes()).hexdigest())
                self.assertLess(report["operators"]["after"], report["operators"]["before"])
                self.assertIn(f"LiteRT-LM {OLDEST_RUNTIME} or later opens the new file", text)
                self.assertEqual(self.left(), ["new.litertlm", "old.litertlm", "report.json"])
                code, text = fast("file", self.new, self.folder / "again.litertlm", "--no-test")
                self.assertEqual((code, "fast form already" in text, len(self.left())), (0, True, 3), text)
                self.new.unlink(), self.report.unlink()

    def test_notes_that_can_not_be_read(self):
        """Those for an engine of embeddings stay as they are, for this runtime does not read them. Those about the model itself have to be sound."""
        write_tiny_file(plain := self.folder / "plain.litertlm")
        c, cut = Container(plain), b"\x0a\x05ab"
        sections = [(s.number, s.items, lambda s=s: [c.data(s)]) for s in c.sections]
        write_sections(self.old, [*sections, (KIND.EmbeddingMetadataProto, {}, lambda: [cut])], c.system, c.version)
        code, text, _ = self.write()
        self.assertEqual(code, 0, text)
        self.assertEqual([bytes(Container(self.new).data(s)) for s in Container(self.new).sections if s.kind == "EmbeddingMetadataProto"], [cut])
        self.old.unlink()
        write_sections(self.old, [(n, items, (lambda: [cut]) if n == KIND.LlmMetadataProto else data) for n, items, data in sections], c.system, c.version)
        code, text = fast("look", self.old)
        self.assertEqual((code, "notes about the model can not be read" in text), (2, True), text)

    def test_gains_of_equal_numbers(self):
        """The gain of a norm begins as a row of ones, and a model that was not trained keeps it."""
        every = ("norm", "0.in_norm", "0.post_norm", "1.in_norm", "1.post_norm")
        for equal, heads in ((every, 2), (("1.in_norm",), 2), (("norm",), 1)):
            with self.subTest(equal=equal, kv_heads=heads):
                write_tiny_file(self.old, equal=equal, kv_heads=heads)
                code, text, report = self.write()
                self.assertEqual((code, report["rewrite"]), (0, "whole"), text)
                self.assertTrue(report["same_weights"]["same"] and report["test"]["passed"], text)
                code, text = fast("file", self.new, self.folder / "again.litertlm", "--no-test")
                self.assertEqual((code, "fast form already" in text), (0, True), text)
                self.new.unlink(), self.report.unlink()

    def test_low_scores(self):
        """Some kernels hide a slot with the score -10,000. A model whose true scores are lower gets another attention, in a second round."""
        write_tiny_file(self.old, 8, far=-12000)
        code, text, report = self.write()
        self.assertEqual((code, report["test"]["passed"]), (0, True), text)
        self.assertEqual(report["first_round"]["form"]["prompt"]["attention"], "one_operator")
        self.assertEqual(report["form"]["prompt"]["attention"], "two_products")
        self.assertEqual(self.left(), ["new.litertlm", "old.litertlm", "report.json"])
        code, text = fast("file", self.new, self.folder / "again.litertlm", "--no-test")
        self.assertEqual((code, "fast form already" in text, len(self.left())), (0, True, 3), text)


class Asked(Folder):
    def test_forms_by_name(self):
        write_tiny_file(self.old)
        for name, place, part in (("attention.two_products", "decode", "attention"), ("prompt:attention.two_products", "prompt", "attention"), ("rotation.operator", "decode", "rotation")):
            with self.subTest(form=name):
                code, text = fast("look", self.old, "--json", "--form", name)
                self.assertEqual((code, json.loads(text)["form"][place][part]), (0, name.rpartition(".")[2]), text)
        code, text = fast("look", self.old, "--form", "activations.fp16")  # the small file does not ask for 32 bits
        self.assertEqual((code, "16 bits already" in text), (3, True), text)

    def test_a_new_file_in_another_form(self):
        """The tool reads its own files, and turns one into another form with the content that the old file gives with it."""
        write_tiny_file(self.old)
        code, text, report = self.write("--no-test")
        self.assertEqual(code, 0, text)
        other = {"one_operator": "two_products", "two_products": "one_operator"}[report["form"]["decode"]["attention"]]
        written = [self.folder / name for name in ("from_old.litertlm", "from_new.litertlm")]
        for source, target in zip((self.old, self.new), written):
            code, text = fast("file", source, target, "--no-test", "--form", f"decode:attention.{other}")
            self.assertEqual((code, target.exists()), (0, True), text)
        old, new, first = map(behind_the_header, (*written, self.new))
        self.assertTrue(old == new != first)

    def test_only_a_gpu_can_tell(self):
        """A file that computes in 16 bits instead of 32 does not get its name before a GPU has answered with it."""
        plain = self.folder / "plain.litertlm"
        write_tiny_file(plain)
        c = Container(plain)
        notes = lambda s: s.items | ({"prefer_activation_type": "fp32"} if s.kind == "TFLiteModel" else {})
        write_sections(self.old, [(s.number, notes(s), lambda s=s: [c.data(s)]) for s in c.sections], c.system, c.version)
        code, text = fast("look", self.old)
        self.assertEqual((code, "in 32-bit numbers" in text), (0, True), text)
        code, text, report = self.write("--form", "activations.fp16")
        self.assertEqual((code, report["test"]["passed"], "unchecked GPU verification is incomplete" in text), (1, False, True), text)
        self.assertEqual(self.left(), ["new.unchecked.litertlm", "old.litertlm", "plain.litertlm", "report.json"])
        new = next(s for s in Container(self.folder / "new.unchecked.litertlm").sections if s.kind == "TFLiteModel")
        self.assertEqual(new.items["prefer_activation_type"], "fp16")
        for name in ("new.unchecked.litertlm", "report.json"):
            (self.folder / name).unlink()
        code, text, report = self.write("--form", "activations.fp16", "--no-test")  # nobody asked for the test, and still only a GPU can tell
        self.assertEqual((code, report["test"], "unchecked GPU verification is incomplete" in text, "Answer checks did not run" in text), (1, "not run", True, False), text)
        self.assertEqual(self.left(), ["new.unchecked.litertlm", "old.litertlm", "plain.litertlm", "report.json"])


class Packed(Folder):
    def test_unnamed_decoder(self):
        from fast.plans import plan_for

        write_tiny_file(self.old, cache=64, prompts=(16, 4))
        c = Container(self.old)
        for index, notes in enumerate(({}, {"prefer_activation_type": "fp32"}, {"author": "somebody"})):
            with self.subTest(notes=notes):
                old, new = (self.folder / f"{name}{index}.litertlm" for name in ("old", "new"))
                items = {"TFLiteModel": notes, "TFLiteWeights": {}}
                write_sections(old, [(s.number, items.get(s.kind, s.items), lambda s=s: [c.data(s)]) for s in c.sections], c.system)
                plan = plan_for(old)
                plan.write(new)
                self.assertTrue(plan.compare(new)["same"])
                result = Container(new)
                graph = next(s for s in result.sections if s.kind == "TFLiteModel")
                self.assertEqual(graph.model_type, "tf_lite_prefill_decode")
                self.assertTrue(notes.items() <= graph.items.items())
                self.assertEqual(result.weights_of(graph.model_type).model_type, graph.model_type)

    def test_notes_when_the_last_weight_moves_inside(self):
        import tiny_file
        from test_widened import halves, widened

        def matrix(g, name):
            if name != "embed":
                return widened(g, name)
            table = halves(g, name).astype("<f4")
            return g.floats(table, table.shape)

        with mock.patch.object(tiny_file._Graph, "matrix", matrix):
            write_tiny_file(self.old, cache=64, prompts=(16, 4))
        c = Container(self.old)
        notes = {"TFLiteWeights": {"license": "test", "author": "weights"}, "TFLiteModel": {"author": "graph"}}
        controls = dict(Backend_Constraint="gpu", PREFER_ACTIVATION_TYPE="fp32", MODEL_TYPE="tf_lite_embedder",
                        model_spread="none", model_rounding="other", nemotron_h="M")
        notes["TFLiteWeights"].update(controls)
        middle = self.folder / "with_notes.litertlm"
        write_sections(middle, [(s.number, s.items | notes.get(s.kind, {}), lambda s=s: [c.data(s)]) for s in c.sections], c.system)
        plan = Rewrite(middle, ["attention.two_products"])
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        result = Container(self.new)
        result.check_hashes()
        self.assertFalse(any(s.kind == "TFLiteWeights" for s in result.sections))
        graph = next(s for s in result.sections if s.kind == "TFLiteModel")
        self.assertEqual((graph.items["license"], graph.items["author"]), ("test", "graph"))

        self.assertTrue(controls.keys().isdisjoint(graph.items))
        again = Rewrite(self.new, ["attention.two_products"])
        self.assertTrue(again.is_fast)
        self.assertEqual((again.form, again.needs_gpu), (plan.form, plan.needs_gpu))

    def test_notes_after_two_rewrites(self):
        import numpy as np
        from fast.check_file import File
        from fast.plans import plan_for

        write_tiny_file(self.old, cache=64, prompts=(16, 4))
        first = Rewrite(self.old)
        parts = []
        for kind, notes, pieces in first._parts():
            if kind == "TFLiteWeights":
                notes = notes | {"license": "test"}
            if kind == "TFLiteModel":
                m = pack.tfl.ModelT.InitFromPackedBuf(b"".join(pieces()), 0)
                m.metadata, m.metadataBuffer = [], [1]
                for name in (b"CONVERSION_METADATA", b"min_runtime_version", b"model_control_dependencies", b"buffer_location"):
                    b, entry = pack.tfl.BufferT(), pack.tfl.MetadataT()
                    b.data = np.frombuffer(name + b"\0", "u1")
                    entry.name, entry.buffer = name, len(m.buffers)
                    m.buffers.append(b)
                    m.metadata.append(entry)
                pieces = lambda: [pack.packed(m, b"TFL3")]
            parts.append((kind, notes, pieces))
        middle = self.folder / "middle.litertlm"
        write_sections(middle, parts)
        plan = plan_for(middle, ["attention.two_products"])
        words = list(plan.words(plan.report()))
        left_out = ["min_runtime_version", "model_control_dependencies", "buffer_location", "metadata_buffer"]
        self.assertEqual(plan.report()["omitted_metadata"], left_out)
        for name in left_out:  # every exported file has some of these, and only an unknown one is worth a line
            self.assertEqual(any(line.startswith("look at   ") and name in line for line in words), name == "model_control_dependencies", words)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        result = Container(self.new)
        self.assertEqual(result.weights_of("tf_lite_prefill_decode").items["license"], "test")
        for s in result.sections:
            self.assertEqual(hashlib.sha256(result.data(s)).hexdigest(), s.items["sha256"])
        m = File(self.new).decoder.model
        self.assertIsNone(m.metadataBuffer)
        self.assertEqual([n.name for n in m.metadata], [b"CONVERSION_METADATA"])
        for n in m.metadata:
            self.assertEqual(bytes(m.buffers[n.buffer].data), n.name + b"\0")

    def test_a_list_that_is_there_twice(self):
        """The proof on the finished file sees a shape and the inputs of an operator that are the same bytes."""

        def once(self, x):
            key = x.dtype.str, x.tobytes()
            if key not in self.seen:
                self.seen[key] = super(pack.Builder, self).CreateNumpyVector(x)
            return self.seen[key]

        write_tiny_file(self.old)
        plan = Rewrite(self.old)
        plan.write(self.new)
        self.assertGreater(plan.compare(self.new)["lists_in_a_place_of_their_own"], 500)
        self.new.unlink()
        with mock.patch.object(pack.Builder, "CreateNumpyVector", once):
            plan.write(self.new)
        self.assertRaisesRegex(Refused, "are the same bytes", plan.compare, self.new)


class NotWritten(Folder):
    def ends(self, code, words, *arguments):
        """The command ends with this code and these words, without a Python error, and leaves nothing new behind."""
        before = self.left()
        got, text = fast(*arguments)
        self.assertEqual((got, words in text, "Traceback" in text), (code, True, False), text)
        self.assertEqual(self.left(), before)

    def test_other_models(self):
        write_tiny_file(self.old, 8, cache=510)
        self.ends(3, "multiple of 4", "file", self.old, self.new)

    def test_a_file_for_another_program(self):
        """The decoder of a speech model has the graphs of any other decoder, but litert-lm finds it by its name and needs notes about the model."""
        write_tiny_file(plain := self.folder / "plain.litertlm")
        c = Container(plain)
        name = lambda s: s.items | ({"model_type": "tf_lite_talker"} if s.kind == "TFLiteModel" else {})
        for items, left_out, words in ((name, "", "no decoder that litert-lm would open: its models are talker"), (lambda s: s.items, "LlmMetadataProto", "no notes about the model")):
            with self.subTest(words=words):
                write_sections(self.old, [(s.number, items(s), lambda s=s: [c.data(s)]) for s in c.sections if s.kind != left_out], c.system, c.version)
                for command in (("look", self.old), ("file", self.old, self.new, "--no-test")):
                    code, text = fast(*command)
                    self.assertEqual((code, words in text, text.count("litert-lm")), (3, True, 1), text)
                self.assertEqual(self.left(), ["old.litertlm", "plain.litertlm"])
                self.old.unlink()

    def test_damage(self):
        write_tiny_file(self.old)
        data = bytearray(self.old.read_bytes())
        whole = bytes(data)
        self.old.write_bytes(whole[: len(whole) // 2])
        self.ends(2, "cut off", "file", self.old, self.new)
        self.old.write_bytes(b"something else")
        self.ends(2, "does not hold", "look", self.old)
        self.old.write_bytes(b"")
        self.ends(2, "is empty", "look", self.old)

    def test_names(self):
        write_tiny_file(self.old)
        self.new.write_bytes(b"mine")
        self.ends(2, "is there already", "file", self.old, self.new)
        self.assertEqual(self.new.read_bytes(), b"mine")
        self.ends(2, "there is no file", "look", self.folder / "nothing.litertlm")
        self.ends(2, "has to end with", "file", self.old, self.folder / "new.bin")
        self.ends(2, "there is no folder", "file", self.old, self.folder / "nowhere" / "new.litertlm")
        self.ends(2, "not a number above 0", "file", self.old, self.folder / "b.litertlm", "--threads", "0")
        self.ends(2, "there is no form", "look", self.old, "--form", "attention.fastest")
        self.ends(2, "or later", "look", self.old, "--runtime", "0.17.0")


if __name__ == "__main__":
    unittest.main()
