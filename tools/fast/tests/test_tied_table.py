"""A table of the tokens that holds the same numbers as the last matrix. A GPU keeps one copy for each number of a buffer, however many graphs name it."""
import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import test_next_steps  # noqa: E402
import tiny_file  # noqa: E402
from test_front import WIDE, at_a_fixed_place, with_picture  # noqa: E402
from test_original import write_original  # noqa: E402

from fast import check_file, embedder, forms, interrupted, rewrite  # noqa: E402
from fast.container import Container, Source  # noqa: E402
from fast.embedder import EMBEDDER, FORM, WARNING, table_of  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.pack import write_sections  # noqa: E402
from fast.read_lm import read  # noqa: E402

WEIGHTS = tiny_file._random_weights
CLI = HERE.parent / "fast.py"
ADDRESS = "https://example.com/model.litertlm"


def tied(row=None, scale_row=None, other_blocks=False, tiny_row=None):
    """A small model whose last matrix matches the token table, with optional faults in a row, a scale or the layout."""
    def weights(*given):
        found = WEIGHTS(*given)
        codes, scales = found["embed"]
        codes = codes.copy()
        if row is not None:
            codes[row, -1] ^= 1
        if scale_row is not None:
            scales = scales.copy()
            scales[scale_row] *= 2
        if tiny_row is not None:
            scales = scales.copy()
            scales[tiny_row] = 2.0**-16
            found["embed"] = codes, scales
        if other_blocks:
            codes, scales = np.clip(codes, -7, 7), scales.astype("<f2")
            found["embed"] = codes, np.repeat(scales, codes.shape[1] // 16, axis=1)
            scales = np.repeat(scales, codes.shape[1] // 24, axis=1)
        return found | {"head": (codes, scales)}
    return mock.patch.object(tiny_file, "_random_weights", weights)


def packed_weights(*, inline=False, deduplicate=False):
    """Choose where the fixture stores the table and the head."""
    builder = tiny_file.litertlm_builder.LitertLmFileBuilder
    build = builder.build

    def pack(self, out):
        return build(self, out, weights_in_model_graph=inline, dedupe_shared_weights=deduplicate)

    return mock.patch.object(builder, "build", pack)


class TiedTable(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.old, self.new = self.folder / "old.litertlm", self.folder / "new.litertlm"

    def ledger(self, status="default"):
        """Read and check a copy with just the status of this form changed."""
        ledger = forms.load()
        next(e for e in ledger["forms"] if e["id"] == FORM).update(status=status, applies={"paths": ["webgpu"]} if status == "default" else {})
        path = self.folder / f"{status}.json"
        path.write_text(json.dumps(ledger))
        return forms.load(path)

    def command(self, *args):
        """Run the command with the test's ledger and the same argument parser as the script."""
        if args[0] in ("file", "test"):
            args = (*args, "--no-gpu")
        main = runpy.run_path(str(CLI))["main"]
        with mock.patch.object(sys, "argv", [str(CLI), *map(str, args)]), mock.patch.object(interrupted, "listen"):
            with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as errs:
                code = main()
        return code, out.getvalue(), errs.getvalue()

    def look(self, path, *args):
        code, out, errs = self.command("look", path, "--json", *args)
        self.assertEqual(code, 0, out + errs)
        return json.loads(out)

    def kept_vectors(self, plan, reason):
        self.assertNotIn("input", plan.form["decode"])
        self.assertIn("embeddings", plan.new.signature("decode").inputs)
        reasons = [text for text in plan.reasons if text.startswith(FORM)]
        self.assertEqual(len(reasons), 1, reasons)
        self.assertIn(reason, reasons[0])

    def numbers(self):
        """The numbers of the outside buffers that the reply graph of the new file names for its table and for its last matrix."""
        graph = check_file.File(self.new).decoder
        sub = graph.subgraph("decode")
        found = {}
        for op in sub.operators:
            tensor = sub.tensors[op.inputs[1]] if len(op.inputs) > 1 else None
            if graph.name(op) in ("EMBEDDING_LOOKUP", "FULLY_CONNECTED") and tensor.shape[0] == tiny_file.VOCABULARY:
                found[graph.name(op)] = tensor.externalBuffer
        return found["EMBEDDING_LOOKUP"], found["FULLY_CONNECTED"]

    def test_one_copy(self):
        with tied():
            tiny_file.write_tiny_file(self.old, vectors=True)
        command = [sys.executable, "-B", CLI, "file", self.old, self.new, "--form", FORM, "--threads", "2", "--no-gpu"]
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        table, head = self.numbers()
        self.assertNotEqual(table, 0)
        self.assertEqual(table, head)

    def test_other_numbers(self):
        """One other bit, and the table stays where it was."""
        with tied(row=-1):
            tiny_file.write_tiny_file(self.old, vectors=True)
        plan = rewrite.Rewrite(self.old, [FORM])
        plan.write(self.new)
        table, head = self.numbers()
        self.assertNotEqual(table, head)
        self.assertTrue(plan.compare(self.new)["same"])

    def test_only_by_name(self):
        """The table goes into decode only when somebody asks, and then a warning says what the checks do not show."""
        with tied():
            tiny_file.write_tiny_file(self.old, vectors=True)
        look = self.look(self.old)
        self.assertNotIn("input", look["form"]["decode"])
        self.assertNotIn(WARNING, look["warnings"])
        look = self.look(self.old, "--form", FORM)
        self.assertEqual(look["form"]["decode"]["input"], "tokens")
        self.assertEqual(look["warnings"].count(WARNING), 1)

    def test_default_one_copy(self):
        with tied(), packed_weights():
            tiny_file.write_tiny_file(self.old, vectors=True)
        old = read(self.old)
        self.assertNotEqual(table_of(old.container, old.config).at, old.matrices["head"].at)
        with mock.patch.object(forms, "load", return_value=self.ledger("switch")), mock.patch.object(rewrite, "table_of") as probe:
            look = self.look(self.old)
            self.assertNotIn("input", look["form"]["decode"])
            self.assertFalse([text for text in look["reasons"] if text.startswith(FORM)])
            probe.assert_not_called()
        report_path = self.folder / "report.json"
        with mock.patch.object(forms, "load", return_value=self.ledger()):
            look = self.look(self.old)
            self.assertEqual(look["form"]["decode"]["input"], "tokens")
            self.assertEqual(look["asked_for"], [])
            self.assertNotIn("input", look["form"]["prompt"])
            code, out, errs = self.command("file", self.old, self.new, "--json", report_path, "--threads", 2)
            self.assertEqual(code, 0, out + errs)
            report = json.loads(report_path.read_text())
            self.assertTrue(report["test"]["passed"])
            self.assertEqual(report["form"], look["form"])
            again = self.look(self.new)
            self.assertFalse(again["changed"])
            self.assertFalse([text for text in again["reasons"] if text.startswith(FORM)])
        table, head = self.numbers()
        self.assertNotEqual(table, 0)
        self.assertEqual(table, head)

    def test_default_uses_one_buffer_for_an_inline_table(self):
        with tied(), packed_weights(inline=True):
            tiny_file.write_tiny_file(self.old, vectors=True)
        with mock.patch.object(forms, "load", return_value=self.ledger()):
            plan = rewrite.Rewrite(self.old)
            self.assertEqual(plan.form["decode"]["input"], "tokens")
            self.assertIsNone(plan.old.matrices["embed"].section)
            plan.write(self.new)
            self.assertTrue(plan.compare(self.new)["same"])
        table, head = self.numbers()
        self.assertNotEqual(table, 0)
        self.assertEqual(table, head)

    def test_default_keeps_a_head_stored_with_the_embedder(self):
        with tied(), packed_weights(deduplicate=True):
            tiny_file.write_tiny_file(self.old, vectors=True)
        with mock.patch.object(forms, "load", return_value=self.ledger()):
            plan = rewrite.Rewrite(self.old)
            self.assertEqual(plan.form["decode"]["input"], "tokens")
            self.assertEqual(plan.old.matrices["head"].section.model_type, EMBEDDER)
            plan.write(self.new)
            self.assertTrue(plan.compare(self.new)["same"])
        self.assertEqual(read(self.new).matrices["head"].section.model_type, EMBEDDER)
        table, head = self.numbers()
        self.assertNotEqual(table, 0)
        self.assertEqual(table, head)

    def test_default_with_other_numbers_scales_and_layout(self):
        """Then the table goes inside as a matrix of its own, and the report says what that costs."""
        for change in (dict(row=-1), dict(scale_row=-1), dict(other_blocks=True)):
            with self.subTest(**change), tied(**change), packed_weights():
                tiny_file.write_tiny_file(self.old, vectors=True)
                with mock.patch.object(forms, "load", return_value=self.ledger()):
                    with mock.patch.object(embedder, "LARGEST_SHARE", 0.001):
                        self.kept_vectors(rewrite.Rewrite(self.old), "% larger. --form input.tokens puts it in")
                        self.assertEqual(rewrite.Rewrite(self.old, [FORM]).form["decode"]["input"], "tokens")
                    plan = rewrite.Rewrite(self.old)
                    self.assertEqual(plan.form["decode"]["input"], "tokens")
                    self.assertTrue(any("a matrix of its own, about 0.0" in text for text in plan.reasons), plan.reasons)
                    self.new.unlink(missing_ok=True)
                    plan.write(self.new)
                    table, head = self.numbers()
                    self.assertNotEqual(table, head)
                    self.assertTrue(plan.compare(self.new)["same"])

    def test_default_leaves_out_other_numbers(self):
        """The timings are of tables in 4 and 8 bits."""
        with tied():
            tiny_file.write_tiny_file(self.old, vectors=True)
            for bits in (2, 16):
                table = mock.Mock(at=None, bits=bits, shape=(8, 48))
                with self.subTest(bits=bits), mock.patch.object(rewrite, "table_of", return_value=table), mock.patch.object(rewrite, "equal", return_value=True):
                    with mock.patch.object(forms, "load", return_value=self.ledger()):
                        self.assertIn(f"{bits}-bit numbers", " ".join(rewrite.Rewrite(self.old).reasons))

    def test_same_bytes_with_other_scales(self):
        """A GPU makes one matrix of tensors that name the same bytes, so one of the two would be wrong without a word."""
        for change in (dict(scale_row=-1), dict(other_blocks=True)):
            with self.subTest(**change), tied(**change), packed_weights(deduplicate=True):
                tiny_file.write_tiny_file(self.old, vectors=True)
                with mock.patch.object(forms, "load", return_value=self.ledger()):
                    self.kept_vectors(rewrite.Rewrite(self.old), "share a storage address but differ in layout or scales")
                    self.assertRaisesRegex(Refused, "Keep the token lookup in its separate graph", rewrite.Rewrite, self.old, [FORM])

    def test_default_leaves_out_small_scales(self):
        """Keep token lookup separate if a row has nonzero codes and a scale below the GPU rewrite's 2^-14 cutoff."""
        with tied(tiny_row=5):
            tiny_file.write_tiny_file(self.old, vectors=True)
        with mock.patch.object(forms, "load", return_value=self.ledger()):
            self.kept_vectors(rewrite.Rewrite(self.old), "1 row of the token table would need a scale below 2^-14")
            self.assertRaisesRegex(Refused, "1 row with nonzero codes", rewrite.Rewrite, self.old, [FORM])

    def test_table_too_large_for_half(self):
        def big(*args):
            weights = WEIGHTS(*args)
            weights["embed"][1][-1] = scale
            weights["embed"][0][-1, 0] = -128
            return weights

        for scale in (131072, 512):
            with self.subTest(scale=scale), mock.patch.object(tiny_file, "_random_weights", big):
                tiny_file.write_tiny_file(self.old, vectors=True)
                with mock.patch.object(forms, "load", return_value=self.ledger()):
                    self.kept_vectors(rewrite.Rewrite(self.old), "range of 16 bits")
                self.assertRaisesRegex(Refused, "range of 16 bits", rewrite.Rewrite, self.old, [FORM])

    def test_default_leaves_out_cpu(self):
        with tied():
            tiny_file.write_tiny_file(self.old, vectors=True)
        with mock.patch.object(forms, "load", return_value=self.ledger()):
            self.kept_vectors(rewrite.Rewrite(self.old, path="cpu"), "timings are on GPUs")
            self.assertEqual(rewrite.Rewrite(self.old, [FORM], path="cpu").form["decode"]["input"], "tokens")

    def test_default_with_a_front(self):
        for decoder, sizes in ((with_picture(), WIDE), (at_a_fixed_place(), dict(vectors=True))):
            with self.subTest(sizes=sizes), tied(), mock.patch.object(tiny_file, "_Decoder", decoder):
                tiny_file.write_tiny_file(self.old, **sizes)
                with mock.patch.object(forms, "load", return_value=self.ledger()):
                    plan = rewrite.Rewrite(self.old)
                    if sizes == WIDE:
                        self.kept_vectors(plan, "read the input `embeddings`")
                        self.assertRaisesRegex(Refused, "read the input", rewrite.Rewrite, self.old, [FORM])
                    else:
                        self.assertEqual(plan.form["decode"]["input"], "tokens")
                        plan.write(self.new)
                        self.assertTrue(plan.compare(self.new)["same"])

    def test_default_leaves_out_two_embedders(self):
        with tied():
            tiny_file.write_tiny_file(self.old, vectors=True)
        old = Container(self.old)
        sections = [(s.number, s.items, lambda s=s: [old.data(s)]) for s in old.sections]
        extra = next(part for part in sections if part[1].get("model_type") == EMBEDDER)
        write_sections(self.new, [*sections, extra], old.system, old.version)
        with mock.patch.object(forms, "load", return_value=self.ledger()):
            self.kept_vectors(rewrite.Rewrite(self.new), "has 2 graphs")
            self.assertRaisesRegex(Refused, "has 2 graphs", rewrite.Rewrite, self.new, [FORM])

    def test_default_leaves_out_an_embedder_without_signatures(self):
        with tied():
            tiny_file.write_tiny_file(self.old, vectors=True)
        old = Container(self.old)
        model = next(s for s in old.sections if s.kind == "TFLiteModel" and s.model_type == EMBEDDER)
        parts = [(s.number, s.items, lambda s=s: [test_next_steps.no_decoder() if s is model else old.data(s)]) for s in old.sections]
        write_sections(self.new, parts, old.system, old.version)
        with mock.patch.object(forms, "load", return_value=self.ledger()):
            self.kept_vectors(rewrite.Rewrite(self.new), "no readable token table")

    def test_remote_samples_rows_and_checks_all_scales(self):
        for change, wanted in (({}, True), (dict(row=1), True), (dict(row=-1), False), (dict(scale_row=1), False)):
            with self.subTest(**change), tied(**change), packed_weights():
                tiny_file.write_tiny_file(self.old, vectors=True)
                data, reads = self.old.read_bytes(), []
                old = read(self.old)
                table, head = table_of(old.container, old.config), old.matrices["head"]
                with mock.patch.object(forms, "load", return_value=self.ledger()):
                    with mock.patch.object(Source, "BLOCK", 128), test_next_steps.Server.ranges(data, reads):
                        look = self.look(ADDRESS)
                        self.assertEqual(look["form"]["decode"].get("input"), "tokens")
                        why = "64 rows and all scales match" if wanted else "a matrix of its own"
                        self.assertTrue(any(why in line for line in look["reasons"]), look["reasons"])
                        for matrix in (table, head):
                            size = matrix.shape[0] * matrix.shape[1]
                            fetched = sum(max(0, min(end, matrix.at + size) - max(start, matrix.at)) for start, end in reads)
                            self.assertLess(fetched, size)
                            if wanted:
                                self.assertGreaterEqual(fetched, 64 * matrix.shape[1])
                        if change == dict(row=1):
                            self.assertTrue(any("depends on all rows being the same" in text for text in look["reasons"]))
                            sampled = rewrite.Rewrite(ADDRESS)
                            self.assertRaisesRegex(Unusable, "differ in a full comparison", sampled.write, self.new)
                            self.assertFalse(self.new.exists())
                    if change:
                        plan = rewrite.Rewrite(self.old)
                        self.assertTrue(any("a matrix of its own" in text for text in plan.reasons), plan.reasons)
                        if change == dict(row=1):
                            plan.write(self.new)
                            self.assertEqual(read(self.new).config.decode_input, "tokens")
                            self.assertTrue(plan.compare(self.new)["same"])

    def test_model_bytes(self):
        original = self.folder / "original"
        original.mkdir()
        write_original(original, "llama")
        results = []
        for status in ("switch", "default"):
            path = self.folder / f"{status}.litertlm"
            with mock.patch.object(forms, "load", return_value=self.ledger(status)):
                code, out, errs = self.command("model", original, path, "--bits", 8, "--context", 256, "--threads", 2, "--no-test", "--why")
                self.assertEqual(code, 0, out + errs)
                self.assertEqual(f"form      {FORM}: With the table inside" in out, status == "default")
            results.append(path.read_bytes())
        self.assertEqual(*results)


if __name__ == "__main__":
    unittest.main()
