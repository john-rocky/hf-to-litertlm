"""A file that asks a GPU for 32-bit numbers is not written again with that note unless somebody says so."""
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from litert_lm_builder.tflite_schema_py_generated import TensorType

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_command_forms import CLI, cli
from test_file import fast
from test_inplace import OddDecoder, no_angles, weights_inside
from test_mamba import N, Mamba
import test_next_steps
from test_precision import changed

from fast import half_places, largest, precision
from fast.arguments import KEEP_FULL
from fast.container import Container
from fast.inplace import NothingToEdit, find_decoder, plan_edits
from fast.old_graph import Model
from fast.skim import Skim


def plans_refusal(path):
    try:
        plan_edits(Container(path))
    except NothingToEdit as why:
        return why


class FullFloats(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source, self.old, self.new = (self.folder / f"{name}.litertlm" for name in ("source", "old", "new"))

    def note(self, path):
        return find_decoder(Container(path)).items.get(precision.NOTE)

    def full(self, cache=2048, change=no_angles, scores=False):
        """A file with room for `cache` tokens that asks for 32 bits. With `scores` its prompt graphs compute scores that nobody reads."""
        for path in (self.source, self.old):
            path.unlink(missing_ok=True)
        with patch.object(tiny_file, "_Decoder", OddDecoder if scores else tiny_file._Decoder):
            tiny_file.write_tiny_file(self.source, cache=cache, prompts=(256, 16))
        weights_inside(self.source, self.old, change, {precision.NOTE: "fp32"})

    def advice(self, *forms, path=None, **more):
        container = Container(self.old)
        section = find_decoder(container)
        way = precision.way_out(section, Skim(Model(container.source, section.begin)), forms, path, **more)
        return way and way.text

    def test_it_stops_and_names_the_forms(self):
        """The prompt graphs can be made shorter, so there would be a new file, and it would ask for 32 bits like the old one."""
        for flag in ((), ("--in-place",)):
            with self.subTest(flag=flag):
                self.full(scores=True)
                before, report = self.old.read_bytes(), self.folder / f"report{len(flag)}.json"
                code, words = fast("file", self.old, self.new, *flag, "--no-test", "--json", report)
                self.assertEqual(code, 3, words)
                for part in (precision.STAYS, f"--form {precision.FORM} or --form {precision.ACCUM}", f"--form {KEEP_FULL}", "sixteen OLD", "Nothing was written."):
                    self.assertIn(part, words)
                self.assertNotIn("can not make this file faster", words)
                self.assertEqual(list(self.folder.glob("new*.litertlm")), [])
                self.assertFalse(json.loads(report.read_text())["changed"])
                self.assertIn("sixteen OLD", json.loads(report.read_text())["numbers_in_32_bits"])
                self.assertEqual(self.old.read_bytes(), before)

    def test_prompt_lengths_keep_the_request(self):
        tiny_file.write_tiny_file(self.source, cache=256, prompts=(48, 12))
        changed(self.source, self.old, lambda *_: False, "fp32")
        cli("file", self.old, self.new, "--prompt-lengths", 32, "--threads", 1, "--no-test")
        self.assertEqual(self.note(self.new), "fp32")

    def test_a_graph_written_anew(self):
        """The old graph computes its angles and the new one does not, so 16 bits are possible in the new file."""
        tiny_file.write_tiny_file(self.source, cache=2048, prompts=(256, 16))
        changed(self.source, self.old, lambda *_: False, "fp32")
        code, words = fast("file", self.old, self.new, "--no-test")
        self.assertEqual(code, 3, words)
        self.assertIn(f"--form {precision.FORM}", words)
        self.assertNotIn("computes angles", words)

    def test_look_says_it_too(self):
        for scores in (True, False):  # without scores to cut nothing else is left to change, and the advice is the same
            with self.subTest(scores=scores):
                self.full(scores=scores)
                code, words = fast("look", self.old)
                self.assertEqual(code, 0 if scores else 3, words)
                self.assertIn(f"--form {precision.FORM}", words)
                self.assertNotIn("can not make this file faster", words)
                if scores:  # the command that it names runs
                    self.assertIn(" --form FORM, with one of the forms above", words)
                code, words = fast("look", self.old, "--json")
                self.assertEqual(code, 0 if scores else 3, words)
                self.assertIn("sixteen OLD", json.loads(words[words.index("{"):])["numbers_in_32_bits"])
        self.full(scores=True)
        code, words = fast("look", self.old, "--form", KEEP_FULL)
        self.assertNotIn("sixteen OLD", words)
        self.assertNotIn("--form FORM", words)

    def test_the_form_goes_by_the_room(self):
        for cache, runtime, found in ((2048, None, (precision.FORM, precision.ACCUM)), (2048, "0.20.0", (precision.FORM,)), (8192, None, (precision.ACCUM,)), (8192, "0.20.0", ())):
            with self.subTest(cache=cache, runtime=runtime):
                self.full(cache)
                line = self.advice(runtime=runtime)
                named = " or ".join(f"--form {form}" for form in found)
                self.assertIn(f"names {named}, use that form with --gpu" if found else f"{precision.ACCUM} requires LiteRT-LM 0.21.0 or later.", line)
        for form in (precision.FORM, precision.ACCUM, "products.fp16", "decode:mamba.step", KEEP_FULL):
            self.assertIsNone(self.advice(form))
        self.assertIsNone(self.advice(path="cpu"))
        self.assertIsNotNone(self.advice("decode:attention.one_operator", path="webgpu"))

    def test_sixteen_advice_for_sound(self):
        from fast.pack import write_sections

        self.full(cache=512)
        box = Container(self.old)
        parts = [(s.number, s.items, lambda s=s: [box.data(s)]) for s in box.sections]
        sections = {s.kind: s for s in box.sections}
        parts.append(("TFLiteModel", {"model_type": "tf_lite_audio_encoder_hw"},
                      lambda: [box.data(sections["TFLiteModel"])]))
        write_sections(self.new, parts, box.system, box.version)
        self.assertIn("16 bits  ok", cli("sixteen", self.new, "--threads", 1))
        self.assertIn("Run `fast.py sixteen OLD`", fast("look", self.new)[1])

    def test_blocks_read_for_products(self):
        """A matrix lies inside the graph. Asking whether it is there needs only its length."""
        def small(model):
            for g in model.subgraphs:
                for t in g.tensors:
                    if t.quantization:
                        t.quantization.scale = t.quantization.scale * 2.0**-16

        tiny_file.write_tiny_file(self.source, layers=1, hidden=512, ffn=5120)
        weights_inside(self.source, self.old, small, {precision.NOTE: "fp32"})
        data = self.old.read_bytes()
        for flags, code in ((("--in-place",), 3), ((), 0)):
            with self.subTest(flags=flags), test_next_steps.Server.ranges(data, reads := []):
                words = cli("look", "https://example.invalid/model.litertlm", *flags, code=code)
                self.assertIn("32-bit", words)
                self.assertLessEqual(len(set(reads)), 4)

    def test_measuring_needs_a_local_file(self):
        self.full(change=lambda _: None)
        with test_next_steps.Server.ranges(self.old.read_bytes(), []), patch.object(largest, "read", side_effect=AssertionError):
            words = cli("look", "https://example.invalid/model.litertlm", "--form", half_places.FORM, code=2)
        self.assertIn("on this machine", words)

    def test_who_names_the_old_numbers_gets_them(self):
        tiny_file.write_tiny_file(self.source, cache=2048, prompts=(256, 16))
        changed(self.source, self.old, lambda *_: False, "fp32")
        code, words = fast("file", self.old, self.new, "--form", KEEP_FULL, "--threads", 2, "--no-gpu")
        self.assertEqual(code, 0, words)
        self.assertEqual(self.note(self.new), "fp32")
        self.assertIn(f"--form {KEEP_FULL}", str(Container(self.new).system.get("made_with", "")) + words)
        code, words = fast("look", self.old, "--form", KEEP_FULL)
        self.assertEqual((code, "sixteen OLD" in words), (0, False), words)
        code, words = fast("file", self.new, self.folder / "again.litertlm", "--no-test")  # nothing is left to change, so there is no question
        self.assertEqual(code, 0, words)
        self.assertIn("Nothing was written.", words)

    def test_files_without_the_question(self):
        for note, path in ((False, None), ("fp16", None), ("fp32", "cpu")):
            with self.subTest(note=note, path=path):
                for p in (self.source, self.old, self.new):
                    p.unlink(missing_ok=True)
                tiny_file.write_tiny_file(self.source, cache=2048, prompts=(256, 16))
                changed(self.source, self.old, lambda *_: False, note)
                code, words = fast("file", self.old, self.new, "--no-test", *(("--path", path) if path else ()))
                self.assertEqual((code, "sixteen OLD" in words), (0, False), words)

    def test_where_16_bits_are_not_possible(self):
        """Angles computed in the graph go wrong in 16 bits. The sentence says so and offers only the old numbers."""
        self.full(change=lambda _: None)
        line = self.advice(products=True)
        self.assertIn("computes angles itself", line)
        self.assertIn(KEEP_FULL, line)
        self.assertNotIn("sixteen", line)
        nothing = plans_refusal(self.old)
        self.assertIn("--form products.fp16 --gpu", nothing.way_out.text)

    def test_where_nothing_can_be_chosen(self):
        """The edit is written, and a sentence says that the new file asks for 32 bits like the old one."""
        self.full(change=lambda _: None, scores=True)
        with patch.object(half_places, "possible", lambda *_: False):  # as with a row in every matrix that has too small a scale
            words = cli("file", self.old, self.new, "--in-place", "--no-test", "--no-gpu")
        self.assertIn("look at   " + precision.STAYS, words)
        self.assertIn("So there is no form to choose, and the request stays.", words)
        self.assertEqual(self.note(self.new), "fp32")

    def test_a_file_for_a_gpu_alone(self):
        """--path cpu is no answer for a file that says it runs on a GPU only."""
        self.full()
        self.assertIsNone(self.advice(path="cpu"))
        for backends, asked in (("gpu", True), ("cpu", False), ("cpu,gpu", False)):
            weights_inside(self.source, self.old, no_angles, {precision.NOTE: "fp32", "backend_constraint": backends})
            self.assertEqual(self.advice(path="cpu") is not None, asked, backends)

    def test_most_products_count(self):
        """A single product in 16 bits, or prompts alone in 16 bits, do not make a file one that computes in 16 bits."""
        def skim_of(*graphs):
            graph = lambda halves: SimpleNamespace(operators=[SimpleNamespace(name="BATCH_MATMUL" if half is None else "FULLY_CONNECTED", inputs=(0, 1) if half is None else (half, 0)) for half in halves],
                                                   kind=lambda half: TensorType.FLOAT16 if half else TensorType.FLOAT32, _tensors=[None, "stored"])
            return SimpleNamespace(signatures={i: SimpleNamespace(graph=graph(halves)) for i, halves in enumerate(graphs)})

        with patch.object(largest, "key_of", lambda _, table: table):  # three matrices that stand in another operator
            self.assertFalse(precision.takes_half(skim_of((1, None, None, None))))
        for graphs, half in ((((0, 0, 0, 1), (0, 0, 0, 0)), False), (((0, 0, 0, 0), (1, 1, 1, 1)), False), (((1, 1, 1, 0), (1, 1, 1, 0)), True), (((1, 1, 0, 0), ()), True), (((), ()), False)):
            self.assertEqual(precision.takes_half(skim_of(*graphs)), half, graphs)

    def test_a_note_that_the_rewrite_brings(self):
        """Other prompt lengths select mamba.step by themselves, and the new file asks for 32 bits where the old one did not."""
        with patch.object(tiny_file, "_Decoder", Mamba):
            tiny_file.write_tiny_file(self.old, layers=3, hidden=N, cache=64, prompts=(5, 2, 1), damage="prefill_5", fault="", parallel=False, gain=True)
        self.assertIsNone(self.note(self.old))
        code, words = fast("file", self.old, self.new, "--prompt-lengths", "8,2,1", "--no-test")
        self.assertIn(f"{precision.COMES} Nothing was written.", words)
        self.assertEqual((code, self.new.exists()), (3, False), words)
        only = lambda backends: weights_inside(self.old, self.source.with_name(f"{backends}.litertlm"), lambda _: None, {"backend_constraint": backends}) or self.source.with_name(f"{backends}.litertlm")
        for more in (("--path", "cpu"), ("--form", KEEP_FULL)):  # neither is an answer for a file that only a GPU runs
            code, words = fast("look", only("gpu"), "--prompt-lengths", "8,2,1", *more)
            self.assertIn(precision.COMES, words)
        code, words = fast("look", only("cpu"), "--prompt-lengths", "8,2,1")
        self.assertNotIn(precision.COMES, words)
        code, words = fast("file", self.old, self.new, "--prompt-lengths", "8,2,1", "--form", "mamba.step", "--no-test")
        self.assertEqual(code, 0, words)
        self.assertEqual(self.note(self.new), "fp32")

    def test_products_where_the_tool_can_write_them(self):
        self.full(change=lambda _: None)
        container = Container(self.old)
        section = find_decoder(container)
        skim = Skim(Model(container.source, section.begin))
        self.assertIn("--form products.fp16 --gpu", precision.way_out(section, skim, products=True).text)

    def test_advice_that_can_be_followed(self):
        """An open cache needs wide sums, which an older runtime does not have; and `sixteen` needs a mask."""
        self.full()
        with patch.object(precision, "why_not", lambda _, __, form, **more: f"With room for more than 4,096 tokens, use {precision.ACCUM} to keep sums in 32 bits." if form == precision.FORM else None):
            line = self.advice(runtime="0.20.0")
            self.assertIn("requires LiteRT-LM 0.21.0 or later", line)
            self.assertNotIn(f"use {precision.ACCUM}", line)
        container = Container(self.old)
        section = find_decoder(container)
        skim = Skim(Model(container.source, section.begin))
        skim.signatures["decode"] = SimpleNamespace(graph=skim.signatures["decode"].graph, inputs=[x for x in skim.signatures["decode"].inputs if x[0] != "mask"])
        with patch.object(precision, "why_not", lambda *_, **__: None), patch.object(precision, "for_slots", lambda _: None):
            self.assertIn("can not check this decoder first", precision.way_out(section, skim).text)

    def test_the_report_and_other_commands(self):
        self.full()
        code, words = fast("file", self.old, self.new, "--in-place", "--no-test", "--json", self.folder / "r.json")
        self.assertEqual(code, 3, words)
        self.assertIn("sixteen OLD", json.loads((self.folder / "r.json").read_text())["numbers_in_32_bits"])
        tiny_file.write_tiny_file(dense := self.folder / "dense.litertlm", cache=2048, prompts=(256, 16))
        changed(dense, self.folder / "full.litertlm", lambda *_: False, "fp32")
        code, words = fast("file", self.folder / "full.litertlm", base := self.folder / "base.litertlm", "--form", KEEP_FULL, "--no-test")
        self.assertEqual(code, 0, words)
        code, words = fast("draft", base, "copy", self.new, "--no-test")
        self.assertEqual(code, 0, words)
        self.assertIn(precision.KEPT, words)
        self.assertNotIn("look NEW", words)
        container = Container(self.new)
        section = find_decoder(container)
        self.assertIsNone(precision.way_out(section, Skim(Model(container.source, section.begin))))
        inherited = runpy.run_path(str(CLI))["inherited"]
        self.assertEqual(inherited(SimpleNamespace(old=base, new=self.new)), precision.KEPT)
        self.assertIsNone(inherited(SimpleNamespace(old=self.folder / "moved.litertlm", new=self.new)))  # the work is done, and this is a note

    def test_it_stands_alone(self):
        tiny_file.write_tiny_file(self.source, cache=2048, prompts=(256, 16))
        changed(self.source, self.old, lambda *_: False, "fp32")
        code, words = fast("look", self.old, "--form", KEEP_FULL, "--form", precision.FORM)
        self.assertEqual(code, 2, words)
        self.assertIn("keeps the numbers of the graph as they are", words)


if __name__ == "__main__":
    unittest.main()
