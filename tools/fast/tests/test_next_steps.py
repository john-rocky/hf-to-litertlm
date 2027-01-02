"""What the commands say to the reader: what to do with a file that has passed, what a file takes besides text, and what a server does."""
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import nullcontext, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from litert_lm_builder import tflite_schema_py_generated as tfl  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import by_inputs, container, next_steps, progress, report  # noqa: E402
from fast.container import Container, Source, in_time  # noqa: E402
from fast.errors import Unusable  # noqa: E402
from fast.new_file import check_names, named_by_result, waiting_name  # noqa: E402
from fast.pack import packed, write_sections  # noqa: E402


def fast(*arguments):
    if arguments[0] in ("file", "test"):
        arguments = (*arguments, "--no-gpu")
    done = subprocess.run([sys.executable, "-B", str(HERE.parent / "fast.py"), *map(str, arguments)], capture_output=True, text=True)
    return done.returncode, done.stdout, done.stderr


def no_decoder():
    """A model without a single operator, in the place of one for pictures or sound."""
    model = tfl.ModelT()
    model.version, model.subgraphs, model.buffers, model.operatorCodes = 3, [tfl.SubGraphT()], [tfl.BufferT()], []
    return packed(model, b"TFL3")


class Commands(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / name for name in ("old file.litertlm", "new.litertlm"))

    def copy(self, notes=None, more=()):
        """The small file once more, with other notes in the header or with more sections."""
        plain = self.old.with_name("plain.litertlm")
        write_tiny_file(plain)
        c = Container(plain)
        parts = [(s.number, {**s.items, **(notes or {} if s.kind == "TFLiteModel" else {})}, lambda s=s: [c.data(s)]) for s in c.sections]
        model = next(s.number for s in c.sections if s.kind == "TFLiteModel")
        write_sections(self.old, parts + [(model, {"model_type": name}, lambda: [no_decoder()]) for name in more], c.system, c.version)

    def test_a_file_of_8_bits_beside_it(self):
        """Names of their own beside NEW, and the options that say what the file is for."""
        said = list(next_steps.beside_eight("owner/model", self.new.with_name("eight.litertlm"), ["--context", "512", "--template", "my chat.jinja"]))
        self.assertRegex(said[1], r"eight\.8bit\.litertlm --bits 8 --context 512 --template 'my chat\.jinja'$")
        self.assertRegex(said[4], r"compare \S*eight\.8bit\.replies \S*eight\.replies$")

    def test_the_last_lines(self):
        write_tiny_file(self.old)
        code, text, _ = fast("file", self.old, self.new, "--threads", 2)
        self.assertEqual(code, 0, text)
        for words in (f"run {self.new} --prompt \"Hello\"", f"benchmark '{self.old}' --backend gpu, then the same with {self.new}"):
            self.assertIn(words, text)
        failed = self.new.with_name("new.failed.litertlm")
        shutil.move(self.new, failed)
        code, text, _ = fast("test", self.old, failed, "--threads", 2)
        self.assertEqual(code, 0, text)
        self.assertIn(f"rename it   mv -n {failed} {self.new}", text)
        self.assertIn(f"run {self.new} --prompt", text)
        self.assertTrue(failed.exists() and not self.new.exists())  # it is only said
        self.new.write_bytes(b"a file of somebody else")
        said = list(next_steps.after_a_test(self.old, failed, True))
        self.assertEqual(said[0], f"its name    {self.new} is another file already; give this one a name of its own, so that neither is lost")
        self.assertEqual((any("mv" in line.split() for line in said), f"run {failed} --prompt" in said[1]), (False, True), said)

    def test_a_file_beside_its_original(self):
        """Behind the test of a folder and a file: the file gets its name, one with products in 16 bits only when a GPU has answered."""
        folder, waiting = self.old.parent, self.new.with_name("new.unchecked.litertlm")
        for notes, on_a_gpu, first in ((None, False, "rename it"), ({"products": "fp16"}, False, "unchecked"), ({"products": "fp16"}, True, "rename it")):
            with self.subTest(notes=notes, on_a_gpu=on_a_gpu):
                self.copy(notes)
                shutil.move(self.old, waiting)
                said = list(next_steps.after_a_test(folder, waiting, on_a_gpu))
                self.assertTrue(said[0].startswith(first), said)
                self.assertEqual(f"rename it   mv -n {waiting} {self.new}" in said, first == "rename it", said)
                self.assertEqual("--gpu" in said[0] and len(said) == 1, first == "unchecked", said)
                self.assertFalse(any("time both" in line for line in said), said)

    def test_a_file_with_an_encoder_for_pictures(self):
        for more, there in (((), False), (("tf_lite_audio_encoder_hw",), False), (("tf_lite_vision_encoder",), True)):
            with self.subTest(more=more):
                self.copy(more=more)
                said = list(next_steps.try_it(self.old))
                self.assertEqual(sum(f"run '{self.old}' --attachment picture.png --prompt " in line for line in said), int(there), said)
                self.old.unlink(), self.old.with_name("plain.litertlm").unlink()

    def test_the_command_of_the_runtime_without_uv(self):
        far, near = Path("/far/bin/litert-lm"), Path.cwd() / "a b/litert-lm"
        for uvx, beside, begin in (("/bin/uvx", far, "uvx litert-lm"), (None, None, "uvx litert-lm"), (None, far, "/far/bin/litert-lm"), (None, near, "'a b/litert-lm'")):
            with self.subTest(uvx=uvx, beside=beside), mock.patch.object(next_steps.shutil, "which", lambda name, path=None: uvx if name == "uvx" else beside and str(beside)):
                self.assertTrue(next_steps.runtime().startswith(begin), next_steps.runtime())

    def test_the_command_of_the_runtime_on_windows_and_in_a_lost_folder(self):
        with mock.patch.object(next_steps.shutil, "which", lambda name, path=None: None if name == "uvx" else "/far/a b/litert-lm"):
            with mock.patch.object(next_steps.Path, "cwd", side_effect=FileNotFoundError):
                self.assertEqual(next_steps.runtime(), "'/far/a b/litert-lm'")
            with mock.patch.object(next_steps, "os", mock.Mock(name="os", path=next_steps.os.path)) as system:
                system.name = "nt"
                self.assertEqual(next_steps.runtime(), '& "/far/a b/litert-lm"')

    def test_the_time_that_the_layers_will_take(self):
        self.assertEqual(by_inputs.layer_of("down", 0, 24, 500), "rounding down of layer 1 of 24")
        self.assertEqual(by_inputs.layer_of("down", 2, 24, 960), "rounding down of layer 3 of 24, about 176 minutes left for the layers")
        self.assertEqual(by_inputs.layer_of("down", 23, 24, 230), "rounding down of layer 24 of 24")
        # The layers of this model run twice. Only their second pass is rounded, so nothing is known at its first layer.
        self.assertEqual(by_inputs.layer_of("down", 12, 24, 0, range(12, 24)), "rounding down of layer 13 of 24")
        self.assertEqual(by_inputs.layer_of("down", 14, 24, 240, range(12, 24)), "rounding down of layer 15 of 24, about 20 minutes left for the layers")

    def test_a_file_that_followed_a_text_should_be_read(self):
        said = "\n".join(next_steps.read_it("a file.litertlm", ["en", "novel"]))
        for words in ("fast.py pieces pieces.json --kinds en,", "fast.py read 'a file.litertlm' pieces.json new.json", "fast.py read GOOD.litertlm pieces.json good.json", "fast.py compare good.json new.json"):
            self.assertIn(words, said)

    def test_a_file_that_only_a_gpu_can_judge(self):
        self.copy({"prefer_activation_type": "fp32"})
        code, text, _ = fast("file", self.old, self.new, "--threads", 2, "--form", "activations.fp16")
        self.assertEqual(code, 1, text)
        code, text, _ = fast("test", self.old, self.new.with_name("new.unchecked.litertlm"), "--threads", 2)
        self.assertEqual((code, "CPU checks cannot verify this edit on a GPU" in text, "rename it" in text), (1, True, False), text)

    def test_the_name_of_a_form(self):
        write_tiny_file(self.old)
        for name, words in (
            ("linear_attention.blok", "did you mean linear_attention.block?"),
            ("LINEAR_ATTENTION.BLOCK", "did you mean linear_attention.block?"),
            ("linear_attention.block ", "did you mean linear_attention.block?"),
            ("linear_attention", "did you mean linear_attention.block?"),
            ("", "the forms are activations.fp16, activations.fp16_fp32_accum, attention.one_operator"),
            ("answer:attention.one_operator", "there is no form"),
            ("prompt:linear_attention.block", "goes into all graphs of a file at once"),
            ("decode:activations.fp16", "goes into all graphs of a file at once"),
        ):
            with self.subTest(name=name):
                code, _, errors = fast("look", self.old, "--form", name)
                self.assertEqual((code, words in errors), (2, True), errors)
        code, _, errors = fast("look", self.old, "--form", "linear_attention.block")  # a model without such layers
        self.assertEqual(code, 3, errors)
        self.assertIn("it stays as it is. linear_attention.block was asked for, and this file has nothing that it could change.", errors)

    def test_32_bits_with_pictures_or_sound(self):
        for kind, takes in (("tf_lite_vision_encoder", False), ("tf_lite_audio_encoder_hw", True)):
            with self.subTest(kind=kind):
                self.copy({"prefer_activation_type": "fp32"}, [kind])
                code, text, errors = fast("look", self.old)
                self.old.unlink()
                self.assertEqual(code, 0, text + errors)
                self.assertEqual("fast.py sixteen OLD" in text, takes)
                self.assertEqual("sixteen needs a text-only file" in text, not takes)
                self.assertIn("--form products.fp16", text)
                self.assertIn("--form activations.fp32", text)

    def test_more_than_text(self):
        for more, words in (((), None), (("tf_lite_vision_encoder", "tf_lite_vision_adapter"), "also takes pictures. "), (("tf_lite_audio_encoder_hw",), "also takes sound. "), (("tf_lite_vision_encoder", "tf_lite_audio_adapter"), "also takes pictures and sound. ")):
            with self.subTest(more=more):
                self.copy(more=more)
                code, text, errors = fast("look", self.old)
                self.assertEqual(code, 0, text + errors)
                self.assertEqual("This model also takes" in text, words is not None, text)
                self.assertIn(words or "", text)
                self.old.unlink(), self.old.with_name("plain.litertlm").unlink()


class Names(unittest.TestCase):
    def test_own_name(self):
        for name, own in (("a.litertlm", None), ("a.failed.litertlm", "a.litertlm"), ("a.failed.tests.litertlm", None), ("a.unchecked.litertlm", "a.litertlm")):
            self.assertEqual(next_steps.own_name(f"/x/{name}"), own and Path("/x", own))

    def test_every_name_can_be_opened(self):
        """Whatever the checks say, the name ends with .litertlm, and a second run does not write over the file."""
        for passed, name in ((True, "new.litertlm"), (False, "new.failed.litertlm"), (None, "new.unchecked.litertlm")):
            with self.subTest(passed=passed), tempfile.TemporaryDirectory() as folder:
                new, output = Path(folder, "new.litertlm"), {}
                Path(waiting_name(new)).write_bytes(b"x")
                with named_by_result(new, output):
                    output["passed"] = passed
                self.assertEqual(([path.name for path in Path(folder).iterdir()], Path(output["path"]).name), ([name], name))
                self.assertRaisesRegex(Unusable, "is there already", check_names, new)

    def test_another_end(self):
        with tempfile.TemporaryDirectory() as folder:
            old, other = Path(folder, "old.litertlm"), Path(folder, "new.litertlm.failed")
            write_tiny_file(old)
            shutil.copy(old, other)
            code, text, errors = fast("test", old, other)
            self.assertEqual(code, 2, text + errors)
            self.assertIn("new.litertlm.failed has to end with .litertlm: the runtime goes by it", text + errors)

    def test_senses(self):
        model = lambda *names: SimpleNamespace(sections=[SimpleNamespace(model_type=name) for name in names])
        self.assertIsNone(report.other_senses(model("", "tf_lite_prefill_decode", "tf_lite_embedder")))
        self.assertIn("no check looks at a picture or listens to a sound", report.other_senses(model("tf_lite_audio_adapter", "tf_lite_vision_adapter")))


class Server(unittest.TestCase):
    """A server that gives a few bytes now and then, and one that has no time."""

    @staticmethod
    def reply(pieces):
        pieces = iter([*pieces, b""])
        return SimpleNamespace(read1=lambda size: next(pieces))

    @classmethod
    def ranges(cls, data, reads):
        """Serve byte ranges of a file and record the intervals sent."""
        def serve(request, timeout):
            first, last = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
            end = min(last + 1, len(data))
            reads.append((first, end))
            reply = cls.reply([data[first:end]])
            reply.status = 206
            reply.headers = {"Content-Range": f"bytes {first}-{end - 1}/{len(data)}"}
            reply.geturl = request.get_full_url
            return nullcontext(reply)

        return mock.patch("fast.container.urllib.request.urlopen", side_effect=serve)

    def test_in_time(self):
        self.assertEqual(in_time(self.reply([b"ab", b"c"])), b"abc")
        with mock.patch.object(container, "PATIENCE", -1), self.assertRaises(TimeoutError):
            in_time(self.reply([b"a"] * 9))

    def said(self, fault):
        with mock.patch("fast.container.urllib.request.urlopen", side_effect=fault), mock.patch("fast.container.time.sleep"), redirect_stderr(io.StringIO()) as out:
            with progress.told(), self.assertRaisesRegex(Unusable, "can not be downloaded"):
                Source("https://example.com/a.litertlm")
        return out.getvalue().splitlines()

    def test_no_data(self):
        for silent in (TimeoutError(), urllib.error.URLError(TimeoutError("timed out"))):  # the second one before there is a connection
            self.assertEqual(self.said(silent), [f"reading   the server does not answer; trying again ({n} of 6)" for n in range(2, 7)])

    def test_a_busy_server(self):
        fault = container.urllib.error.HTTPError("https://example.com", 429, "Too Many Requests", {"retry-after": "7"}, None)
        self.assertEqual(self.said(fault), [f"reading   the server is busy (429); trying again in 7 seconds ({n} of 6)" for n in range(2, 7)])


if __name__ == "__main__":
    unittest.main()
