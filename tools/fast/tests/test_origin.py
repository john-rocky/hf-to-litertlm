"""The notes in the header of a new file: how it was made, in words that somebody else can use, and nothing about this machine."""
import hashlib
import io
import re
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_file import Folder, fast  # noqa: E402
from test_original import run_model, write_original  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import __version__, find_model, origin, precision, progress  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Unusable  # noqa: E402


class OriginTest(Folder):
    def test_hash_shards_in_name_order(self):
        from threading import Barrier

        names = ["z.safetensors", "a.safetensors"]
        source = SimpleNamespace(folder=self.folder, read=names)
        lines = []
        for name in sorted([*names, "config.json"]):
            data = name.encode()
            (self.folder / name).write_bytes(data)
            lines.append(f"{name} {len(data)} {hashlib.sha256(data).hexdigest()}\n")
        together = Barrier(3, timeout=10)
        original = open

        def read(path, mode):
            together.wait()
            return original(path, mode)

        with mock.patch("builtins.open", read), mock.patch.object(origin, "wait", return_value=SimpleNamespace(not_done=True)) as waited, mock.patch.object(origin.progress, "say") as said:
            actual = origin.checkpoint_digest(source, 3)
        self.assertEqual(waited.call_args.kwargs["timeout"], 5)
        self.assertIn("checkpoint", said.call_args.args[0])
        self.assertEqual(actual, hashlib.sha256("".join(lines).encode()).hexdigest())

    def test_cancel_hashing(self):
        from threading import Event

        source = SimpleNamespace(folder=self.folder, read=["one", "two"])
        for name in ["config.json", *source.read]:
            (self.folder / name).write_bytes(b"abc")
        started, closing = Event(), Event()
        shutdown = origin.ThreadPoolExecutor.shutdown

        def close(pool, *args, **kwargs):
            closing.set()
            return shutdown(pool, *args, **kwargs)

        def read(size):
            if started.is_set():
                return b""
            started.set()
            self.assertTrue(closing.wait(5))
            return b"a"

        def interrupt(*args, **kwargs):
            self.assertTrue(started.wait(5))
            raise KeyboardInterrupt

        with mock.patch("builtins.open", mock.mock_open()) as opened, mock.patch.object(origin.ThreadPoolExecutor, "shutdown", close), mock.patch.object(origin, "wait", interrupt):
            opened.return_value.read.side_effect = read
            with self.assertRaises(KeyboardInterrupt):
                origin.checkpoint_digest(source, 1)
            opened.assert_called_once()
            opened.return_value.read.assert_called_once()
        (self.folder / "config.json").unlink()
        with mock.patch("builtins.open", wraps=open) as opened, self.assertRaisesRegex(Unusable, "config.json"):
            origin.checkpoint_digest(source, 1)
        opened.assert_not_called()

    def test_activation_forms_before_download(self):
        with mock.patch("fast.model.find_model", side_effect=AssertionError):
            for forms in ((precision.FORM,), (precision.ACCUM,), (precision.ACCUM, precision.FORM), (precision.FORM, precision.ACCUM)):
                words = [word for form in forms for word in ("--form", form)]
                with self.subTest(forms=forms), self.assertRaises(Unusable) as refusal:
                    run_model("owner/model", self.new, "--bits", 4, *words)
                advice = str(refusal.exception)
                self.assertIn("model cannot change activation precision", advice)
                if forms[0] == precision.FORM:
                    self.assertIn("Leave the form out. A GPU then uses 16-bit activations, except where a model needs 32 bits", advice)
                    self.assertNotIn("file NEW", advice)
                else:
                    self.assertIn(f"file NEW NEW2 --form {precision.ACCUM} --gpu", advice)

    def test_accumulation_advice(self):
        from fast.check_file import File

        write_original(self.folder, "llama")
        code, text = run_model(self.folder, self.old, "--bits", 4, "--context", 256)
        self.assertEqual(code, 0, text)
        self.assertIsNone(File(self.old).activation_note)
        code, text = fast("file", self.old, self.new, "--form", precision.ACCUM, "--gpu", "--no-test")
        self.assertEqual(code, 1, text)
        self.assertIn("GPU verification is incomplete", text)
        self.assertEqual(File(self.folder / "new.unchecked.litertlm").activation_note, precision.NOTES[precision.ACCUM])

    def test_missing_text_and_template(self):
        write_original(self.folder, "llama")
        missing = self.folder / "missing.txt"
        for option in ("--text", "--template"):
            code, text = fast("model", self.folder, self.new, "--bits", 4, "--rounding", "text", option, missing, "--no-test")
            self.assertEqual(code, 2, text)
            self.assertNotIn("Traceback", text)
            self.assertEqual(text.count(str(missing)), 1)
            self.assertIn(f"{missing} can not be read.", text)
        write_tiny_file(self.old)
        code, text = fast("file", self.old, self.new, "--form", "text.original", "--original", self.folder, "--template", missing)
        self.assertEqual(code, 2, text)
        self.assertNotIn("Traceback", text)
        self.assertIn(f"{missing} can not be read", text)

    def test_a_file_made_from_a_file(self):
        """Rebuilt, then edited in place: each file names the one before it."""
        write_tiny_file(self.old)
        code, text = fast("file", self.old, self.new, "--no-test", "--runtime", "0.21.0")
        self.assertEqual(code, 0, text)
        said = Container(self.new).system
        self.assertEqual(said["made_from"], f"old.litertlm, sha256 {hashlib.sha256(self.old.read_bytes()).hexdigest()}")
        self.assertEqual(said["made_with"], "file --runtime 0.21.0")
        self.assertRegex(said["made_by"], rf"^hf-to-litertlm/tools/fast {__version__}, sha256 [0-9a-f]{{12}}$")
        self.assertNotIn(str(self.folder), str(said))
        code, text = fast("file", self.new, self.folder / "third.litertlm", "--in-place", "--form", precision.ACCUM, "--no-test")
        again = Container(self.folder / "third.unchecked.litertlm").system  # only a GPU can test this form
        self.assertEqual(again["made_from"], f"new.litertlm, sha256 {hashlib.sha256(self.new.read_bytes()).hexdigest()}", text)
        self.assertEqual(again["made_with"], f"file --in-place --form {precision.ACCUM}")

    def test_a_file_made_from_a_model(self):
        write_original(self.folder, "llama")
        code, text = run_model(self.folder, self.new, "--bits", "4", "--context", 64)
        self.assertEqual(code, 0, text)
        said = Container(self.new).system
        self.assertEqual((said["made_from"], said["made_with"]), ("a folder", "model --bits 4 --rounding plain --scales 32 --output-bits 4 --table 8 --context 64"))
        write_original(self.folder, "qwen3")
        code, text = run_model(self.folder, self.folder / "named.litertlm", "--bits", "8", "--context", 64, "--type", "qwen3")
        self.assertEqual(code, 0, text)
        self.assertIn(" --type qwen3", Container(self.folder / "named.litertlm").system["made_with"])
        self.assertIn("the file calls its model qwen3", text)

    def test_a_model_with_its_revision(self):
        (talks := self.folder / "talks.json").write_text("[]")
        a = SimpleNamespace(bits=4, rounding="text", spread=False, type="generic_model", scales="fit", output_scales="128", output_bits=4, table=4, context=None, text=talks, template=None, form=["activations.fp16"], path=None, runtime=None)
        said = origin.of_a_model(a, SimpleNamespace(name="owner/model", revision="0123abcd"))
        self.assertEqual(said["made_from"], "owner/model@0123abcd")
        said["made_with"], n = re.subn(r"( --table 4) (--loops avx\w*|\(on \w+\))", r"\1", said["made_with"])
        self.assertEqual(n, 1)
        self.assertEqual(said["made_with"], f"model --bits 4 --rounding text --scales fit --output-scales 128 --output-bits 4 --table 4 --text FILE (sha256 {hashlib.sha256(b'[]').hexdigest()}) --form activations.fp16")
        a.text = None
        digest = hashlib.sha256((HERE.parent / "fast" / "sample_text.json").read_bytes()).hexdigest()
        self.assertIn(f" (sample text, sha256 {digest[:12]}) --form ", origin.of_a_model(a, SimpleNamespace(name="owner/model", revision=None))["made_with"])

    def test_a_revision_in_the_name(self):
        """The server is asked for it, and a wrong one gets a sentence of its own."""

        class RevisionNotFoundError(Exception):
            response = SimpleNamespace(status_code=404)

        with mock.patch("huggingface_hub.HfApi") as server:
            server().model_info.side_effect = RevisionNotFoundError("404")
            self.assertRaisesRegex(Unusable, "no such revision", find_model.find_model, "owner/model@0123abcd")
            server().model_info.assert_called_with("owner/model", revision="0123abcd", files_metadata=True)

    def test_too_many_requests(self):
        """Hugging Face says how long to wait. The tool waits, and gives up at the third refusal."""

        class Busy(Exception):
            response = SimpleNamespace(status_code=429, headers={"retry-after": "143"})

        def behind():
            try:
                raise Busy
            except Busy as e:
                raise RuntimeError("not in the cache") from e

        def second():
            asked.append(1)
            return behind() if len(asked) < 2 else "the answer"

        asked = []
        with mock.patch.object(find_model.time, "sleep") as slept, redirect_stderr(io.StringIO()) as out, progress.told():
            self.assertEqual(find_model.patiently(second), "the answer")
            self.assertEqual([x.args for x in slept.call_args_list], [(144,)])
            slept.reset_mock()
            asked.clear()
            with mock.patch.object(Busy.response, "headers", {"ratelimit": '"api";r=0;t=143'}):
                self.assertEqual(find_model.patiently(second), "the answer")
            self.assertEqual([x.args for x in slept.call_args_list], [(144,)])
            with mock.patch("huggingface_hub.HfApi") as server:
                server().model_info.side_effect = Busy("429")
                self.assertRaisesRegex(Unusable, "no more requests from here for a while", find_model.find_model, "owner/model")
                self.assertEqual(server().model_info.call_count, 3)
            with self.assertRaises(ZeroDivisionError):
                find_model.patiently(lambda: 1 / 0)
            self.assertEqual(slept.call_count, 3)
        line = "waiting   Hugging Face takes no more requests from here at the moment. Trying again in 144 seconds ({} of 3)"
        self.assertEqual(out.getvalue().splitlines(), [line.format(n) for n in (2, 2, 2, 3)])


if __name__ == "__main__":
    unittest.main()
