"""The notes in the header of a new file: how it was made, in words that somebody else can use, and nothing about this machine."""
import hashlib
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_file import Folder, fast  # noqa: E402
from test_original import run_model, write_original  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import __version__, find_model, origin, precision  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Unusable  # noqa: E402


class OriginTest(Folder):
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

    def test_a_revision_in_the_name(self):
        """The server is asked for it, and a wrong one gets a sentence of its own."""

        class RevisionNotFoundError(Exception):
            response = SimpleNamespace(status_code=404)

        with mock.patch("huggingface_hub.HfApi") as server:
            server().model_info.side_effect = RevisionNotFoundError("404")
            self.assertRaisesRegex(Unusable, "no such revision", find_model.find_model, "owner/model@0123abcd")
            server().model_info.assert_called_with("owner/model", revision="0123abcd", files_metadata=True)


if __name__ == "__main__":
    unittest.main()
