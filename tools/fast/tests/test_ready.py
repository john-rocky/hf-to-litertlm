"""What `look` says last: the file that a page has already, and the command that comes next."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fast import ready


class Ready(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old = Path(folder.name) / "old 1.litertlm"
        self.old.write_bytes(b"weights")
        rows = [dict(made_from=self.old.name, made_from_sha256=hashlib.sha256(b"weights").hexdigest(), page="maker/model", file="new.litertlm")]
        made = Path(folder.name) / "made.json"
        made.write_text(json.dumps(rows))
        self.enterContext(patch.object(ready, "LIST", made))

    def test_same_input(self):
        lines = list(ready.words(self.old))
        self.assertIn("https://huggingface.co/maker/model has the new file already: new.litertlm", lines[0])
        self.assertIn(f"file \'{self.old}\' faster.litertlm", lines[1])

    def test_other_input(self):
        self.assertFalse([x for x in ready.words(self.old, options=True) if x.startswith("ready")])
        self.old.write_bytes(b"others")
        self.assertIsNone(ready.published(self.old))
        self.assertIsNone(ready.published(self.old.with_name("absent.litertlm")))

    def test_the_name_of_the_new_file(self):
        with patch.object(ready.Path, "exists", lambda path: path.name in ("faster.litertlm", "faster2.litertlm")):
            self.assertTrue(list(ready.words(self.old))[1].endswith(" faster3.litertlm"))
        self.assertIn("give the file a name that ends with .litertlm", list(ready.words(self.old.with_suffix(".bin")))[-1])

    def test_address(self):
        here = "https://huggingface.co/maker/model/resolve/main/old 1.litertlm"
        self.assertEqual(ready.published(here)["file"], "new.litertlm")
        self.assertIsNone(ready.published(here.replace("maker", "other")))
        self.assertIn("download the file", list(ready.words(here))[-1])

    def test_list_of_the_tool(self):
        from importlib import reload
        rows = json.loads(reload(ready).LIST.read_text())
        self.assertTrue(rows and all({"made_from", "made_from_sha256", "page", "file"} <= row.keys() for row in rows))


if __name__ == "__main__":
    unittest.main()
