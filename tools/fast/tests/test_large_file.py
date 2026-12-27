"""A file of more than 4 GiB. A graph counts its own places in 32 bits, but its place in such a file does not fit into 32 bits.

The file here is the small one with its sections moved apart: a hole of 4 GiB lies between them, and nobody writes to it, so it takes no
room on the disk. Every command has to say and write the same as for the small file itself. No download; about a minute.

    python -m unittest tests.test_large_file        or        python tests/test_large_file.py"""
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from tiny_file import behind_the_header, write_tiny_file  # noqa: E402

from fast import pack  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_lists import shared_lists  # noqa: E402
from fast.container import HEADER_AT, MAGIC, Container  # noqa: E402

HOLE = 1 << 32


def fast(*arguments):
    if arguments[0] in ("file", "test"):
        arguments = (*arguments, "--no-gpu")
    done = subprocess.run([sys.executable, "-B", str(HERE.parent / "fast.py"), *map(str, arguments)], capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def with_a_hole(path, new):
    """Writes the same sections, the first one at its place and all others 4 GiB further on."""
    c, table = Container(path), []
    with open(path, "rb") as source, open(new, "xb") as f:
        for n, s in enumerate(c.sections):
            by = HOLE if n else 0
            source.seek(s.begin), f.seek(s.begin + by)
            f.write(source.read(s.end - s.begin))
            table.append((s.number, s.items, s.begin + by, s.end + by))
        data = pack.head(c.system, table)
        f.seek(0)
        f.write(MAGIC + struct.pack("<4IQ", *c.version, 0, HEADER_AT + len(data)) + data)


class LargeFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.small, cls.large = (Path(cls.folder.name, name) for name in ("small.litertlm", "large.litertlm"))
        write_tiny_file(cls.small, vectors=True)  # two graphs, one of them for the vectors of the tokens
        with_a_hole(cls.small, cls.large)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_the_file(self):
        """It is what this module says it is: every graph behind 4 GiB, and next to nothing on the disk."""
        graphs = [s for s in Container(self.large).sections if s.kind == "TFLiteModel"]
        self.assertEqual((len(graphs), min(s.begin for s in graphs) > HOLE), (2, True))
        self.assertLess(self.large.stat().st_blocks * 512, 1 << 26)

    def test_lists(self):
        self.assertEqual(shared_lists(File(self.large)), shared_lists(File(self.small)))

    def test_look(self):
        said = [fast("look", path) for path in (self.small, self.large)]
        self.assertEqual(said[0][0], 0, said[0][1])
        self.assertEqual(said[1][1].replace("large.litertlm", "small.litertlm"), said[0][1])

    def test_new_file(self):
        """The same new file as from the small one, and it passes; laid out with the hole, it passes as the new file too."""
        new, again, apart = (self.small.with_name(f"{name}.litertlm") for name in ("new", "again", "apart"))
        for old, path in ((self.small, new), (self.large, again)):
            code, text = fast("file", old, path, "--threads", 2)
            self.assertEqual(code, 0, text)
        self.assertTrue(behind_the_header(again) == behind_the_header(new))
        with_a_hole(new, apart)
        code, text = fast("test", self.large, apart, "--threads", 2)
        self.assertEqual(code, 0, text)


if __name__ == "__main__":
    unittest.main()
