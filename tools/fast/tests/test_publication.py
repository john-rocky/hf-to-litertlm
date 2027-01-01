"""The final name is either absent or complete."""
import errno
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch

from fast import new_file, pack, publish
from fast.errors import Unusable


class Publication(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source, self.target = self.folder / "before", self.folder / "after"
        self.source.write_bytes(b"finished")

    def test_interrupted_move(self):
        script = """
import os, sys
from fast import publish
def crash(*args):
    os._exit(33)
publish.exclusive_move = crash
def no_links(*args):
    raise OSError()
os.link = no_links
publish.give_name(*sys.argv[1:])
"""
        done = subprocess.run([sys.executable, "-B", "-c", script, self.source, self.target])
        self.assertEqual(done.returncode, 33)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), b"finished")

    def test_link_cleanup(self):
        with patch("os.remove", side_effect=PermissionError()), redirect_stderr(io.StringIO()) as errors:
            publish.give_name(self.source, self.target)
        self.assertEqual(self.target.read_bytes(), b"finished")
        self.assertTrue(self.target.samefile(self.source))
        self.assertIn("is complete", errors.getvalue())
        self.assertIn("cleanup", errors.getvalue())

    def test_close_before_model_publication(self):
        def bad_close(*args):
            stream = open(*args)
            wrapped = MagicMock(wraps=stream)

            def end(*why):
                stream.close()
                raise OSError(errno.ENOSPC, "full")

            wrapped.__exit__.side_effect = end
            return wrapped

        with patch("fast.pack.open", bad_close), self.assertRaisesRegex(Unusable, "full"):
            pack.write_sections(self.target, [("TFLiteModel", {}, lambda: [b"finished"])])
        self.assertEqual(list(self.folder.iterdir()), [self.source])

    def test_directory_cleanup(self):
        cleanup = tempfile.TemporaryDirectory.cleanup

        def fail(folder):
            cleanup(folder)
            raise PermissionError()

        with patch.object(tempfile.TemporaryDirectory, "cleanup", fail), redirect_stderr(io.StringIO()) as errors:
            new_file.write_report(self.target, {"ok": True})
        self.assertEqual(json.loads(self.target.read_bytes()), {"ok": True})
        self.assertIn("is complete", errors.getvalue())

    def test_unsupported(self):
        with (patch("os.link", side_effect=OSError()), patch.object(sys, "platform", "unknown"),
              patch("os.name", "posix"), self.assertRaises(Unusable)):
            publish.give_name(self.source, self.target)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(), b"finished")

    def test_intervening_writer(self):
        dump = json.dump

        def race(data, out, **kw):
            self.assertFalse(self.target.exists())
            self.target.write_bytes(b"other")
            dump(data, out, **kw)

        for links in (False, True):
            with (self.subTest(links=links), patch("os.link", side_effect=os.link if links else OSError()),
                  patch("json.dump", race), self.assertRaises(Unusable)):
                new_file.write_report(self.target, {"ok": True})
            self.assertEqual(self.target.read_bytes(), b"other")
            self.target.unlink()

    def test_both_report_writers(self):
        for links in (False, True):
            with patch("os.link", side_effect=os.link if links else OSError()):
                with new_file.whole_or_none(self.target) as stream:
                    stream.write('{"ok": true}')
                    stream.flush()
                    self.assertFalse(self.target.exists())
                self.assertEqual(json.loads(self.target.read_bytes()), {"ok": True})
                self.target.unlink()
                with patch("os.fsync", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(OSError):
                    new_file.write_report(self.target, {"a": 1})
                self.assertFalse(self.target.exists())
                new_file.write_report(self.target, {"a": 2})
                self.assertEqual(json.loads(self.target.read_bytes()), {"a": 2})
                self.target.unlink()
        self.assertEqual(list(self.folder.iterdir()), [self.source])
