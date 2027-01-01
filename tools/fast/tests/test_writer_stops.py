"""Stop a write at each change of name. A retry must leave any survivor alone."""
import errno
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from test_original import Folder
from fast import drafting, interrupted, new_file, pack
from fast.errors import Unusable
from fast.names import failed_name, waiting_name


class Stops(Folder):
    def setUp(self):
        super().setUp()
        self.final = self.folder / "result.litertlm"
        self.waiting = Path(waiting_name(self.final))
        self.part = Path(str(self.waiting) + ".part")
        self.sections = [("GenericBinaryData", {}, lambda: [b"numbers"])]

    def write(self):
        pack.write_sections(self.waiting, self.sections)

    def test_stop_while_listing_drafts(self):
        import io
        import runpy

        old = self.folder / "old.litertlm"
        old.touch()
        main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "fast.py"))["main"]
        with (patch("sys.argv", ["fast.py", "draft", str(old), "auto"]), patch("sys.stderr", io.StringIO()) as err,
              patch.object(interrupted, "listen"), patch.object(drafting, "check_request", side_effect=KeyboardInterrupt)):
            self.assertEqual(main(), 130)
        self.assertEqual(err.getvalue().strip(), "Stopped.")

    def test_draft_report_after_write_error(self):
        old = self.folder / "old.litertlm"
        old.touch()
        path = self.folder / "report"
        args = SimpleNamespace(old=str(old), new=str(self.final), json=str(path), no_command=True)

        def finish(a, report):
            self.write()
            report.update(changed=True, output={})
            with new_file.named_by_result(a.new, report["output"]):
                raise Unusable("Cannot read the new file.")

        with patch.object(drafting, "draft", finish), self.assertRaisesRegex(Unusable, "Cannot read"):
            drafting.run(args)
        report = json.loads(path.read_text())
        self.assertEqual(report["exit"], 2)
        self.assertTrue(report["changed"])
        self.assertEqual(report["output"]["path"], failed_name(self.final))
        self.assertTrue(Path(report["output"]["path"]).exists())

    def test_partial_writes(self):
        def partial(*args):
            stream = open(*args)
            write = stream.write

            def short(piece):
                if (stream.tell() == 0) == header:
                    return write(piece[:-1])
                return write(piece)

            stream.write = short
            return stream

        for header in (False, True):
            with patch.object(pack, "open", partial, create=True), self.assertRaisesRegex(Unusable, "Only part"):
                self.write()
            self.assertFalse(self.part.exists())
            self.assertFalse(self.waiting.exists())
            new_file.check_names(self.final)
        self.write()
        self.assertTrue(self.waiting.exists())

    def test_stop_after_a_piece(self):
        def pieces():
            yield b"numbers"
            raise error

        for error, raised in ((KeyboardInterrupt(), KeyboardInterrupt), (OSError(errno.ENOSPC, "full"), Unusable)):
            with self.assertRaises(raised):
                pack.write_sections(self.waiting, [("GenericBinaryData", {}, pieces)])
            self.assertFalse(self.part.exists())
            new_file.check_names(self.final)
        self.write()

    def test_stop_before_link(self):
        with patch.object(pack, "give_name", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.write()
        self.assertTrue(self.part.exists())
        self.assertFalse(self.waiting.exists())
        self.assertIn(".part", interrupted.sentence(SimpleNamespace(command="model", new=self.final)))
        with self.assertRaises(Unusable):
            new_file.check_names(self.final)

    def test_stop_during_hash(self):
        with patch.object(pack, "digest_of", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.write()
        self.assertFalse(self.part.exists())
        self.assertTrue(self.waiting.exists())
        with self.assertRaises(Unusable):
            new_file.check_names(self.final)

    def test_stop_during_test(self):
        self.write()
        with self.assertRaises(KeyboardInterrupt), new_file.named_by_result(self.final, {}):
            raise KeyboardInterrupt
        self.assertTrue(self.waiting.exists())
        self.assertFalse(self.final.exists())
        with new_file.named_by_result(self.final, {}):
            pass
        self.assertTrue(Path(failed_name(self.final)).exists())
        with self.assertRaises(Unusable):
            new_file.check_names(self.final)

    def test_full_report(self):
        path = self.folder / "report"
        with patch.object(new_file.json, "dump", side_effect=OSError(errno.ENOSPC, "full")), self.assertRaises(OSError):
            new_file.write_report(path, {})
        self.assertFalse(path.exists())
        new_file.write_report(path, {})

    def test_numbers_of_arrays(self):
        path = self.folder / "report"
        new_file.write_report(path, {"checks": [{"bytes": np.int32(7), "gap": np.float32(.5), "ok": np.bool_(True)}]})
        self.assertEqual(json.loads(path.read_text()), {"checks": [{"bytes": 7, "gap": .5, "ok": True}]})
        with self.assertRaisesRegex(TypeError, "set"):
            new_file.write_report(self.folder / "other", {"a": {1}})
        self.assertFalse((self.folder / "other").exists())
