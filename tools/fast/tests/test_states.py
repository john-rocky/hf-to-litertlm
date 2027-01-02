"""What is on disk before a run, or comes between, is never lost, never named as the new file, and never hidden from the user."""
import errno
import io
import json
import os
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from fast import asking, interrupted, new_file, pack, publish, tune
from fast.errors import Refused, Unusable


class Teacher:
    def __init__(self, token):
        self.token = token

    def written(self, front, length, count):
        return [[*front, *[self.token] * (length - len(front))] for _ in range(count)]

    def answered(self, asked, *_, **__):
        return [[*tokens, self.token] for tokens in asked]


class States(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.new = self.folder / "new.litertlm"
        self.waiting, self.failed = self.folder / "new.unchecked.litertlm", self.folder / "new.failed.litertlm"
        self.part = self.folder / "new.unchecked.litertlm.part"

    def test_a_disk_without_links(self):
        """An exFAT disk has neither hard links nor a move that spares an existing file."""
        with patch("os.link", side_effect=OSError(errno.ENOTSUP, "no links")), patch.object(publish, "exclusive_move", publish.claimed_move):
            self.waiting.write_bytes(b"new")
            publish.give_name(self.waiting, self.new)
            self.assertEqual((self.names(), self.new.read_bytes()), (["new.litertlm"], b"new"))
            self.waiting.write_bytes(b"newer")
            self.assertRaisesRegex(Unusable, "is there already", publish.give_name, self.waiting, self.new)
            self.assertEqual((self.new.read_bytes(), self.waiting.read_bytes()), (b"new", b"newer"))
            for stop in (OSError(errno.EIO, "torn cable"), KeyboardInterrupt()):
                with self.subTest(stop=type(stop)), patch("os.replace", side_effect=stop), self.assertRaises(type(stop)):
                    publish.give_name(self.waiting, self.failed)
                self.assertEqual(self.names(), ["new.litertlm", "new.unchecked.litertlm"])

    def names(self):
        return sorted(path.name for path in self.folder.iterdir())

    def text(self, own, token):
        with redirect_stdout(io.StringIO()):
            return tune.own_text(self.folder / "new.litertlm.tune", Teacher(token), {2}, [[110] * 32] * 16, [3], own, [[3, 4]] * 8, [([3, 5], False)] * 8, tune.CPU)

    def test_texts_of_a_stopped_tuning_stay(self):
        kept, state = self.folder / "new.litertlm.tune.json", self.folder / "new.litertlm.tune"
        self.text(16, 7)
        before = kept.read_bytes()
        state.write_bytes(b"an hour of training")
        self.assertRaisesRegex(Unusable, "another NEW", self.text, 32, 8)
        self.assertEqual(kept.read_bytes(), before)
        self.text(16, 9)
        self.assertEqual(kept.read_bytes(), before)

    def test_texts_replace_only_their_own_file(self):
        kept, other = self.folder / "new.litertlm.tune.json", self.folder / "mine"
        for text in ('{"mine": 1}', "[1]", "no json", '{"wanted":"my notes"}', '{"wanted": [3'):
            kept.write_text(text)
            self.assertRaises(Unusable, self.text, 16, 7)
            self.assertEqual(kept.read_text(), text)
        kept.unlink()
        self.text(16, 7)
        kept.rename(other)
        before = other.read_bytes()
        kept.symlink_to(other.name)
        self.assertRaises(Unusable, self.text, 32, 7)
        self.assertEqual(other.read_bytes(), before)

    def test_stop_saving_text(self):
        kept = self.folder / "new.litertlm.tune.json"
        dump = json.dump

        def stop(data, stream):
            if "answers" in data:
                raise KeyboardInterrupt
            dump(data, stream)

        with patch.object(json, "dump", stop), self.assertRaises(KeyboardInterrupt):
            self.text(16, 7)
        self.assertEqual(set(json.loads(kept.read_text())), {"wanted", "written"})
        self.text(16, 8)
        self.assertEqual(json.loads(kept.read_text())["written"][0][-1], 7)
        self.assertEqual(self.names(), [kept.name])

        def change(data, stream):
            dump(data, stream)
            kept.write_text("my notes")

        with patch.object(json, "dump", change), self.assertRaises(Unusable):
            self.text(32, 8)
        self.assertEqual(kept.read_text(), "my notes")

    def test_another_run_took_the_unchecked_name(self):
        self.waiting.write_bytes(b"ours")
        output = {}
        with self.assertRaisesRegex(Unusable, "removed or replaced"), new_file.named_by_result(self.new, output):
            self.waiting.unlink()
            self.waiting.write_bytes(b"theirs")
            output["passed"] = True
        self.assertEqual((self.names(), self.waiting.read_bytes()), ([self.waiting.name], b"theirs"))

    def test_another_run_took_the_part(self):
        for error in (None, KeyboardInterrupt()):
            with self.subTest(error=error):
                def pieces():
                    yield b"ours"
                    self.part.unlink()
                    self.part.write_bytes(b"half")
                    if error:
                        raise error

                with self.assertRaises((Unusable, KeyboardInterrupt)):
                    pack.write_sections(self.waiting, [("TFLiteModel", {}, pieces)])
                self.assertEqual((self.names(), self.part.read_bytes()), ([self.part.name], b"half"))
                self.part.unlink()

    def test_part_gone_and_disk_full(self):
        def pieces():
            yield b"ours"
            self.part.unlink()
            raise OSError(errno.ENOSPC, "full")

        self.assertRaisesRegex(Unusable, "full", pack.write_sections, self.waiting, [("TFLiteModel", {}, pieces)])

    def test_found_before_the_work(self):
        for path in (self.new, self.waiting, self.failed, self.part):
            path.symlink_to("nowhere")
            self.assertRaisesRegex(Unusable, "is there already", new_file.check_names, self.new)
            path.unlink()
        with patch("fast.new_file.give_name", side_effect=Unusable("This disk cannot publish the file safely.")):
            self.assertRaisesRegex(Unusable, "disk", new_file.check_names, self.new)
        self.assertRaisesRegex(Unusable, "cannot be written", new_file.check_names, self.folder / ("n" * 235 + ".litertlm"))
        new_file.check_names(self.new)
        self.assertEqual(self.names(), [])

    @unittest.skipIf(os.name == "nt" or hasattr(os, "geteuid") and os.geteuid() == 0, "needs a folder that this user cannot write")
    def test_folder_without_permission(self):
        closed = self.folder / "closed"
        closed.mkdir()
        closed.chmod(0o555)
        self.assertRaisesRegex(Unusable, "cannot be written", new_file.check_names, closed / "new.litertlm")

    def test_name_taken_during_the_checks(self):
        for passed, taken, words in ((True, self.new, "passed its checks"), (False, self.failed, "did NOT pass its checks")):
            self.waiting.write_bytes(b"ours")
            taken.write_bytes(b"theirs")
            output = {}
            with self.assertRaisesRegex(Unusable, words + " and remains as .*unchecked"), new_file.named_by_result(self.new, output):
                output["passed"] = passed
            self.assertEqual((taken.read_bytes(), self.waiting.read_bytes(), output["path"]), (b"theirs", b"ours", str(self.waiting)))
            taken.unlink()

    def test_path_after_a_stop_behind_the_move(self):
        self.waiting.write_bytes(b"ours")
        output, give_name = {}, new_file.give_name

        def stopped(old, new):
            give_name(old, new)
            raise SystemExit(143)

        with patch("fast.new_file.give_name", stopped), self.assertRaises(SystemExit), new_file.named_by_result(self.new, output):
            output["passed"] = True
        self.assertEqual(output["path"], str(self.new))

    def test_stop_behind_a_failed_check(self):
        self.failed.write_bytes(b"ours")
        for command in ("file", "model", "draft"):
            a = types.SimpleNamespace(command=command, new=str(self.new), json=None)
            self.assertIn("new.failed.litertlm did not pass", interrupted.sentence(a))
            self.assertTrue(interrupted.fields(a)["changed"])

    def test_answers_need_a_folder_for_the_report(self):
        a = types.SimpleNamespace(json=str(self.folder / "missing" / "r.json"), replies=str(self.folder / "replies"))
        with patch.object(asking, "ask") as work:
            self.assertRaisesRegex(Unusable, "cannot be written", asking._run, a)
        work.assert_not_called()

    def test_lost_report(self):
        report = self.folder / "report"
        report.write_bytes(b"theirs")
        self.new.write_bytes(b"ours")
        found = {"output": {"path": str(self.new)}}
        self.assertRaisesRegex(Unusable, "report .* The new file is .*new.litertlm", new_file.save_report, report, found)
        with redirect_stderr(io.StringIO()) as said, self.assertRaisesRegex(Refused, "why"):
            try:
                raise Refused("why")
            finally:
                new_file.save_report(report, {})
        self.assertIn("Could not write the report", said.getvalue())
        self.assertEqual(report.read_bytes(), b"theirs")


if __name__ == "__main__":
    unittest.main()
