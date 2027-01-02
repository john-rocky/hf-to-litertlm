"""Ask with a stand-in for the engine, including a process that stops without a reply."""
import errno
import io
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import contextmanager, nullcontext, redirect_stdout
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import ask_engine, ask_prompt, asking, questions, right  # noqa: E402
from fast.errors import Unusable  # noqa: E402


class Asking(unittest.TestCase):
    def test_disk_full_in_first_reply_after_restart(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.error = None
        save = asking._save

        def full(stream, row):
            if "id" in row:
                stream.write(b'{"id":')
                stream.flush()
                raise OSError(errno.ENOSPC, "no space")
            save(stream, row)

        with mock.patch.object(asking, "_save", full), self.assertRaises(Unusable):
            self.ask()
        self.assertEqual(len(self.ask()), 4)
        self.assertEqual(len(right.load(self.out)[1]), 4)

    @unittest.skipIf(os.name == "nt", "Windows keeps the name while the file is open")
    def test_replaced_part_is_not_published(self):
        def reply(index):
            if index == 1:
                self.part.rename(self.file.with_suffix(".saved"))
                self.part.write_text("mine")
            return Asking.reply(self, index)

        with mock.patch.object(self, "reply", reply), self.assertRaises(Unusable):
            self.ask()
        self.assertFalse(self.out.exists())
        self.assertEqual(self.part.read_text(), "mine")

    def test_disk_full_in_header(self):
        def full(stream, row):
            stream.write(b'{"format":')
            stream.flush()
            raise OSError(errno.ENOSPC, "no space")

        with mock.patch.object(asking, "_save", full), self.assertRaises(Unusable):
            self.ask()
        self.assertFalse(self.part.exists())
        self.assertEqual(len(self.ask()), 4)

    def test_disk_full_in_reply(self):
        save = asking._save
        def full(stream, row):
            if row.get("id") == self.plan[1]["id"]:
                stream.write(b'{"id":')
                raise OSError(errno.ENOSPC, "no space")
            save(stream, row)

        with mock.patch.object(asking, "_save", full), self.assertRaises(Unusable):
            self.ask()
        self.calls.clear()
        self.ask()
        self.assertEqual(self.calls, [1, 2, 3])

    def test_saved_reply_without_final_newline(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.part.write_bytes(self.part.read_bytes().rstrip())
        self.calls.clear()
        self.error = None
        self.ask()
        self.assertEqual(self.calls, [1, 2, 3])
        self.assertEqual(len(right.load(self.out)[1]), 4)

    def test_other_name_for_saved_file(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        other = self.file.with_suffix(".saved")
        os.link(self.part, other)
        before = other.read_bytes()
        self.error = None
        with self.assertRaises(Unusable):
            self.ask()
        self.assertEqual(other.read_bytes(), before)

    def test_change_in_an_unasked_prompt(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.plan[-1].update(ask_prompt.record("different", 20))
        self.error = None
        with self.assertRaisesRegex(Unusable, "prompt"):
            self.ask()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file, self.out = (Path(folder.name, name).resolve() for name in ("model.litertlm", "replies"))
        self.file.write_bytes(b"model")
        self.part = self.out.with_suffix(".part")
        self.rows = questions.questions(["sums"], 4)
        self.plan = [ask_prompt.for_replies(row) | ask_prompt.record(row["question"], 20) for row in self.rows]
        self.calls, self.breaks, self.starts = [], set(), 0
        self.error, self.dated, self.cut = None, False, set()
        self.extra = {}
        self.runtime_errors = set()
        self.settings = []
        self.model = SimpleNamespace(decoder=SimpleNamespace(signatures={}, ports=lambda _: ({}, {})),
                                     helpers=[], only_on_a_gpu=False, activation_note=None, drafts="")
        patch = mock.patch("fast.check_file.File", return_value=self.model)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(asking, "engine", self.engine)
        patch.start()
        self.addCleanup(patch.stop)

    @contextmanager
    def engine(self, path, settings):
        self.starts += 1
        self.settings.append(settings)
        self.assertEqual(path, self.file)
        self.assertEqual(settings["fixed"]["sums"], self.rows)
        yield SimpleNamespace(ready={"ready": self.plan, **questions.digests(self.rows), **self.extra, "dated": self.dated},
                              gpu=None, groups=lambda start: ([self.reply(index)] for index in range(start, len(self.plan))))

    def reply(self, index):
        self.calls.append(index)
        if self.error and index == 1:
            raise self.error
        if index in self.breaks:
            return None
        row = self.plan[index]
        if index in self.runtime_errors:
            found = row | {
                "id": row["id"], "error": "could not answer", "text": "", "thought": "", "tokens": None, "cut": False,
            }
            return asking._line(SimpleNamespace(stdout=[json.dumps(found)]))
        return {"id": row["id"], "text": "A story." if row["set"] == "long" else row["answer"], "thought": "", "tokens": 4, "cut": index in self.cut}

    def ask(self, **options):
        with mock.patch.object(asking, "version", return_value="0.21.0"):
            return asking.ask(self.file, self.out, ["sums"], first=4, cpu=True, **options)

    def test_careful_becomes_the_reference_after_an_early_stop(self):
        self.rows = questions.questions(["sums"], 110)
        self.plan = [ask_prompt.for_replies(r) | ask_prompt.record(r["question"], 20) for r in self.rows]
        reference = self.out.with_name("eight")

        @contextmanager
        def engine(path, settings):
            def groups(start, order=None):
                for i in (order or range(len(self.plan)))[start:]:
                    row = self.reply(i)
                    if wrong and i >= 100:
                        row["text"] = "0"
                    yield [row]

            yield SimpleNamespace(ready={"ready": self.plan, **questions.digests(self.rows), "dated": False}, gpu=None, groups=groups)

        with mock.patch.dict(os.environ, FAST_ASK_AUTOMATIC="1"), mock.patch.object(asking, "engine", engine):
            wrong = False
            asking.ask(self.file, reference, ["sums"], first=110, cpu=True)
            self.calls.clear()
            wrong = True
            asking.ask(self.file, self.out, ["sums"], first=110, cpu=True, against=reference)
            self.assertLess(len(self.calls), 110)
            self.out.rename(self.part)
            asking.ask(self.file, self.out, ["sums"], first=110, cpu=True)
        self.assertEqual(sorted(self.calls), list(range(110)))

    def test_two_files_stop_at_the_same_problem(self):
        from contextlib import ExitStack
        from concurrent.futures import ThreadPoolExecutor
        from fast.choose_steps import connections
        from fast.stop_early import Together

        names, count = questions.SHORT, 20
        rows = [questions.question(name, i, name, answer) for name in names
                for i, answer in enumerate(questions.answers(name, count), 1)]
        plan = [ask_prompt.for_replies(r) | ask_prompt.record(r["question"], 20) for r in rows]
        old, new = self.file, self.file.with_name("new.litertlm")
        new.write_bytes(b"new")
        before, after = self.out, self.out.with_name("new")
        calls = {old: [], new: []}

        @contextmanager
        def engine(path, settings):
            def groups(start, order=None):
                for i in (order or range(len(rows)))[start:]:
                    calls[path].append(i)
                    text = "0" if path == new and rows[i]["set"] == "problems" else rows[i]["answer"]
                    yield [dict(text=text, thought="", tokens=1, cut=False)]

            yield SimpleNamespace(ready={"ready": plan, **questions.digests(rows), "dated": False}, gpu=None, groups=groups)

        self.enterContext(mock.patch.object(asking, "engine", engine))
        self.enterContext(mock.patch.object(asking, "version", return_value="0.21.0"))
        self.enterContext(mock.patch.object(asking, "questions", return_value=[]))

        def together():
            links = connections(self.enterContext(ExitStack()))
            peers = dict(zip((old, new), links))

            def connect(files, path):
                reader, writer = peers[path]
                return Together(files.enter_context(reader), files.enter_context(writer), path == new)

            with mock.patch.object(asking, "peer_of", connect), ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(asking.ask, path, out, names, count, True) for path, out in ((old, before), (new, after))]
                self.assertEqual([len(job.result()) for job in jobs], [75, 75])

        together()
        self.assertEqual(calls[old], calls[new])
        for path, out, kept in ((old, before, 71), (new, after, 68)):
            part = out.rename(Path(str(out) + ".part"))
            part.write_bytes(b"".join(part.read_bytes().splitlines(keepends=True)[:kept + 1]))
            del calls[path][kept:]
        together()
        for path in (old, new):
            self.assertEqual(calls[path], list(range(75)))
        self.assertIn("NEW lost 15 answers of the reference in the set problems", json.loads(after.read_text().splitlines()[-1])["why"])
        for path, out in ((old, before), (new, after)):
            out.rename(Path(str(out) + ".part"))
            asking.ask(path, out, names, count, cpu=True)
            self.assertEqual(calls[path], list(range(len(rows))))
        self.assertEqual(right.verdict(right.load(before), right.load(after))["word"], "BELOW")
        serial = asking.ask(new, self.out.with_name("serial"), names, count, cpu=True, against=before)
        self.assertEqual(len(serial), 60 + 6)

    def test_whole(self):
        rows = self.ask()
        about, saved = right.load(self.out)
        self.assertEqual(rows, saved)
        self.assertEqual(about["questions_sha256"], questions.digest(self.rows))
        self.assertNotIn("drafts", about)
        self.assertEqual(about["set_sha256"], {"sums": questions.digest(self.rows)})
        self.assertTrue(all(row["right"] for row in rows))
        self.assertTrue(all("passes" not in row and "kept" not in row for row in rows))
        self.assertEqual(self.calls, list(range(4)))
        self.assertFalse(self.part.exists())
        with self.assertRaisesRegex(Unusable, "there already"):
            self.ask()

    def test_bad_draft_fields(self):
        self.ask()
        original = [json.loads(line) for line in self.out.read_bytes().splitlines()]
        for i, field in ((0, "drafts"), (1, "kept"), (1, "passes")):
            rows = [dict(row) for row in original]
            rows[i][field] = "x"
            self.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(Unusable, field):
                right.load(self.out)

    def add_draft_model(self):
        from fast.hand_out import DRAFTER

        self.model.helpers = [SimpleNamespace(model_type=DRAFTER)]
        self.model.decoder.signatures["verify"] = 0
        self.model.decoder.ports = lambda _: ({"tokens": 0, "mask": 1, "input_pos": 2, "kv_cache_k_0": 3, "kv_cache_v_0": 4}, {})

    def test_find_drafts_and_refuse_unsupported_runs(self):
        with self.assertRaisesRegex(Unusable, "holds a draft model"):
            self.ask(drafts=True)
        with self.assertRaisesRegex(Unusable, "original weights"):
            asking.ask(self.file.parent, self.out, drafts=True)
        self.add_draft_model()
        self.model.decoder.ports = lambda _: ({"tokens": 0, "kv_cache_k_0": 1, "recurrent_state": 2}, {})
        with self.assertRaisesRegex(Unusable, "Use a GPU with --drafts"):
            self.ask(drafts=True)
        self.assertEqual(self.starts, 0)
        with mock.patch.object(asking.progress, "say") as said:
            self.ask()
        self.assertIn(mock.call("drafts    off (use --drafts to enable the draft model)"), said.call_args_list)
        self.assertIs(right.load(self.out)[0]["drafts"], False)
        self.assertIs(self.settings[-1]["drafts"], False)

    def test_draft_setting_and_metrics_survive_resume(self):
        self.add_draft_model()
        self.error = KeyboardInterrupt()
        reply = self.reply

        def measured(index):
            return reply(index) | {"passes": 2, "kept": index + 3}

        with mock.patch.object(self, "reply", measured):
            with self.assertRaises(KeyboardInterrupt):
                self.ask(drafts=True)
            self.error = None
            with self.assertRaisesRegex(Unusable, "run differs in drafts"):
                self.ask()
            rows = self.ask(drafts=True)
        self.assertEqual(self.calls, [0, 1, 1, 2, 3])
        self.assertTrue(all(settings["drafts"] is True for settings in self.settings))
        about, saved = right.load(self.out)
        self.assertIs(about["drafts"], True)
        self.assertEqual(saved, rows)
        self.assertEqual([(row["passes"], row["kept"]) for row in rows], [(2, 3), (2, 4), (2, 5), (2, 6)])

    def test_resume_a_run_with_no_draft_setting(self):
        self.add_draft_model()
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        header, first = map(json.loads, self.part.read_bytes().splitlines())
        header.pop("drafts")
        for key in ("passes", "kept"):
            first.pop(key)
        self.part.write_text("".join(json.dumps(row) + "\n" for row in (header, first)))
        self.error = None
        with self.assertRaisesRegex(Unusable, "run differs in drafts"):
            self.ask(drafts=True)
        rows = self.ask()
        self.assertEqual(self.calls, [0, 1, 1, 2, 3])
        self.assertIs(right.load(self.out)[0]["drafts"], False)
        self.assertNotIn("passes", rows[0])
        self.assertEqual(rows[1]["passes"], 0)
        self.assertEqual(right.load(self.out)[1], rows)

    def test_break(self):
        self.breaks = {1}
        rows = self.ask()
        self.assertEqual(self.starts, 2)
        self.assertEqual(self.calls, list(range(4)))
        self.assertEqual([r["right"] for r in rows], [True, False, True, True])
        self.assertTrue(rows[1]["broken"])
        self.assertIsNone(rows[1]["tokens"])
        self.assertEqual(rows[1]["prompt_sha256"], self.plan[1]["prompt_sha256"])

    def test_three_breaks(self):
        self.breaks = {0, 1, 2}
        with self.assertRaisesRegex(Unusable, "sums-1, sums-2, sums-3"):
            self.ask()
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertFalse(self.out.exists())
        self.assertEqual(len(self.part.read_text().splitlines()), 4)
        rows = self.ask()
        self.assertEqual(self.calls, list(range(4)))
        self.assertEqual(sum(r["broken"] for r in rows), 3)

    def test_errors_keep_the_engine_and_a_reply_clears_the_count(self):
        self.runtime_errors = {0, 1, 3}
        rows = self.ask()
        self.assertEqual(self.starts, 1)
        self.assertEqual(self.calls, list(range(4)))
        self.assertEqual(right.load(self.out)[1], rows)
        self.assertEqual([row["right"] for row in rows], [False, False, True, False])
        self.assertEqual([row["broken"] for row in rows], [True, True, False, True])
        self.assertEqual([row.get("error") for row in rows], ["could not answer", "could not answer", None, "could not answer"])

    def test_runtime_failures_in_selection(self):
        self.runtime_errors = {0, 1, 2}
        with mock.patch.dict(os.environ, FAST_ASK_DAY="2000-01-02"):
            rows = self.ask()
        self.assertEqual([r["right"] for r in rows], [False, False, False, True])
        self.assertEqual(right.load(self.out)[0]["day"], "2000-01-02")

    def test_second_batch_candidate(self):
        self.rows = questions.questions(["sums2"], 30)
        self.plan = [ask_prompt.for_replies(r) | ask_prompt.record(r["question"], 20) for r in self.rows]
        self.runtime_errors = set(range(30))

        @contextmanager
        def engine(path, settings):
            yield SimpleNamespace(ready={"ready": self.plan, **questions.digests(self.rows), "dated": False},
                                  gpu=None, groups=lambda start, order: ([self.reply(i)] for i in order[start:]))

        with (mock.patch.dict(os.environ, FAST_ASK_DAY="2000-01-02", FAST_ASK_AUTOMATIC="1", FAST_ASK_CANDIDATE="1"),
              mock.patch.object(asking, "engine", engine)):
            asking.ask(self.file, self.out, ["sums2"], first=30, cpu=True)
        self.assertIn("runtime failed", json.loads(self.out.read_text().splitlines()[-1])["why"])

    def test_three_errors_leave_three_saved_replies(self):
        self.runtime_errors = {0, 1, 2}
        with self.assertRaisesRegex(Unusable, "errors on sums-1, sums-2, sums-3"):
            self.ask()
        self.assertEqual(self.starts, 1)
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertFalse(self.out.exists())
        self.assertEqual(len(self.part.read_text().splitlines()), 4)
        rows = self.ask()
        self.assertEqual(self.calls, list(range(4)))
        self.assertTrue(rows[-1]["right"])

    def test_go_on_behind_the_last_whole_line(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        with self.part.open("ab") as stream:
            stream.write(b'{"id": "sums-2"')
        self.error = None
        rows = self.ask()
        self.assertEqual(self.calls, [0, 1, 1, 2, 3])
        self.assertEqual(right.load(self.out)[1], rows)

    def test_go_on_behind_the_last_line(self):
        self.ask()
        self.out.rename(self.part)
        self.calls.clear()
        before = self.part.read_bytes()
        self.ask()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.out.read_bytes(), before)

    def test_go_on_after_the_last_reply(self):
        save = asking._save

        def stop(stream, row):
            if "asked" in row:
                raise KeyboardInterrupt
            save(stream, row)

        with mock.patch.object(asking, "_save", stop), self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.assertEqual(len(self.part.read_text().splitlines()), 5)
        self.calls.clear()
        self.assertEqual(len(self.ask()), 4)
        self.assertEqual(self.calls, [])
        self.assertEqual(json.loads(self.out.read_text().splitlines()[-1]), {"asked": 4})

    def test_no_question_stands_twice(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        lines = self.part.read_bytes().splitlines(keepends=True)
        self.part.write_bytes(b"".join([*lines, lines[-1]]))
        with self.assertRaisesRegex(Unusable, "more than one reply to the same question"):
            self.ask()
        self.assertEqual(self.calls, [0, 1])

    def test_a_cut_reply_stays_counted_once(self):
        self.error, self.cut = KeyboardInterrupt(), {0}
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.error = None
        rows = self.ask()
        self.assertEqual(self.calls, [0, 1, 1, 2, 3])
        self.assertEqual([row["id"] for row in rows if row["cut"]], ["sums-1"])
        self.assertFalse(rows[0]["right"])

    def test_resume_on_a_later_day(self):
        for self.dated in (True, False):
            with self.subTest(dated=self.dated):
                self.error = KeyboardInterrupt()
                with mock.patch.object(asking, "date") as clock, self.assertRaises(KeyboardInterrupt):
                    clock.today.return_value = date(2026, 12, 27)
                    self.ask()
                self.error = None
                with mock.patch.object(asking, "date") as clock:
                    clock.today.return_value = date(2026, 12, 28)
                    if self.dated:
                        with self.assertRaisesRegex(Unusable, "ask all questions on one day"):
                            self.ask()
                        self.part.unlink()
                    else:
                        self.ask()
                        self.assertEqual(right.load(self.out)[0]["day"], "2026-12-27")

    def test_template_is_checked_before_asking_and_on_resume(self):
        template = self.file.with_suffix(".jinja")
        for data in (None, b"", b"  \n", b"\xff"):
            if data is not None:
                template.write_bytes(data)
            with self.assertRaisesRegex(Unusable, "Give --template"):
                self.ask(template=template)
        self.assertEqual(self.starts, 0)
        template.write_bytes(b"first template\r\n")
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask(template=template)
        head = json.loads(self.part.read_text().splitlines()[0])
        self.assertEqual(head["template"], ask_prompt.record("first template\r\n", 0)["prompt_sha256"])
        template.write_bytes(b"another template")
        with self.assertRaisesRegex(Unusable, "run differs in template"):
            self.ask(template=template)
        self.assertEqual(self.starts, 1)

    def test_leave_unrecognized_files_alone(self):
        for data in (b"", b"foreign", b"\xff", b'{"format":"replies 2"}', b'{"day":"today"}\nunfinished'):
            self.part.write_bytes(data)
            with self.assertRaises(Unusable):
                self.ask()
            self.assertEqual(self.part.read_bytes(), data)
        self.assertEqual(self.starts, 0)

    def test_a_refused_start_leaves_nothing(self):
        with mock.patch.object(asking, "about", side_effect=Unusable("not this file")), self.assertRaisesRegex(Unusable, "not this file"):
            self.ask()
        self.assertFalse(self.part.exists())
        self.assertEqual(len(self.ask()), 4)

    def test_embedded_template_and_added_set_digests(self):
        self.extra["embedded_template"] = "a" * 64
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.error = None
        header, row = map(json.loads, self.part.read_text().splitlines())
        header.pop("set_sha256")
        self.part.write_text(json.dumps(header) + "\n" + json.dumps(row) + "\n")
        before = self.part.read_bytes()
        self.extra["embedded_template"] = "b" * 64
        with self.assertRaisesRegex(Unusable, "embedded_template"):
            self.ask()
        self.assertEqual(self.part.read_bytes(), before)
        self.extra["embedded_template"] = "a" * 64
        self.ask()
        self.assertEqual(right.load(self.out)[0]["set_sha256"], {"sums": questions.digest(self.rows)})

    def test_limit_must_still_match(self):
        self.plan[0]["limit"] = 20
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        before = self.part.read_bytes()
        self.plan[0]["limit"] = 19
        with self.assertRaisesRegex(Unusable, "limit"):
            self.ask()
        self.assertEqual(self.part.read_bytes(), before)

    def test_regrade_before_resuming_and_interrupted_replacement(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        header, row = map(json.loads, self.part.read_text().splitlines())
        self.part.write_text(json.dumps(header) + "\n" + json.dumps(row | {"right": False}) + "\n")
        before = self.part.read_bytes()
        with mock.patch.object(os, "replace", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.assertEqual(self.part.read_bytes(), before)
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.assertEqual(json.loads(self.part.read_text().splitlines()[1]), row)
        self.error = None
        returned = self.ask()
        self.assertEqual(list(map(json.loads, self.out.read_text().splitlines()[1:-1])), returned)

    def test_part_of_another_file(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        before = self.part.read_bytes()
        self.file.write_bytes(b"another model")
        with self.assertRaisesRegex(Unusable, r"Take .*\.part away.*bytes, sha256"):
            self.ask()
        self.assertEqual(self.part.read_bytes(), before)
        self.assertEqual(self.starts, 1)

    def test_old_prompt_does_not_match_the_new_plan(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        self.error = None
        self.plan[0]["prompt_tokens"] += 1
        with self.assertRaisesRegex(Unusable, "prompt"):
            self.ask()
        self.plan[0].update(ask_prompt.record("different prompt", 20))
        with self.assertRaisesRegex(Unusable, "prompt"):
            self.ask()

    def test_corrupt_saved_verdict(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        head, row = map(json.loads, self.part.read_text().splitlines())
        row.update(right=False, said="9", broken=True)
        self.part.write_text(json.dumps(head) + "\n" + json.dumps(row) + "\n")
        self.error = None
        rows = self.ask()
        self.assertEqual((rows[0]["right"], rows[0]["said"], rows[0]["broken"]), (True, "42", False))
        self.assertEqual(list(map(json.loads, self.out.read_text().splitlines()[1:-1])), rows)
        head, saved = right.load(self.out)
        self.assertEqual(saved, rows)
        self.assertEqual(head["starts"], 2)
        self.assertIn("resumed", " ".join(right.verdict((head, rows), (head, saved))["look_at"]))

    def test_restart_after_model_replacement(self):
        from fast.pack import digest_of

        self.breaks = {1}
        def changing(index):
            if index == 1:
                stamp = self.file.stat().st_mtime_ns
                self.file.write_bytes(b"other")
                os.utime(self.file, ns=(stamp, stamp + 1_000_000_000))
            return Asking.reply(self, index)

        with (mock.patch.object(self, "reply", changing), mock.patch("fast.pack.digest_of", wraps=digest_of) as hashed,
              self.assertRaisesRegex(Unusable, "changed")):
            self.ask()
        hashed.assert_called_once_with(self.file)
        self.assertEqual(self.calls, [0, 1])
        self.assertFalse(self.out.exists())

    def test_model_changes_as_second_worker_closes(self):
        self.breaks = {1}

        @contextmanager
        def changing(path, settings):
            with self.engine(path, settings) as worker:
                yield worker
            if self.starts == 2:
                path.write_bytes(b"other model")

        with mock.patch.object(asking, "engine", changing), self.assertRaisesRegex(Unusable, "changed"):
            self.ask()
        self.assertEqual(self.starts, 2)
        self.assertEqual(self.calls, [0, 1, 2, 3])
        self.assertFalse(self.out.exists())
        self.assertEqual(len(self.part.read_bytes().splitlines()), 3)
        self.file.write_bytes(b"model")
        self.ask()
        self.assertEqual(self.calls, [0, 1, 2, 3, 2, 3])
        self.assertEqual(len(right.load(self.out)[1]), 4)

    def test_second_opening_checks_the_model_again(self):
        self.breaks = {0}

        @contextmanager
        def changing(path, settings):
            with self.engine(path, settings) as worker:
                if self.starts == 2:
                    path.write_bytes(b"other model")
                yield worker

        with mock.patch.object(asking, "engine", changing), self.assertRaisesRegex(Unusable, "changed"):
            self.ask()
        self.assertEqual(self.starts, 2)
        self.assertEqual(self.calls, [0])

    def test_resume_checks_the_actual_prefix(self):
        self.error = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.ask()
        with self.assertRaisesRegex(Unusable, "first"):
            asking.ask(self.file, self.out, ["sums"], first=5, cpu=True)
        self.assertEqual(self.starts, 1)
        self.error = None
        self.ask()
        self.assertEqual(self.calls, [0, 1, 1, 2, 3])

    def test_size_changed_while_opening(self):
        @contextmanager
        def changing(path, settings):
            with self.engine(path, settings) as worker:
                stamp = path.stat().st_mtime_ns
                path.write_bytes(b"longer")
                os.utime(path, ns=(stamp, stamp))
                yield worker

        with mock.patch.object(asking, "engine", changing), self.assertRaisesRegex(Unusable, "changed"):
            self.ask()
        self.assertFalse(self.calls)
        self.assertFalse(self.out.exists())

    def test_a_worker_restart_checks_the_plan(self):
        self.breaks = {1}
        def changing(index):
            if index == 1:
                self.plan[0].update(ask_prompt.record("another prompt", 20))
            return Asking.reply(self, index)

        with mock.patch.object(self, "reply", changing), self.assertRaisesRegex(Unusable, "prompt"):
            self.ask()
        self.assertEqual(self.calls, [0, 1])

    def test_partial_worker_line_uses_restart(self):
        def reply(index):
            if index == 1:
                return asking._line(SimpleNamespace(stdout=['{"text":"4']))
            return Asking.reply(self, index)

        with mock.patch.object(self, "reply", reply):
            rows = self.ask()
        self.assertEqual(self.starts, 2)
        self.assertIsNone(rows[1]["tokens"])
        self.assertTrue(rows[1]["broken"])
        self.assertTrue(rows[2]["right"])
        with self.assertRaises(json.JSONDecodeError):
            asking._line(SimpleNamespace(stdout=['{"text":"4\n']))

    def test_rollback_keeps_pending_restart(self):
        self.error = KeyboardInterrupt()
        for _ in range(2):
            with self.assertRaises(KeyboardInterrupt):
                self.ask()
        self.error = None
        before = self.part.read_bytes()
        self.assertEqual(json.loads(before.splitlines()[-1]), {"starting": 2})

        @contextmanager
        def failing(path, settings):
            with self.engine(path, settings) as worker:
                yield worker
            raise asking.InvalidRun("kernel failed")

        with mock.patch.object(asking, "engine", failing), self.assertRaises(asking.InvalidRun):
            self.ask()
        self.assertEqual(self.part.read_bytes(), before)
        self.ask()
        self.assertEqual(right.load(self.out)[0]["starts"], 3)

    def test_restarts_without_a_new_reply(self):
        self.error = KeyboardInterrupt()
        for _ in range(3):
            with self.assertRaises(KeyboardInterrupt):
                self.ask()
        self.error = None
        self.ask()
        head, rows = right.load(self.out)
        self.assertEqual(head["starts"], 4)
        self.assertEqual(len(rows), 4)

    def test_dates_and_worker_starts(self):
        self.breaks = {1}
        with mock.patch.object(asking, "date") as clock:
            clock.today.side_effect = [date(2026, 1, 1), date(2026, 1, 2)]
            self.ask()
        head, _ = right.load(self.out)
        self.assertEqual((head["day"], head["end_day"], head["starts"]), ("2026-01-01", "2026-01-02", 2))

    def test_no_room(self):
        self.error = Unusable("Use a file with more room or leave out sums-2.")
        with self.assertRaisesRegex(Unusable, "leave out sums-2"):
            self.ask()
        self.assertEqual(self.starts, 1)
        self.assertFalse(self.out.exists())
        self.assertEqual(len(self.part.read_text().splitlines()), 2)


class Engine(unittest.TestCase):
    def test_open_room(self):
        from fast.metadata import LlmMetadata

        with mock.patch("fast.check_file.File") as file:
            for slots, asked, expected in ((521, None, 512), (8209, 0, 4096), (521, 500, 500), (8192, 0, 8192)):
                file.return_value.decoder.slots.return_value = slots
                data = {} if asked is None else {("LlmMetadataProto", ""): memoryview(LlmMetadata(max_num_tokens=asked).SerializeToString())}
                file.return_value.others.return_value = data
                self.assertEqual(ask_engine.room_of("model.litertlm"), expected)

    class LiteRtLmError(RuntimeError):
        pass

    def test_drafts_saves_runtime_metrics(self):
        settings = {"backend": "gpu", "chat_template": None, "think": False, "day": "2026-12-28",
                    "sets": ["sums"], "fixed": {"sums": questions.questions("sums", 1)}, "tokens": 8, "drafts": True}
        chat = SimpleNamespace(
            render_message_to_string=lambda message: message["content"][0]["text"],
            send_message=mock.Mock(return_value=SimpleNamespace(
                contents="42", channels={}, finish_reason="stop", tool_calls=[],
                executor_stats=SimpleNamespace(metrics={"mtp_rounds": 2, "mtp_emitted_tokens": 5}))),
            get_benchmark_info=lambda: SimpleNamespace(last_decode_token_count=5),
        )
        engine = SimpleNamespace(tokenize=lambda text: list(range(20)), bos_token_id=None,
                                 create_conversation=lambda **kw: nullcontext(chat))
        lm = SimpleNamespace(Backend=mock.Mock(), Engine=mock.Mock(return_value=nullcontext(engine)),
                             SamplerConfig=mock.Mock(), ThinkingConfig=mock.Mock(), LiteRtLmError=self.LiteRtLmError,
                             SpeculativeDecodingConfig=mock.Mock(), SpeculativeDecodingMode=SimpleNamespace(ON="on", OFF="off"))
        with (mock.patch.dict(sys.modules, {"litert_lm": lm}), mock.patch.object(ask_engine, "room_of", return_value=100),
              mock.patch.object(sys, "stdin", io.StringIO(json.dumps(settings) + "\n0\n")),
              redirect_stdout(io.StringIO()) as output):
            ask_engine.main("file", "cache")
        lm.SpeculativeDecodingConfig.assert_called_once_with(mode=lm.SpeculativeDecodingMode.ON)
        self.assertIs(lm.Engine.call_args.kwargs["speculative_decoding_config"], lm.SpeculativeDecodingConfig.return_value)
        _, reply = map(json.loads, output.getvalue().splitlines())
        self.assertEqual((reply["passes"], reply["kept"], reply["text"]), (2, 5, "42"))

    def test_conversations_keep_calls_and_the_next_reply_after_a_runtime_error(self):
        settings = {"backend": "cpu", "threads": 1, "chat_template": None, "think": False, "day": "2026-12-28",
                    "sets": ["sums"], "fixed": {"sums": questions.questions("sums", 4)}, "tokens": 8}

        def reply(text, *, call=None, reason="stop"):
            return SimpleNamespace(contents=text, channels={}, finish_reason=reason,
                                   tool_calls=[SimpleNamespace(name=call)] if call else [])

        chat = SimpleNamespace(
            render_message_to_string=lambda message: message["content"][0]["text"],
            send_message=mock.Mock(side_effect=[reply("", call="add"), self.LiteRtLmError("x" * 250), reply("42"), reply("42")]),
            get_benchmark_info=mock.Mock(side_effect=[SimpleNamespace(last_decode_token_count=n) for n in (3, 7, 8)]),
        )
        engine = SimpleNamespace(tokenize=lambda text: list(range(20)), bos_token_id=None,
                                 create_conversation=mock.Mock(side_effect=lambda **kw: nullcontext(chat)))
        lm = SimpleNamespace(Backend=mock.Mock(), Engine=mock.Mock(return_value=nullcontext(engine)),
                             SamplerConfig=mock.Mock(), ThinkingConfig=mock.Mock(), LiteRtLmError=self.LiteRtLmError)
        with (mock.patch.dict(sys.modules, {"litert_lm": lm}), mock.patch.object(ask_engine, "room_of", return_value=100),
              mock.patch.object(sys, "stdin", io.StringIO(json.dumps(settings) + "\n0\n1\n2\n3\n")),
              redirect_stdout(io.StringIO()) as output):
            ask_engine.main("file", "cache")
        lm.Engine.assert_called_once()
        self.assertEqual(engine.create_conversation.call_count, 5)
        for call in engine.create_conversation.call_args_list:
            self.assertIs(call.kwargs["filter_channel_content_from_kv_cache"], False)
            self.assertIs(call.kwargs["automatic_tool_calling"], False)
        ready, tool, error, early, limit = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(tool["calls"], ["add"])
        self.assertEqual(tool["text"], "")
        found = asking._judged(ready["ready"][0], tool)
        self.assertEqual((found["right"], found["broken"], found["calls"]), (False, True, ["add"]))
        self.assertEqual(error["error"], "x" * 200)
        self.assertEqual(error["id"], "sums-2")
        self.assertIsNone(error["tokens"])
        self.assertNotIn("calls", early)
        self.assertEqual((early["tokens"], early["cut"]), (7, False))
        self.assertEqual((limit["tokens"], limit["cut"]), (8, True))

    def test_question_count_comes_first(self):
        args = Namespace(file="model", replies="replies", sets="sums,only,copies", first=None,
                         cpu=True, threads=1, think=False, tokens=None, template=None, drafts=False)
        for first, tokens, expected in (
            (None, None, "questions 2057 (sums 1000, only 1000, copies 57), requested token cap 160 for copies and 1024 otherwise"),
            (2, 8, "questions 6 (sums 2, only 2, copies 2), requested token cap 8"),
        ):
            args.first, args.tokens = first, tokens
            with redirect_stdout(io.StringIO()) as out, mock.patch.object(asking, "ask") as ask:
                ask.side_effect = lambda *a: self.assertEqual(out.getvalue(), expected + "\n") or []
                self.assertEqual(asking._run(args), 0)
                self.assertNotIn("pass", out.getvalue())

    def test_draft_difference_is_reported_with_same_file_and_other_settings(self):
        from test_compare_replies import both_wordings, command

        old, new = both_wordings()
        old[0]["drafts"] = False
        new[0].update(old[0] | {"drafts": True})
        code, text = command(old, new)
        self.assertEqual(code, 3)
        self.assertIn("Drafts differ (REFERENCE off, NEW on)", text)
        self.assertIn("This pair shows what drafts change", text)
        new[0]["file"] = "another.litertlm"
        self.assertNotIn("This pair shows what drafts change", command(old, new)[1])
        new[0]["think"] = True
        code, text = command(old, new)
        self.assertEqual(code, 2)
        self.assertIn("runs differ in think", text)
        self.assertIn("Drafts differ", text)

    def test_tokens_per_pass_are_totalled_by_set(self):
        args = Namespace(file="model", replies="replies", sets="sums,only", first=2,
                         cpu=False, threads=1, think=False, tokens=None, template=None, drafts=True)
        rows = [dict(set=name, passes=passes, kept=kept, tokens=4, right=True, cut=False, broken=False)
                for name, passes, kept in (("sums", 1, 3), ("sums", 3, 5), ("only", 2, 5))]
        with redirect_stdout(io.StringIO()) as out, mock.patch.object(asking, "ask", return_value=rows):
            self.assertEqual(asking._run(args), 0)
        self.assertRegex(out.getvalue(), r"sums +2 of 2 right[^\n]*2\.00 tokens per pass")
        self.assertRegex(out.getvalue(), r"only +1 of 1 right[^\n]*2\.50 tokens per pass")

        self.assertIn("The runtime counted 5 tokens across 2 speculative passes", out.getvalue())
        self.assertIn("The saved reply contains 4 tokens", out.getvalue())
        self.assertIn("Saved replies contain 8 tokens", out.getvalue())
        self.assertNotIn("rounds", out.getvalue())

    def test_date_format(self):
        self.assertTrue(ask_prompt.dated("2026-12-28", "Today is 2026/12/28. Q", "Q"))

    def test_cache_can_hold_the_requested_reply(self):
        try:
            limit = ask_prompt.limit_of(80, 100, 8, "sums-1")
        except Unusable as error:
            self.fail(str(error))
        self.assertEqual(limit, 8)

    def test_question_is_required(self):
        row = questions.questions("sums", 1)[0]
        with self.assertRaisesRegex(Unusable, "verbatim"):
            ask_prompt.planned(row, "Always answer 42", ask_prompt.record("Always answer 42", 10), 100, 10)

    def test_room_and_limit(self):
        chat = SimpleNamespace(render_message_to_string=lambda message: "some tokens")
        engine = SimpleNamespace(tokenize=lambda text: list(range(20)), bos_token_id=100)
        text, found = ask_engine.fit(engine, chat, {})
        self.assertEqual((text, found), ("some tokens", ask_prompt.record("some tokens", 21)))
        self.assertEqual(ask_prompt.limit_of(found["prompt_tokens"], 100, 160, "copies-1"), 79)
        self.assertEqual(ask_prompt.limit_of(found["prompt_tokens"], 100, 8, "copies-1"), 8)
        with self.assertRaisesRegex(Unusable, "copies-1.*fewer than 64"):
            ask_prompt.limit_of(found["prompt_tokens"], 84, 64, "copies-1")

    def test_only_visible_text_is_judged(self):
        row = {"id": "sums-1", "set": "sums", "answer": "42"}
        reply = {"id": "sums-1", "text": " ", "thought": "#### 42", "tokens": 8, "cut": False}
        found = asking._judged(row, reply)
        self.assertEqual((found["right"], found["said"], found["broken"], found["thought"]), (False, None, True, "#### 42"))
        self.assertFalse(asking._judged(row, reply | {"cut": True})["right"])

    def test_a_copy_and_its_end_are_counted(self):
        serial = "1234567890" * 4 + "12345678"
        row = {"id": "copies-1", "set": "copies", "answer": serial}
        reply = {"id": "copies-1", "text": serial, "thought": "", "tokens": 160, "cut": True}
        found = asking._judged(row, reply)
        self.assertEqual((found["right"], found["said"], found["cut"]), (True, serial, True))

    def test_day_spellings_and_a_date_in_the_question(self):
        day = "2026-01-02"
        for text in ("2026-01-02", "2026-1-2", "2 January 2026", "02 January 2026", "January 2, 2026",
                     "2 Jan 2026", "Jan 02, 2026", "2/01/2026", "1/2/2026"):
            with self.subTest(text=text):
                question = f"What day follows {text}?"
                self.assertTrue(ask_prompt.dated(day, f"Today is {text}.\n{question}", question))
                self.assertFalse(ask_prompt.dated(day, f"user: {question}\nassistant:", question))
        self.assertFalse(ask_prompt.dated(day, "11/2/2026", "question"))


class OneDay(unittest.TestCase):
    """All questions of a run see the day on which it began."""

    def test_a_template_that_asks_whether_there_is_a_date(self):
        for asks in ("{% if strftime_now is defined %}", "{%- if strftime_now is not defined -%}", ""):
            text = asks + "{{ strftime_now('%d %b %Y') }}"
            with self.subTest(asks=asks):
                self.assertEqual(ask_engine.on_day(text, "2026-12-31"), asks + '{{ "31 Dec 2026" }}')

    def test_a_date_that_cannot_be_fixed(self):
        for text in ("{% set now = strftime_now %}", "{{ strftime_now(form) }}"):
            with self.subTest(text=text), self.assertRaises(Unusable):
                ask_engine.on_day(text, "2026-12-31")
