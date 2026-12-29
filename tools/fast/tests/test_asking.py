"""Ask with a stand-in for the engine, including a process that stops without a reply."""
import errno
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import ArgumentParser, Namespace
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
        self.file, self.out = (Path(folder.name, name) for name in ("model.litertlm", "replies"))
        self.file.write_bytes(b"model")
        self.part = self.out.with_suffix(".part")
        self.rows = questions.questions(["sums"], 4)
        self.plan = [ask_prompt.for_replies(row) | ask_prompt.record(row["question"], 20) for row in self.rows]
        self.calls, self.breaks, self.starts = [], set(), 0
        self.error, self.dated, self.cut = None, False, set()
        self.extra = {}
        self.runtime_errors = set()
        patch = mock.patch.object(asking, "engine", self.engine)
        patch.start()
        self.addCleanup(patch.stop)

    @contextmanager
    def engine(self, path, settings):
        self.starts += 1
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
        return {"id": row["id"], "text": row["answer"], "thought": "", "tokens": 4, "cut": index in self.cut}

    def ask(self, **options):
        with mock.patch.object(asking, "version", return_value="0.21.0"):
            return asking.ask(self.file, self.out, ["sums"], first=4, cpu=True, **options)

    def test_whole(self):
        rows = self.ask()
        about, saved = right.load(self.out)
        self.assertEqual(rows, saved)
        self.assertEqual(about["questions_sha256"], questions.digest(self.rows))
        self.assertEqual(about["set_sha256"], {"sums": questions.digest(self.rows)})
        self.assertTrue(all(row["right"] for row in rows))
        self.assertEqual(self.calls, list(range(4)))
        self.assertFalse(self.part.exists())
        with self.assertRaisesRegex(Unusable, "there already"):
            self.ask()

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

    def test_a_worker_restart_checks_the_plan(self):
        self.breaks = {1}
        def changing(index):
            if index == 1:
                self.plan[0].update(ask_prompt.record("another prompt", 20))
            return Asking.reply(self, index)

        with mock.patch.object(self, "reply", changing), self.assertRaisesRegex(Unusable, "prompt"):
            self.ask()
        self.assertEqual(self.calls, [0, 1])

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
    class LiteRtLmError(RuntimeError):
        pass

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
                         cpu=True, threads=1, think=False, tokens=None, template=None)
        for first, tokens, expected in (
            (None, None, "questions 2057 (sums 1000, only 1000, copies 57), requested token cap 160 for copies and 1024 otherwise"),
            (2, 8, "questions 6 (sums 2, only 2, copies 2), requested token cap 8"),
        ):
            args.first, args.tokens = first, tokens
            with redirect_stdout(io.StringIO()) as out, mock.patch.object(asking, "ask") as ask:
                ask.side_effect = lambda *a: self.assertEqual(out.getvalue(), expected + "\n") or []
                self.assertEqual(asking._run(args), 0)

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


class Files(unittest.TestCase):
    def test_module_runs_without_fcntl(self):
        code = ("import runpy, sys; sys.modules['fcntl'] = None; "
                "runpy.run_module('fast.asking', run_name='__main__')")
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=HERE.parent, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_windows_lock_does_not_import_fcntl(self):
        windows = SimpleNamespace(locking=mock.Mock(), LK_NBLCK=2)
        stream = mock.Mock()
        stream.fileno.return_value = 10
        with mock.patch.dict(sys.modules, {"fcntl": None, "msvcrt": windows}), mock.patch.object(asking.os, "name", "nt"):
            asking._lock(stream, "replies.part")
            windows.locking.assert_called_once_with(10, windows.LK_NBLCK, 1)
            windows.locking.side_effect = OSError(errno.EACCES, "busy")
            with self.assertRaisesRegex(Unusable, "Wait for the other run"):
                asking._lock(stream, "replies.part")

    @unittest.skipIf(os.name == "nt", "the other platform takes its lock on a separate file")
    def test_another_writer_is_kept_out_and_a_disk_without_links_works(self):
        with tempfile.TemporaryDirectory() as folder:
            path, part = (Path(folder, name) for name in ("replies", "replies.part"))
            with mock.patch("fast.pack.os.link", side_effect=OSError(errno.EOPNOTSUPP, "no links")), asking._part(path, part) as stream:
                stream.write(b"whole\n")
                with self.assertRaisesRegex(Unusable, "Wait for the other run"):
                    with asking._part(path, part):
                        self.fail("a second writer got in")
            self.assertEqual(path.read_bytes(), b"whole\n")
            self.assertFalse(part.exists())


def help_of(add):
    parser = ArgumentParser()
    add(parser.add_subparsers())
    with redirect_stdout(io.StringIO()) as out, unittest.TestCase().assertRaises(SystemExit):
        parser.parse_args(["ask" if add is asking.add_ask_command else "compare", "--help"])
    return out.getvalue()


class Words(unittest.TestCase):
    def test_interruption_uses_the_original_name(self):
        from fast import interrupted
        with mock.patch.object(os.path, "exists", return_value=True):
            text = interrupted.sentence(Namespace(command="ask", replies="my replies"))
        self.assertIn("original name my replies.", text)
        self.assertIn("resumes from my replies.part and skips saved errors", text)

    def test_next_thousand_is_opt_in(self):
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        args = ["ask", "model", "replies"]
        self.assertEqual(parser.parse_args(args).sets, "sums,only,copies,problems")
        self.assertEqual(asking.names_of(parser.parse_args(args + ["--sets", "sums2,only2"]).sets), ["sums2", "only2"])

    def test_ask_help(self):
        help_text = help_of(asking.add_ask_command)
        self.assertNotIn(";", help_text)
        self.assertIn("Review disagreements", " ".join(help_text.split()))
        self.assertIn("ASCII serial", " ".join(help_text.split()))
        for detail in ("sums2", "only2", "GSM8K", ".part", "64", "GPU", "enable_thinking", "broken", "cut", "48"):
            with self.subTest(detail=detail):
                self.assertIn(detail, help_text)
