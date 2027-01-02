"""Long replies can repeat themselves before or at the limit."""
import json
import math
import os
import tempfile
import unittest
from argparse import ArgumentParser
from contextlib import chdir, contextmanager, redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import ask_prompt, asking, questions, right
from fast.errors import Unusable
from tests import test_asking
from test_compare_replies import command
from test_right import sample


class Long(unittest.TestCase):
    def test_questions(self):
        rows = questions.questions(asking.names_of("long"))
        self.assertEqual(len(rows), len({r["question"] for r in rows}))
        self.assertEqual(len(rows), 40)
        self.assertEqual(questions.DEFAULTS[-1], "long")
        self.assertEqual(questions.questions("long", 10), rows[:10])
        self.assertEqual([r["answer"] for r in rows], questions.answers("long", None))
        for row, kind in zip(rows, ("explain", "story", "week", "20", "program", "compare", "letter", "history", "table", "step")):
            self.assertIn(kind, row["question"].lower())

    def test_limit(self):
        row = dict(set="long")
        self.assertEqual([ask_prompt.allowance(row, n) for n in (None, 3000, 256)], [1024, 1024, 256])


LOOP = "The key is still in the top drawer. " * 4 + "The key is"
TEXT = "We found the key."


def replies(repeats=(), cut=()):
    head, rows = sample("long", 40)
    for i, row in enumerate(rows):
        row.update(text=LOOP if i in repeats else TEXT, thought=LOOP, cut=i in cut, tokens=1024 if i in cut else 12)
    right.regrade(rows)
    return head, rows


class Counting(unittest.TestCase):
    def test_repeated_table_and_lesson_plan(self):
        old, new = replies(), replies()
        for i, row in enumerate(new[1][:5]):
            row.update(text=f"Lesson {i}\n" + "\n".join(f"- **Main exercise** Read {j}.\n- **Common mistake** Omit {j}." for j in range(5)))
        right.regrade(new[1])
        self.assertEqual(right.verdict(old, new)["word"], "CLEAR")
        for row in new[1][:5]:
            row.update(text="| pear | 2 |\n| plum | 4 |\n| apple | 5 |\n" * 3 + "That is the full table.")
        right.regrade(new[1])
        self.assertEqual(right.verdict(old, new)["word"], "BELOW")

    def test_only_visible_pairs_count(self):
        from fast.choosing import NoAnswers, check_eight
        from fast.stop_early import Against

        old, new = replies(), replies(range(5))
        for i, row in enumerate(old[1]):
            row.update(text="  " if i % 2 else "<think>thinking</think>", cut=True)
        right.regrade(old[1])
        self.assertFalse(any(row["right"] for row in old[1]))
        for a, b in ((old, new), (new, old)):
            self.assertEqual(right.verdict(a, b)["word"], "VOID")
        result = right.verdict(old, new)
        self.assertEqual(result["sets"]["long"]["errors"]["REFERENCE"], 40)
        self.assertRaises(NoAnswers, check_eight, result, "long")
        watch = Against(None, ["long"], old[0]["first"], old)
        self.assertFalse(any(map(watch.sees, new[1])))
        old[1][-1].update(text=TEXT)
        right.regrade(old[1])
        self.assertEqual(right.verdict(old, new)["word"], "OPEN")

    def test_signs(self):
        for lost, won, word in ((4, 0, "CLEAR"), (5, 0, "BELOW"), (0, 5, "CLEAR"), (6, 1, "CLEAR"),
                                (7, 1, "BELOW"), (16, 6, "BELOW"), (0, 0, "CLEAR")):
            old = replies(range(won))
            new = replies(range(10, 10 + lost), range(40))
            score = right.verdict(old, new, most_lost=0)["sets"]["long"]
            self.assertEqual(score["word"], word)
            self.assertEqual(score["p"], sum(math.comb(lost + won, i) for i in range(won + 1)) / 2**(lost + won))
            self.assertNotIn("new_right", score)

    def test_compare(self):
        old = replies(range(6), range(10))
        new = replies(range(2, 18))
        new[1].reverse()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "report")
            code, said = command(old, new, path, show=1)
            score = json.loads(path.read_text())["sets"]["long"]
        self.assertEqual(code, 1)
        self.assertIn("only reference 2, only new 12", said)
        self.assertIn("ended 30 and 40", said)
        self.assertIn("hit the limit 10 and 0", said)
        self.assertIn("one-sided", said)
        self.assertNotIn("right in both", said)
        self.assertIn("only reference, long-1", said)
        self.assertIn("only new, long-7", said)
        self.assertNotIn("only new, long-8", said)
        first = right.long_score([(old[1][0], new[1][-1])])
        self.assertNotIn("1 questions", right.long_line(first))
        self.assertEqual([score[key] for key in ("reference_repeated", "new_repeated")], [6, 16])

    def test_missing_counts_in_terminal(self):
        old, new = replies(), replies()
        old[1][0].update(text="")
        for row in new[1][:2]:
            row.update(text=" ")
        with tempfile.TemporaryDirectory() as folder:
            _, said = command(old, new, Path(folder, "report"))
        self.assertIn("missing 1 and 2", said)

    def test_unfinished_thought(self):
        _, rows = replies(cut=[0, 1])
        rows[0].update(text="", tokens=82)
        right.regrade(rows)
        self.assertEqual(right.long_counts(rows), dict(repeated=0, ended=38, limit=1))

    def test_errors_are_not_replies(self):
        old, new = replies(), replies(range(5))
        old[1][0].update(error="no reply", text="", tokens=None)
        right.regrade(old[1])
        score = right.verdict(old, new)["sets"]["long"]
        self.assertEqual((score["only_new_repeated"], score["reference_ended"], score["word"]), (4, 39, "OPEN"))
        for row in old[1]:
            row.update(error="no reply", text="", tokens=None)
        right.regrade(old[1])
        self.assertEqual(right.verdict(old, new)["word"], "VOID")


class Run(unittest.TestCase):
    def setUp(self):
        test_asking.Asking.setUp(self)
        self.rows = questions.questions("long")
        self.plan = [asking.for_replies(r) | ask_prompt.record(r["question"], 20) | dict(limit=1024) for r in self.rows]
        self.repeated = set()

    @contextmanager
    def engine(self, path, settings):
        def groups(start, order=None):
            for i in (order or range(len(self.plan)))[start:]:
                self.calls.append(i)
                if self.plan[i]["set"] == "sums":
                    text = "" if path.name == "new.litertlm" else self.plan[i]["answer"]
                    yield [dict(text=text, tokens=4, cut=False, thought="")]
                    continue
                loop = i in self.repeated or path.name == "new.litertlm" and i < 5
                yield [dict(text=LOOP if loop else TEXT, tokens=1024, cut=True, thought="")]

        dated = self.dated and path.name == "new.litertlm"
        yield SimpleNamespace(ready={"ready": self.plan, **questions.digests(self.rows), "dated": dated}, gpu=self.extra.get("gpu"), groups=groups)

    def test_two_models(self):
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        new = self.file.with_name("new.litertlm")
        new.write_bytes(b"second")
        args = parser.parse_args(["ask", str(self.file), str(new), "--cpu", "--kinds", "long"])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(args.run(args), 1)
        self.assertIn("only reference 0, only new 5", out.getvalue())
        self.assertEqual((self.file.read_bytes(), new.read_bytes()), (b"model", b"second"))

    def test_new_replies_name(self):
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        missing = self.file.with_name("missing.litertlm")
        args = parser.parse_args(["ask", str(missing), str(self.file), "--cpu", "--sets", "long"])
        with self.assertRaises(Unusable):
            args.run(args)
        self.assertFalse(missing.exists())
        self.assertFalse(self.calls)
        args = parser.parse_args(["ask", str(self.file), str(missing), "--cpu", "--sets", "long"])
        with redirect_stdout(StringIO()), self.assertRaisesRegex(Unusable, "two readable"):  # a model whose name is mistyped
            args.run(args)
        self.assertFalse(missing.exists())
        replies = self.file.with_name("new.replies")
        args = parser.parse_args(["ask", str(self.file), str(replies), "--cpu", "--sets", "long"])
        with redirect_stdout(StringIO()):
            self.assertEqual(args.run(args), 0)
        self.assertEqual(len(right.load(replies)[1]), 40)

    def two_models(self):
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers(dest="command"))
        new = self.file.with_name("new.litertlm")
        new.write_bytes(b"second")
        return parser.parse_args(["ask", str(self.file), str(new), "--cpu", "--sets", "long"])

    def run_pair(self, args):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(args.run(args), 1)
        folder = Path(out.getvalue().split("Replies in ")[1].splitlines()[0])
        self.assertTrue((folder / "new").is_file())
        return folder.resolve()

    def stop_pair(self, args):
        save = asking._save
        self.calls.clear()

        def stop(stream, row):
            save(stream, row)
            if len(self.calls) == 43:
                raise KeyboardInterrupt

        with patch.object(asking, "_save", stop), redirect_stdout(StringIO()) as out, self.assertRaises(KeyboardInterrupt):
            args.run(args)
        self.assertIn("each file", out.getvalue())
        self.assertIn("Replies in", out.getvalue())
        folder = Path(out.getvalue().split("Replies in ")[1].splitlines()[0])
        self.assertTrue((folder / "new.part").is_file())
        return folder.resolve()

    def test_cached_settings(self):
        args = self.two_models()
        folder = self.run_pair(args)
        runs = {path: path.read_bytes().split(b"\n", 1) for path in (folder / "reference", folder / "new")}
        for field, value in (("machine", "other"), ("system", "other"), ("threads", 100), ("tokens", 42),
                             ("think", True), ("think", None)):
            with self.subTest(field=field):
                for path, (first, rest) in runs.items():
                    path.write_bytes(json.dumps(json.loads(first) | {field: value}).encode() + b"\n" + rest)
                saved = {path: path.read_bytes() for path in runs}
                with self.assertRaisesRegex(Unusable, field):
                    self.run_pair(args)
                self.assertEqual({path: path.read_bytes() for path in runs}, saved)
        self.assertEqual(len(self.calls), 80)

    def test_cached_gpu(self):
        args = self.two_models()
        args.cpu = False
        self.extra["gpu"] = {"name": "A"}
        folder = self.run_pair(args)
        self.assertEqual(self.run_pair(args), folder)
        self.extra["gpu"] = {"name": "B"}
        with self.assertRaisesRegex(Unusable, "gpu|GPU"):
            self.run_pair(args)
        self.assertEqual(len(self.calls), 80)

    def test_same_template_in_both_passes(self):
        args = self.two_models()
        args.template = self.file.with_name("template")
        args.template.write_text("before")
        seen = []

        @contextmanager
        def change(path, settings):
            seen.append(settings["chat_template"])
            with self.engine(path, settings) as worker:
                yield worker
            args.template.write_text("after")

        with patch.object(asking, "engine", change):
            self.run_pair(args)
        self.assertEqual(seen, ["before", "before"])

    def test_first_model_changes_during_second_pass(self):
        args = self.two_models()

        @contextmanager
        def change(path, settings):
            with self.engine(path, settings) as worker:
                yield worker
            if path != self.file:
                self.file.write_bytes(b"changed")

        with patch.object(asking, "engine", change), self.assertRaisesRegex(Unusable, "changed"):
            self.run_pair(args)

    def test_resume_second_model(self):
        args = self.two_models()
        folder = self.stop_pair(args)
        self.assertEqual(self.run_pair(args), folder)
        self.assertEqual(len(self.calls), 80)

    def test_changed_model(self):
        args = self.two_models()
        folder = self.run_pair(args)
        for model in (self.file, Path(args.replies)):
            saved = {p: p.read_bytes() for p in folder.iterdir()}
            model.write_bytes(b"x" * model.stat().st_size)
            self.calls.clear()
            fresh = self.run_pair(args)
            self.assertNotEqual(folder, fresh)
            self.assertEqual(self.run_pair(args), fresh)
            self.assertEqual(len(self.calls), 80)
            self.assertEqual(saved, {p: p.read_bytes() for p in folder.iterdir()})
            folder = fresh

    def test_changed_runtime(self):
        args = self.two_models()
        folder = self.run_pair(args)
        saved = (folder / "new").read_bytes()
        with patch.object(asking, "version", return_value="0.99.0"):
            self.assertNotEqual(self.run_pair(args), folder)
        self.assertEqual((folder / "new").read_bytes(), saved)

    def test_changed_day(self):
        args = self.two_models()
        with patch.object(asking, "date") as clock:
            clock.today.return_value = date(2026, 12, 31)
            folder = self.run_pair(args)
            clock.today.return_value = date(2027, 1, 1)
            self.assertEqual(self.run_pair(args), folder)
            self.assertEqual(len(self.calls), 80)
            self.dated = True
            args.tokens = 1024
            old = self.run_pair(args)
            saved = (old / "new").read_bytes()
            clock.today.return_value = date(2027, 1, 2)
            fresh = self.run_pair(args)
            self.assertNotEqual(fresh, old)
            self.assertEqual(self.run_pair(args), fresh)
            self.assertEqual(len(self.calls), 240)
            self.assertEqual((old / "new").read_bytes(), saved)
            args.threads += 1
            old = self.stop_pair(args)
            saved = (old / "new.part").read_bytes()
            clock.today.return_value = date(2027, 1, 3)
            self.assertNotEqual(self.run_pair(args), old)
            self.assertEqual((old / "new.part").read_bytes(), saved)

    def test_read_only_models(self):
        args = self.two_models()
        work, cache = self.file.parent / "work", self.file.parent / "cache"
        work.mkdir()
        mkdir = Path.mkdir
        denied = set()

        def create(path, *args, **kwargs):
            if path.resolve().parent in denied and path.name.startswith("fast-ask-"):
                raise PermissionError
            mkdir(path, *args, **kwargs)

        with chdir(work), patch.dict(os.environ, XDG_CACHE_HOME=str(cache)), patch.object(Path, "mkdir", create):
            for place, blocked in ((work, [self.file.parent]), (cache, [self.file.parent, work])):
                with self.subTest(place=place):
                    denied.update(blocked)
                    folder = self.stop_pair(args)
                    self.assertIn(place, folder.parents)
                    denied.clear()
                    self.assertEqual(self.run_pair(args), folder)
                    self.assertEqual(len(self.calls), 80)
                args.tokens = 1024

    def test_interrupted_pair_ignores_sidecar(self):
        from fast import interrupted

        args = self.two_models()
        Path(args.replies + ".part").write_text("unrelated")
        self.assertNotIn(args.replies + ".part", interrupted.sentence(args))
        folder = self.stop_pair(args)
        message = interrupted.sentence(args)
        self.assertNotIn(args.replies + ".part", message)
        self.assertIn("same command", message)
        self.assertIn(str(folder), message)

    def test_against_without_output_name(self):
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        asking.ask(self.file, self.out, ["long"], cpu=True)
        args = parser.parse_args(["ask", str(self.file), "--against", str(self.out), "--cpu", "--threads", "8", "--sets", "long"])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(args.run(args), 0)
        self.assertIn("only reference 0, only new 0", out.getvalue())

    def test_against(self):
        self.repeated = {0, 1}
        asking.ask(self.file, self.out, ["long"], cpu=True)
        self.repeated = set(range(1, 6))
        self.calls.clear()
        report = self.out.with_name("report")
        with redirect_stdout(StringIO()) as out:
            asking._run(SimpleNamespace(file=self.file, replies=str(self.out) + "2", against=self.out, sets="long", first=None,
                                        cpu=True, threads=8, think=None, tokens=None, template=None, drafts=False, json=report))
        self.assertIn("only reference 1, only new 4", out.getvalue())
        self.assertIn("hit the limit 40 and 40", out.getvalue())
        self.assertIn("overall   CLEAR", out.getvalue())
        saved = json.loads(report.read_text())
        self.assertEqual(saved["word"], "CLEAR")
        self.assertEqual(saved["long"]["new_repeated"], 5)
        self.assertEqual(len(self.calls), 40)

    def test_early(self):
        asking.ask(self.file, self.out, ["long"], cpu=True)
        self.calls.clear()
        report = {}
        self.repeated = set(range(10))
        asking.ask(self.file, self.out.with_name("new"), ["long"], cpu=True, against=self.out, report=report)
        self.assertEqual(self.calls, list(range(5)))
        self.assertIn("repeat", report["why"])
        self.assertEqual(report["long"]["only_new_repeated"], 5)

    def test_against_checks_completed_pairs(self):
        asking.ask(self.file, self.out, ["long"], cpu=True)
        self.repeated = set(range(5))
        for field in ("backend", "limit"):
            with self.subTest(field=field):
                report = {}
                if field == "limit":
                    self.plan[-1]["limit"] = 512
                path = self.out.with_name(field)
                asking.ask(self.file, path, ["long"], cpu=field == "limit", against=self.out, report=report)
                found = right.verdict(right.load(self.out), right.load(path))
                self.assertEqual(found["word"], "VOID")
                self.assertEqual((report["word"], report["why"]), (found["word"], found["why"]))
                self.assertEqual(report["long"]["word"], "VOID")
                self.assertIn("backend" if field == "backend" else "limits", report["long"]["why"])

    def test_against_overall_void(self):
        self.rows = questions.questions("sums,long", 5)
        self.plan = [asking.for_replies(r) | ask_prompt.record(r["question"], 20) | dict(limit=1024) for r in self.rows]
        asking.ask(self.file, self.out, ["sums", "long"], first=5, cpu=True)
        self.repeated = set(range(5, 10))
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        report, path = self.out.with_name("report"), self.out.with_name("answers")
        model = self.file.with_name("new.litertlm")
        model.write_bytes(b"second")
        args = parser.parse_args(["ask", str(model), str(path), "--against", str(self.out), "--cpu", "--threads", "8", "--first", "5",
                                  "--json", str(report)])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(args.run(args), 0)
        result = right.verdict(right.load(self.out), right.load(path))
        why = result["sets"]["sums"]["why"]
        saved = json.loads(report.read_text())
        self.assertEqual(saved["long"]["word"], "BELOW")
        self.assertEqual(saved["word"], "VOID")
        self.assertIn(why, saved["why"])
        self.assertIn("BELOW", out.getvalue())
        self.assertIn("VOID", out.getvalue())
        self.assertIn(why, out.getvalue())

    def test_together(self):
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import ExitStack
        from fast.choose_steps import connections
        from fast.stop_early import Together

        with ExitStack() as stack, ThreadPoolExecutor(2) as pool:
            def ask(link, candidate):
                peer = Together(*link, candidate)
                header, rows = replies(range(40) if candidate else (), range(40))
                for n in range(1, 41):
                    if peer.check(header, self.plan, rows[:n]):
                        return n

            jobs = [pool.submit(ask, link, bool(i)) for i, link in enumerate(connections(stack))]
            # With 26 losses, even 14 wins are too few. With 25, 15 can still save it.
            self.assertEqual([j.result() for j in jobs], [26, 26])

    def short_run(self):
        short = [questions.question(k, 1, k, questions.answers(k, 1)[0]) for k in questions.SHORT]
        self.rows = short
        self.plan = [asking.for_replies(r) | ask_prompt.record(r["question"], 20) | dict(limit=1024) for r in short]
        self.enterContext(patch.object(asking, "questions", return_value=[]))
        asking.ask(self.file, self.out, questions.SHORT, first=1, cpu=True)
        self.calls.clear()
        return short

    def test_legacy_prefix(self):
        from fast.errors import Unusable

        self.short_run()
        header, first, *_ = self.out.read_text().splitlines()
        header = json.loads(header)
        header.pop("set_sha256")
        header["format"] = right.PREVIOUS
        self.out.rename(self.part)
        for field in ("questions_sha256", "prompts_sha256"):
            self.part.write_text(json.dumps(header | {field: "0" * 64}) + "\n" + first + "\n")
            before = self.part.read_bytes()
            with self.assertRaises(Unusable):
                asking.ask(self.file, self.out, first=1, cpu=True)
            self.assertEqual(self.part.read_bytes(), before)
        self.part.write_text(json.dumps(header) + "\n" + first + "\n")
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        args = parser.parse_args(["ask", str(self.file), str(self.out), "--first", "1", "--cpu", "--threads", "8"])
        with redirect_stdout(StringIO()) as out:
            args.run(args)
        self.assertIn("long is pending", out.getvalue())
        self.assertEqual(self.calls, [1, 2, 3])
        self.assertEqual(len(right.load(self.out)[1]), 4)

    def test_inherit_old_sets(self):
        from fast.errors import Unusable

        self.short_run()
        parser = ArgumentParser()
        asking.add_ask_command(parser.add_subparsers())
        path = self.out.with_name("new")
        words = ["ask", str(self.file), str(path), "--against", str(self.out), "--first", "1", "--cpu"]
        with self.assertRaises(Unusable):
            asking._run(parser.parse_args([*words, "--sets", ",".join(questions.DEFAULTS)]))
        with redirect_stdout(StringIO()) as out:
            asking._run(parser.parse_args(words))
        self.assertIn("long was not compared", out.getvalue())
        self.assertEqual(right.load(path)[0]["sets"], list(questions.SHORT))

    def test_previous_default(self):
        from fast.errors import Unusable

        short = self.short_run()
        self.assertEqual(len(right.load(self.out)[1]), 4)
        self.out.rename(self.part)
        saved = self.part.read_bytes()
        row = questions.questions("long", 1)[0]
        self.rows = short + [row]
        self.plan.append(asking.for_replies(row) | ask_prompt.record(row["question"], 20) | dict(limit=1024))
        self.plan[3]["limit"] = 100
        with self.assertRaises(Unusable):
            asking.ask(self.file, self.out, first=1, cpu=True)
        self.assertEqual(self.part.read_bytes(), saved)
        self.plan[3]["limit"] = 1024
        asking.ask(self.file, self.out, first=1, cpu=True)
        self.assertEqual(self.calls, [4])
        self.assertEqual(len(right.load(self.out)[1]), 5)

    def test_read(self):
        from fast import reading

        parser = ArgumentParser()
        reading.add_read_command(parser.add_subparsers())
        self.repeated = {0, 1, 5}
        asking.ask(self.file, self.out, ["long"], cpu=True)
        args = parser.parse_args(["read", str(self.out)])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(args.run(args), 0)
        self.assertIn("repeated 3, ended 0, hit the limit 40", out.getvalue())

    def test_read_stopped_prefix(self):
        from fast import reading
        from fast.errors import Unusable

        asking.ask(self.file, self.out, ["long"], cpu=True)
        path = self.out.with_name("new")
        self.repeated = set(range(5))
        asking.ask(self.file, path, ["long"], cpu=True, against=self.out)
        parser = ArgumentParser()
        reading.add_read_command(parser.add_subparsers())
        args = parser.parse_args(["read", str(path)])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(args.run(args), 0)
        self.assertIn("repeated 5", out.getvalue())
        self.assertIn("after 5 of 40", out.getvalue())
        head, *rows, stop = map(json.loads, path.read_text().splitlines())
        self.assertIn(stop["why"], out.getvalue())
        self.assertRaises(Unusable, right.compare, [self.out, path])
        for change in (dict(stopped=4), dict(of=41), dict(why=""), dict(why=4)):
            path.write_text("".join(json.dumps(r) + "\n" for r in [head, *rows, stop | change]))
            self.assertRaises(Unusable, args.run, args)
        path.write_text("".join(json.dumps(r) + "\n" for r in [head, *reversed(rows), stop]))
        self.assertRaises(Unusable, args.run, args)

    def test_original_keeps_a_cut_reply_and_leaves_out_the_prompt(self):
        from fast import choosing, tensor_writing, tune_model

        def generate(model, prompts, most, stops):
            self.assertEqual((most, stops), (1024, {3}))
            return [(p + [7] * 1024, False) if i == 0 else (p + [8, 3], True) for i, p in enumerate(prompts)]

        def decoded(i, tokens, cut):
            self.assertEqual(tokens, [7] * 1024 if i == 0 else [8, 3])
            self.assertEqual(cut, i == 0)
            return dict(text=LOOP if cut else TEXT, thought="", cut=cut, tokens=len(tokens))

        worker = SimpleNamespace(original=None, ready={"ready": self.plan}, prompts=[[1, 2]] * 40, stops={3}, reply=decoded)
        self.repeated = set(range(6))
        rows = asking.ask(self.file, self.out, ["long"], cpu=True)
        with patch.object(tensor_writing, "replies", generate), patch.object(tune_model, "Original"), patch.object(tune_model, "prepare"):
            found = choosing.original_score(worker, rows, "cuda", 1)
        self.assertEqual((found["word"], found["reference_repeated"], found["reference_limit"]), ("BELOW", 1, 1))
