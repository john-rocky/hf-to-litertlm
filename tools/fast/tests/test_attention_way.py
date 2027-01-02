"""One set of weights, three graphs. Only the small decoder really runs."""
import json
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import attention_way as way, reading
from fast.check_file import Line
from fast.errors import Unusable
from tests.test_command_forms import cli
from tests.test_original import Folder
from tiny_file import write_tiny_file


class Ways(Folder):
    def setUp(self):
        super().setUp()
        self.old = self.folder / "before.litertlm"
        self.old.write_bytes(b"old")
        self.new = self.folder / "new.litertlm"
        self.out = self.folder / "out.json"
        self.args = "choose", "--same-weights", self.old, self.new
        self.speeds = {"before": [100]*9, "rows": [120]*3, "one_operator": [110]*3}
        self.prompt = 485
        self.calls = []
        self.enterContext(patch.object(way, "options", return_value=("two_products", ["one_operator", "rows"], [])))
        self.enterContext(patch.object(way, "run_lines", return_value=[("limits", Line(True, "Safe."))]))
        self.enterContext(patch.object(reading, "attention_capacities", return_value=[512, 4096]))
        self.enterContext(patch.object(way, "child", self.child))
        self.read = self.enterContext(patch.object(reading, "read", side_effect=self.scores))

    def child(self, out, kind, file, *args):
        if kind == "file":
            path = args[0]
            self.assertEqual(path.parent.parent, self.new.parent)
            self.assertIn("decode:attention." + path.stem, args)
            self.assertIn("--no-test", args)
            path.write_bytes(path.stem.encode())
            return dict(changed=True, graph_checks=dict(passed=True), same_weights=dict(same=True),
                        input=dict(sha256=way.digest_of(file)), form=dict(decode=dict(attention=path.stem)),
                        output=dict(path=str(path), sha256=way.digest_of(path), bytes=path.stat().st_size))
        self.calls.append(file.stem)
        return dict(prompt=500 if file == self.old else self.prompt, reply=self.speeds[file.stem].pop(0), prompt_tokens=256, reply_tokens=64)

    def scores(self, file, pieces, **kwargs):
        return dict(file=file.name, sha256=way.digest_of(file), backend="gpu", runtime="LiteRT-LM", gpu={"name": "Card"},
                    floats=16, pieces_sha256="same", pieces=[dict(id=p["id"], kind=p["kind"], front=[4, "a"], rest=[10, "b"],
                    scores=[-1.]*10, picks=["a"]*10, next=[-1.]*10, missed=[], reply=["a"]*24) for p in pieces])

    def same(self):
        self.text = cli(*self.args, "--json", self.out)
        self.assertEqual(self.old.read_bytes(), b"old")
        self.assertFalse(Path(str(self.new) + ".work").exists())
        return json.loads(self.out.read_text())

    def test_win(self):
        moves = []

        def move(src, dst):
            self.assertTrue(src.parent.name.startswith(way.PREFIX))
            self.assertFalse((src.parent / "steps.json").exists())
            moves.append(dst)
            original(src, dst)

        original = way.exclusive_move
        with patch.object(way, "exclusive_move", move):
            result = self.same()
        self.assertEqual(moves, [self.new, self.out])
        self.assertEqual(result["capacities"], [512, 4096])
        self.assertEqual(self.read.call_count, 6)
        self.assertEqual(self.new.read_bytes(), b"rows")
        self.assertEqual(result["output"]["sha256"], way.digest_of(self.new))
        self.assertEqual(result["form"]["decode"]["attention"], "rows")
        self.assertTrue(result["checks"]["limits"]["passed"])
        self.assertFalse(list(self.folder.glob(way.PREFIX + "*")))

    def test_trial_tie(self):
        self.speeds.update(one_operator=[102, 103, 105, 107, 108, 110], rows=[101, 102, 104, 106, 107, 109])
        result = self.same()
        self.assertEqual(self.calls[-9:], ["before", "one_operator", "rows"] * 3)
        self.assertTrue(result["final"]["tie"])
        self.assertEqual(result["selected"], "rows")

    def test_trial_separates(self):
        self.speeds.update(one_operator=[101, 102, 103, 110, 110, 110], rows=[102, 103, 104, 105, 105, 105])
        result = self.same()
        self.assertEqual(self.calls[-9:], ["before", "rows", "one_operator"] * 3)
        self.assertFalse(result["final"]["tie"])
        self.assertEqual(result["selected"], "one_operator")
        self.assertEqual(result["reply"], 110)

    def test_final_keeps_old(self):
        self.speeds.update(one_operator=[101, 102, 103] + [92]*3, rows=[102, 103, 104] + [91]*3)
        result = self.same()
        self.assertFalse(result["changed"])
        self.assertFalse(self.new.exists())
        self.assertIn("OLD", result["why_not"])
        self.assertIn(result["why_not"], self.text)

    def test_third_qualifier_gets_a_rematch(self):
        self.speeds.update(before=[100]*15, one_operator=[117, 118, 120] + [92]*3,
                           rows=[118, 119, 121] + [91]*3, two_products=[109]*3 + [108]*3)
        with patch.object(way.options, "return_value", ("original", list(way.WAYS), [])):
            result = self.same()
        self.assertEqual(self.calls[-6:], ["before", "two_products"] * 3)
        self.assertEqual(result["selected"], "two_products")
        self.assertEqual(result["reply"], 108)

    def test_only_one_still_faster(self):
        self.speeds.update(one_operator=[101, 102, 103, 101, 102, 103], rows=[102, 103, 104, 100, 103, 104])
        result = self.same()
        self.assertEqual(result["selected"], "one_operator")
        self.assertEqual(len(result["final"]["two_products"]), 3)

    def test_faster_replies_but_a_slow_final_turn(self):
        self.speeds.update(one_operator=[101, 102, 103, 110, 110, 110], rows=[102, 103, 104, 105, 105, 105])

        def slower(out, kind, file, *args):
            result = self.child(out, kind, file, *args)
            if out.name.startswith("final") and file.stem == "one_operator":
                result["prompt"] = 10
            return result

        with patch.object(way, "child", slower):
            self.assertEqual(self.same()["selected"], "rows")

    def test_slow_turn_in_the_final(self):
        """In the last round both read prompts slowly, and the whole turn counts there too."""
        self.speeds.update(one_operator=[101, 102, 103] * 2, rows=[102, 103, 104] * 2)
        child = self.child

        def slower(out, kind, file, *args):
            result = child(out, kind, file, *args)
            if kind == "benchmark" and out.name.startswith("final") and file != self.old:
                result["prompt"] = 100
            return result

        with patch.object(way, "child", slower):
            self.assertFalse(self.same()["changed"])
        self.assertFalse(self.new.exists())

    def test_no_room_for_the_report(self):
        with patch.object(way, "flush", side_effect=OSError("No space left on device")):
            text = cli(*self.args, "--json", self.out, code=2)
        self.assertIn(f"report at {self.out}", text)
        self.assertFalse(self.new.exists() or self.out.exists())  # so the same command can run again

    def test_old_fastest(self):
        self.speeds["before"] = [125]*6
        self.assertFalse(self.same()["changed"])
        self.assertIn("No new file", self.text)
        self.assertFalse(self.new.exists())
        self.read.assert_not_called()

    def test_old_tie(self):
        self.speeds.update(before=[100]*9, rows=[100, 103, 105]*2, one_operator=[99]*3)
        self.assertFalse(self.same()["changed"])
        self.assertEqual(self.calls[-6:], ["before", "rows"]*3)
        self.assertEqual(len(self.calls), 18)

    def test_turn(self):
        self.prompt = 440
        self.assertEqual(self.same()["selected"], "rows")

    def test_slow_turn(self):
        self.prompt = 350
        self.assertFalse(self.same()["changed"])
        self.assertIn("whole turn", self.text)

    def test_bounds_and_second_choice(self):
        def read(file, *args, **kw):
            data = self.scores(file, *args, **kw)
            if file != self.old:
                data["pieces"][0]["scores"][0] = -1.30001 if file.stem == "rows" else -1.30
            return data

        self.read.side_effect = read
        self.assertEqual(self.same()["selected"], "one_operator")

    def test_mark_in_the_last_word(self):
        old, new = (self.scores(self.old, [{"id": n, "kind": "test"} for n in ("one", "two")]) for _ in range(2))
        old["pieces"][0]["reply"] = ["Wh", "y"]
        row = dict(way="rows", scores={}, lost="?!")
        new["pieces"][0]["reply"] = ["Why?"]
        way.compare(old, new, row, 512)
        for text in ("Why ?", "Why?!", "Who?"):
            new["pieces"][0]["reply"] = [text]
            with self.assertRaisesRegex(Unusable, "differs at token"):
                way.compare(old, new, row, 512)

    def test_stopped_after_the_model_move(self):
        move = way.exclusive_move

        def stop(src, dst):
            move(src, dst)
            if dst == self.new:
                raise KeyboardInterrupt

        with patch.object(way, "exclusive_move", stop):
            text = cli(*self.args, "--json", self.out, code=130)
        report, = self.folder.glob(way.PREFIX + "*/result.json")
        self.assertIn(str(report), text)
        self.assertEqual(json.loads(report.read_text())["output"]["sha256"], way.digest_of(self.new))
        self.assertFalse(self.out.exists())

    def test_model_move_fails(self):
        move = way.exclusive_move

        def place(src, dst):
            if dst == self.new:
                raise OSError("name too long")
            move(src, dst)

        with patch.object(way, "exclusive_move", place):
            cli(*self.args, "--json", self.out, code=2)
        self.assertFalse(self.out.exists())

    def test_report_race(self):
        def compete(*args, **kwargs):
            self.out.write_bytes(b"another writer")
            return self.scores(*args, **kwargs)

        self.read.side_effect = compete
        text = cli(*self.args, "--json", self.out, code=2)
        self.assertEqual(self.out.read_bytes(), b"another writer")
        self.assertEqual(self.new.read_bytes(), b"rows")
        self.assertIn(f"Written   {self.new}", text)
        self.assertIn("report", text)
        self.assertIn(str(self.out), text)
        self.assertFalse(list(self.folder.glob(way.PREFIX + "*")))

    def test_fresh(self):
        left = self.folder / (way.PREFIX + "abandoned")
        left.mkdir()
        (left / "file").write_bytes(b"12345")
        self.same()
        self.assertIn(f"{left} (5 bytes)", self.text)
        self.assertEqual((left / "file").read_bytes(), b"12345")
        self.assertEqual(list(self.folder.glob(way.PREFIX + "*")), [left])

    def test_signals(self):
        script = """
import os, runpy, sys
from fast import attention_way
def stop(old, folder, *args):
    print(folder, flush=True)
    (folder / 'child').touch()
    os.kill(os.getpid(), int(number))
attention_way.choose = stop
number = sys.argv.pop(1)
sys.exit(runpy.run_path('fast.py')['main']())
"""
        for number in (signal.SIGINT, signal.SIGTERM):
            result = subprocess.run([sys.executable, "-B", "-c", script, str(int(number)), *self.args], capture_output=True, text=True)
            self.assertEqual(result.returncode, 128 + number, result.stderr)
            self.assertIn(way.PREFIX, result.stdout)
            self.assertFalse(list(self.folder.glob(way.PREFIX + "*")))

    def test_options(self):
        for args in (("--hours", 1), ("--keep-all",), ("--work", self.folder)):
            self.assertIn("--same-weights", cli(*self.args, *args, code=2))
        self.assertIn("starts from the beginning", self.help())

    def help(self):
        import argparse
        from fast.arguments import add_choose_command

        parser = argparse.ArgumentParser()
        add_choose_command(parser.add_subparsers())
        with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit):
            parser.parse_args(["choose", "--help"])
        return out.getvalue()


class Real(Folder):
    def test_benchmark_log(self):
        from fast import choose_steps

        script = """
import sys
from pathlib import Path
for i in range(25):
    print(i, file=sys.stderr)
Path(sys.argv[3]).write_text('{"prompt": 500, "reply": 100}')
sys.exit(int(sys.argv[-1]))
"""
        program = [sys.executable, "-B", "-c", script]
        model = self.folder / "model"
        model.touch()
        tail = [str(i) for i in range(5, 25)]
        with patch.object(way, "program", return_value=program), patch.object(choose_steps, "program", return_value=program), \
                tempfile.TemporaryFile("w+") as errors, redirect_stderr(errors), choose_steps.working(self.folder / "work", {}) as work:
            for code in (0, 1):
                out = self.folder / f"{code}.json"
                with self.assertRaises(Unusable) if code else nullcontext():
                    way.child(out, "benchmark", model, out, "gpu", code)
                step = work.step(str(code), ["benchmark", model, "OUTPUT", "gpu", code], [model])
                self.assertEqual(step["done"], not code)
                for report in (out, Path(step["report"])):
                    self.assertEqual(report.with_suffix(".log").read_text().splitlines(), [str(i) for i in range(25)])
                errors.seek(0)
                self.assertEqual(errors.read().splitlines(), tail * 3 if code else [])  # plain choose retries once

    def test_benchmark_on_the_cpu(self):
        script = "import sys; print('Selected adapter: llvmpipe, arch=x, adapterType=CPU / Software', file=sys.stderr); open(sys.argv[3], 'w').write('{\"prompt\": 500}')"
        model = self.folder / "model"
        model.touch()
        with patch.object(way, "program", return_value=[sys.executable, "-B", "-c", script]), redirect_stderr(StringIO()), self.assertRaisesRegex(Unusable, "exit 1"):
            way.child(self.folder / "one.json", "benchmark", model, self.folder / "one.json", "gpu", 1)
        self.assertIn("nothing about the speed", (self.folder / "one.log").read_text())

    def test_media(self):
        from fast.container import Container
        from fast.errors import Refused

        path = self.folder / "media.litertlm"
        write_tiny_file(path, vectors=True)
        for part in ("vision_encoder", "audio_encoder_hw"):
            box = Container(path)
            next(s for s in box.sections if s.kind == "TFLiteModel" and "embedder" in s.model_type).model_type = "tf_lite_" + part
            with patch("fast.container.Container", return_value=box), self.assertRaisesRegex(Refused, "picture|sound"):
                way.options(path)

    def test_later_layer(self):
        self.later_layer("attention.two_products")

    def test_last_reply_layer(self):
        self.later_layer("prompt:attention.one_operator", "--form", "end.cache")

    def later_layer(self, *forms):
        import tiny_file
        from fast.check_file import File
        from fast.check_logits import Comparison
        from fast.check_short import low_scores

        def later(weights, sizes):
            for key in ("o", "down"):
                weights["0." + key][1][:] *= .04
            rare({"embed": weights["embed"], **{"0." + k: weights["1." + k] for k in ("q", "k", "in_norm")}}, sizes)

        raw, old, new = (self.folder / (name + ".litertlm") for name in ("raw", "old", "new"))
        rare = tiny_file._far_scores
        with patch.object(tiny_file, "_far_scores", later):
            write_tiny_file(raw, heads=8, cache=64, far=-12000, far_tokens=[7], far_for_all=True)
        cli("file", raw, old, "--form", *forms, "--no-test")
        cli("file", old, new, "--form", "decode:attention.rows", "--no-test", *way.options(old)[2])
        comparison = Comparison(File(old), File(new), 1)
        lines = comparison.run()
        self.assertTrue(all(line.passed for line in lines), lines)
        self.assertFalse(low_scores(comparison).passed)
        result = low_scores(comparison, reply=True)
        self.assertFalse(result.passed)
        self.assertIn("hidden", result.sentence)
        self.assertTrue(any(f["token"] == 7 and f["layer"] == 1 for f in result.details["faults"]))

    def test_large_vocabulary_in_steps(self):
        """Only the graph for one token runs the last attention, and there each entry goes through every layer: a few entries stand for all,
        unless one of them comes near the limit."""
        import tiny_file
        from fast import check_short
        from fast.check_file import File
        from fast.check_logits import Comparison

        def checked(new, large=check_short.LARGE, steps=check_short.STEPS):
            asked, ask = [], check_short.ask

            def counted(questions, text, *args, **kwargs):
                asked.extend(int(i) for q in questions if text is None and q.program.signature == "decode" for i in q.text.tokens)
                return ask(questions, text, *args, **kwargs)

            comparison = Comparison(File(new), File(new), 1)
            with patch.object(check_short, "ask", counted), patch.multiple(check_short, LARGE=large, STEPS=steps):
                line = check_short.low_scores(comparison, alone=True)
            return line, asked

        def later(weights, sizes):
            for key in ("o", "down"):
                weights["0." + key][1][:] *= .04
            rare({"embed": weights["embed"], **{"0." + k: weights["1." + k] for k in ("q", "k", "in_norm")}}, sizes)

        rare = tiny_file._far_scores
        for name, sizes in (("far off", {}), ("near", dict(far=-12000, far_tokens=[0], far_for_all=True))):
            raw, old, new = (self.folder / f"{name}-{n}.litertlm" for n in ("raw", "old", "new"))
            with patch.object(tiny_file, "_far_scores", later):
                write_tiny_file(raw, heads=8, cache=64, **sizes)
            cli("file", raw, old, "--form", "prompt:attention.one_operator", "--form", "end.cache", "--no-test")
            cli("file", old, new, "--form", "decode:attention.rows", "--no-test", *way.options(old)[2])
            whole, every = checked(new)
            few, some = checked(new, 100, (32, 64))
            with self.subTest(name):
                self.assertEqual((whole.passed, few.passed), (name == "far off",) * 2, few.sentence)
                self.assertIn("all 258 entries through every attention layer", whole.details["read"])
                faults = [{(f["layer"], f["token"], f["part"], f["path"]) for f in line.details["faults"]} for line in (whole, few)]
                self.assertEqual(*faults)
                self.assertEqual(len(some), len(set(some)))  # no entry twice
                self.assertIn("all 258 entries of the vocabulary alone in the first attention", few.details["read"])
                self.assertEqual("no measured score" in few.sentence, few.passed)
                self.assertNotIn("measured", whole.sentence)
                if few.passed:
                    self.assertLess(len(some), 64)
                    self.assertIn(f"{len(some)} of 258 entries through every attention layer (sample, lowest score ", few.details["read"])
                else:
                    self.assertEqual(sorted(some), list(range(258)))
                    self.assertEqual({(layer, part) for layer, _, part, _ in faults[0]}, {(1, "decode")})
                    self.assertEqual(whole.details["read"], few.details["read"])

    def test_large_vocabulary_of_two_files(self):
        """A fault of both files that only the sample of the new one holds: the old file is then read whole, too. Nothing is sampled with 16-bit products."""
        from fast import check_short
        from fast.check_file import File
        from fast.check_limits import Limits
        from fast.check_logits import Comparison

        raw, path = self.folder / "raw.litertlm", self.folder / "one.litertlm"
        write_tiny_file(raw, heads=8, cache=64)
        cli("file", raw, path, "--form", "prompt:attention.one_operator", "--form", "end.cache", "--no-test")
        cli("file", path, self.folder / "two.litertlm", "--form", "decode:attention.rows", "--no-test", *way.options(path)[2])
        files = [File(self.folder / "two.litertlm") for _ in range(2)]
        comparison, asked = Comparison(*files, 1), {id(f): set() for f in files}
        few, scores = check_short._few, check_short._self_scores

        def sample(program, order, vocabulary, count):
            take = few(program, order, vocabulary, count)
            take[49] = program.graph.file is files[1]
            return take

        def low(question, op, values):
            found = scores(question, op, values)
            if question.program.signature == "decode" and op is max((a for group in question.program.attentions.values() for a, _ in group), key=lambda a: a.inputs[1]):
                tokens = question.text.tokens
                asked[id(question.program.graph.file)].update(int(t) for t in tokens)
                found = np.where(np.asarray(tokens) == 49, -12000, found)
            return found

        import numpy as np
        with patch.multiple(check_short, LARGE=100, STEPS=(32, 64), _few=sample, _self_scores=low):
            line = check_short.low_scores(comparison)
            self.assertTrue(line.passed, line.sentence)
            self.assertIn("with the old file as well", line.sentence)
            self.assertEqual([len(asked[id(f)]) for f in files], [258, 258])

            # A fault that stands elsewhere in the new file does not make the check read all of the old one.
            comparison = Comparison(*files, 1)
            for seen in asked.values():
                seen.clear()
            with patch.multiple(check_short, _few=few, _self_scores=scores), patch.object(check_short, "read_short_texts", side_effect=lambda *a, **k: (
                    a[3].faults.update({("Metal", "prompt", "conversation", 0, 5): dict(path="Metal", part="prompt", layer=0, lowest_score=-9000., limit=-6931.,
                                                                                         difference=1., text="conversation", token=5)}) or "one conversation")):
                line = check_short.low_scores(comparison)
            self.assertTrue(line.passed, line.sentence)
            self.assertEqual([comparison.limits[f].sampled for f in files], [True, True])
            decode, limits = comparison.programs[files[0]]["decode"], Limits(None, comparison.programs[files[0]]["decode"])
            with patch.object(decode.sub, "half_products", {0}, create=True), patch.object(check_short, "ask", side_effect=lambda group, *a, **k: [
                    found.update(int(t) for t in q.text.tokens) for q in group]), patch.object(check_short, "_record"), patch.object(check_short, "_finite"):
                found = set()
                check_short._all_layers(decode, 258, limits, 1)
            self.assertEqual(found, set(range(258)))
            self.assertFalse(limits.sampled)

    def test_low_score(self):
        old = self.folder / "before.litertlm"
        new = self.folder / "new.litertlm"
        report = self.folder / "report.json"
        write_tiny_file(old, heads=8, cache=64, far=-12000, far_tokens=[7], far_for_all=True)
        self.enterContext(patch.object(way, "options", return_value=("original", ["rows"], way.options(old)[2])))
        with patch.object(way, "trial", return_value=([dict(reply=100, prompt=500)], [dict(reply=120, prompt=500)])), patch.object(reading, "read", side_effect=AssertionError):
            cli("choose", "--same-weights", old, new, "--json", report, "--threads", 1)
        self.assertIn("hidden", json.loads(report.read_text())["ways"][-1]["reason"])
        self.assertFalse(new.exists())

    def test_an_extra_reply_token_with_a_low_score(self):
        files = []
        for name, tokens in (("old", [199]), ("new", [199, 200])):
            raw, path = (self.folder / f"{name}{end}.litertlm" for end in ("-raw", ""))
            write_tiny_file(raw, heads=8, cache=64, far=-8000, far_tokens=tokens)
            cli("file", raw, path, "--form", "decode:attention.rows", "--form", "prompt:attention.two_products", "--no-test")
            files.append(path)
        for options in ((), ("attention",)):
            result = dict(way.run_lines("fast.check", *files, 1, *options))["limits"]
            self.assertFalse(result.passed, result.sentence)
            self.assertEqual({(f["layer"], f["token"]) for f in result.details["faults"]}, {(0, 200)})
            self.assertEqual({(f["layer"], f["token"]) for f in result.details["matching_old_faults"]}, {(0, 199)})

    def test_nonfinite_vocabulary_score(self):
        import numpy as np
        from fast.check_file import File
        from fast.check_logits import Comparison
        from fast.check_short import low_scores
        from fast.rewrite import Rewrite

        raw, path = self.folder / "raw.litertlm", self.folder / "model.litertlm"
        write_tiny_file(raw)
        Rewrite(raw, ["prompt:attention.one_operator"]).write(path)
        scores = np.zeros(258)
        for value in (np.nan, np.inf, -np.inf):
            scores[220] = value
            with self.subTest(value=value), patch("fast.check_short.own_scores", return_value=scores):
                result = low_scores(Comparison(File(path), File(path), 1))
                self.assertFalse(result.passed)
                self.assertIn("220", result.sentence)

    def probe(self, slots, asked=0, token=97, reject="", eos=False, reply="a"*24):
        class Engine:
            bos_token_id, eos_token_ids = 256, [[257]]

            def tokenize(self, text):
                if reject and reject in text:
                    raise ValueError("unavailable")
                return list(text.encode())

            def detokenize(self, tokens):
                return bytes(tokens).decode()

            def run_prefill(self, texts):
                self.count = len(self.tokenize(texts[0])) + 1
                self.decoded = None

            def create_session(self, **kw):
                self.limit = kw.get("max_output_tokens", 1)
                return nullcontext(self)

            def clone(self):
                return nullcontext(self)

            def run_decode(self):
                self.decoded = token
                return SimpleNamespace(texts=["" if eos else reply[:self.limit]])

            def run_text_scoring(self, texts):
                score = -2. if self.decoded == 500 else -1.
                return SimpleNamespace(token_scores=[[score] * len(self.tokenize(texts[0]))])

            def get_benchmark_info(self):
                return SimpleNamespace(last_prefill_token_count=self.count)

        rooms = []

        def engine(path, max_num_tokens, **kw):
            rooms.append(max_num_tokens)
            return nullcontext(Engine())

        lm = SimpleNamespace(Engine=engine, SamplerConfig=lambda **kw: kw, Backend=SimpleNamespace(GPU=lambda: None))
        file = self.folder / "old.litertlm"
        write_tiny_file(file, cache=slots, asked=asked)
        with patch.dict(sys.modules, litert_lm=lm), redirect_stdout(StringIO()) as out:
            for room in reading.attention_capacities(file):
                reading._main(file, way.TEXT, "gpu", 0, 1, self.folder, room)
        return rooms, [json.loads(line) for line in out.getvalue().splitlines() if '"scores"' in line]

    def test_capacities(self):
        rooms, rows = self.probe(4099, asked=512)
        self.assertEqual(rooms, [512, 4096])
        self.assertTrue(any(512 < p["front"][0] < 2048 for p in rows))
        self.assertTrue(any(p["front"][0] > 2048 for p in rows))
        self.assertEqual(self.probe(32768)[0], [32768])

    def test_alternatives(self):
        rooms, rows = self.probe(64, reject="?")
        self.assertEqual(rooms, [64])
        self.assertEqual(len(rows), 3)
        self.assertIn("original text", rows[0]["missed"])
        self.assertIn("past 2048 tokens", rows[-1]["missed"])
        self.assertTrue(all(p["front"][0] + p["rest"][0] < 64 for p in rows))

    def test_eos(self):
        with self.assertRaisesRegex(SystemExit, "not settled.*sum"):
            self.probe(64, eos=True)

    def data(self, **kw):
        _, rows = self.probe(64, **kw)
        return dict(file="file", sha256="test", runtime="LiteRT-LM", gpu={"name": "Card"}, backend="gpu", floats=16,
                    pieces_sha256="same", pieces=[p | {"kind": "test"} for p in rows])

    def test_unclear_reply(self):
        with self.assertRaisesRegex(SystemExit, "not settled.*reply"):
            self.probe(64, reply="63\ufffd")

    def test_greedy_reply(self):
        old = self.data(reply="63"*13)
        for reply in ("64", "6"):
            new = self.data(reply=reply)
            with self.assertRaisesRegex(Unusable, "reply.*sum.*token 2"):
                way.compare(old, new, dict(way="rows", scores={}), 64)
        self.assertEqual(old["pieces"][0]["reply"], list("63"*12))
        self.assertNotIn("reply", old["pieces"][1])

    def test_letters_of_a_reply(self):
        """Only the text comes back from the runtime. Cut into tokens again, equal letters can look like other tokens."""
        for x, y, at in ((["a", "b", "c"], ["ab", "c"], None), (["a", "bc"], ["ab", "d"], 2), (["a", "b"], ["a", "b", "c"], 3), ([], ["a"], 1), ([1, 2], [1, 3], 2)):
            self.assertEqual(way.differs_at(x, y), at)

    def test_short_replies(self):
        """No piece had eight tokens, so nothing is settled. A reply that is missing on one side differs."""
        old = self.data(reply="63")
        self.assertTrue(all("reply" in p for p in old["pieces"]))
        with self.assertRaisesRegex(Unusable, "not settled"):
            way.compare(old, self.data(reply="63"), dict(way="rows", scores={}), 64)
        new = self.data(reply="63")
        new["pieces"][0]["reply"] = []
        with self.assertRaisesRegex(Unusable, "token 1"):
            way.compare(old, new, dict(way="rows", scores={}), 64)

    def test_same_text(self):
        old, new = self.data(token=97), self.data(token=500)
        self.assertEqual(old["pieces"][0]["picks"], new["pieces"][0]["picks"])
        with self.assertRaisesRegex(Unusable, "next scores"):
            way.compare(old, new, dict(way="rows", scores={}), 64)

    def test_unchangeable(self):
        from fast.errors import Refused

        for sizes in (dict(kv_heads=4), dict(windows={0: 8})):
            path = self.folder / (next(iter(sizes)) + ".litertlm")
            write_tiny_file(path, **sizes)
            with self.assertRaises(Refused):
                way.options(path)

    def test_placeholders(self):
        from fast.rewrite import opened

        source = self.folder / "old.litertlm"
        lengths = [521, 131, 11]
        write_tiny_file(source, heads=8, cache=1024, prompts=lengths)
        for name in way.WAYS:
            target = self.folder / (name + ".litertlm")
            flags = way.options(source)[2]
            self.assertNotIn("--prompt-lengths", flags)
            way.rewrite(source, target, 1, flags, dict(way=name), way.digest_of(source))
            self.assertEqual(list(opened(target).lengths), lengths)
            source = target

    def test_three_graphs(self):
        from fast.check_file import File
        from fast.check_logits import Comparison
        from fast.check_weights import compare_weights

        original = source = self.folder / "old.litertlm"
        write_tiny_file(original, heads=8, cache=64, prompts=(16, 4))
        for name in way.WAYS:
            target = self.folder / (name + ".litertlm")
            cli("file", source, target, "--form", f"decode:attention.{name}", "--no-test", *way.options(source)[2])
            self.assertEqual(way.options(target)[0], name)
            old, new = File(original), File(target)
            weights = compare_weights(old, new, 1)
            self.assertTrue(weights.passed, weights)
            sums = weights.details["sha256_of_the_weights"]
            self.assertEqual(sums["old"], sums["new"])
            logits, control = Comparison(old, new, 1).run()
            self.assertTrue(logits.passed, logits)
            self.assertTrue(control.passed, control)
            self.assertLessEqual(logits.details["largest_difference"], logits.details["limit"])
            source = target
