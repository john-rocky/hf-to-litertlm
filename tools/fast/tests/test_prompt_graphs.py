"""One prompt more for each prompt graph that the questions of the test leave out: a fault in such a graph shows, and one that no prompt
reaches is named. Small random models, no download; about half a minute.

    python -m unittest tests.test_prompt_graphs        or        python tests/test_prompt_graphs.py"""
import contextlib
import importlib.util
import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from litert_lm_builder import tflite_schema_py_generated as tfl  # noqa: E402
from test_inplace import weights_inside  # noqa: E402

from fast import answer_tasks, check_answers, check_original, prompt_graphs, run_inplace  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.prompt_graphs import AFTER, Pace, called, left_out, not_reached, opened, room_for, sizes_of, text_of  # noqa: E402

HAS_RUNTIME = importlib.util.find_spec("litert_lm") is not None
NAMES = lambda *sizes: {f"prefill_{n}": n for n in sizes}


class Lengths(unittest.TestCase):
    def room(self, backend, context, slots, *lengths):
        runtime = mock.MagicMock()
        with (mock.patch.dict(sys.modules, litert_lm=runtime),
              mock.patch.object(answer_tasks, "sizes_of", return_value=(NAMES(*lengths), slots))):
            answer_tasks.main("new", context, backend, 1, "")
        return runtime.Engine.call_args.kwargs["max_num_tokens"]

    def test_shortest_prompt(self):
        for backend in ("gpu", "cpu"):
            self.assertEqual(self.room(backend, 256, 260, 260), 260)
            self.assertEqual(self.room(backend, 256, 4096, 258), 260)

    def test_retry_room(self):
        self.assertEqual(self.room("cpu", 1024, 32768, 16384, 64), 1024)

    def test_which_run(self):
        sizes = NAMES(1024, 512, 256, 128, 64, 32, 16, 8)
        run = lambda *prompts, **more: {int(name[8:]) for name in called(sizes | more, prompts, 2048)}
        self.assertEqual(run(545), {512, 32, 8})
        self.assertEqual(run(3), {8})
        self.assertEqual(run(1024, 40), {1024, 32, 8})
        self.assertEqual(run(1024, 40, prefill_1024b=1024), {32, 8})  # nothing tells which of the two it was
        self.assertEqual(called(sizes, [900], 600), ["prefill_512", "prefill_256", "prefill_128"] + ["prefill_8"])

    def test_place_holders(self):
        """Primes from 11 on. The runtime opens such a graph with a rounder length."""
        for tokens, real in ((1031, 1024), (521, 512), (257, 256), (131, 128), (67, 64), (17, 16), (11, 8), (7, 7), (2, 2), (1, 1), (1024, 1024), (121, 121), (1023, 1023)):
            self.assertEqual(opened(tokens), real, tokens)

    def test_every_length_reaches_its_graph(self):
        """Also: what is left of the prompt finds room for the smallest graph, which writes all its places."""
        draw = random.Random(0)
        for _ in range(500):
            sizes = NAMES(*draw.sample(range(1, 1500), draw.randint(1, 6)))
            slots, prompts = draw.choice([None, 1024, 1300, 2048, 4096]), draw.sample(range(1, 700), 3)
            room = room_for(sizes, slots, 1024)
            asked = left_out(sizes, prompts, room)
            for name, low, high in asked:
                for tokens in (low, high - 1):
                    self.assertIn(name, called(sizes, [tokens], room))
                    left = tokens % sizes[name] and min(sizes.values())
                    self.assertLessEqual(tokens + left + AFTER, room + (tokens == low == sizes[name]) * left)
            missing = sizes.keys() - set(called(sizes, prompts, room)) - {name for name, *_ in asked}
            self.assertTrue(all(sizes[name] + AFTER > room for name in missing), (sizes, room, missing))

    def test_text(self):
        for name, count in (("words", lambda text: len(text.split())), ("letters", len), ("start", lambda text: 1 + len(text.split())), ("pairs", lambda text: (len(text) + 1) // 2)):
            for low, high in ((64, 65), (1024, 1025), (300, 340)):
                with self.subTest(name, low=low):
                    text = text_of(count, low, high, "The number is 12. ", " So it is")
                    self.assertTrue(low <= count(text) < high and text.startswith("The number is 12. ") and text.endswith(" So it is"))
        self.assertIsNone(text_of(len, 5, 6, "longer than that"))

    def test_words(self):
        self.assertIn("call prefill_64 on a CPU, so this line does not speak for it", not_reached(["prefill_64"]))
        self.assertIn("call prefill_4, prefill_8 and prefill_64 on a CPU, so this line does not speak for them", not_reached(["prefill_4", "prefill_8", "prefill_64"]))


def other_gain(signature):
    """The last norm of one graph gets another vector, only there."""

    def change(model):
        g = next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey.decode() == signature)
        t = next(t for t in g.tensors if t.name == b"1.in_norm")
        b = tfl.BufferT()
        b.data = np.frombuffer((np.arange(int(np.prod(t.shape)), dtype="<f4") / 10).tobytes(), "u1")
        model.buffers.append(b)
        t.buffer, t.externalBuffer = len(model.buffers) - 1, 0

    return change


@unittest.skipUnless(HAS_RUNTIME, "needs litert-lm")
class InPlace(unittest.TestCase):
    """The released runtime, and the questions for a file that was edited in place."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.old = Path(cls.folder.name) / "old.litertlm"
        tiny_file.write_tiny_file(cls.old, cache=2048, prompts=(1024, 256, 128, 32, 8))
        cls.same = cls.old.with_name("same.litertlm")
        weights_inside(cls.old, cls.same)

    def test_every_graph_runs(self):
        line = run_inplace.same_answers(self.old, self.same, 2)
        sizes, slots = sizes_of(self.same)
        self.assertEqual((slots, line["graphs_with_a_text_of_their_own"]), (2048, ["prefill_128"]))
        self.assertEqual(set(called(sizes, line["prompts"], 2048)), set(sizes))
        self.assertIn("behind a long text (prefill_128, which the questions leave out), bit by bit", line["what"])

    def test_every_graph_runs_with_place_holders(self):
        """The runtime makes 512, 128 and 8 of these lengths. A fault in the middle one shows."""
        old, wrong = self.old.with_name("primes.litertlm"), self.old.with_name("primes.wrong.litertlm")
        tiny_file.write_tiny_file(old, cache=2048, prompts=(521, 131, 11))
        line = run_inplace.same_answers(old, old, 2)
        self.assertEqual((sizes_of(old)[0], line["graphs_with_a_text_of_their_own"]), ({"prefill_521": 512, "prefill_131": 128, "prefill_11": 8}, ["prefill_131"]))
        weights_inside(old, wrong, other_gain("prefill_131"))
        with self.assertRaisesRegex(Refused, "another answer to 'a long text of 1.. tokens, for prefill_131'"):
            run_inplace.same_answers(old, wrong, 2)

    def test_a_long_text_all_the_same(self):
        """Where the questions call every graph, the long text of before is read."""
        path = self.old.with_name("few.litertlm")
        tiny_file.write_tiny_file(path, cache=2048, prompts=(32, 8))
        line = run_inplace.same_answers(path, path, 2)
        self.assertEqual(line["graphs_with_a_text_of_their_own"], [])
        self.assertGreater(line["prompts"][-1], 1000)  # a token is one letter here
        self.assertIn("behind a long text, bit by bit", line["what"])

    def test_a_fault_in_a_graph_that_no_question_calls(self):
        wrong = self.old.with_name("wrong.litertlm")
        weights_inside(self.old, wrong, other_gain("prefill_128"))
        with self.assertRaisesRegex(Refused, "another answer to 'a long text of 1.. tokens, for prefill_128'"):
            run_inplace.same_answers(self.same, wrong, 2)

    def test_a_graph_as_large_as_the_cache(self):
        path = self.old.with_name("large.litertlm")
        tiny_file.write_tiny_file(path, cache=2048, prompts=(2048, 256))
        with mock.patch.object(run_inplace, "same_states", side_effect=run_inplace.NoSuchOperator("The caches were not compared")):
            line = run_inplace.run_both(path, path, 2)["answers"]
        self.assertEqual((line["graphs_not_called"], line["graphs_with_a_text_of_their_own"]), (["prefill_2048"], []))
        self.assertTrue(line["what"].endswith(not_reached(["prefill_2048"])))


class Slow(unittest.TestCase):
    """The runtime restarts its ten-minute clock after each graph."""

    def test_one_run_at_a_time(self):
        pace = Pace(NAMES(128, 1024), 2048)
        pace.note(100, 90)
        self.assertFalse(pace.too_slow(924))
        self.assertTrue(pace.too_slow(1024))
        pace.note(924, 720)
        self.assertFalse(pace.too_slow(256))
        self.assertTrue(pace.too_slow(1025))

    def test_start_token_selects_the_larger_graph(self):
        for start in (0, 1):
            runtime = mock.MagicMock()
            engine = runtime.Engine.return_value.__enter__.return_value
            engine.tokenize.side_effect = lambda text: range(255 if text == "number" else 10)
            session = engine.create_session.return_value.__enter__.return_value
            session.get_benchmark_info.return_value.last_prefill_token_count = 10 + start
            session.run_decode.return_value.texts = ["answer"]
            with (mock.patch.dict(sys.modules, litert_lm=runtime), contextlib.redirect_stdout(io.StringIO()) as out,
                  mock.patch.object(answer_tasks, "sizes_of", return_value=(NAMES(256, 64), 512)),
                  mock.patch.object(answer_tasks, "text_with_number", return_value="number"),
                  mock.patch.object(answer_tasks, "left_out", return_value=[]),
                  mock.patch.object(answer_tasks, "time", monotonic=mock.Mock(side_effect=[0, 160, 160, 320]))):
                answer_tasks.main("new", 512, "cpu", 1, "04", "null")
            rows = list(map(json.loads, out.getvalue().splitlines()))
            self.assertEqual(rows[1].get(answer_tasks.TOO_SLOW), "4" if start else None)
            self.assertEqual(session.run_prefill.call_count, 1 if start else 2)

    def test_pace(self):
        pace = Pace({"a": 1024, "b": 128, "c": 16, "too large": 4096}, 2048)
        self.assertEqual([pace.work(n) for n in (0, 5, 16, 17, 130, 924, 1100)], [0, 16, 16, 32, 144, 928, 1024 + 80])
        self.assertFalse(pace.too_slow(1024))
        pace.note(500, 200.)  # 512 places
        pace.note(5, 60.)  # a short prompt says less about a long one
        self.assertEqual((pace.places, pace.too_slow(1024), pace.too_slow(1100)), (512, False, False))
        pace.note(500, 260.)
        self.assertTrue(pace.too_slow(1024))
        self.assertFalse(Pace({}, 512).too_slow(9999))

    @unittest.skipUnless(HAS_RUNTIME, "needs litert-lm")
    def test_long_prompts_are_left_out(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "a.litertlm"
        tiny_file.write_tiny_file(path, cache=4096, prompts=(1024, 256, 64, 4))
        said = io.StringIO()
        with mock.patch.object(prompt_graphs, "PATIENCE", 0), contextlib.redirect_stdout(said):
            answer_tasks.main(str(path), 1024, "cpu", 2, answer_tasks.ALL, "null")
        done = subprocess.CompletedProcess([], 0, said.getvalue(), "")
        with mock.patch("fast.check_answers._run_process", return_value=done):
            line = check_original.judge_answers(path, 2)
            both = check_answers.compare_answers("old", "new", 4096, "cpu", 2)
        for found in line, both:
            self.assertTrue(found.passed or found is both, found.sentence)
            self.assertIn("; 3 of the tasks and the prompt graphs ", found.sentence)
            self.assertIn("left out, because this machine would need longer for one step of a prompt of that length than the 10 minutes after which LiteRT-LM gives up", found.sentence)
            self.assertEqual(len(found.details["tasks"]), 4)
            self.assertEqual(found.details["too_slow"][:3], ["a number behind 100 tokens", "a number in half the context", "a number in the whole context"])
            self.assertIn("prefill_1024", found.details["too_slow"])
            self.assertNotIn("prefill_1024", found.details["graphs_not_called"])


class Anew(unittest.TestCase):
    """The small tasks for a file that was written anew: words are compared there, not bits."""

    @unittest.skipUnless(HAS_RUNTIME, "needs litert-lm")
    def test_every_graph_gets_a_number(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "a.litertlm"
        for sizes, cache, more, missing in (((1024, 256, 64, 4), 4096, ["prefill_1024"], []), ((1024, 256), 1024, [], ["prefill_1024"]), ((16, 4), 512, [], [])):
            with self.subTest(sizes, cache=cache):
                path.unlink(missing_ok=True)
                tiny_file.write_tiny_file(path, cache=cache, prompts=sizes)
                found, silent, too_long, slow, _ = check_answers.answers(path, threads=2)
                self.assertEqual((too_long, slow), ([], ([], [])))
                self.assertEqual(([task for task, *_ in found][7:], silent), ([check_answers.THROUGH + name for name in more], missing))

    def test_old_graph_left_out_only_with_a_reason(self):
        graph = "prefill_1024"
        task = check_answers.THROUGH + graph
        for slow in ([], [graph]):
            wanted = [[graph, 1024, 1089]]

            def run(command, **kwargs):
                tasks, graphs = command[-2:]
                rows = [{"task": f"ordinary {n}", "right": n != "0", "text": "answer"} for n in tasks]
                if Path(command[3]).name == "new":
                    rows.append({"task": task, "graph": graph, "right": False, "text": "no"})
                    rows.append({check_answers.GRAPHS: {"asked": wanted, "not_reached": []}})
                else:
                    self.assertEqual((tasks, json.loads(graphs)), ("0", wanted))
                    rows.append({check_answers.GRAPHS: {"asked": [], "not_reached": [], check_answers.TOO_SLOW: slow}})
                return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, rows)), "")

            with mock.patch.object(check_answers, "_run_process", side_effect=run):
                line = check_answers.compare_answers("old", "new", 2048, "cpu", 1)
            self.assertEqual(line.passed, bool(slow), line)
            if slow:
                self.assertEqual(line.details["old_left_out"], [task])
                self.assertEqual([entry["task"] for entry in line.details["tasks"]], [f"ordinary {n}" for n in check_answers.ALL])
            else:
                self.assertIn("did not answer", line.sentence)

    def test_the_old_file_is_asked_the_same(self):
        """The old file copies and scores the numbers through the same graphs."""
        graphs = [["prefill_256", 256, 1024], ["prefill_1024", 1024, 1089]]
        numbers = {check_answers.THROUGH + graph: (f"The prompt for {graph}", f"{low:04}" * 6) for graph, low, _ in graphs}
        for new, old, distance, passed, words in (
            ((1, 1), None, None, True, "gets 9 of 9 small tasks right (3 sentences, 1 chat question, 3 long numbers up to 1,024 tokens, "
                                      "1 number through prefill_256, 1 number through prefill_1024); no prompt"),
            ((1, 0), (None, 1), 0.02, True, "gets this one right: a number of 24 digits through prefill_1024"),
            ((0, 1), (1, None), 0.21, False, "gets this one right: a number of 24 digits through prefill_256"),
            ((0, 0), (0, 0), None, True, "gets the others wrong too, in the same words; no prompt was found that makes the runtime call prefill_2048"),
        ):
            asked = []
            missed = [g for g, right in zip(graphs, new) if not right]

            def run(command, input, **_):
                path, _, _, _, tasks, wanted = command[3:]
                file, wanted = Path(path).name, json.loads(wanted)
                asked.append((file, tasks, wanted))
                if tasks == check_answers.SCORE_NUMBERS:
                    task = check_answers.THROUGH + missed[0][0]
                    self.assertEqual(json.loads(input), {task: list(numbers[task])})
                    lines = [{"task": task, "right": True, "text": [-1 - (distance if file == "new" else 0)] * 24}]
                else:
                    lines = [{"task": f"task {n}", "right": True, "text": "yes"} for n in tasks]
                    right = new if file == "new" else old
                    for graph in graphs if wanted is None else wanted:
                        task = check_answers.THROUGH + graph[0]
                        copied = bool(right[graphs.index(graph)])
                        lines.append({"task": task, "graph": graph[0], "right": copied, "text": numbers[task][1] if copied else "1", check_answers.NUMBERS: numbers[task]})
                    lines += [{check_answers.GRAPHS: {"asked": graphs if wanted is None else wanted, "not_reached": ["prefill_2048"]}}]
                return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, lines)), "")

            with self.subTest(new=new, old=old), mock.patch("fast.check_answers._run_process", side_effect=run):
                line = check_answers.compare_answers("old", "new", 4096, "cpu", 2)
                self.assertEqual(line.passed, passed, line.sentence)
                self.assertIn(words, line.sentence)
                self.assertEqual(line.details["graphs_not_called"], ["prefill_2048"])
                expected = [("new", "0123456", None)] + ([("old", "", missed)] if old else [])
                if distance is not None:
                    expected += [("new", check_answers.SCORE_NUMBERS, None), ("old", check_answers.SCORE_NUMBERS, missed)]
                    scored, = [task for task in line.details["tasks"] if "apart" in task]
                    self.assertAlmostEqual(scored["apart"], distance)
                    self.assertEqual(scored["limit"], check_answers.APART)
                self.assertEqual(asked, expected)


if __name__ == "__main__":
    unittest.main()
