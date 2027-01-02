"""The command `test` on small random models: right files pass, and every kind of wrong file is refused by the line that should see
it. No download; the whole takes about a minute.

    python -m unittest tests.test_check        or        python tests/test_check.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import wrong_files  # noqa: E402
from test_inplace import weights_inside  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import answer_tasks, check_answers, check_logits, pack  # noqa: E402
from fast.check import FAILED, PASSED, UNSUPPORTED, UNUSABLE, test_report  # noqa: E402
from fast.check_advice import advised  # noqa: E402
from fast.check_answers import _adapter, _place  # noqa: E402
from fast.check_conditions import compare_conditions  # noqa: E402
from fast.check_file import File, Line  # noqa: E402
from fast.check_lists import changed_number  # noqa: E402
from fast.check_run import Program, _Copy  # noqa: E402
from fast.check_short import conversations  # noqa: E402
from fast.check_stopped import guarded  # noqa: E402
from fast.check_text import Vocabulary, ordinary_tokens  # noqa: E402
from fast.rewrite import Rewrite  # noqa: E402

REFUSED_BY = {
    "q_scale": "logits",
    "swapped_layers": "weights",
    "shifted_scales": "weights",
    "larger_scales": "weights",
    "swapped_heads": "logits",
    "short_table": "kernels",
    "norm_epsilon": "kernels",
    "norm_body": "kernels",
    "mask_of_some_heads": "logits",
    "one_prompt_graph": "logits",
    "stop_token": "weights",
    "long_context": "weights",
}
# In the fast form a GPU reads the scale of q and the angles from the operator of the rotation, and a CPU does not.
REFUSED_BY_FAST = {
    "q_scale": "kernels",
    "kernel_attributes": "kernels",
    "norm_epsilon": "kernels",
    "norm_body": "kernels",
    "slots_in_use": "kernels",
    "slots_near_the_start": "kernels",
    "no_head_size": "kernels",
    "hidden_slot": "kernels",
    "swapped_layers": "weights",
    "shifted_scales": "weights",
    "larger_scales": "weights",
    "q_and_k_exchanged": "logits",
    "swapped_heads": "logits",
    "one_prompt_graph": "logits",
    "stop_token": "weights",
    "long_context": "weights",
}
LINES = ["weights", "kernels", "logits", "control", "limits", "answers"]
COMPUTED = "rotation.computed"
THETA = (10000.0,) * 7 + (20000.0,)
COARSE = "Beyond 2,048 a GPU that computes in 16 bits turns the heads as coarsely as with the old file."


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.old = {}
        for bits in (8, 4):
            cls.old[bits] = Path(cls.folder.name) / f"old{bits}.litertlm"
            write_tiny_file(cls.old[bits], bits)

    def run_test(self, old, new):
        text = []
        report = test_report(old, new, threads=2, tell=text.append, no_gpu=True)
        return report["exit"], {check["name"]: check["passed"] for check in report["checks"] if check["name"] != "opens"}, "\n".join(text)

    def refused(self, old, new, line):
        """The file is refused, and by this line: those before it have to pass."""
        code, lines, text = self.run_test(old, new)
        self.assertEqual((code, lines), (FAILED, {name: name != line for name in LINES[: LINES.index(line) + 1]}), text)
        self.assertNotIn("ended with exit", text)  # a crash of the test itself is no refusal
        return text

    def new(self, name):
        return Path(self.folder.name) / f"{name}.litertlm"

    def test_gather_token_table(self):
        import tiny_file
        from fast.check_file import tables

        def lookup(g, ids, count, width):
            codes, scales = g.model.weights["embed"]
            table = g.floats(codes * scales, codes.shape)
            return g.add(tiny_file.OP.GATHER, [table, ids], [1, count, width], options="GatherOptions")

        old, new = self.new("gather"), self.new("gather_fast")
        with mock.patch.object(tiny_file._Graph, "look_up", lookup):
            write_tiny_file(old)
        Rewrite(old).write(new)
        file = File(old)
        op = next(op for op in file.decoder.subgraph("decode").operators if file.decoder.name(op) == "GATHER")
        before = list(op.inputs)
        self.assertEqual(tables(file)[0].rows, tiny_file.VOCABULARY)
        self.assertEqual(list(op.inputs), before)
        code, _, text = self.run_test(old, new)
        self.assertEqual(code, PASSED, text)
        done = subprocess.run([sys.executable, "-B", str(HERE.parent / "fast.py"), "look", str(old)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)  # the rewrite takes this lookup away, so it is no reason to refuse the old file

    def test_two_views_of_one_buffer(self):
        from copy import copy
        from test_original import run_model, write_original

        old, new = self.new("shared"), self.new("view")
        with tempfile.TemporaryDirectory() as folder, mock.patch("fast.model.LENGTHS", (64, 16)):
            code, said = run_model(write_original(Path(folder), "llama"), old, "--bits", 8, "--context", 256, "--threads", 1)
            self.assertEqual(code, 0, said)
        file = wrong_files.File(old)
        tensor = file.matrices(file.graphs["prefill_64"])[0][1]
        buffers = file.model.externalBuffers
        view = copy(next(x for x in buffers if x.id == tensor.externalBuffer))
        view.length //= 2
        view.id = tensor.externalBuffer = max(x.id for x in buffers) + 1
        buffers.append(view)
        tensor.type = wrong_files.TYPE.INT4
        file.write(new)
        self.assertIn("prefill_64", self.refused(old, new, "weights"))
        logits, _ = check_logits.Comparison(File(old), File(new), 1).run()
        self.assertFalse(logits.passed, logits.sentence)

    def test_prompt_rows_are_a_subset(self):
        from fast.check_weights import _match

        def matrix(*values):
            return SimpleNamespace(rows=len(values), columns=32, bits=8, bias=None,
                                   codes=np.repeat(np.array(values, "i1")[:, None], 32, 1), scales=np.ones((len(values), 1), "f4"))

        for related in (True, False):
            for rows, ok in (((2, 3), True), ((1, 2, 3, 99), False), ((1, 2, 3), True), ((2, 2), False)):
                with self.subTest(rows=rows, related=related):
                    self.assertEqual(_match([matrix(1, 2, 3)], [matrix(*rows)], False, related)[0] is None, ok)
            self.assertIsNone(_match([matrix(1, 2, 2)], [matrix(2, 2)], False, related)[0])
            self.assertIsNotNone(_match([matrix(1, 2)], [matrix(1), matrix(2), matrix(3)], False, related)[0])

    def test_zero_states_and_kernels(self):
        from fast import check_kernels

        program = SimpleNamespace(graph=SimpleNamespace(name=lambda op: "test"), slots=1)
        op = SimpleNamespace(inputs=[], outputs=[])
        z = np.zeros((1, 2, 128, 16), "f4")
        for a, b, gap in ((z, z, 0.), (z, z + 1, np.inf), (z + np.inf, z + np.inf, np.inf), (z + np.nan, z + np.nan, np.inf)):
            self.assertEqual(check_logits._gap(a, b), gap)
            self.assertEqual(check_logits._gap(a, b, 0.), gap)
            with mock.patch.multiple(check_kernels, definition=lambda *args: lambda *xs: [a], attributes=lambda op: {}, _run=lambda *args: [b]):
                self.assertEqual(check_kernels._difference(program, {}, op, None, 1), gap)

    def test_prompt_at_the_end(self):
        for lengths in ((64, 16), (64,)):
            path = self.new(f"full{len(lengths)}")
            write_tiny_file(path, cache=64, prompts=lengths)
            file = File(path)
            line = check_logits.Comparison(file, file, 1).run()[0]
            self.assertTrue(line.passed, line.sentence)
            if len(lengths) == 2:
                self.assertIn("64, 16 tokens from the start, 16 behind other tokens", line.sentence)
            else:
                self.assertNotIn("behind", line.sentence)

    def test_right_files_pass(self):
        for bits, old in self.old.items():
            wrong_files.make(old, "right_table", self.new("right_table"))
            with self.subTest(bits=bits):
                code, lines, text = self.run_test(old, self.new("right_table"))
                self.assertEqual(code, PASSED, text)
                self.assertEqual(lines, dict.fromkeys(LINES, True), text)

    def test_wrong_files_are_refused(self):
        self.assertEqual({*REFUSED_BY, *REFUSED_BY_FAST}, set(wrong_files.WRONG) - {"ring_buffer", "other_graph", "hidden_too_low"})
        for bits, old in self.old.items():
            for name, line in REFUSED_BY.items():
                wrong_files.make(old, name, self.new(name))
                with self.subTest(bits=bits, wrong=name):
                    text = self.refused(old, self.new(name), line)
                    self.assertEqual("rows in another order" in text, name == "swapped_heads")

    def test_an_old_file_with_a_short_table(self):
        """The fault of the old file is told, and does not stand in the way of a new file without it."""
        wrong_files.make(self.old[8], "short_table", self.new("short_table"))
        code, _, text = self.run_test(self.new("short_table"), self.old[8])
        self.assertEqual(code, PASSED, text)
        self.assertIn("fails behind them", text)

    def test_a_second_graph_for_the_vectors(self):
        old = self.new("vectors")
        write_tiny_file(old, vectors=True)
        wrong_files.make(old, "right_table", self.new("right_table"))
        code, lines, text = self.run_test(old, self.new("right_table"))
        self.assertEqual((code, lines), (PASSED, dict.fromkeys(LINES, True)), text)
        wrong_files.make(old, "other_graph", self.new("other_graph"))
        self.refused(old, self.new("other_graph"), "weights")

    def faster(self, old, new, *arguments):
        """Writes the new file with the command `file`."""
        done = subprocess.run([sys.executable, str(HERE.parent / "fast.py"), "file", str(old), str(new), "--no-test", *arguments], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return new

    def test_scores_that_a_gpu_takes_for_hidden_ones(self):
        """One head gives true scores near a number. Some kernels hide with -6,931, others with -10,000, a CPU with much less."""
        for far, tokens, words in (
            (-5000, None, None),
            (-8000, None, "in every conversation"),
            (-8000, [257], "the special token '</s>'"),
            (-8000, [7, 8], "in a plain text with '\\x07' or one of 1 other entries"),
        ):
            name = f"far{-far}_{len(tokens or [])}"
            old = self.new(name)
            write_tiny_file(old, far=far, far_tokens=tokens)
            new = self.faster(old, self.new(f"{name}_new"))
            with self.subTest(far=far, tokens=tokens):
                if words is None:
                    code, lines, text = self.run_test(old, new)
                    self.assertEqual((code, lines), (PASSED, dict.fromkeys(LINES, True)), text)
                else:
                    text = self.refused(old, new, "limits").split("limits ")[1]
                    self.assertIn(words, text)
                    self.assertIn("in layer 0", text)
                    self.assertNotIn("WebGPU", text)

    def test_a_number_too_low_for_16_bits(self):
        """Two products with the softmax between them. The number that hides a slot stands in the graph then, and a GPU reads it."""
        new = self.faster(self.old[8], self.new("products"), "--form", "prompt:attention.two_products")
        code, lines, text = self.run_test(self.old[8], new)
        self.assertEqual((code, lines), (PASSED, dict.fromkeys(LINES, True)), text)
        wrong_files.make(new, "hidden_too_low", self.new("hidden_too_low"))
        self.assertIn("minus infinity", self.refused(self.old[8], self.new("hidden_too_low"), "kernels"))

    def test_open_slots(self):
        for slots, room, most in ((521, 512, 520), (4099, 4096, 4096)):  # an app can ask for `most`
            path = self.new(f"open{room}")
            write_tiny_file(path, cache=slots, asked=room)
            file = File(path)
            check = check_logits.Comparison(file, file, 1)
            self.assertEqual(check.last, most - 1)
            self.assertEqual(check.programs[file]["last"].slots, most)
            self.assertEqual(answer_tasks.sizes_of(path)[1], room)
            fixed = self.new(f"fixed{room + 4}")
            write_tiny_file(fixed, cache=room + 4)
            self.assertEqual(check_answers.common_room(File(fixed), file), room)
            with mock.patch.object(check_answers, "_ask", return_value=({}, None, None)) as ask:
                check_answers.answers(path)
            self.assertEqual(ask.call_args.args[1], min(room, 1024))

    def test_the_room_in_the_settings(self):
        old, new = self.new("open520"), self.new("cut512")
        write_tiny_file(old, cache=521, asked=520)
        cut = wrong_files.File(old)
        wrong_files.rotation_table(cut, missing=9)
        cut.write(new)
        line, _ = check_logits.Comparison(File(old), File(new), 1).run()
        self.assertFalse(line.passed, line.sentence)
        self.assertIn("512 positions for a cache of 520 slots", line.sentence)

    def test_the_room_behind_the_default(self):
        """An app can ask for more than the settings name, so the check goes up to there."""
        old, new = self.new("open256"), self.new("cut256")
        write_tiny_file(old, cache=521, asked=256)
        cut = wrong_files.File(old)
        wrong_files.rotation_table(cut, missing=200)
        cut.write(new)
        line, _ = check_logits.Comparison(File(old), File(new), 1).run()
        self.assertFalse(line.passed, line.sentence)
        write_tiny_file(path := self.new("large_prompt"), cache=521, asked=256, prompts=(512,))
        line, control = check_logits.Comparison(File(path), File(path), 1).run()
        self.assertTrue(line.passed and control.passed, line.sentence)

    def test_a_prompt_longer_than_the_default(self):
        path = self.new("long_prompt")
        write_tiny_file(path, cache=521, asked=520, prompts=(516,))
        line, control = check_logits.Comparison(File(path), File(path), 1).run()
        self.assertTrue(line.passed and control.passed, line.sentence)
        self.assertEqual(line.details["position_range"], [0, 519])

    def test_computed_rotation_at_short_and_long_contexts(self):
        for slots in (1024, 4096):
            old, new = self.new(f"waves{slots}"), self.new(f"computed{slots}")
            with self.subTest(slots=slots):
                write_tiny_file(old, cache=slots, prompts=(128, 32), theta=THETA)
                self.faster(old, new, "--form", COMPUTED)
                for other in (new, old) if slots == 4096 else (new,):
                    with self.subTest(new=other.name):
                        code, lines, text = self.run_test(old, other)
                        self.assertEqual((code, lines), (PASSED, dict.fromkeys(LINES, True)), text)
                        self.assertEqual(COARSE in text, slots == 4096, text)

    def test_computed_rotation_needs_the_same_kind_of_graph(self):
        old, table, prompt, decode = (self.new(name) for name in ("waves", "waves_table", "prompt_waves", "decode_waves"))
        write_tiny_file(old, cache=4096, theta=THETA)
        wrong_files.make(old, "right_table", table)
        for path, names in ((prompt, ("decode",)), (decode, ("prefill_32", "prefill_8"))):
            file = wrong_files.File(old)
            wrong_files.rotation_table(file, signatures=names)
            file.write(path)
        words = "MUL takes positions as FLOAT32, not exact beyond 2,048 in the 16 bits of most GPUs."
        for before, after, where in (
            (table, prompt, "prefill_"), (decode, prompt, "prefill_"), (prompt, decode, "decode:"),
            (decode, old, "prefill_"), (prompt, old, "decode:"),
        ):
            with self.subTest(old=before.name, new=after.name):
                text = self.refused(before, after, "kernels")
                self.assertIn(f"a GPU computes something else: {where}", text)
                self.assertIn(words, text)
        line = compare_conditions(None, File(decode))
        self.assertFalse(line.passed)
        self.assertEqual(line.sentence, f"a GPU computes something else: decode: {words}")

    def test_computed_rotation_still_checks_the_angles_and_kernels(self):
        old = self.new("right_waves")
        write_tiny_file(old, cache=4096, theta=THETA)
        changed = self.new("another_base")
        write_tiny_file(changed, cache=4096, theta=(*THETA[:-1], 40000.0))
        computed = self.faster(changed, self.new("other_waves"), "--form", COMPUTED)
        self.assertIn(COARSE, self.refused(old, computed, "logits"))
        for fault, words in (("no_head_size", "the attribute head_size is missing"), ("norm_epsilon", "its body computes on a CPU")):
            with self.subTest(fault=fault):
                bad = self.new(f"computed_{fault}")
                wrong_files.make(computed, fault, bad)
                self.assertIn(words, self.refused(bad, bad, "kernels"))

    def test_a_file_that_only_a_gpu_may_run(self):
        """The runtime opens it on no CPU. That is no fault of the new file: all that a CPU can compare is compared, and the file waits for a GPU."""
        old, new = self.new("gpu_only"), self.new("gpu_only_fast")
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.litertlm"
            write_tiny_file(source)
            weights_inside(source, old, notes={"backend_constraint": "gpu"})
        args = [sys.executable, "-B", HERE.parent / "fast.py", "file", old, new, "--threads", "2"]
        done = subprocess.run([*args, "--path", "metal"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual((done.returncode, new.exists(), new.with_name("gpu_only_fast.unchecked.litertlm").exists()), (1, False, True), done.stdout)
        self.assertIn("gpu_only_fast.unchecked.litertlm --gpu", done.stdout)
        for option in ("--no-gpu", "--no-test"):
            target = self.new(option)
            skipped = subprocess.run([*args[:5], target, *args[6:], option], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual((skipped.returncode, target.exists()), (0, True), skipped.stdout)
            self.assertIn("No GPU has run", skipped.stdout.splitlines()[-1])
            self.assertTrue(skipped.stdout.strip().endswith(f"{target} --gpu"))
        self.assertIn("answers   not run", done.stdout)
        self.assertIn("only a GPU may run this file", done.stdout)
        self.assertNotIn("FAILED", done.stdout)

    def test_a_run_that_was_stopped(self):
        """A closed laptop is no fault of the file: the run is made once more, and a second stop ends without a verdict."""
        right = "\n".join(json.dumps({"task": f"task {n}", "right": True, "text": "yes"}) for n in range(7))
        good = subprocess.CompletedProcess([], 0, right, "")
        late = subprocess.CompletedProcess([], 1, "", "RuntimeError: DEADLINE_EXCEEDED: Session 4 made no progress for 10m")
        killed, crash = subprocess.CompletedProcess([], -9, "", ""), subprocess.CompletedProcess([], -11, "", "")
        for runs, passed, finished in (([late, good], True, True), ([late, late], False, False), ([late, killed], False, False), ([crash, good], False, True)):
            with self.subTest(runs=[run.returncode for run in runs]), mock.patch("fast.check_answers._run_process", side_effect=runs):
                line = check_answers.compare_answers("old", "new", 512, "cpu", 2)
                self.assertEqual((line.passed, line.details.get("finished", True)), (passed, finished), line.sentence)
        with mock.patch("fast.check._lines", return_value=[("answers", line._replace(details={"finished": False}))]):
            report = test_report(self.old[8], self.old[8], tell=lambda text: None, no_gpu=True)
        self.assertEqual((report["exit"], report["finished"]), (FAILED, False))
        self.assertIn("nothing is known", report["verdict"])

    def test_a_fault_of_the_test_itself(self):
        """An error in the program of the test is told as such, and not laid to the file."""
        ended = subprocess.CompletedProcess([], 4, "", "IndexError: list index out of range")
        with mock.patch("fast.check_answers._run_process", return_value=ended), self.assertRaisesRegex(RuntimeError, "list index"):
            check_answers.compare_answers("old", "new", 512, "cpu", 2)
        with self.assertRaises(SystemExit) as end:
            guarded({}.__getitem__, ["no such key"])
        self.assertEqual(end.exception.code, 4)

    def test_failure_after_the_prompt(self):
        import litert_lm as lm

        with mock.patch.object(lm.Conversation, "send_message", side_effect=RuntimeError("decode failed")):
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                answer_tasks.main(str(self.old[8]), 512, "cpu", 2, "3")

    def test_the_capital_of_italy(self):
        said = {"Rome": True, "Roma.": True, "**ROMA**": True, "The capital is Rome": True, "Romania": False, "aroma": False, "Milan": False, "": False}
        self.assertEqual({text: bool(answer_tasks.ROME.search(text)) for text in said}, said)

    def test_the_chances_of_a_text(self):
        """What --gpu asks beside the small tasks, here on a CPU: with the whole length that a GPU gets, and with a short one."""
        long = self.new("long")
        write_tiny_file(long, cache=4096)
        for path, context in ((long, check_answers.CONTEXT["gpu"]), (self.old[8], 512)):
            with self.subTest(context=context):
                found, error, _ = check_answers._ask_once(path, context, "cpu", 2, check_answers.CHANCES)
                self.assertIsNone(error)
                self.assertGreater(len(found["chances"][1]), 100)  # a token is one letter here
                self.assertEqual(check_answers._apart(*[found["chances"][1]] * 2), 0)

    def test_every_refusal_says_what_to_do_now(self):
        fault = {"part": "prompt", "path": "Metal", "layer": 0}
        for name, details, model, words in (
            ("weights", {}, False, "keep the old file"),
            ("control", {}, False, "can not judge"),
            ("limits", {"faults": [fault, fault]}, False, "fast.py file OLD RETRY.litertlm --form prompt:attention.two_products"),
            ("limits", {"faults": [fault]}, True, "fast.py model MODEL RETRY.litertlm --bits 4 --no-gpu --threads 4 --form prompt:attention.two_products"),
            ("answers", {"backend": "cpu"}, False, "keep the old file;"),
            ("answers", {"backend": "gpu"}, False, "for this GPU"),
            ("answers", {"backend": "gpu", "now": check_answers.NEWER}, False, "update litert-lm"),
            ("prompts", {}, True, "open an issue"),
        ):
            with self.subTest(name=name, details=details, model=model):
                line = advised(name, Line(False, "wrong", details), model, options=("--bits", "4", "--no-gpu", "--threads", "4"))
                self.assertRegex(line.sentence, "^wrong. Now: ")
                self.assertIn(words, line.sentence)
        for line in (Line(True, "right", {}), Line(False, "stopped", {"finished": False})):
            self.assertEqual(advised("logits", line), line)

    def test_which_file_goes_wrong_on_a_gpu(self):
        """When the chances on a GPU do not agree, the old file on a CPU tells which file is wrong there."""
        nan = float("nan")
        for old, new, old_on_cpu, passed, words in (
            (-3.0, -3.05, None, True, "as likely as the old one"),  # nobody asks the CPU
            (-4.6, -3.0, -3.2, True, "2,784 tokens of text the OLD file goes wrong"),
            (nan, -3.0, -3.2, True, "OLD file goes wrong"),
            (-3.0, -4.6, -3.2, False, "old 0.2, new 1.4"),
            (-4.6, -6.0, -3.2, False, "old 1.4, new 2.8"),
            (-3.0, -3.3, -3.2, False, "0.3 apart"),  # both near the CPU, and still too far apart
            (-3.0, nan, None, False, "the new file has no result"),
            (nan, -3.0, nan, False, "no result on a CPU either"),
        ):

            def run(command, **_):
                path, _, backend, _, tasks = command[3:]
                chance = old_on_cpu if backend == "cpu" else old if path.endswith("old") else new
                self.assertFalse(backend == "cpu" and (tasks != check_answers.CHANCES or path.endswith("new") or chance is None))
                said = [{"task": f"task {n}", "right": True, "text": "yes"} for n in tasks if n != check_answers.CHANCES]
                said += [{"task": "chances", "right": True, "text": [chance] * 16}] if check_answers.CHANCES in tasks else []
                return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, said)), "")

            with self.subTest(old=old, new=new, cpu=old_on_cpu), mock.patch("fast.check_answers._run_process", side_effect=run):
                line = check_answers.compare_answers("old", "new", 4096, "gpu", 2)
                self.assertEqual(line.passed, passed, line.sentence)
                self.assertIn(words, line.sentence)
                json.dumps(line.details, allow_nan=False)

    def test_only_a_placeholder_gets_another_length(self):
        """The runtime changes a length that is a prime number, and no other: a graph for 2,048 slots runs with 2,048."""
        for cache, changed, room in ((2053, True, 2052), (2048, False, 2048)):
            path = self.new(f"cache{cache}")
            write_tiny_file(path, cache=cache)
            programs = check_logits.Comparison(File(path), File(path), 2).programs
            for by_name in programs.values():
                self.assertEqual(by_name["last"].slots, room)
                for name, program in by_name.items():
                    self.assertEqual(program.slots < 2048, changed and name != "last")

    def test_a_constant_as_long_as_a_placeholder(self):
        """A layer that sees only the last tokens compares their place with the number of every slot, a row as long as the cache. The runtime
        cuts this row with the cache, and so has a test with a shorter cache to do."""
        path = self.new("window")
        write_tiny_file(path, cache=2053, windows={0: 12})
        comparison = check_logits.Comparison(File(path), File(path), 2)
        self.assertLess(comparison.programs[comparison.new]["decode"].slots, 2053)
        for line in comparison.run():
            self.assertTrue(line.passed, line.sentence)

    def test_multiples_of_a_placeholder_change_too(self):
        shapes = {(1, 53): 53, (106, 2): 106, (1, 48): None, (0,): None, (41, 53): 41}
        self.assertEqual({shape: changed_number(shape, {53, 41}) for shape in shapes}, shapes)
        graph = SimpleNamespace(spelled=4099, slots=1300)
        self.assertEqual(Program.resized(graph, [1, 4099, 8198, 4096, 0, -1]), [1, 1300, 2600, 4096, 0, -1])

    def test_a_length_that_only_a_run_knows(self):
        """An old graph may take just the filled part of its cache. The copy that runs here has to leave that length open too."""
        program = Program(File(self.old[8]).decoder, "decode")
        i = next(int(op.outputs[0]) for op in program.operators[0] if len(program.sub.tensors[op.outputs[0]].shape) > 1)
        known = [int(n) for n in program.sub.tensors[i].shape[:-1]]
        for signature in (None, [*known, -1]):
            program.sub.tensors[i].shapeSignature = signature and np.array(signature, "i4")
            copied = next(t for t in _Copy(program, 0).model.subgraphs[0].tensors if t.name == b"t%d" % i)
            self.assertEqual(copied.shapeSignature is not None and copied.shapeSignature.tolist(), signature or False)

    def test_one_list_for_a_shape_and_an_operator(self):
        """A writer that stores equal lists once is right as long as the runtime changes none of them. With a prompt graph of 53 tokens it
        puts another length over the 53 of a shape, and the operator that reads tensor 53 has the same bytes."""
        first = pack.Builder.CreateNumpyVector

        def once(builder, x):
            if x.dtype.itemsize == 1:
                return first(builder, x)
            key = x.dtype.str, x.tobytes()
            if key not in builder.seen:
                builder.seen[key] = super(pack.Builder, builder).CreateNumpyVector(x)
            return builder.seen[key]

        for prompts, spoiled in (((53, 41), True), ((32, 8), False)):
            old, new = self.new(f"lists{prompts[0]}"), self.new(f"lists{prompts[0]}_new")
            write_tiny_file(old, cache=2048, prompts=prompts)
            Rewrite(old).write(new)
            self.assertIsNone(compare_conditions(File(old), File(new)))
            with mock.patch.object(pack.Builder, "CreateNumpyVector", once):
                Rewrite(old).write(self.new(f"lists{prompts[0]}_once"))
            line = compare_conditions(File(old), File(self.new(f"lists{prompts[0]}_once")))
            self.assertEqual(line is not None, spoiled, line)
            if spoiled:
                self.assertRegex(line.sentence, "over the (53|41|106|82) in the shape of tensor .* takes another tensor")

    def test_what_runs_the_kernels(self):
        """The runtime names the adapter in its log. A software driver is not called a GPU."""
        line = "I0000 environment.cc:565] Selected adapter: {}, arch={}, vendor=x, backend={}, adapterType={}\n"
        for name, arch, backend, kind, gpu in (
            ("llvmpipe (LLVM 20.1.2, 256 bits)", "software", "Vulkan", "CPU / Software", False),
            ("Apple M4 Max", "metal-3", "Metal", "Integrated GPU", True),
        ):
            place, found = _place("gpu", _adapter(line.format(name, arch, backend, kind)))
            self.assertEqual((name in place, "software driver" in place, found), (True, not gpu, gpu))
        self.assertEqual(_place("gpu", _adapter("nothing"))[1], False)

    def test_ordinary_text(self):
        tokens = ordinary_tokens(File(self.old[8]), 40)
        self.assertEqual(tokens, [256, *b"The old lighthouse stood at the end of "])
        words = Vocabulary(File(self.old[8]))
        self.assertEqual(words.cut("<s>a b</s>\n"), [256, *b"a b", 257, 10])
        self.assertEqual([words.word(n) for n in (256, 32, 97)], ["'<s>'", "' '", "'a'"])

    def test_a_conversation(self):
        prompts, common = conversations(File(self.old[8]), Vocabulary(File(self.old[8])))
        self.assertEqual(bytes(prompts[0][1:]), b"user: What is the capital of France? ")
        self.assertEqual(bytes(prompts[1][1:])[:36], b"system: You are a helpful assistant.")
        self.assertTrue({256, *b"user:"} <= common and 63 not in common, common)

    def test_other_weights(self):
        write_tiny_file(self.new("other_seed"), seed=1)
        self.refused(self.old[8], self.new("other_seed"), "weights")

    def test_files_that_can_not_be_used(self):
        wrong_files.make(self.old[8], "cut_short", self.new("cut_short"))
        self.new("no_model").write_bytes(b"not a model")
        for name, words in (("cut_short", "cut short"), ("no_model", "does not hold what"), ("missing", "there is no file")):
            code, _, text = self.run_test(self.old[8], self.new(name))
            self.assertEqual(code, UNUSABLE, text)
            self.assertIn(words, text)

    def test_the_control_can_fail(self):
        """With a control that changes nothing the test has to say that it proves nothing."""
        file, factor = File(self.old[8]), check_logits.WRONG
        check_logits.WRONG = 1.0
        try:
            logits, control = check_logits.Comparison(file, file, 2).run()
        finally:
            check_logits.WRONG = factor
        self.assertTrue(logits.passed, logits.sentence)
        self.assertFalse(control.passed, control.sentence)

    def test_the_limit_of_a_model_in_which_one_matrix_does_little(self):
        """The limit goes down to half of what the wrong copy does, and never to what rounding does. Here the copy is made less wrong instead."""
        file, factor = File(self.old[8]), check_logits.WRONG
        other = wrong_files.File(self.old[8])
        wrong_files.larger_scales(other, 1 + 6e-5)
        other.write(self.new("a_little_wrong"))

        def compare(new, wrong):
            check_logits.WRONG = wrong
            try:
                return check_logits.Comparison(file, new, 2).run()
            finally:
                check_logits.WRONG = factor

        logits, control = compare(file, 1.0001)
        bent = control.details["largest_difference"]
        self.assertTrue(2 * check_logits.ROUNDING < bent < check_logits.LIMIT, bent)
        self.assertTrue(logits.passed and control.passed, logits.sentence + control.sentence)
        self.assertEqual(logits.details["limit"], bent / 2)
        self.assertIn("lower than usual", logits.sentence)
        # A file that is wrong by more than the lowered limit and less than the usual one: only the lowered limit refuses it.
        wrong = File(self.new("a_little_wrong"))
        logits, control = compare(wrong, 1.0001)
        self.assertTrue(bent / 2 < logits.details["largest_difference"] < check_logits.LIMIT, logits.sentence)
        self.assertFalse(logits.passed, logits.sentence)
        self.assertIn("lower than usual", logits.sentence)
        self.assertTrue(compare(wrong, factor)[0].passed)
        # A copy that does no more than rounding: the usual limit, and the control says that it proves nothing.
        logits, control = compare(file, 1 + 1e-7)
        self.assertLessEqual(control.details["largest_difference"], 2 * check_logits.ROUNDING)
        self.assertEqual(logits.details["limit"], check_logits.LIMIT)
        self.assertFalse(control.passed, control.sentence)

    def test_the_faster_file(self):
        """The file that the command `file` writes: it passes, and wrong copies of it are refused."""
        for bits, old in self.old.items():
            new = self.faster(old, self.new(f"new{bits}"))
            with self.subTest(bits=bits):
                code, _, text = self.run_test(old, new)
                self.assertEqual(code, PASSED, text)
            for name, line in REFUSED_BY_FAST.items():
                wrong_files.make(new, name, self.new(name))
                with self.subTest(bits=bits, wrong=name):
                    self.refused(old, self.new(name), line)
            wrong_files.make(new, "ring_buffer", self.new("ring_buffer"))
            with self.subTest(bits=bits, wrong="ring_buffer"):  # nobody here knows what a GPU makes of it, so there is no verdict
                code, _, text = self.run_test(old, self.new("ring_buffer"))
                self.assertEqual(code, UNSUPPORTED, text)
                self.assertIn("is_ring_buffer", text)


if __name__ == "__main__":
    unittest.main()
