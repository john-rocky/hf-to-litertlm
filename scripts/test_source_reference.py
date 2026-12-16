#!/usr/bin/env python3
"""The source model's own run on the 8 questions (scripts/source_reference.py) and what convert.py does with it
when a stock bundle falls below the bar: when the run applies, what it records, a
reference of its own held to each answer, and the failure line and hint it leaves; and the screen convert.py
--source-check runs before an export (source_reference.py --stop-on-degenerate).

    python3 scripts/test_source_reference.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("convert", HERE / "convert.py")
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)
from failure_line import failure  # noqa: E402
from verify_quality import QUESTIONS, SUFFIX, reference_score  # noqa: E402

LABELS = [label for label, _, _ in QUESTIONS]
ADD, DEC = "17+25=42", "0.9>0.11"


def src(score, degenerate=False, right=None, lost=None):
    right = sorted(right if right is not None else LABELS[:score])
    s = {"score": score, "degenerate": degenerate, "file": "/x/source_reference.50d3.json", "seconds": 1,
         "right": right, "thinking_template": False, "turn_end": 2}
    if lost is not None:
        s["lost"] = lost
    return s


def gate(score, degenerate=False, right=None):
    right = set(right if right is not None else LABELS[:score])
    return {"score": score, "of": 8, "degenerate": degenerate, "passed": False,
            "questions": [{"label": label, "ok": label in right} for label in LABELS]}


class HeldToSourceAnswers(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.gate_json = self.d / "gate.json"

    def source_file(self, name, ok, source="transformers float32 CPU, greedy, scripts/source_reference.py"):
        """A reference file as the source run writes it (its "source" field), named `name`."""
        path = self.d / name
        path.write_text(json.dumps({"dtype": "float32", "source": source}))
        return {"path": str(path), "score": sum(ok.values()), "ok": ok}

    def test_held_to_each_source_answer(self):  # 5/8 against a 5/8 source run, but another question
        common = ["capital=Tokyo", "opp(hot)=cold", "days/week=7", "8*7=56"]
        g = dict(gate(5, right=common + [DEC]), passed=True, min_correct=5,
                 reference=self.source_file("source_reference.50d3060a1132.4242.json",
                                            {lb: lb in common + [ADD] for lb in LABELS}))
        self.assertEqual(cv.hold_to_source_answers(self.gate_json, g), [ADD])
        saved = json.loads(self.gate_json.read_text())
        self.assertEqual((saved["passed"], saved["lost"]), (False, [ADD]))
        what = cv.gate_failure_what(cv.gate_summary(g, None, None), 6)
        self.assertEqual(what, "8-question check 5/8 (bar 5/8); the source model in float32: 5/8; wrong on "
                               "17+25=42 the source model answers right")

    def test_held_by_content_not_name(self):  # the source run's file renamed is still held to each answer
        common = ["capital=Tokyo", "opp(hot)=cold", "days/week=7", "8*7=56"]
        g = dict(gate(5, right=common + [DEC]), passed=True, min_correct=5,
                 reference=self.source_file("baseline.json", {lb: lb in common + [ADD] for lb in LABELS}))
        self.assertEqual(cv.hold_to_source_answers(self.gate_json, g), [ADD])

    def test_failing_check_names_the_lost_questions(self):  # 3/8 against a 5/8 source run
        g = dict(gate(3, right=["capital=Tokyo", "opp(hot)=cold", "days/week=7"]), min_correct=5,
                 reference=self.source_file("source_reference.50d3060a1132.ab12.json",
                                            {lb: lb in LABELS[:4] + ["8*7=56"] for lb in LABELS}))
        self.assertEqual(cv.hold_to_source_answers(self.gate_json, g), [ADD, "8*7=56"])
        self.assertTrue(cv.gate_failure_what(cv.gate_summary(g, None, None), 6).endswith(
            "; the source model in float32: 5/8; wrong on 17+25=42, 8*7=56 the source model answers right"))

    def test_other_references_count_only(self):  # a hand-made or a recipe's reference keeps verify_quality's rule
        for name, source in (("source_reference.handmade.json", "a person's float32 run"),
                             ("reference_8q.json", "klm_work/klm_reference.py")):
            g = dict(gate(5, right=LABELS[1:6]), passed=True, min_correct=5,
                     reference=self.source_file(name, {lb: lb in LABELS[:5] for lb in LABELS}, source))
            self.assertEqual(cv.hold_to_source_answers(self.gate_json, g), [])
        self.assertFalse(self.gate_json.exists())


class FailureLine(unittest.TestCase):
    def test_source_loops(self):
        what = cv.gate_failure_what(gate(1, True), 6, src(1, True))
        self.assertEqual(what, "8-question check 1/8 (bar 6/8, degenerate); the source model in float32: 1/8, "
                               "degenerate")
        self.assertIn("the source model itself loops or gives no answer", failure("generate", what)["hint"])

    def test_reference_comparison_hints(self):  # --reference: only the comparison tells shared from new loops
        shared = {"outcome": "source_failure_reproduced", "lost_correct": [], "newly_degenerate": [],
                  "also_degenerate_in_source": [DEC]}
        what = cv.gate_failure_what(dict(gate(0, True), source_comparison=shared), 6)
        self.assertTrue(what.endswith("; all degenerate replies also fail in float32"))
        self.assertIn("retains its correct answers", failure("generate", what)["hint"])
        new = dict(shared, outcome="bundle_regression", newly_degenerate=["capital=Tokyo"])
        what = cv.gate_failure_what(dict(gate(0, True), source_comparison=new), 6)
        self.assertTrue(what.endswith("; 1 newly degenerate"))
        self.assertIn("next-token logits", failure("generate", what)["hint"])

    def test_source_answers_more(self):
        what = cv.gate_failure_what(gate(4), 6, src(5))
        self.assertEqual(what, "8-question check 4/8 (bar 6/8); the source model in float32: 5/8")
        self.assertIn("read gate.json", failure("generate", what)["hint"])

    def test_lost_questions_named(self):  # the first int8 run of Triangulum
        what = cv.gate_failure_what(gate(5), 6, src(5, lost=[ADD]))
        self.assertEqual(what, "8-question check 5/8 (bar 6/8); the source model in float32: 5/8; wrong on "
                               "17+25=42 the source model answers right")
        hint = failure("generate", what)["hint"]
        self.assertIn("another quantization form", hint)
        self.assertIn("weight-only form runs on the CPU only and is not shipped", hint)

    def test_source_score_survives_the_line_cut(self):  # 0/8 looping against an 8/8 source losing all eight
        what = cv.gate_failure_what(gate(0, True), 6, src(8, lost=LABELS))
        self.assertTrue(what.endswith("wrong on 8 questions the source model answers right"))
        self.assertIn("the source model in float32: 8/8", failure("generate", what)["what"])

    def test_source_notes(self):  # answers left unread because of a special token: not a loop
        what = cv.gate_failure_what(gate(5), 6, dict(src(5), marked=2))
        self.assertEqual(what, "8-question check 5/8 (bar 6/8); the source model in float32: 5/8, 2 replies with "
                               "control tokens inside")

    def test_source_run_failed(self):
        what = cv.gate_failure_what(gate(3), 6, {"error": "ValueError: unknown model_type", "exit": 1})
        self.assertTrue(what.endswith("; the source model's own run gave no answers: ValueError: unknown model_type"))

    def test_continuation_failure(self):
        result = dict(kind="continuation", score=0, of=8, min_prompts=6, inputs_match=True)
        what = cv.gate_failure_what(result, 6)
        self.assertEqual(what, "continuation check 0/8 (bar 6/8)")
        self.assertIn("gate.json", failure("generate", what)["hint"])
        self.assertIn("prefill counts differ", cv.gate_failure_what(dict(result, inputs_match=False), 6))
        self.assertIn("did not finish (exit 2)", cv.gate_failure_what({"kind": "continuation"}, 6, harness_exit=2))

    def test_unchanged_without_source(self):  # named templates are not "no chat template"
        self.assertEqual(cv.gate_failure_what(gate(3), 6), "8-question check 3/8 (bar 6/8)")
        self.assertEqual(cv.gate_failure_what({}, 6, None, 1, "g.py"), "gate g.py failed (exit 1)")


class Applies(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.args = SimpleNamespace(model="org/model-that-is-not-a-local-dir")
        self.calls = []
        # the stored score and flags claim 5/8 and no looping; the answers give 1/8 and one loop
        answers = {ADD: "42", "capital=Tokyo": "Kyoto", DEC: "the the the the the the the the the the the the"}
        self.written = {"model": "org/model-that-is-not-a-local-dir", "revision": "abcdef0123456789",
                        "dtype": "float32", "score": 5, "degenerate": False, "empty": 0,
                        "source": "transformers float32 CPU, greedy, scripts/source_reference.py",
                        "thinking_template": False, "turn_end": 2,
                        "prompts": [{"label": label, "messages": [{"role": "user", "content": q + SUFFIX}],
                                     "decoded_text": answers.get(label, "I do not know."), "ok": True}
                                    for label, q, _ in QUESTIONS]}
        self.real_run = cv.subprocess.run

        def fake_run(cmd, text=True, capture_output=False, errors=None):
            self.calls.append(cmd)
            Path(cmd[3]).write_text(json.dumps(self.written))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        cv.subprocess.run = fake_run

    def tearDown(self):
        cv.subprocess.run = self.real_run

    def report(self, params=134_515_008, form="dual", basis="string"):
        return {"revision": "abcdef0123456789", "output_dir": str(self.out), "stage": "bundle",
                "decisions": {"params": params, "template": {"form": form, "basis": {"c1": basis}}}}

    def test_runs_and_records(self):
        r = self.report(basis="parts")
        s = cv.source_reference(self.args, r, self.out, 512, plain=True)
        self.assertEqual((s["score"], s["degenerate"], s["right"]), (1, True, [ADD]))  # read from the answers
        self.assertEqual(r["source_reference"], s)
        self.assertEqual(r["stage"], "bundle")
        own = self.calls[0][3]
        self.assertRegex(Path(own).name, r"^source_reference\.abcdef012345\.[0-9a-f]{12}\.json$")
        self.assertEqual(Path(own).parent, self.out)
        self.assertEqual(self.calls[0][2:3] + self.calls[0][4:], ["org/model-that-is-not-a-local-dir", "--revision",
                                                                  "abcdef0123456789", "--max-tokens", "512",
                                                                  "--content", "parts"])
        self.assertNotEqual(own, (cv.source_reference(self.args, self.report(), self.out, 512, True) or {})
                            .get("file"))  # each run its own file

    def test_source_run_explains_shared_degeneration(self):
        g = gate(1, True, [ADD])
        for q in g["questions"]:
            q["degenerate"] = q["label"] == DEC
        s = cv.source_reference(self.args, self.report(), self.out, 512, True, gate=g)
        self.assertEqual(s["comparison"], {"outcome": "source_failure_reproduced",
                                           "lost_correct": [], "newly_degenerate": [],
                                           "also_degenerate_in_source": [DEC]})
        what = cv.gate_failure_what(g, 6, s)
        self.assertIn("all degenerate replies also fail in float32", what)
        self.assertIn("the source model itself loops or gives no answer", failure("generate", what)["hint"])

    def test_another_repos_file_is_not_read(self):
        self.written["model"] = "other/model-that-is-not-a-local-dir"
        r = self.report()
        self.assertIsNone(cv.source_reference(self.args, r, self.out, 512, plain=True))
        self.assertIn("names other/", r["source_reference"]["error"])

    def test_failed_run_recorded(self):
        cv.subprocess.run = lambda cmd, text=True, capture_output=False, errors=None: SimpleNamespace(
            returncode=1, stdout="", stderr="Traceback ...\nValueError: unknown model_type\n")
        r = self.report()
        self.assertIsNone(cv.source_reference(self.args, r, self.out, 512, plain=True))
        self.assertEqual(r["source_reference"], {"error": "ValueError: unknown model_type", "exit": 1})

    def test_unsigned_file_is_an_error(self):  # a file without the source run's "source" is not read as one
        self.written = {k: v for k, v in self.written.items() if k != "source"}
        r = self.report()
        self.assertIsNone(cv.source_reference(self.args, r, self.out, 512, plain=True))
        self.assertIn("does not say scripts/source_reference.py wrote it", r["source_reference"]["error"])

    def test_malformed_file_is_an_error(self):  # recorded, never a crash of the conversion
        good = dict(self.written)
        for bad in ([good], dict(good, prompts=good["prompts"][:7]), dict(good, prompts=None)):
            self.written = bad
            r = self.report()
            self.assertIsNone(cv.source_reference(self.args, r, self.out, 512, plain=True))
            self.assertIn("error", r["source_reference"])
        for extra in ({}, {"label": "extra", "messages": []}):  # rows that are not one of the 8 questions are skipped
            self.written = dict(good, prompts=good["prompts"] + [extra])
            self.assertEqual(cv.source_reference(self.args, self.report(), self.out, 512, plain=True)["score"], 1)

    def test_does_not_apply(self):
        with patch.object(cv, "available_source_memory", return_value=None):
            for r, plain in ((self.report(form="none"), True), (self.report(params=8_000_000_000), True),
                             (self.report(params=None), True), (self.report(), False)):
                self.assertIsNone(cv.source_reference(self.args, r, self.out, 512, plain=plain))
                self.assertIn("skipped", r["source_reference"])
        local = Path(tempfile.mkdtemp())
        (local / "config.json").write_text("{}")
        self.assertIsNone(cv.source_reference(SimpleNamespace(model=str(local)), self.report(), self.out, 512, True))
        self.assertEqual(self.calls, [])

    def test_output_folder_named_like_the_model(self):  # `org/model --out org/model`: still a Hub model
        self.assertFalse(cv.is_local_model(str(self.out)))
        cv.source_reference(SimpleNamespace(model=str(self.out)), self.report(), self.out, 512, True)
        self.assertEqual(len(self.calls), 1)


LOOP = "the the the the the the the the the the the the"


class Screen(unittest.TestCase):
    """convert.py --source-check: source_screen reads the screen's file (source_reference.py --stop-on-degenerate)."""

    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.args = SimpleNamespace(model="org/model-that-is-not-a-local-dir")
        self.calls = []
        self.real_run = cv.subprocess.run
        self.screened({ADD: ("42", "end"), "capital=Tokyo": ("Tokyo", "end"), "opp(hot)=cold": (LOOP, "end")}, 4)

    def tearDown(self):
        cv.subprocess.run = self.real_run

    def screened(self, answers, code, marked=(), **fields):
        """The screen's run: exit `code`, a file with the replies of `answers` (label -> (answer, how the reply
        ended: "end" at an end id, "budget" at --max-tokens 512, "cut" before either)) in the questions' order, its
        flags all claiming no loop; the labels in `marked` have a special token inside."""
        ends = {"end": [7, 7, 2], "budget": [7] * 502, "cut": [7] * 128}

        def run(cmd, text=True, capture_output=False, errors=None):
            self.calls.append(cmd)
            rows = [{"label": label, "messages": [{"role": "user", "content": q + SUFFIX}], "prompt_ids": [5] * 10,
                     "decoded_text": answers[label][0], "reply_ids": ends[answers[label][1]],
                     "marked_tokens_inside": [9] if label in marked else [], "whole": True, "loops": False}
                    for label, q, _ in QUESTIONS if label in answers]
            Path(cmd[3]).write_text(json.dumps(dict({
                "model": "org/model-that-is-not-a-local-dir", "revision": "abcdef0123456789",
                "source": cv.SCREEN_SOURCE, "max_tokens": 512, "applies": True, "thinking_template": False,
                "turn_end": 2, "stop_ids": [1, 2], "asked": len(rows), "screen_rows": rows}, **fields)))
            return SimpleNamespace(returncode=code, stdout="", stderr="")
        cv.subprocess.run = run

    def report(self, params=134_515_008, form="dual", basis="string"):
        return {"revision": "abcdef0123456789", "output_dir": str(self.out), "stage": "template",
                "decisions": {"params": params, "template": {"form": form, "basis": {"c1": basis}}}}

    def screen(self, max_tokens=512):
        r = self.report()
        return cv.source_screen(self.args, r, self.out, max_tokens, plain=True), r

    def test_stops_at_a_loop(self):  # read again from the replies, not from the flags stored with them
        r = self.report(basis="parts")
        s = cv.source_screen(self.args, r, self.out, 512, plain=True)
        self.assertEqual(self.calls[0][2:], ["org/model-that-is-not-a-local-dir", self.calls[0][3], "--revision",
                                             "abcdef0123456789", "--max-tokens", "512", "--content", "parts",
                                             "--stop-on-degenerate"])
        self.assertRegex(Path(self.calls[0][3]).name, r"^source_check\.abcdef012345\.[0-9a-f]{12}\.json$")
        self.assertEqual((s["applies"], s["loops"], s["stopped_at"], s["asked"], s["answer"]),
                         (True, True, "opp(hot)=cold", 3, LOOP))
        self.assertEqual((s["turn_end"], s["thinking_template"]), (2, False))  # main() refuses the model on these
        self.assertEqual(cv.SCREEN_SOURCE, sr.SCREEN_SOURCE)
        self.assertIs(r["source_check"], s)
        self.assertNotIn("source_reference", r)  # the gate's source run is another record
        self.assertEqual(r["stage"], "template")

    def test_reads_thinking_screen(self):
        for text, code in (("<think>" + LOOP + "</think>42", 0), ("<think>42</think>" + LOOP, 4)):
            with self.subTest(code=code):
                self.screened({ADD: (text, "end")}, code, thinking_template=True)
                result, report = self.screen()
                self.assertIsNotNone(result, report["source_check"])
                self.assertEqual(result["loops"], code == 4)

    def test_only_a_whole_reply_loops(self):  # a cut reply is not judged; one that filled the budget is whole
        self.screened({ADD: (LOOP, "cut")}, 0)
        self.assertFalse(self.screen()[0]["loops"])
        self.screened({ADD: (LOOP, "budget")}, 4)
        self.assertTrue(self.screen()[0]["loops"])
        self.screened({ADD: ("ab" * 20, "end")}, 4)  # degenerate as the gate judges it, not only loops_for_good
        self.assertTrue(self.screen()[0]["loops"])
        self.screened({ADD: ("", "end")}, 0)  # no answer is not a loop
        self.assertFalse(self.screen()[0]["loops"])

    def test_marked_token_inside_is_no_loop(self):  # a reply that runs into a turn of its own gives no answer
        self.screened({ADD: (LOOP, "end")}, 0, marked=(ADD,))
        self.assertFalse(self.screen()[0]["loops"])

    def test_exit_status_must_agree(self):
        self.screened({ADD: ("42", "end")}, 4)  # exit 4 with no answer that loops
        s, r = self.screen()
        self.assertIsNone(s)
        self.assertIn("exit 4 with 0 answers that loop", r["source_check"]["error"])
        self.screened({ADD: (LOOP, "end")}, 0)  # a loop the run did not stop at
        s, r = self.screen()
        self.assertIsNone(s)
        self.assertIn("exit 0 with 1 answers that loop", r["source_check"]["error"])

    def test_not_a_screen_file(self):
        for fields, said in (({"source": "transformers float32 CPU, greedy, scripts/source_reference.py"},
                              "does not say the screen wrote it"),
                             ({"model": "other/model"}, "names other/model"),
                             ({"max_tokens": 3200}, "ran with --max-tokens 3200"),
                             ({"applies": False, "turn_end": None}, "replies where the screen does not apply")):
            self.screened({ADD: (LOOP, "end")}, 4, **fields)
            s, r = self.screen()
            self.assertIsNone(s)
            self.assertIn(said, r["source_check"]["error"])
        for bad in ({"screen_rows": [{"messages": []}]}, {"screen_rows": None}):  # rows not of the 8 questions
            self.screened({ADD: (LOOP, "end")}, 4, **bad)
            s, r = self.screen()
            self.assertIsNone(s)
            self.assertIn("error", r["source_check"])
        self.screened({}, 1)
        s, r = self.screen()
        self.assertIsNone(s)
        self.assertEqual(r["source_check"]["exit"], 1)

    def test_does_not_apply(self):
        self.screened({}, 0, applies=False, turn_end=None)
        s, _ = self.screen()
        self.assertEqual((s["applies"], s["loops"], s["asked"]), (False, False, 0))
        self.screened({}, 0, applies=False, turn_end=None, thinking_template=True)
        self.assertFalse(self.screen()[0]["applies"])
        calls = len(self.calls)
        with patch.object(cv, "available_source_memory", return_value=None):
            for r, plain in ((self.report(form="none"), True), (self.report(params=8_000_000_000), True),
                             (self.report(), False)):
                self.assertIsNone(cv.source_screen(self.args, r, self.out, 512, plain=plain))
                self.assertIn("skipped", r["source_check"])
        local = Path(tempfile.mkdtemp())
        (local / "config.json").write_text("{}")
        self.assertIsNone(cv.source_screen(SimpleNamespace(model=str(local)), self.report(), self.out, 512, True))
        self.assertEqual(len(self.calls), calls)

    def test_malformed_files_are_no_result(self):  # recorded, never a crash and never a refusal
        cases = (({"applies": None, "screen_rows": []}, 0, "applies None"),  # no "applies" in the file
                 ({"turn_end": None}, 4, "applies True with turn end None"),  # applies where it cannot
                 ({"thinking_template": None}, 4, "thinking template None"))
        for fields, code, said in cases:
            self.screened({ADD: (LOOP, "end")}, code, **fields)
            if fields.get("applies", 0) is None:
                real = cv.subprocess.run

                def without_key(cmd, text=True, capture_output=False, errors=None, real=real):
                    res = real(cmd, text, capture_output)
                    data = json.loads(Path(cmd[3]).read_text())
                    del data["applies"]
                    Path(cmd[3]).write_text(json.dumps(data))
                    return res
                cv.subprocess.run = without_key
            s, r = self.screen()
            self.assertIsNone(s)
            self.assertIn(said, r["source_check"]["error"])

    def test_no_script_is_no_result(self):  # a package built without scripts/source_reference.py
        saved = sys.modules.get("source_reference")
        sys.modules["source_reference"] = None  # the import raises ImportError
        try:
            s, r = self.screen()
        finally:
            if saved is None:
                sys.modules.pop("source_reference", None)
            else:
                sys.modules["source_reference"] = saved
        self.assertIsNone(s)
        self.assertIn("ModuleNotFoundError: import of source_reference", r["source_check"]["error"])

    def test_only_with_the_stock_text_gate(self):  # refused before anything downloads
        for extra in (["--no-gate"], ["--smoke"], ["--gate-script", "g.py"], ["--check"], ["--task", "asr"],
                      ["--task", "tts"], ["--task", "vlm"]):
            proc = self.real_run([sys.executable, str(HERE / "convert.py"), "org/model", "--source-check", *extra],
                                 capture_output=True, text=True)  # setUp put a fake in subprocess.run
            self.assertEqual(proc.returncode, 2, (extra, proc.stderr[-500:]))
            self.assertIn("--source-check screens the source model", proc.stderr)

    def test_screen_file_is_no_reference(self):  # most replies are cut: verify_quality --reference refuses it
        from verify_quality import ReferenceFileError
        self.screen()
        with self.assertRaises(ReferenceFileError):
            reference_score(self.calls[0][3])


_sspec = importlib.util.spec_from_file_location("source_reference", HERE / "source_reference.py")
sr = importlib.util.module_from_spec(_sspec)
_sspec.loader.exec_module(sr)


class Reply(unittest.TestCase):
    """How a reply becomes the final answer: a thought the prompt left open, the budget, the end ids, the files."""

    class Model:
        def __init__(self, new):
            self.new = new

        def generate(self, x, attention_mask=None, max_new_tokens=None):
            import torch
            self.max_new_tokens = max_new_tokens
            return torch.tensor([x[0].tolist() + self.new])

    class Tok:
        TEXT = {5: "working", 6: "</think>", 7: " 42", 1: "<eos>"}

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.TEXT[i] for i in ids)

    def test_opened_tag(self):  # read on the generation prompt alone
        self.assertEqual(sr.opened_tag("assistant : <think>"), "<think>")
        self.assertEqual(sr.opened_tag("assistant :"), "")
        self.assertEqual(sr.opened_tag("assistant : [reasoning]"), "[reasoning]")
        self.assertEqual(sr.opened_tag("assistant : <think> </think>"), "")

    def test_unclosed_thought_is_no_answer(self):
        new, text, ans = sr.reply(self.Model([5, 7, 1]), self.Tok(), [2, 3], 40, [1], opened="<think>")
        self.assertEqual((text, ans), ("<think>working 42", ""))
        _, _, ans = sr.reply(self.Model([5, 7, 1]), self.Tok(), [2, 3], 40, [1], opened="")
        self.assertEqual(ans, "working 42")

    def test_closed_thought(self):
        _, _, ans = sr.reply(self.Model([5, 6, 7, 1]), self.Tok(), [2, 3], 40, [1], opened="<think>")
        self.assertEqual(ans, "42")

    def test_budget_is_the_whole_context(self):
        m = self.Model([7])
        sr.reply(m, self.Tok(), [2, 3], 40, [1], opened="")
        self.assertEqual(m.max_new_tokens, 38)
        self.assertEqual(sr.reply(m, self.Tok(), list(range(40)), 40, [1], opened=""), ([], "", ""))

    def test_end_ids(self):  # Qwen3.5: config eos 248044 without generation_config.json, tokenizer eos 248046
        self.assertEqual(sr.stop_ids({}, {"text_config": {"eos_token_id": 248044}}, 248046), [248044, 248046])
        self.assertEqual(sr.stop_ids({"eos_token_id": [0, 2]}, {"eos_token_id": 0}, None), [0, 2])
        self.assertEqual(sr.stop_ids({"eos_token_id": 0}, {}, 0, turn_end=2), [0, 2])  # cevher3: <|im_end|> = 2

    def test_top_level_files_only(self):
        names = ["config.json", "model.safetensors", "original/consolidated.safetensors", "README.md",
                 "tokenizer.json", "chat_template.jinja", "sub/tokenizer.json", "original.safetensors"]
        self.assertEqual(sr.top_level(names), ["chat_template.jinja", "config.json", "model.safetensors",
                                               "tokenizer.json"])
        sharded = ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                   "consolidated.safetensors", "model.safetensors.index.json"]
        shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        self.assertEqual(sr.top_level(sharded, shards), ["config.json"] + shards + ["model.safetensors.index.json"])
        # a single model.safetensors is what a load reads, an index beside it or not; neither: no weights
        self.assertEqual(sr.top_level(sharded + ["model.safetensors"], shards),
                         ["config.json", "model.safetensors", "model.safetensors.index.json"])
        self.assertEqual(sr.top_level(["config.json", "original.safetensors"]), ["config.json"])

    def test_loops_for_good(self):  # the signal to run a cut reply whole: what more plain text does not undo
        from verify_quality import degenerate
        self.assertTrue(sr.loops_for_good("week " * 11))
        self.assertTrue(sr.loops_for_good("<|x|> " * 5))
        self.assertFalse(sr.loops_for_good("a b c d e f g h i j k l"))
        self.assertFalse(sr.loops_for_good("a b c d e a b c d e a b c d e"))  # the last word may still grow
        self.assertTrue(sr.loops_for_good("a b c d e a b c d e a b c d e a"))
        few_chars = "ab" * 20  # degenerate now, but more text may add characters
        self.assertTrue(degenerate(few_chars))
        self.assertFalse(sr.loops_for_good(few_chars))

    def test_whole_answer_loops(self):  # the gate's test, on a whole reply only
        self.assertTrue(sr.whole([7, 1], 10, [1, 2], 512))  # ended at an end id
        self.assertTrue(sr.whole([7] * 502, 10, [1, 2], 512))  # filled the budget
        self.assertFalse(sr.whole([7] * 128, 10, [1, 2], 512))  # cut
        self.assertFalse(sr.whole([], 10, [1, 2], 512))
        loop = "the " * 12
        self.assertTrue(sr.answer_loops("ab" * 20, [], True))
        self.assertFalse(sr.answer_loops(loop, [], False))
        self.assertFalse(sr.answer_loops(loop, [9], True))  # a special token inside: no answer
        self.assertFalse(sr.answer_loops("", [], True))  # no answer is not a loop
        self.assertFalse(sr.answer_loops("42", [], True))

    def test_screen_budget(self):
        self.assertEqual(sr.screen_budget(512, 30), 30 + sr.SCREEN_TOKENS)
        self.assertEqual(sr.screen_budget(512, 500), 512)

    def test_marked_tokens_inside_a_reply(self):  # "32", a turn end the stops missed, "42" from a turn of its own
        self.assertEqual(sr.marked_inside([7, 9, 8, 1], marked={9, 1}, stop=[1]), [9])
        self.assertEqual(sr.marked_inside([7, 8, 1], marked={9, 1}, stop=[1]), [])

    def test_added_text_listed_in_all_special_ids(self):
        from tokenizers import AddedToken

        pieces = ["<unk>", "4", ".", "\n", "<p>", "<|user|>", "<turn>", "</think>", "<pad>"]
        tok = SimpleNamespace(all_special_ids=[0, 1, 2, 3, 4, 8], special_tokens_map={"pad_token": "<pad>"},
                              added_tokens_decoder={i: AddedToken(pieces[i], special=i in (6, 7))
                                                    for i in range(1, len(pieces))},
                              convert_ids_to_tokens=pieces.__getitem__)
        self.assertEqual(sr.marked_token_ids(tok), {0, 5, 6, 8})

    def test_literal_patterns(self):
        import fnmatch
        p = sr.literal("extra*.safetensors")
        self.assertTrue(fnmatch.fnmatch("extra*.safetensors", p))
        self.assertFalse(fnmatch.fnmatch("extra/archive.safetensors", p))


class Script(unittest.TestCase):
    """source_reference.py end to end on a tiny random llama: the file it writes is one verify_quality.py reads."""

    WORDS = ["<unk>", "<eos>"] + sorted(set("what is the capital of japan answer briefly tokyo 17 + 25 ? user "
                                            "assistant : 42 cold days week 7".split()))
    STRING = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}"
              "{% if add_generation_prompt %}assistant : {% endif %}")
    PARTS = ("{% for m in messages %}{{ m['role'] }} : {% for p in m['content'] %}{{ p['text'] }}{% endfor %} "
             "{% endfor %}{% if add_generation_prompt %}assistant : {% endif %}")

    def model_dir(self, template, special=(), added=(), fuse=False):
        """A tiny random llama with a word-level tokenizer; `fuse` decodes its tokens with no space between them."""
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        d = Path(tempfile.mkdtemp())
        tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(self.WORDS)}, unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        if fuse:
            tk.decoder = decoders.Fuse()
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<eos>")
        if special:
            tok.add_special_tokens({"additional_special_tokens": list(special)})
        if added:
            tok.add_tokens(list(added))
        tok.chat_template = template
        tok.save_pretrained(d)
        LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                     eos_token_id=1)).save_pretrained(d)
        return d

    def run_script(self, d, *extra):
        out = d / "ref.json"
        proc = subprocess.run([sys.executable, str(HERE / "source_reference.py"), str(d), str(out),
                               "--max-tokens", "40", *extra], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        return out, json.loads(out.read_text()), proc

    def test_writes_a_reference_the_gate_reads(self):
        out, data, proc = self.run_script(self.model_dir(self.STRING))
        self.assertEqual((data["dtype"], len(data["prompts"])), ("float32", 8))
        score, oks = reference_score(out)
        self.assertEqual(score, data["score"])
        self.assertEqual(len(oks), 8)
        self.assertIn("SOURCE_REFERENCE", proc.stdout)

    def test_added_thought_tags_and_role_marker(self):
        from unittest.mock import patch
        from transformers import AutoTokenizer

        template = self.STRING.replace("assistant : {% endif %}", "assistant : <think>{% endif %}")
        d = self.model_dir(template, added=("<think>", "</think>", "<|user|>", "\n\n", "56"), fuse=True)
        tok = AutoTokenizer.from_pretrained(d)
        out = d / "ref.json"
        for marker in ([], ["<|user|>"]):
            tokens = ["42", "</think>", "\n\n", *marker, "56", "<eos>"]
            model = Reply.Model(tok.convert_tokens_to_ids(tokens))
            with self.subTest(marker=marker), patch.object(sr, "load_model", return_value=model), \
                    patch.object(sys, "argv", ["source_reference.py", str(d), str(out)]):
                sr.main()
                rows = json.loads(out.read_text())["prompts"]
                row = next(r for r in rows if r["label"] == "8*7=56")
                self.assertEqual(row["raw_text"], "<think>42</think>\n\n" + "".join(marker) + "56")
                self.assertEqual(row["marked_tokens_inside"], tok.convert_tokens_to_ids(marker))
                self.assertEqual(row["decoded_text"], "" if marker else row["raw_text"])
                self.assertEqual((row["ok"], row["empty"]), (not marker, bool(marker)))

    def test_parts_content(self):  # a template that reads only text parts gets the question as a part
        _, string_data, _ = self.run_script(self.model_dir(self.STRING))
        _, parts_data, _ = self.run_script(self.model_dir(self.PARTS), "--content", "parts")
        self.assertEqual([p["prompt_ids"] for p in parts_data["prompts"]],
                         [p["prompt_ids"] for p in string_data["prompts"]])
        self.assertEqual(parts_data["prompts"][0]["messages"],
                         [{"role": "user", "content": "What is 17 + 25? Answer briefly."}])

    def test_generation_prompt_and_turn_end(self):  # a system text that names <think> is not an open thought
        from transformers import AutoTokenizer
        chatml = ("{{ 'system : finish each <think> block. ' }}{% for m in messages %}{{ m['role'] }} : "
                  "{{ m['content'] }} <|im_end|> {% endfor %}{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(chatml, special=("<|im_end|>",)))
        shown = [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]
        self.assertEqual(sr.generation_prompt(tok, shown), " <|im_end|> assistant : ")
        self.assertEqual(sr.opened_tag(sr.generation_prompt(tok, shown)), "")
        self.assertEqual(sr.turn_end_id(tok, shown), tok.convert_tokens_to_ids("<|im_end|>"))
        thinking = AutoTokenizer.from_pretrained(self.model_dir(
            self.STRING.replace("assistant : {% endif %}", "assistant : <think> {% endif %}"), special=("<think>",)))
        self.assertEqual(sr.opened_tag(sr.generation_prompt(thinking, shown)), "<think>")
        self.assertIsNone(sr.turn_end_id(thinking, shown))  # no special token after a reply

    def test_reply_opening_in_every_turn(self):  # the same render with or without add_generation_prompt
        from transformers import AutoTokenizer
        always = "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} assistant : <think> {% endfor %}"
        tok = AutoTokenizer.from_pretrained(self.model_dir(always, special=("<think>",)))
        shown = [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]
        self.assertEqual(sr.opened_tag(sr.generation_prompt(tok, shown)), "<think>")

    def test_lowercased_question_with_a_system_think(self):  # the question found without regard to case
        from transformers import AutoTokenizer
        lower = ("{{ 'system : finish each <think> block. ' }}{% for m in messages %}{{ m['role'] }} : "
                 "{{ m['content'] | lower }} {% endfor %}{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(lower))
        shown = [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]
        self.assertEqual(sr.opened_tag(sr.generation_prompt(tok, shown)), "")

    def test_two_token_turn_end_is_not_a_stop(self):  # <A><B> after a reply: stopping at <A> would cut replies
        from transformers import AutoTokenizer
        two = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} <A><B> {% endfor %}"
               "{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(two, special=("<A>", "<B>")))
        self.assertIsNone(sr.turn_end_id(tok, [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]))

    def test_special_then_text_turn_end_is_not_a_stop(self):  # <A>END after a reply: <A> alone is not the turn end
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} <A>END {% endfor %}"
             "{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t, special=("<A>",)))
        self.assertIsNone(sr.turn_end_id(tok, [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]))

    def test_plain_text_turns_have_no_turn_end(self):  # "User :" / "Assistant :" turns: the run only reports
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{% if m['role'] == 'user' %}User : {{ m['content'] }} {% else %}Assistant : "
             "{{ m['content'] }} {% endif %}{% endfor %}{% if add_generation_prompt %}Assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t))
        self.assertIsNone(sr.turn_end_id(tok, [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]))

    def test_end_of_conversation_is_not_a_turn_end(self):  # </s> only after the last reply: turns end in plain text
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% if loop.last and m['role'] == "
             "'assistant' %}<eos>{% endif %}{% endfor %}{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t))
        self.assertIsNone(sr.turn_end_id(tok, [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]))
        chatml = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} <|im_end|> {% endfor %}"
                  "{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(chatml, special=("<|im_end|>",)))
        prompts = [[{"role": "user", "content": q + SUFFIX}] for _, q, _ in QUESTIONS]
        self.assertEqual(sr.turn_end_all(tok, prompts), tok.convert_tokens_to_ids("<|im_end|>"))

    def test_dropped_following_user_is_not_a_turn_end(self):  # a training template: pairs only, </s> at the end
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{% if not (m['role'] == 'user' and loop.last) %}{{ m['role'] }} : "
             "{{ m['content'] }} {% endif %}{% endfor %}<eos>{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t))
        self.assertIsNone(sr.turn_end_id(tok, [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]))

    def test_tag_before_a_second_user_turn(self):  # the three-message render is read too
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{% if m['role'] == 'user' and not loop.first %}{{ '</' ~ 'think>' }}{% endif %}"
             "{{ m['role'] }} : {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t))
        self.assertTrue(sr.thinking_template(tok, [[{"role": "user", "content": "What is 17 + 25? Answer briefly."}]]))

    def test_turn_end_must_hold_on_every_prompt(self):  # a terminator left out for one question: no turn end
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% if 'hot' not in messages[0]['content'] %}"
             "<|im_end|>{% endif %} {% endfor %}{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t, special=("<|im_end|>",)))
        prompts = [[{"role": "user", "content": q + SUFFIX}] for _, q, _ in QUESTIONS]
        self.assertIsNotNone(sr.turn_end_id(tok, prompts[0]))
        self.assertIsNone(sr.turn_end_all(tok, prompts))

    def test_closing_tag_alone_is_a_thinking_template(self):  # the reply starts after </think>
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}"
             "{% if add_generation_prompt %}assistant : {{ '</' ~ 'think>' }} {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t))
        self.assertTrue(sr.thinking_template(tok, [[{"role": "user", "content": "What is 17 + 25? Answer briefly."}]]))

    def test_unknown_suffix_is_not_a_turn_end(self):  # a character outside the vocabulary encodes as <unk>
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} ¶ {% endfor %}"
             "{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t))
        self.assertIsNone(sr.turn_end_id(tok, [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]))

    def test_thought_tag_built_from_pieces(self):  # the rendered text counts, on any of the 8 prompts
        from transformers import AutoTokenizer
        prompts = [[{"role": "user", "content": q + SUFFIX}] for _, q, _ in QUESTIONS]
        t = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {{ '<' ~ 'think>' }} {% endfor %}"
             "{% if add_generation_prompt %}assistant : {% endif %}")
        self.assertTrue(sr.thinking_template(AutoTokenizer.from_pretrained(self.model_dir(t)), prompts))
        only_hot = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% if 'hot' in m['content'] %}"
                    "{{ '<' ~ 'think>' }}{% endif %} {% endfor %}{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(only_hot))
        self.assertFalse(sr.thinking_template(tok, prompts[:1]))
        self.assertTrue(sr.thinking_template(tok, prompts))
        plain = AutoTokenizer.from_pretrained(self.model_dir(self.STRING))
        self.assertFalse(sr.thinking_template(plain, prompts))

    def test_plain_added_token_is_not_a_stop(self):  # an added token that is not special is not a turn end
        from transformers import AutoTokenizer
        t = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} <T> {% endfor %}"
             "{% if add_generation_prompt %}assistant : {% endif %}")
        tok = AutoTokenizer.from_pretrained(self.model_dir(t, added=("<T>",)))
        self.assertIsNone(sr.turn_end_id(tok, [{"role": "user", "content": "What is 17 + 25? Answer briefly."}]))

    CHATML = ("{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} <|im_end|> {% endfor %}"
              "{% if add_generation_prompt %}assistant : {% endif %}")

    def one_word_model(self, template, special=(), fuse=False):
        """A model that answers every prompt with the word "week", over and over: the layers add nothing to the
        token's embedding, whose first dimension is 1, and only that dimension reaches the logit of "week"."""
        import torch
        from transformers import LlamaForCausalLM
        d = self.model_dir(template, special=special, fuse=fuse)
        m = LlamaForCausalLM.from_pretrained(d)
        with torch.no_grad():
            for layer in m.model.layers:
                layer.self_attn.o_proj.weight.zero_()
                layer.mlp.down_proj.weight.zero_()
            m.model.embed_tokens.weight[:, 0] = 1.0
            m.model.norm.weight.zero_()
            m.model.norm.weight[0] = 1.0
            m.lm_head.weight.zero_()
            m.lm_head.weight[self.WORDS.index("week"), 0] = 1.0
        m.save_pretrained(d)
        return d

    def screen(self, d):
        """(process, file data, file path) of the screen on the model in `d`."""
        out = d / "screen.json"
        proc = subprocess.run([sys.executable, str(HERE / "source_reference.py"), str(d), str(out),
                               "--max-tokens", "200", "--stop-on-degenerate"], capture_output=True, text=True)
        return proc, (json.loads(out.read_text()) if out.exists() else None), out

    def test_screen_stops_at_the_first_loop(self):  # a turn end, no thought: the first reply loops, exit 4
        from verify_quality import ReferenceFileError
        proc, data, out = self.screen(self.one_word_model(self.CHATML, special=("<|im_end|>",)))
        self.assertEqual(proc.returncode, 4, proc.stderr[-2000:])
        self.assertEqual((data["applies"], data["asked"], data["stopped_at"]), (True, 1, "17+25=42"))
        row = data["screen_rows"][0]
        # it stopped at the first look (LOOK_EVERY tokens), then ran whole to the budget, as the gate's run would
        self.assertEqual(row["screened_tokens"], sr.LOOK_EVERY)
        self.assertEqual((row["run_whole"], row["whole"], row["loops"]), (True, True, True))
        self.assertEqual(len(row["prompt_ids"]) + len(row["reply_ids"]), 200)
        self.assertEqual(set(row["reply_ids"]), {self.WORDS.index("week")})
        self.assertIn("SOURCE_SCREEN", proc.stdout)
        with self.assertRaises(ReferenceFileError):  # never read as a --reference
            reference_score(out)

    def test_screen_cuts_a_reply(self):  # no lasting loop: cut at SCREEN_TOKENS, not judged, all 8 asked, exit 0
        # "weekweekweek...": one word, so no 5-word run; degenerate on its few characters, but a cut reply is not judged
        proc, data, _ = self.screen(self.one_word_model(self.CHATML, special=("<|im_end|>",), fuse=True))
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertEqual((data["applies"], data["asked"], data["stopped_at"]), (True, 8, None))
        for row in data["screen_rows"]:
            self.assertEqual((row["screened_tokens"], len(row["reply_ids"]), row["run_whole"], row["whole"],
                              row["loops"]), (sr.SCREEN_TOKENS, sr.SCREEN_TOKENS, False, False, False))
            self.assertTrue(row["decoded_text"].startswith("weekweek"))

    def test_screen_reads_the_answer_after_a_long_thought(self):
        from unittest.mock import patch
        from transformers import AutoTokenizer
        import torch

        answers = ["42", "tokyo", "cold", "7", "merci", "56", "0.9", "blue"]
        self.WORDS = self.WORDS + [word for word in answers if word not in self.WORDS]
        template = self.CHATML.replace("assistant : {% endif %}", "assistant : <think> {% endif %}")
        d = self.model_dir(template, special=("<|im_end|>", "<think>", "</think>"))
        tok = AutoTokenizer.from_pretrained(d)
        out = d / "result.json"

        class Model:
            def __init__(self, replies):
                self.replies = iter(replies)

            def generate(self, x, attention_mask, max_new_tokens, stopping_criteria=()):
                tokens = tok.convert_tokens_to_ids(next(self.replies))[:max_new_tokens]
                seq = torch.tensor([x[0].tolist() + tokens])
                for n in range(sr.LOOK_EVERY, len(tokens) + 1, sr.LOOK_EVERY):
                    prefix = seq[:, :x.shape[1] + n]
                    if any(stop(prefix, None).item() for stop in stopping_criteria):
                        return prefix
                return seq

        def run(replies, *flags):
            with patch.object(sr, "load_model", return_value=Model(replies)), patch.object(
                    sys, "argv", ["source_reference.py", str(d), str(out), "--max-tokens", "800", *flags]):
                code = sr.main()
            return code, json.loads(out.read_text())

        thought = ["week"] * (sr.SCREEN_TOKENS + 16)
        clean = [thought + ["</think>", ans, "<|im_end|>"] for ans in answers]
        _, reference = run(clean)
        self.assertEqual((reference["score"], reference["degenerate"]), (8, False))
        code, data = run(clean, "--stop-on-degenerate")
        self.assertEqual((code, data["applies"], data["asked"]), (0, True, 8))
        self.assertEqual(data["screen_tokens"], sr.THINKING_SCREEN_TOKENS)
        for row, ans in zip(data["screen_rows"], answers):
            self.assertTrue(row["whole"])
            self.assertEqual(sr.strip_think(row["decoded_text"]), ans)
            self.assertFalse(row["run_whole"])

        # A loop after the same thought is confirmed on the whole reply.
        loop = thought + ["</think>"] + ["week"] * 40 + ["<|im_end|>"]
        code, data = run([loop, loop], "--stop-on-degenerate")
        self.assertEqual((code, data["asked"], data["stopped_at"]), (4, 1, ADD))
        row = data["screen_rows"][0]
        self.assertTrue(row["run_whole"] and row["loops"])

        # A later closing tag can discard even a loop visible during the probe.
        corrected = loop[:-1] + ["</think>", "42", "<|im_end|>"]
        code, data = run([corrected, corrected, *clean[1:]], "--stop-on-degenerate")
        self.assertEqual((code, data["asked"]), (0, 8))
        row = data["screen_rows"][0]
        self.assertTrue(row["run_whole"])
        self.assertEqual(sr.strip_think(row["decoded_text"]), "42")

        # A thought still open at the probe limit has no final answer to judge.
        late = [["week"] * data["screen_tokens"] + ["</think>", ans, "<|im_end|>"] for ans in answers]
        _, reference = run(late)
        self.assertEqual((reference["score"], reference["degenerate"]), (8, False))
        code, data = run(late, "--stop-on-degenerate")
        self.assertEqual((code, data["asked"]), (0, 8))
        for row in data["screen_rows"]:
            self.assertEqual(row["screened_tokens"], data["screen_tokens"])
            self.assertFalse(row["whole"])
            self.assertEqual(sr.strip_think(row["decoded_text"]), "")

    def test_screen_does_not_apply_without_a_turn_end(self):  # no weights loaded, nothing asked, exit 0
        proc, data, _ = self.screen(self.one_word_model(self.STRING))
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertEqual((data["applies"], data["asked"], data["screen_rows"], data["load_seconds"]),
                         (False, 0, [], None))
        self.assertIn("does not apply (no turn end)", proc.stdout)

    def test_template_kind_recorded(self):
        _, plain, _ = self.run_script(self.model_dir(self.STRING))
        _, thinking, _ = self.run_script(self.model_dir(
            self.STRING.replace("assistant : {% endif %}", "assistant : <think> {% endif %}"), special=("<think>",)))
        self.assertEqual((plain["thinking_template"], thinking["thinking_template"]), (False, True))

    def test_output_folder_is_not_a_local_model(self):  # `org/model --out org/model`: no config.json in it
        d = Path(tempfile.mkdtemp())
        proc = subprocess.run([sys.executable, str(HERE / "source_reference.py"), str(d), str(d / "r.json")],
                              capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("config.json", proc.stderr.strip().splitlines()[-1])  # it went to the Hub, not the folder

    def test_refuses_repo_code(self):
        d = Path(tempfile.mkdtemp())
        (d / "config.json").write_text(json.dumps({"model_type": "x", "auto_map": {"AutoConfig": "c.C"}}))
        proc = subprocess.run([sys.executable, str(HERE / "source_reference.py"), str(d), str(d / "r.json")],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("auto_map", proc.stderr)
        self.assertFalse((d / "r.json").exists())


if __name__ == "__main__":
    unittest.main()
