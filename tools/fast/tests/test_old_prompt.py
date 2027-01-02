"""An old prompt graph can give an error on a CPU. The old file's graph for one token then reads the text."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import wrong_files  # noqa: E402
from test_file import fast  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast import check_answers
from fast.check import FAILED, PASSED, UNSUPPORTED, test_report
from fast.check_file import File, Line
from fast.check_logits import DECODE_READ, Comparison
from fast.check_short import low_scores
from fast.rewrite import Rewrite


def shared_body(plain, old):
    """Use the decode norm body in the longest prompt. Its slice reads the whole tensor but declares one token: ai-edge-litert 2.3.0 gives an error for that,
    2.5.0 finds the shape by itself."""
    file = wrong_files.File(plain)
    name = "odml.rms_norm"
    index = file.operators(file.graphs["decode"], name)[0].builtinOptions2.decompositionSubgraphIndex
    body = file.model.subgraphs[index]
    source, target = body.inputs[0], len(body.tensors)
    body.tensors.append(copy.copy(body.tensors[source]))
    op = tfl.OperatorT()
    op.opcodeIndex = wrong_files._code(file, tfl.BuiltinOperator.SLICE)
    bounds = [file.constant(body, np.full(3, n, "<i4"), [3], tfl.TensorType.INT32) for n in (0, -1)]
    op.inputs, op.outputs = [source, *bounds], [target]
    for step in body.operators:
        step.inputs = [target if i == source else i for i in step.inputs]
    body.operators.insert(0, op)
    longest = max(file.graphs, key=lambda n: wrong_files.graph_length(file, n))
    for norm in file.operators(file.graphs[longest], name):
        norm.builtinOptions2.decompositionSubgraphIndex = index
    file.write(old)


def refused(plain, old, *more):
    """The CPU runtime gives an error for the longest prompt graph, and for the graphs named in `more`: a composite there, which hands the mask on, has no
    attributes."""
    file = wrong_files.File(plain)
    longest = max(file.graphs, key=lambda n: wrong_files.graph_length(file, n))
    for name in (longest, *more):
        sub, port = file.graphs[name], file.ports[name]["mask"]
        step, body = tfl.OperatorT(), tfl.SubGraphT()
        step.opcodeIndex, step.inputs, step.outputs = wrong_files._code(file, tfl.BuiltinOperator.RESHAPE), [0], [1]
        body.name, body.tensors = b"test.same", [copy.copy(sub.tensors[port]) for _ in range(2)]
        body.operators, body.inputs, body.outputs = [step], [0], [1]
        file.model.subgraphs.append(body)
        same = copy.deepcopy(file.operators(sub, "odml.rms_norm")[0])
        options = same.builtinOptions2
        options.name, options.decompositionSubgraphIndex, options.compositeAttributes = b"test.same", len(file.model.subgraphs) - 1, None
        same.inputs, same.outputs = [port], [len(sub.tensors)]
        for op in sub.operators:
            op.inputs = [len(sub.tensors) if i == port else i for i in op.inputs]
        sub.tensors.append(copy.copy(sub.tensors[port]))
        sub.operators.insert(0, same)
    file.write(old)


def wrong_prompt_mask(file):
    """Only the longest prompt loses its mask, letting it see later tokens."""
    graph = max(file.graphs, key=lambda n: wrong_files.graph_length(file, n))
    sub = file.graphs[graph]
    op = file.operators(sub, "odml.sdpa_transposed")[0]
    wrong_files._attribute(op, "is_causal", lambda _: False)
    mask = sub.tensors[op.inputs[3]]
    replace = tfl.OperatorT()
    replace.opcodeIndex = wrong_files._code(file, tfl.BuiltinOperator.LOGICAL_OR)
    replace.builtinOptionsType, replace.builtinOptions = tfl.BuiltinOptions.LogicalOrOptions, tfl.LogicalOrOptionsT()
    replace.inputs = [op.inputs[3], file.constant(sub, np.ones(mask.shape, "?"), mask.shape, mask.type)]
    replace.outputs = [len(sub.tensors)]
    sub.tensors.append(copy.copy(mask))
    sub.operators.insert(next(i for i, step in enumerate(sub.operators) if step is op), replace)
    op.inputs = op.inputs.copy()
    op.inputs[3] = replace.outputs[0]


class OldPrompt(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.plain, self.old, self.new = [self.folder / f"{name}.litertlm" for name in ("plain", "old", "new")]
        write_tiny_file(self.plain, prompts=(256, 8))

    def report(self, new):
        return test_report(self.old, new, threads=1, tell=lambda _: None, no_gpu=True)

    def test_shared_body(self):
        shared_body(self.plain, self.old)
        code, output = fast("file", self.old, self.new, "--threads", 1)
        self.assertEqual(code, PASSED, output)
        self.assertTrue(self.new.is_file())

    @mock.patch.object(check_answers, "cpu_answers", return_value=Line(True, "not asked: LiteRT-LM can not open this old file"))
    def test_the_old_text_is_read_one_token_at_a_time(self, _):
        refused(self.plain, self.old)
        Rewrite(self.old).write(self.new)
        report = self.report(self.new)
        self.assertIn(DECODE_READ, next(line["sentence"] for line in report["checks"] if line["name"] == "logits"))
        self.assertEqual(report["exit"], PASSED, report)
        self.assertEqual([line["name"] for line in report["checks"]], ["weights", "kernels", "logits", "control", "limits", "opens", "answers"])
        self.assertTrue(all(line["passed"] for line in report["checks"] if line["name"] != "opens"), report)

        for plant, line in ((wrong_files.larger_scales, "weights"), (wrong_files.norm_epsilon, "kernels"), (wrong_prompt_mask, "logits")):
            with self.subTest(fault=plant.__name__):
                edited, path = wrong_files.File(self.new), self.folder / f"{plant.__name__}.litertlm"
                plant(edited)
                edited.write(path)
                report = self.report(path)
                self.assertEqual((report["exit"], report["checks"][-1]["name"]), (FAILED, line), report)

        # An error in a new prompt is still a failure even with this old file.
        report = self.report(self.old)
        self.assertEqual(report["exit"], FAILED, report)

    def old_decode(self):
        source, fast_old = (self.folder / f"{name}.litertlm" for name in ("low", "low-fast"))
        write_tiny_file(source, prompts=(256, 8), far=-8000)
        Rewrite(source).write(fast_old)
        refused(fast_old, self.old)
        Rewrite(self.old, ["decode:attention.two_products"]).write(self.new)
        comparison = Comparison(File(self.old), File(self.new), 1)
        for line in comparison.run():
            self.assertTrue(line.passed, line.sentence)
        return comparison

    def test_limits_use_the_old_decode_scores_for_short_texts(self):
        line = low_scores(self.old_decode())
        self.assertTrue(line.passed, line.sentence)
        self.assertIn(DECODE_READ, line.sentence)
        self.assertTrue(line.details["faults_of_both_files"], line.sentence)

    def test_prompt_sweep_with_old_decode(self):
        line = low_scores(self.old_decode(), reply=True)
        self.assertTrue(line.passed, line.sentence)
        self.assertTrue(line.details["prompt_fallback"])
        self.assertTrue(any(f["part"] == "prompt" and f["text"] == "vocabulary" for f in line.details["faults_of_both_files"]))

    def test_broken_decode_leaves_the_new_file_unchecked(self):
        refused(self.plain, self.old, "decode")
        report_path = self.folder / "report.json"
        code, output = fast("file", self.old, self.new, "--threads", 1, "--json", report_path)
        self.assertEqual(code, FAILED, output)
        report = json.loads(report_path.read_text())
        unchecked = self.folder / "new.unchecked.litertlm"
        self.assertTrue(unchecked.is_file(), output)
        self.assertEqual(report["output"]["path"], str(unchecked))
        self.assertEqual((report["test"]["exit"], report["test"]["finished"]), (UNSUPPORTED, False))
        self.assertRegex(report["test"]["verdict"], r"^Not tested: the old file itself gives an error, prefill_256 from the start: .*composite_attributes")
        self.assertIn(f"uv run fast.py test {self.old} {unchecked} --gpu", output)
        self.assertNotIn(DECODE_READ, output)

    def test_answers_only_needs_the_old_file_for_a_missed_task(self):
        old, new = File(self.plain), File(self.plain)
        tasks = check_answers.ALL_TASKS.values()
        replies = dict.fromkeys(tasks, (True, "right"))
        with mock.patch.object(check_answers, "_ask", return_value=(replies, None, None)) as ask:
            line = check_answers.cpu_answers(old, new, 512, 1)
            self.assertTrue(line.passed, line.sentence)
            ask.assert_called_once_with(new.path, 512, "cpu", 1, check_answers.ALL, None)
        replies[next(iter(tasks))] = (False, "wrong")
        with mock.patch.object(check_answers, "_ask", side_effect=[(replies, None, None), (None, "Failed to allocate tensors", None)]):
            line = check_answers.cpu_answers(old, new, 512, 1)
            self.assertFalse(line.passed, line.sentence)
            self.assertIn("the old file cannot be asked on a CPU", line.sentence)


if __name__ == "__main__":
    unittest.main()
