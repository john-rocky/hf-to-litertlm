"""Verdicts for the individual checks and for the file as a whole."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import check, check_answers, check_original, check_written, parallel
from fast.check_file import Line
from fast.check_stopped import NotFinished
from fast.names import waiting_name
from fast.new_file import named_by_result
from tests import tiny_file
from tests.test_original import Folder


def write_report(new, name, line):
    """What the command model reports and names when one line of its test ends like this."""
    a = SimpleNamespace(no_test=False, no_sums=False, bits=4, threads=1, path=None, no_gpu=True, new=new, gpu=False)
    clock = SimpleNamespace(parts={name: 0, "opens": 0}, stop=lambda name: None)
    original = SimpleNamespace(kind="llama", folder=None, config=SimpleNamespace(parts=(), channels_apart=False))
    output, report = {}, {"form": {"decode": {}}}
    Path(waiting_name(new)).touch()
    with (named_by_result(new, output),
          patch.object(check_written, "compare", return_value={"before": {"matrices": 1}, "same": True}),
          patch.object(check_written, "checks", return_value=[(name, line)]),
          patch.object(check_written, "opens_alone", return_value=Line(True, ""))):
        output["passed"] = check_written.test(a, waiting_name(new), {}, None, original, report, clock, False, graph=None)
    return report["test"], output["path"]


class Repairs(Folder):
    def setUp(self):
        super().setUp()
        self.old, self.new = (self.folder / name for name in ("old.litertlm", "new.litertlm"))

    def test_stopped_answers(self):
        with patch.object(check_answers, "answers", side_effect=NotFinished("no time")):
            line = check_original.judge_answers(self.new, 1)
        report, path = write_report(self.new, "answers", line)
        self.assertFalse(line.details["finished"])
        self.assertEqual(path, waiting_name(self.new))
        self.assertFalse(report["passed"])

    def test_inconclusive(self):
        line = Line(None, "too few correct answers", {"shown": False, "status": "inconclusive"})
        written, _ = write_report(self.new, "sums", line)
        tiny_file.write_tiny_file(self.old)
        tiny_file.write_tiny_file(self.new)
        with patch.object(check, "_lines", return_value=[("sums", line)]):
            tested = check.test_report(self.old, self.new, threads=1, no_gpu=True, tell=lambda _: None)
        for report in (written, tested):
            self.assertEqual(report["inconclusive"], ["sums"])
            self.assertIsNone(report["checks"][0]["passed"])

    def test_context(self):
        from fast.record import LinearConfig

        c = LinearConfig(layers=2, hidden=64, heads=8, kv_heads=2, head_dim=16, ffn=96, vocab=259,
                         cache=32768, theta=1e4, norm_eps=1e-6, conv_layers=(0,), conv_length=4,
                         linear_heads=128, linear_keys=128, linear_value=128)
        free = replace(c, cache=32704)
        self.assertGreater(parallel.memory(c, 1024), parallel.memory(free, 1024))
        with patch.object(parallel, "available", return_value=16 << 30), patch.object(parallel, "cores", return_value=8):
            self.assertLess(parallel.workers(c, 1024), parallel.workers(free, 1024))
        advice = parallel.advice(c, 1024)
        for word in ("32704", "ten times", "GB"):
            self.assertIn(word, advice)
        self.assertFalse(parallel.advice(free, 1024))
        self.assertEqual(c.cache, 32768)
