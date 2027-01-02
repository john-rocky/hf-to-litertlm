"""Use stand-ins to check the order and lifetime of the three slow checks."""
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

from fast import check, check_answers, check_file, check_opens, check_weights, interrupted, parallel
from fast.check_file import Line

GRAPHS = ("kernels", "logits", "control", "limits")
LATER = ("opens", "answers")
GOOD = Line(True, "ok")
GIB = 1 << 30


def wait_for(folder, names):
    files = [Path(folder, name) for name in names]
    until = time.monotonic() + 10
    while not all(file.exists() and file.stat().st_size for file in files):
        if time.monotonic() >= until:
            raise TimeoutError(files)
        time.sleep(.02)


def held(folder, fail):
    def child(name):
        code = ("import os, signal, sys, time; from pathlib import Path; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(20)")
        with check._own_process([sys.executable, "-c", code, str(Path(folder, name))]) as process:
            process.wait()
        return GOOD

    def graphs():
        wait_for(folder, LATER)
        if not fail:
            child("kernels")
        yield "kernels", Line(False, "graph failed")

    return check._side_by_side(graphs(), lambda: child("opens"), lambda: child("answers"))


class SideBySide(unittest.TestCase):
    def test_order_and_streaming(self):
        opened, answered, released = (threading.Event() for _ in range(3))

        def graphs():
            yield "kernels", GOOD
            self.assertTrue(released.wait(5) and opened.wait(5))
            yield from ((name, GOOD) for name in GRAPHS[1:])

        def opens():
            self.assertTrue(answered.wait(5))
            opened.set()
            return GOOD

        def answers():
            answered.set()
            return GOOD

        with closing(check._side_by_side(graphs(), opens, answers)) as lines:
            self.assertEqual(next(lines), ("kernels", GOOD))
            released.set()
            self.assertEqual([name for name, _ in lines], [*GRAPHS[1:], *LATER])

    def assert_gone(self, folder, names):
        for name in names:
            pid = int(Path(folder, name).read_text())
            with self.assertRaises(ProcessLookupError, msg=f"{name} process {pid} survived"):
                os.kill(pid, 0)

    @unittest.skipUnless(os.name == "posix", "requires POSIX process signals")
    def test_failure_ends_children(self):
        with tempfile.TemporaryDirectory() as folder:
            with closing(held(folder, True)) as lines:
                self.assertEqual(next(lines), ("kernels", Line(False, "graph failed")))
            self.assert_gone(folder, LATER)

    @unittest.skipUnless(os.name == "posix", "requires sending SIGINT to the runner")
    def test_interrupt_ends_children(self):
        with tempfile.TemporaryDirectory() as folder, check._own_process(
            [sys.executable, "-m", "tests.test_side_by_side", folder],
        ) as process:
            names = ("kernels", *LATER)
            wait_for(folder, names)
            process.send_signal(signal.SIGINT)
            self.assertEqual(process.wait(timeout=15), 128 + signal.SIGINT)
            self.assert_gone(folder, names)

    def test_serial_with_little_or_unknown_memory_or_one_thread(self):
        file = mock.Mock(path="model", bytes=b"x", only_on_a_gpu=False, half_products=False, **{"decoder.slots.return_value": 32, "decoder.signatures": {}})
        with (
            mock.patch.object(check_file, "layers"),
            mock.patch.object(check_weights, "compare_weights", return_value=GOOD),
            mock.patch.object(check, "_pictures", return_value=None),
            mock.patch.object(check, "_media", return_value=None),
            mock.patch.object(check, "run_lines", return_value=[(n, GOOD) for n in GRAPHS]) as graphs,
            mock.patch.object(check_opens, "check_opens", return_value=GOOD) as opens,
            mock.patch.object(check_answers, "cpu_answers", return_value=GOOD) as answers,
        ):
            for free, threads in (((8 * GIB) + 11, 6), (None, 6), (9 * GIB, 1)):
                with self.subTest(free=free, threads=threads), mock.patch.object(parallel, "available", return_value=free):
                    opens.reset_mock()
                    answers.reset_mock()
                    lines = check._lines(file, file, False, threads)
                    self.assertEqual([next(lines)[0] for _ in range(5)], ["weights", *GRAPHS])
                    self.assertEqual((graphs.call_args.args[-1], graphs.call_args.kwargs), (threads, {}))
                    opens.assert_not_called()
                    answers.assert_not_called()
                    self.assertEqual([name for name, _ in lines], list(LATER))


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)  # a shell starts its background commands with this signal ignored
    interrupted.listen()
    list(held(sys.argv[1], False))
