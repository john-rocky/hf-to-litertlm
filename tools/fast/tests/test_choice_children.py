"""Show which workers can outlive a chooser, without using a GPU."""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).absolute()


def worker(root):
    (root / "worker").write_text(str(os.getpid()))
    for _ in range(500):
        if (root / "probe").exists():
            (root / "alive").touch()
            return
        time.sleep(.02)


def launch(root, case, *words):
    (root / "launcher").write_text(str(os.getpid()))
    if case == "hung":
        worker(root)
    else:
        subprocess.run([sys.executable, "-B", HERE, root, "worker"])


def parent(root, case):
    from fast import choose_steps

    actual = choose_steps._own_process

    @contextmanager
    def cut(command, **options):
        with actual(command, **options) as process:
            for _ in range(500):
                if (root / "worker").exists():
                    if case == "caught":
                        raise KeyboardInterrupt
                    os._exit(33)
                time.sleep(.02)
            yield process

    cpu = ["--cpu"] if case in ("cpu", "caught") else []
    command = [sys.executable, "-B", HERE, root, "launch", case]
    with patch.object(choose_steps, "_own_process", cut), patch.object(choose_steps, "program", return_value=command):
        with choose_steps.working(root / "work", {}) as work:
            work.step("test", ["ask", "stand-in", "OUTPUT", *cpu])


@unittest.skipUnless(os.name == "posix", "uses SIGKILL")
class Orphans(unittest.TestCase):
    def exercise(self, case):
        from fast import choose_steps
        from fast.errors import Unusable

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        result = subprocess.run([sys.executable, "-B", HERE, root, "parent", case], timeout=20)
        self.assertEqual(result.returncode, 33)
        if case == "oom":
            os.kill(int((root / "launcher").read_text()), signal.SIGKILL)
            time.sleep(.1)
        try:
            with choose_steps.working(root / "work", {}):
                locked = False
        except Unusable as error:
            self.assertIn("Another run", str(error))
            locked = True
        (root / "probe").touch()
        for _ in range(100):
            if (root / "alive").exists():
                break
            time.sleep(.02)
        self.assertTrue((root / "alive").exists())
        self.assertFalse(locked)

    def test_hung(self):
        self.exercise("hung")

    def test_old_workers(self):
        for case in ("cpu", "oom", "caught"):
            with self.subTest(case=case):
                self.exercise(case)


if __name__ == "__main__":
    root, role, *args = sys.argv[1:]
    try:
        {"worker": worker, "launch": launch, "parent": parent}[role](Path(root), *args)
    except KeyboardInterrupt:
        sys.exit(33)
