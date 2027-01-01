"""The proof of a long prompt on several cores: it says what one core says, and it ends whatever happens to a worker. Small random models, no download."""
import io
import os
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import test_recurrent  # noqa: E402

from fast import padded, parallel, progress, read_lm  # noqa: E402
from fast.errors import Differs, Refused  # noqa: E402
from fast.plans import plan_for  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.rewrite import BLOCK, Rewrite  # noqa: E402


class Workers(unittest.TestCase):
    setUp, write = test_recurrent.Recurrent.setUp, test_recurrent.Recurrent.write

    def test_parallel_proof(self):
        self.write()
        with mock.patch.object(parallel, "workers", return_value=1):
            expected = plan_for(self.old, [BLOCK]).report()["graph_checks"]
        log, follow = self.old.with_suffix(".calls"), padded._follow

        def record(*args, **more):
            with log.open("a") as out:
                print(args[0].name, args[8], file=out)
            return follow(*args, **more)

        with mock.patch.multiple(parallel, workers=lambda *_: 3, SPLIT=2), mock.patch.object(padded, "_follow", record):
            found = plan_for(self.old, [BLOCK]).report()["graph_checks"]
        self.assertEqual(found, expected)
        calls = log.read_text().splitlines()
        for n in (2, 5):
            for half, least in ((False, 2), (True, 1)):  # the old graph is not run in 16 bits
                self.assertGreaterEqual(calls.count(f"prefill_{n} {half}"), least)

    def test_parallel_refusal(self):
        self.write("late")
        for count in (1, 3):
            with mock.patch.multiple(parallel, workers=lambda *_: count, SPLIT=2), self.assertRaises(Refused) as refused:
                read(self.old).prove()
            if count == 1:
                why = str(refused.exception)
            else:
                self.assertEqual(str(refused.exception), why)

    def test_parallel_order(self):
        def fail(n, part):
            raise Differs(f"fault in {n}", n / 10)

        with self.assertRaisesRegex(Differs, "fault in 2") as refused:
            parallel.prompts([2, 5], fail, 3)
        self.assertEqual(refused.exception.difference, .2)

        def stop(n, part):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            parallel.prompts([2, 5], stop, 3)

    def test_killed_worker(self):
        """Nothing is wrong with a file when the system ends a worker, as it does where the memory is short."""
        here = os.getpid()

        def proof(n, part):
            if os.getpid() != here:
                os._exit(9)
            return n

        self.assertEqual(parallel.prompts([2, 5], proof, 3), [2, 5])

    def ends(self, body):
        """What a program prints that has the signals of the command and then runs `body`. It has to end by itself."""
        code = f"import errno, os, signal, sys\nsys.path.insert(0, {str(HERE.parent)!r})\nfrom fast import interrupted, parallel\ninterrupted.listen()\n"
        found = subprocess.run([sys.executable, "-B", "-c", code + body], capture_output=True, text=True, timeout=30)
        self.assertEqual(found.returncode, 0, found.stderr)
        return found.stdout.strip()

    @unittest.skipUnless(sys.platform == "linux", "one process elsewhere")
    def test_one_worker_is_killed(self):
        """Where the memory is short, the system ends one worker while the others compute. Those have to end too, or the command waits for ever."""
        self.assertEqual(self.ends("""
here = os.getpid()
def proof(n, part):
    if os.getpid() != here:
        if n == 2:
            os.kill(os.getpid(), signal.SIGKILL)
        sum(range(1 << 25))  # one long step, as a product of matrices is: a signal waits for its end
    return n
print(parallel.prompts([2, 5, 7], proof, 5), flush=True)
"""), "[2, 5, 7]")

    @unittest.skipUnless(sys.platform == "linux", "one process elsewhere")
    def test_workers_that_can_not_start(self):
        """With a limit on processes only some of them start. The proof goes on in one process, and the program has to end as well."""
        self.assertEqual(self.ends("""
fork, calls = os.fork, []
def few():
    calls.append(1)
    if len(calls) > 2:
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
    return fork()
os.fork = few
print(parallel.prompts([2, 5, 7], lambda n, part: n, 5), len(calls), flush=True)
"""), "[2, 5, 7] 3")

    @unittest.skipUnless(sys.platform == "linux", "one process elsewhere")
    def test_interrupted_worker_startup(self):
        import multiprocessing

        process = multiprocessing.get_context("fork").Process
        start = process.start
        for error in (MemoryError(), SystemExit(130)):
            started = []

            def limited(child):
                if started:
                    raise error
                start(child)
                started.append(child)

            with self.subTest(error=error), mock.patch.object(process, "start", limited):
                try:
                    with self.assertRaises(type(error)):
                        parallel._submit(3, [2, 5], lambda n, part: n)
                    child, = started
                    child.join(2)
                    self.assertFalse(child.is_alive())
                finally:
                    for child in started:
                        if child.is_alive():
                            child.kill()
                            child.join()

    def test_no_memory_and_no_semaphores(self):
        """Neither a worker that gets no memory nor a system without semaphores for processes says anything about the file."""
        here = os.getpid()

        def proof(n, part):
            if os.getpid() != here:
                raise MemoryError
            return n

        self.assertEqual(parallel.prompts([2, 5], proof, 3), [2, 5])
        with mock.patch.object(parallel, "_submit", side_effect=ImportError):
            self.assertEqual(parallel.prompts([2, 5], proof, 3), [2, 5])

    def test_trial_sizes(self):
        def proof(n, part):
            if part is None:
                return 3
            return (1 if n == 64 or part == "start" else 2), 1 if part == "start" else 2

        # If all three runs settle on the same size, take their largest gap.
        # Different sizes must go back to a single trial of all three together.
        self.assertEqual(parallel.prompts([64, 128], proof, 3), [2, 3] if sys.platform == "linux" else [3, 3])

    def test_trial_cache(self):
        def proof(old):
            trial = old._short_model({64: read_lm.Unsure(53)})
            prompt = trial.signature("prefill_5")
            return read_lm.prove(prompt, replace(old.config, cache=53), *old.stand_ins(), 3)

        self.write()
        self.assertLess(proof(read(self.old)), 1e-11)
        self.write("states")
        with self.assertRaises(Refused):
            proof(read(self.old))

    def test_worker_progress(self):
        def report(n, part):
            progress.part(f"prefill_{n}")
            progress.place(3, 5)
            time.sleep(.6)
            return os.getpid()

        with redirect_stderr(io.StringIO()) as out, mock.patch.object(progress, "FIRST", .1), progress.told(.05):
            progress.step("running a prompt")
            pid, = parallel.prompts([5], report, 3)
            self.assertIn("prefill_5, operator 3 of 5", out.getvalue())
        if sys.platform == "linux":
            self.assertNotEqual(pid, os.getpid())

    def test_worker_count(self):
        c = mock.Mock(linear_heads=16, conv_layers=range(18), linear_value=128, channels=6144)
        with mock.patch.object(parallel.os, "sched_getaffinity", create=True) as cores, mock.patch.object(parallel, "available", return_value=None):
            cores.return_value = {0}
            self.assertEqual(parallel.workers(c, 1024), 1)
            cores.return_value = set(range(24))
            self.assertLessEqual(parallel.workers(c, 1024), 8)
            with mock.patch.object(parallel.sys, "platform", "darwin"):
                self.assertEqual(parallel.workers(c, 1024), 1)
            self.assertEqual(parallel.workers(c, 1), 1)
            c.linear_heads = 0
            self.assertEqual(parallel.workers(c, 1024), 1)

    def test_workers_and_memory(self):
        """Each worker holds arrays of its own: there are fewer of them where little memory is left, and the report counts them all."""
        c = mock.Mock(channels=6144, cache=4096)
        with mock.patch.object(parallel, "cores", return_value=8), mock.patch.object(parallel, "available") as available, \
                mock.patch("fast.lengths.short_cache", return_value={4096: 64}):
            for free, count in ((None, 8), (64e9, 8), (4e9, 3), (1e9, 1)):
                available.return_value = free
                self.assertEqual(parallel.workers(c, 1024), count)
        self.write()
        plan = Rewrite(self.old, [BLOCK])
        with mock.patch.object(parallel, "memory", return_value=10**9), mock.patch.object(parallel, "workers") as workers:
            workers.return_value = 1
            alone = plan.own_memory()
            workers.return_value = 8
            self.assertEqual(plan.own_memory() - alone, 6 * 10**9)


if __name__ == "__main__":
    unittest.main()
