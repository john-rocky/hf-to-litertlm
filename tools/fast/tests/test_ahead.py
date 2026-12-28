"""Work that goes on at the same time (fast/cores.py).

    python -m unittest tests.test_ahead        or        python tests/test_ahead.py"""
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event, Lock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast.cores import Cores, Ended, ahead, several  # noqa: E402
from fast.errors import Unusable  # noqa: E402


class Ahead(unittest.TestCase):
    """The next layer is read while the matrices of this one are rounded."""

    class Items(list):
        def __init__(self, *items, fault=None):
            super().__init__(items)
            self.unwanted, self.fault, self.asked = Event(), fault, 0

        def __iter__(self):
            for x in list.__iter__(self):
                self.asked += 1
                yield x
            if self.fault:
                raise self.fault

    def test_the_same_items_in_the_same_order(self):
        self.assertEqual(list(ahead(self.Items(*"abcdefg"))), list("abcdefg"))
        self.assertEqual(list(ahead(self.Items())), [])

    def test_a_fault_reaches_the_caller_behind_what_was_made(self):
        found = []
        with self.assertRaisesRegex(Unusable, "no such file"):
            for x in ahead(self.Items("a", "b", fault=Unusable("no such file"))):
                found.append(x)
        self.assertEqual(found, ["a", "b"])

    def test_a_caller_that_leaves_early(self):
        items = self.Items(*range(100))
        with closing(ahead(items, room=2)) as ready:
            self.assertEqual(next(ready), 0)
        self.assertTrue(items.unwanted.is_set())
        self.assertLessEqual(items.asked, 5)


class Several(unittest.TestCase):
    """Groups of matrices are rounded at the same time, and their results come in the order of the groups."""

    def test_the_order_stays(self):
        stopped = []
        self.assertEqual(list(several(range(12), lambda n: (time.sleep(0.01 * (n % 3)), n)[1], 4, lambda: stopped.append(1))), list(range(12)))
        self.assertEqual(stopped, [])

    def test_a_fault_ends_the_others(self):
        stopped, done = [], []

        def work(n):
            if n == 2:
                raise Unusable("too large for the chosen scales")
            done.append(n)
            return n

        found = []
        with self.assertRaisesRegex(Unusable, "too large"):
            for n in several(iter(range(100)), work, 3, lambda: stopped.append(1)):
                found.append(n)
        self.assertEqual((found, stopped), ([0, 1], [1]))
        self.assertLess(len(done), 12)

    def test_a_fault_is_told_while_the_next_item_is_not_there(self):
        asked, told, seen = Event(), Event(), []

        def items():
            yield 1
            asked.set()
            seen.append(told.wait(20))
            raise Ended("The command is about to end.")

        def work(n):
            asked.wait(20)
            raise Unusable("too large for the chosen scales")

        with self.assertRaisesRegex(Unusable, "too large"):
            list(several(items(), work, 3, told.set))
        self.assertEqual(seen, [True])

    def test_a_caller_that_leaves_early(self):
        stopped = []
        with closing(several(range(100), lambda n: n, 3, lambda: stopped.append(1))) as found:
            self.assertEqual(next(found), 0)
        self.assertEqual(stopped, [1])


class OnCores(unittest.TestCase):
    def test_never_more_than_the_cores(self):
        """Two pools with many workers share three cores."""
        cores, now, most, lock = Cores(3), [0], [0], Lock()

        def work(n):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(0.002)
            with lock:
                now[0] -= 1
            return n

        with ThreadPoolExecutor(8) as one, ThreadPoolExecutor(8) as other, ThreadPoolExecutor(2) as callers:
            results = [callers.submit(lambda pool=pool: list(cores.of(pool).map(work, range(40)))) for pool in (one, other)]
            self.assertEqual([r.result() for r in results], [list(range(40))] * 2)
        self.assertEqual(most, [3])

    def test_a_fault_gives_its_core_back(self):
        cores = Cores(1)

        def work(n):
            raise Unusable("no such file")

        with ThreadPoolExecutor(1) as pool:
            for _ in range(3):
                with self.assertRaisesRegex(Unusable, "no such file"):
                    list(cores.of(pool).map(work, [1]))
            self.assertEqual(list(cores.of(pool).map(abs, [-1, 2])), [1, 2])


if __name__ == "__main__":
    unittest.main()
