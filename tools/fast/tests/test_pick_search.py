"""Small deterministic timing experiments."""
import os
import shlex
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast.errors import Refused
from fast.pick_search import METRICS, Expired, Move, Search
from fast.pick_time import Timer, rates


class Decisions(unittest.TestCase):
    def search(self, timer, moves, prefer=None):
        self.log = []
        search = Search((), moves, timer, prefer, tell=self.log.append)
        winners = search.run()
        self.assertLessEqual(search.count, search.maximum)
        return winners

    def test_interaction(self):
        def time_it(names):
            names = names or ()
            speed = 80 if len(names) == 2 else 105 if "a.on" in names else 104 if names else 100
            return dict(reply=speed, prompt=200)

        moves = [Move(name, ("reply",)) for name in ("b.on", "a.on")]
        self.assertEqual(self.search(time_it, moves), [("a.on",)])
        self.assertIn("a.on b.on", "\n".join(self.log))

    def test_alternation_outlier_refusal_and_second_pass(self):
        calls = []

        def time_it(names):
            calls.append(names)
            if "a.bad" in (names or ()):
                raise Refused("No kernel.")
            speed = 100 if "b.on" not in (names or ()) else 120 if "a.on" in names else 110
            return dict(reply=30 if len(calls) == 3 else speed, prompt=100)

        moves = [Move(name, ("reply",)) for name in ("a.bad", "a.on", "b.on")]
        self.assertEqual(set(self.search(time_it, moves)[0]), {"a.on", "b.on"})
        self.assertIn("No kernel.", "\n".join(self.log))
        self.assertEqual(calls[1:5], [None, (), (), None])

    def test_replacement_is_a_fallback(self):
        def rate(names):
            speed = 120 if names == ("x.first",) else 110 if names else 100
            return dict(reply=speed, prompt=100)

        moves = [Move("x.first", ("reply",)), Move("x.second", ("reply",))]
        self.assertEqual(self.search(rate, moves), [("x.first",), ("x.second",)])

    def test_preference_and_guard(self):
        def rate(names):
            return dict(reply=100, prompt=100) if not names else dict(reply=112, prompt=94 if "x.bad" in names else 100)

        moves = [Move("x.bad", METRICS), Move("x.ok", METRICS)]
        self.assertEqual(self.search(rate, moves, "prompt"), [])
        self.assertEqual(self.search(rate, moves, "reply"), [("x.ok",)])

    def test_stop_with_incumbent(self):
        def rate(names):
            if names:
                raise Expired
            return dict(reply=100 if names is None else 110, prompt=100)

        self.assertEqual(self.search(rate, [Move("a.on", ("reply",))]), [()])
        self.assertIn("time limit", "\n".join(self.log))

    def test_external(self):
        with tempfile.TemporaryDirectory() as place:
            code = 'import sys,json; print(json.dumps(dict(reply=len(sys.argv[-1]),prompt=2)))'
            args = SimpleNamespace(time_with=shlex.join([sys.executable, "-c", code]))
            timer = Timer(args, None, place, time.monotonic() + 10)
            self.assertEqual(timer("a b"), {"reply": 3, "prompt": 2})
            timer.command = [sys.executable, "-c", "raise SystemExit(7)"]
            with self.assertRaisesRegex(Refused, "code 7"):
                timer("a")
            timer.deadline = time.monotonic() + .04
            timer.command = [sys.executable, "-c", "import time; time.sleep(10)"]
            with self.assertRaises(Expired):
                timer("a")
            self.assertEqual(os.listdir(place), [])
        for bad in ("{}", "abc", "[]", '{"reply":1, "prompt":NaN}', '{"reply":false, "prompt":1}'):
            with self.assertRaises(Refused):
                rates(bad)
