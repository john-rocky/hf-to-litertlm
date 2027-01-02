"""Small files through the real planner, binder, proof and file writer."""
import errno
import io
import math
import runpy
import shlex
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import test_experts
from tiny_file import write_tiny_file
from fast import forms, rewrite, pick
from fast.container import Container
from fast.errors import Refused, Unusable
from fast.read_lm import OldFile, read
from fast.report import weights_hash
from fast.pick_search import Move
from fast.pick_time import Timer

COMMAND = runpy.run_path(str(HERE.parent / "fast.py"))


def cli(*words):
    with patch.object(sys, "argv", ["fast.py", *map(str, words)]):
        a = COMMAND["arguments"]().parse_args()
        return a.run(a)


class Files(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.old = self.folder / "before plan.litertlm"
        self.new = self.folder / "after plan.litertlm"
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_allowed(self):
        def available(*also):
            return {move.name for group in pick.names_from(forms.load(), also) for move in group}

        for name in ("head.int4", "products.fp16", "activations.fp16", "activations.fp16_fp32_accum"):
            self.assertNotIn(name, available())
            self.assertIn(name, available(name))
        self.assertIn("decode:attention.two_products", available())
        self.assertIn("prompt:attention.two_products", available())

    def test_expert_tables_and_outside_weights_never_move(self):
        with patch("tiny_file._Decoder", test_experts.Decoder):
            write_tiny_file(self.old, layers=3, hidden=64, prompts=(8,), cache=128, first=False)
        with patch.object(sys, "argv", ["fast.py", "pick", str(self.old), str(self.new), "--path", "cpu"]):
            a = COMMAND["arguments"]().parse_args()
        trials = pick.Trials(a, self.folder, None, math.inf)
        groups = [[Move("attention.rows", ("reply",))], [Move("prompt:rotation.written", ("prompt",))]]
        with patch.object(rewrite, "prove_graph", side_effect=AssertionError), patch.object(pick, "names_from", return_value=groups):
            trials.candidates()
        c = trials.carrier
        self.assertGreater(c.weights.size, 0)
        self.assertGreater(c.tables.size, 0)
        self.assertGreaterEqual(len(trials.cache), 3)
        initial = c.path.read_bytes()[c.tables.begin:]
        want = weights_hash(trials.old.matrices)
        identity = c.path.stat().st_ino
        for names, compressed in trials.cache.items():
            path = c.install(zlib.decompress(compressed))
            self.assertEqual(path.stat().st_ino, identity)
            self.assertEqual(path.read_bytes()[c.tables.begin:], initial)
            self.assertEqual(weights_hash(read(path).matrices), want, names)
            self.assertEqual(Container(path).system["made_with"].count("--form"), len(names))

    def test_refusal_proof_and_reproduction(self):
        write_tiny_file(self.old, layers=1, cache=256, prompts=(8,))
        before = self.old.read_bytes()
        proofs = []
        prove = OldFile.prove
        check = rewrite.prove_graph

        def proof(old):
            proofs.append(old.container.source.name)
            return prove(old)

        def timing(timer, path):
            note = Container(path).system.get("made_with", "")
            if "rotation.written" in note:
                raise Refused("The kernel stopped.")
            if "attention.rows" in note:
                return dict(reply=130, prompt=100)
            return dict(reply=110 if note else 100, prompt=100)

        def final(*args, **kwargs):
            if not attempts:
                attempts.append(True)
                raise Refused("This proof failed.")
            return check(*args, **kwargs)

        attempts = []
        groups = [[Move(name, ("reply",))] for name in ("attention.rows", "decode:rotation.written")]
        with (patch.object(pick, "names_from", return_value=groups), patch.object(Timer, "__call__", timing),
              patch.object(OldFile, "prove", proof), patch.object(rewrite, "prove_graph", final),
              patch("fast.plans.Whole.test", return_value=True) as test):
            self.assertEqual(cli("pick", self.old, self.new, "--path", "cpu"), 0)
            self.assertEqual(proofs, [str(self.old)])
            self.assertEqual(test.call_count, 1)
        log = self.output.getvalue()
        self.assertIn("The kernel stopped.", log)
        self.assertIn("This proof failed.", log)
        words = shlex.split(log.strip().splitlines()[-1])
        self.assertEqual(words[:4], ["uv", "run", "fast.py", "file"])
        self.assertEqual(self.old.read_bytes(), before)
        expected = self.new.read_bytes()
        self.new.unlink()
        with patch("fast.plans.Whole.test", return_value=True):
            self.assertEqual(cli(*words[3:]), 0)
        self.assertEqual(self.new.read_bytes(), expected)
        self.assertEqual(set(self.folder.iterdir()), {self.old, self.new})

    def test_reproduce_with_32_bits(self):
        from tests.test_command_forms import cli as run
        from tests.test_precision import changed

        source = self.folder / "source.litertlm"
        write_tiny_file(source, layers=1, cache=256, prompts=(8,))
        changed(source, self.old, lambda *_: False, "fp32")
        with (patch.object(pick, "names_from", return_value=[]), patch.object(pick.Search, "run", return_value=[()]),
              patch("fast.plans.Whole.test", return_value=True)):
            self.assertEqual(cli("pick", self.old, self.new), 0)
            words = shlex.split(self.output.getvalue().strip().splitlines()[-1])
            expected = self.new.read_bytes()
            self.new.unlink()
            run(*words[3:])
            self.assertEqual(self.new.read_bytes(), expected)

    def test_interruption(self):
        write_tiny_file(self.old, layers=1, cache=256, prompts=(8,))
        before = self.old.read_bytes()
        with (patch.object(pick, "names_from", return_value=[]),
              patch.object(Timer, "__call__", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt)):
            cli("pick", self.old, self.new, "--path", "cpu")
        self.assertEqual(self.old.read_bytes(), before)
        self.assertEqual(list(self.folder.iterdir()), [self.old])

    def test_full_disk_during_publication(self):
        write_tiny_file(self.old, layers=1, cache=256, prompts=(8,))
        before = self.old.read_bytes()

        def speed(timer, path):
            return dict(reply=100 if Path(path) == self.old else 120, prompt=100)

        def partial(plan, path, origin):
            Path(path).write_bytes(b"partial")
            raise OSError(errno.ENOSPC, "No space left on device")

        with (patch.object(pick, "names_from", return_value=[]),
              patch.object(Timer, "__call__", speed), patch("fast.plans.Whole.write", partial),
              self.assertRaisesRegex(Unusable, "No space left")):
            cli("pick", self.old, self.new, "--path", "cpu")
        self.assertEqual(self.old.read_bytes(), before)
        self.assertEqual(list(self.folder.iterdir()), [self.old])
