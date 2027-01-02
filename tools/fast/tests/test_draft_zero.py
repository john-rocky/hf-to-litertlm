"""Looped prompt counts and recognition of a token-based graph."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fast import check_drafts, pack, pass_file, pass_graph, pass_proof, quantize, read_hf
from fast.check_file import File
from fast.errors import Differs
from fast.prove import Weights
from tests import test_draft_turns as turns
from tests.draft_fixture import command
from tests.test_original import write_original


class Zero(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_middle(self):
        p = turns.session(*turns.looped(self.folder))
        self.assertEqual([p.tokens[i] for i in (0, 5, 10)], [0, 0, 0])
        p.tokens = [124, 0, 97, 92, 100, 66, 17, 107, 58, 64, 48, 70]
        p.one(p.prompt, 0)
        p.one("decode", 11)

    def test_nonzero_padding(self):
        p = turns.session(*turns.looped(self.folder))
        p.one("prefill_4", 0, piece=1)
        p.one(p.prompt, 1)
        p.one("decode", 11)

    def test_plain_proof(self):
        original = read_hf.read_model(write_original(self.folder, "dory2"), 96)
        weights = Weights({k: w.shape for k, w in (original.weights | original.vectors).items()})
        c = original.config
        with self.assertRaises(Differs):
            pass_proof.prove(pass_graph.write(c, [16], legacy=True), c, weights)
        self.assertLess(pass_proof.prove(pass_graph.write(c, [16]), c, weights), 3e-6)

    def test_reader(self):
        original = read_hf.read_model(write_original(self.folder, "dory2"), 96)
        items = dict(model_type="tf_lite_prefill_decode", model_passes="2")
        pool = self.enterContext(ThreadPoolExecutor(1))
        weights = dict(quantize.rounded(original.weights, 4, pool)) | original.vectors
        for legacy in (False, True):
            path = self.folder / f"{legacy}.litertlm"
            graph = pass_graph.write(original.config, [16], legacy=legacy)
            pack.write_file(path, graph, weights, [], items=items)
            file = File(path)
            language = pass_file.Language(file)
            self.assertEqual(language.legacy, legacy)
            check_drafts.check_looped(file, language)
        out = self.folder / "out.litertlm"
        for args in (("look", path), ("file", path, out, "--no-test"), ("test", path, path, "--threads", 1, "--no-gpu")):
            with self.subTest(command=args[0]):
                result = command(self.folder, *args)
                self.assertIn(pass_file.LEGACY, result.stdout + result.stderr)
                if args[0] != "test":
                    self.assertEqual(result.returncode, 0, result.stderr)
        result = command(self.folder, "file", path, out, "--context", "open")
        self.assertEqual(result.returncode, 1, result)
        self.assertEqual((result.stdout + result.stderr).strip(), "--context open cannot be used with Dory 2. For another room, run model on the original checkpoint with --context N.")
        self.assertFalse(out.exists())
