"""A decoder can use both attention operators with the same cache."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from fast import forms
from fast.decoder import write_graph
from fast.old_graph import Model
from fast.container import Source
from fast.record import Config
from fast.rewrite import without_precision


class Ratios(unittest.TestCase):
    def test_layers(self):
        one, product = "odml.sdpa_transposed", "odml.runtime_bmm"
        for keys, heads in ((1, (8, 16)), (2, (4, 32)), (2, (4, 8)), (2, (6, 8)), (1, (2, 32))):
            c = Config(2, 64, heads[0], keys, 16, 96, 128, 80, 10000., 1e-6, heads_per_layer=heads)
            for path in ("webgpu", "metal", "opencl", "cpu"):
                with self.subTest(heads=heads, path=path):
                    form, _ = forms.choose(c, "", 4, path)
                    graph = Model(Source(write_graph(c, without_precision(form), [16]))).signature("decode").graph
                    found = [o.kind for o in graph.operators if o.kind in (one, product)]
                    want = []
                    for queries in heads:
                        products = path == "cpu" or (path in ("webgpu", "metal") and queries >= 4 * keys)
                        want.extend([product, product] if products else [one])
                    self.assertEqual(found, want)
                    if want == [one, one]:
                        self.assertEqual(form["decode"]["attention"], "one_operator")

    def test_file(self):
        from fast.check_file import File
        from fast.check_model import AgainstTheOriginal
        from fast.read_hf import read_model
        from fast.read_lm import read
        from tests.laguna_model import checkpoint
        from tests.test_original import run_model

        with TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "mixed.litertlm"
            checkpoint(folder, window_heads=8)
            code, told = run_model(folder, path, "--bits", 8, "--context", 128, "--threads", 1)
            self.assertEqual(code, 0, told)
            self.assertEqual(read(path).config.heads_per_layer, (4, 8, 8, 8, 4))
            for line in AgainstTheOriginal(File(path), read_model(folder, 128), 1).run():
                self.assertTrue(line.passed, line.sentence)
