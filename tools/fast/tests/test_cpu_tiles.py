"""Small memory budgets, partial expert rows and two-dimensional score tiles."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_texts, cpu_budget, parallel, read_hf, tiles
from fast.hf_config import TYPES
from fast.check_scores import Scores, score
from fast.check_stopped import NotFinished
from fast.expert_tiles import Columns
from fast.expert_weights import Bank, Tables
from fast.record import ExpertConfig, Mixture
from test_original import Folder, run_model, write_original


class Memory(Folder):
    def test_text_batches(self):
        original = read_hf.read_model(write_original(self.folder, "llama"), 256)
        bank = original.weights
        texts = [np.arange(n) % 128 for n in (141, 130, 116, 72, 81)]
        counts = []

        def rows(name):
            self.assertNotEqual(name, "head")
            return bank[name].rows(0, bank[name].shape[0])

        def head(start, n):
            counts.append(n)
            return bank["head"].rows(start, n)

        rows.head = head
        embed = bank["embed"].rows(0, 128)
        with ThreadPoolExecutor(1) as pool:
            def read():
                return check_texts.chances(original, rows, lambda ids: embed[ids], texts, pool,
                                           lambda _: None, answers=[(17, 26), (24, 39)])
            whole = read()
            counts.clear()
            token = tiles.current.set(tiles.Tiles(16384, 1))
            try:
                parts = read()
            finally:
                tiles.current.reset(token)
        self.assertEqual(counts, [64, 64, 64, 64])
        self.assertEqual(list(map(len, parts)), [140, 129, 115, 9, 15])
        for a, b in zip(whole[:3], parts[:3], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-4)
        self.assertEqual(whole[3:], parts[3:])

    def test_sizes_from_settings(self):
        for kind in TYPES:
            with self.subTest(kind=kind):
                settings = read_hf.read_settings(write_original(self.folder, kind), 256)
                plan = cpu_budget.Plan(settings[2], [16])
                _, details = plan.fit(1, None)
                self.assertGreater(details["scale_bytes"], 0)
                self.assertIn("proof", details["stages"])

    def test_stop_before_graph(self):
        write_original(self.folder, "llama")
        path = self.folder / "result.litertlm"
        with (patch.object(parallel, "available", return_value=1), patch("fast.model.write_graph") as graph,
              patch("fast.find_model.Source.get_weights") as weights, patch("fast.metadata.describe") as describe,
              self.assertRaisesRegex(NotFinished, "GB")):
            run_model(self.folder, path, "--threads", 1, "--bits", 8)
        graph.assert_not_called()
        describe.assert_not_called()
        weights.assert_not_called()
        self.assertFalse(path.exists())

    def test_reduce_workers_and_rows(self):
        c = ExpertConfig(48, 4096, 32, 4, 128, 8192, 150000, 2048, 10000., 1e-6,
                         expert_layers=tuple(range(48)), mixture=Mixture(128, 4, 2048, bits=4, block=32))
        plan = cpu_budget.Plan(c, [16], text=True, mixed=True)
        wide, initial = plan.fit(4, None)
        self.assertEqual(initial["bank_bytes"], 576 << 20)
        self.assertLess(initial["bank_tile_bytes"], initial["bank_bytes"])
        self.assertGreater(initial["scale_bytes"], 150000 * 4)
        self.assertIn("weights", initial["stages"])
        self.assertIn("logits", initial["stages"])
        self.assertIn("scores", initial["stages"])
        least = max(plan.peaks(tiles.Tiles(32768, 1)).values())
        narrow, small = plan.fit(4, least)
        self.assertEqual(narrow.workers, 1)
        self.assertLess(narrow.bytes, wide.bytes)
        self.assertLessEqual(small["peak_bytes"], least)
        with self.assertRaisesRegex(NotFinished, "GB"):
            plan.fit(1, least - 1)

    def test_context_is_restored(self):
        c = ExpertConfig(2, 64, 4, 2, 16, 96, 512, 256, 10000., 1e-6)
        with patch.object(parallel, "available", return_value=1), self.assertRaisesRegex(NotFinished, "GB"):
            with cpu_budget.checking(c, [16], 1, False, False, False):
                self.fail("No space for a worker")
        self.assertEqual(tiles.current.get(), tiles.Tiles())


class Pieces(unittest.TestCase):
    def test_shared_rows_and_columns(self):
        rng = np.random.default_rng(128)

        def weight(shape):
            x = rng.normal(size=shape).astype("f4")
            return SimpleNamespace(name="part", shape=shape, path="", offset=0, rows=lambda i, n: x[i:i+n])

        m = Mixture(4, 2, 32, bits=8, inside=2)
        with ThreadPoolExecutor(1) as pool:
            for part, shape, shared in (("up", (32, 64), (64, 64)), ("down", (64, 32), (64, 64))):
                bank = Bank([weight(shape) for _ in range(4)])
                cache = Tables(m, pool, 1)
                pair = cache.tables("0.expert_" + part, bank, weight(shared))
                expected = [bytes(w.codes(0, w.shape[0])) for w in pair.values()]
                cache.clear()
                cache.limit = 5 * (shape[1] + 2)
                for w, data in zip(pair.values(), expected, strict=True):
                    self.assertEqual(bytes(w.codes(0, w.shape[0])), data)
                cache.clear()

    def test_banks(self):
        rng = np.random.default_rng(42)
        for bits, gate, block in ((4, True, 32), (8, False, 0), (4, False, 32)):
            x = rng.normal(0, .1, (12, 35, 64)).astype("f4")
            weights = [SimpleNamespace(path="", offset=12-i, name=str(i), shape=a.shape,
                                       rows=lambda start, n, a=a: a[start:start+n]) for i, a in enumerate(x)]
            bank = Bank(weights)
            m = Mixture(12, 2, 64, bits=bits, block=block, gate=gate)
            with ThreadPoolExecutor(1) as pool:
                cache = Tables(m, pool, 1)
                made = cache.tables("0.expert_up", bank)
                expected = [bytes(w.codes(0, w.shape[0])) for w in made.values()]
                cache.clear()
                cache.limit = 233
                piece = cache.piece

                def bounded(*args):
                    arrays = piece(*args)
                    self.assertLessEqual(sum(a.nbytes for a in arrays), cache.limit)
                    return arrays

                cache.piece = bounded
                for w, data in zip(made.values(), expected, strict=True):
                    joined = b"".join(w.codes(i, min(w.shape[0] - i, 3)) for i in range(0, w.shape[0], 3))
                    self.assertEqual(joined, data)
                self.assertIsNotNone(cache.scratch)
                cache.clear()

    def test_columns(self):
        with tempfile.TemporaryFile() as f:
            token = tiles.current.set(tiles.Tiles(200))
            try:
                f.write(b"prefix")
                a = Columns(f, 24, 9, 3, "<f2")
                b = Columns(f, 24, 9, 1, "i1")
                end = f.tell()
                for i in reversed(range(9)):
                    a.put(i, np.full((24, 3), i))
                    b.put(i, np.full((24, 1), -i))
                    self.assertEqual(f.tell(), end)
                for piece, sign in ((a, 1), (b, -1)):
                    at, shape, dtype = piece.finish()
                    f.seek(at)
                    x = np.fromfile(f, dtype, np.prod(shape)).reshape(shape)
                    np.testing.assert_array_equal(x, np.repeat(np.tile(np.arange(9) * sign, 24)[:, None], shape[1], 1))
            finally:
                tiles.current.reset(token)

    def test_scores(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(49, 16)).astype("f4")
        head = rng.normal(size=(213, 16)).astype("f4")
        head[197] = head[0] = 50
        x[0] = 1
        target = rng.integers(len(head), size=len(x))
        target[0] = 197
        readers = Scores(target), Scores()
        for reader in readers:
            reader.times(x)
        reads = []

        def read(start, count):
            reads.append(count)
            return head[start:start+count]

        token = tiles.current.set(tiles.Tiles(1024))
        try:
            logs, picks = score(readers, read, len(head), 1.25)
            saved, head[-1, 0] = head[-1, 0], np.nan
            invalid = Scores()
            invalid.times(x)
            self.assertTrue((score([invalid], read, len(head), 1.)[0] == -1).all())
        finally:
            tiles.current.reset(token)
        self.assertLessEqual(max(reads), 16)
        head[-1, 0] = saved
        # Equal rows must tie even when the last columns use a different BLAS kernel.
        y = np.einsum("ik,jk->ij", x, head, dtype="f8") * 1.25
        self.assertEqual(picks[0], 0)
        np.testing.assert_array_equal(picks, y.argmax(1))
        z = y.astype("f8") - y.max(1, keepdims=True)
        np.testing.assert_allclose(logs, z[np.arange(len(x)), target] - np.log(np.exp(z).sum(1)), atol=1e-4)
