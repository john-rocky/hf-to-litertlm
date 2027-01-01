"""Peak storage for scoring, expert banks and packed graphs."""
import hashlib
import tracemalloc
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_agreement, check_latent, check_products, expert_weights, pack, quantize
from fast.record import Mixture


def measured(call):
    tracemalloc.start()
    try:
        answer = call()
        return answer, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


class Streaming(unittest.TestCase):
    def test_scales_by_run(self):
        x = np.random.default_rng(42).standard_normal((73, 128), dtype="f4")
        weight = SimpleNamespace(shape=x.shape, rows=lambda first, n: x[first:first+n])
        with ThreadPoolExecutor(1) as pool, patch.object(quantize, "RUN", 512):
            for bits, block in ((4, 32), (4, 0), (8, 0)):
                matrix = quantize.Rounded(weight, bits, pool, block)
                expected = matrix.find_scales((0, len(x)))
                with patch.object(np, "concatenate", side_effect=AssertionError("duplicate scales")):
                    self.assertEqual(matrix.scales(3, 70), expected[3:].tobytes())
                np.testing.assert_array_equal(matrix.found, expected)
                expected_codes = quantize.signed_codes(x, expected.astype("f4"), bits, block)
                self.assertEqual(matrix.codes(3, 70), expected_codes[3:].tobytes())

    def test_code_pieces(self):
        weight = SimpleNamespace(shape=(8192, 1024))
        with ThreadPoolExecutor(1) as pool:
            matrix = quantize.Rounded(weight, 8, pool)
            matrix.found = np.ones((8192, 1), "f4")
            matrix.round_run = lambda run: bytes(run[1] * 1024)
            codes, peak = measured(lambda: matrix.codes(0, 8192))
        self.assertEqual(len(codes), 8 << 20)
        self.assertLess(peak, len(codes) * 1.5)

    def test_digest_pieces(self):
        data = bytes(8 << 20)
        with patch.object(pack, "RUN", 2 << 20), patch.object(pack, "open", return_value=BytesIO(data), create=True):
            digest, peak = measured(lambda: pack.digest_of("file"))
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        self.assertLess(peak, 3 << 20)

    def test_scoring(self):
        weight = SimpleNamespace(shape=(8193, 4), rows=lambda start, count: np.ones((count, 4), "f4"))
        x = np.ones((2, 128, 4), "f4")
        with ThreadPoolExecutor(1) as pool:
            matrix = check_agreement.Matrix("head", weight, pool, None)
            scores, peak = measured(lambda: matrix.times(x))
        self.assertEqual(scores.shape, (2, 128, 8193))
        self.assertLess(peak, scores.nbytes * 1.6)
        np.testing.assert_array_equal(scores, 4)

    def test_unpacked_head(self):
        reads = []

        def floats(first, stop):
            reads.append((first, stop))
            x = np.empty((stop - first, 1024), "f4")
            x[:] = np.arange(first, stop)[:, None]
            return x

        m = SimpleNamespace(rows=4097, columns=1024, floats=floats)
        products = check_products.Products.__new__(check_products.Products)
        products.stacks = {"head": ([m], 0), "pair": ([m, m], 4095)}
        rows, peak = measured(lambda: products.rows("head", 0, m.rows))
        self.assertLess(peak, rows.nbytes * 1.5)
        self.assertLessEqual(max(stop - start for start, stop in reads), 1024)
        np.testing.assert_array_equal(rows[:, -1], np.arange(m.rows))
        np.testing.assert_array_equal(products.rows("pair", 0, 4)[:, 0], [4095, 4096, 0, 1])

    def test_expanded_output(self):
        a = SimpleNamespace(query=0, plain=8, value=16, rank=256)
        c = SimpleNamespace(heads=16, head_dim=272, hidden=256, turned=16, latent=a)
        rng = np.random.default_rng(42)
        w = rng.normal(size=(256, 256)).astype("f4")
        e = rng.normal(size=(384, 256)).astype("f4")
        def source(x):
            return SimpleNamespace(floats=lambda i, j: x[i:j])
        fold = check_latent.Fold(c, "o", source(w), source(e))
        result, peak = measured(lambda: fold.floats(1, 256))
        self.assertLess(peak, result.nbytes * 2)
        pieces = [b[8:].astype("f8").T @ x.astype("f8").T for b, x in zip(np.split(e, 16), np.split(w[1:], 16, axis=1))]
        np.testing.assert_array_equal(result, np.vstack(pieces).T.astype("f4"))

    def test_one_bank(self):
        def read(start, count):
            return np.ones((count, 64), "f4")
        bank = expert_weights.Bank([SimpleNamespace(path="", offset=e, name=str(e), shape=(64, 64), rows=read) for e in range(128)])
        with ThreadPoolExecutor(1) as pool:
            cache = expert_weights.Tables(Mixture(128, 2, 64, bits=4, block=32), pool, 1)
            codes, scales = cache.pair(bank)
            x, y = cache.get(bank)
            self.assertEqual(x.nbytes + y.nbytes, 294912)
            self.assertTrue(np.shares_memory(x, np.asarray(codes.codes(0, 128))))
            self.assertTrue(np.shares_memory(y, np.asarray(scales.codes(0, 128))))
            ref = weakref.ref(x)
            del x, y
            cache.clear()
        self.assertIsNone(ref())

    def test_packed(self):
        item = pack.tfl.BufferT()
        item.data = np.arange(1024, dtype="i4").view("u1")
        builder = pack.Builder()
        builder.Finish(item.Pack(builder))
        expected = bytes(builder.Output())
        with patch.object(pack.Builder, "Output", side_effect=AssertionError("extra slice")):
            self.assertEqual(pack.packed(item), expected)

    def test_header_repacked(self):
        class Header(bytearray):
            pass

        binder = pack.Binder.__new__(pack.Binder)
        binder.model, binder.behind = object(), [SimpleNamespace(offset=pack.ALIGN)]
        earlier = []
        def build(*args):
            if earlier:
                self.assertIsNone(earlier[0]())
            header = Header(b"data")
            earlier.append(weakref.ref(header))
            return header
        with patch.object(pack, "packed", build):
            self.assertEqual(len(binder.graph_header), pack.ALIGN)
        self.assertEqual(len(earlier), 2)
