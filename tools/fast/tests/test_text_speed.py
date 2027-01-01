"""Numerical boundaries of the CPU text readers."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from fast import check_texts, reference, text_inputs
from fast.record import Config


class Reading(unittest.TestCase):
    def test_clipping_and_silu_preserve_the_input(self):
        x = np.random.default_rng(16).standard_normal((512, 256), dtype="f4")
        x[100:120] = 0
        x[29] *= 100
        x.flags.writeable = False
        size = np.sqrt(np.square(x).mean(1, keepdims=True))
        usual = text_inputs.LARGE * np.median(size)
        expected = x[1:] * np.minimum(1, usual / np.maximum(size[1:], usual))
        np.testing.assert_array_equal(text_inputs.Sum(x.shape[1]).clipped(x), expected)
        with np.errstate(over="ignore"):
            np.testing.assert_array_equal(reference.silu(x), x / (1 + np.exp(-x)))

    def test_strips_across_batches(self):
        rng = np.random.default_rng(42)
        for width in (513, 960, 1536):
            xs = [rng.standard_normal((511, width), dtype="f4") for _ in range(3)]
            expected = text_inputs.Sum(width)
            for a in range(0, width, text_inputs.RUN):
                expected.add_columns(xs, a)
            together, apart = text_inputs.Sum(width), text_inputs.Sum(width)
            for group in (xs[:1], xs[1:]):
                for job in reversed(list(apart.strips(group))):
                    apart.collect(job)
            for job in together.strips(xs):
                together.collect(job)
            np.testing.assert_array_equal(together.whole(), apart.whole())
            # A different BLAS can add the tile edges in another order.
            np.testing.assert_allclose(together.whole(), expected.whole(), rtol=2e-6, atol=1e-4)

    def test_masked_attention(self):
        rng = np.random.default_rng(8)
        for n in (33, 263, 512):
            q, k, v = (rng.standard_normal((n, heads, 32), dtype="f4").swapaxes(0, 1) for heads in (10, 2, 2))
            mask = np.tri(n, dtype=bool)
            mask[5:, 2:5] = False
            scores = np.where(mask, reference.shared_product(q, k, keys=True), -np.inf)
            weights = np.exp(scores - scores.max(-1, keepdims=True))
            expected = reference.shared_product(weights / weights.sum(-1, keepdims=True), v)
            np.testing.assert_array_equal(reference.text_attention(q, k, v, mask), expected)

    def test_full_layers_against_cache_updates(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from fast.read_hf import read_model
        from test_original import write_original

        class Cached(text_inputs.Reading):
            def steps(self, vectors, empty, seen, piece=0):
                c, n = self.original.config, len(vectors)
                places = np.arange(n)
                def blank(*args):
                    return np.zeros((c.kv_heads, n, c.head_dim), "f4")
                return reference.decoder(c, lambda name: self.weight(name, seen, piece), vectors, places, places,
                                         np.tri(n, dtype=bool), blank, blank, attention=np.float32, stored=False)

        with TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool:
            model = read_model(write_original(Path(folder), "llama"), 256)
            pieces = [[1, 4, 8, 11], [1, 2, 5, 6], [1, 7, 9, 3]]
            def sums(reader, batch):
                stream = reader(model, pieces, pool, lambda _: None, together=batch)
                return {(layer, group): total.whole() for layer, group, total in stream}

            old, new = sums(Cached, 1), sums(text_inputs.Reading, 2)
            self.assertEqual(old.keys(), new.keys())
            for key in old:
                np.testing.assert_array_equal(old[key], new[key])

    def test_shared_answer_paths(self):
        texts = [[1, 2, 3, 5, 6, 9], [1, 2, 4, 5, 6, 9], [1, 2, 3, 5, 7, 9]]
        spans = [(3, 5), (2, 5), (4, 5)]
        (tokens, positions, mask, reader), = check_texts.questions(texts, spans)
        self.assertEqual(len(tokens), 6)
        paths = [text[:i] for text, (a, b) in zip(texts, spans) for i in range(a, b)]
        for i, path in zip(reader.span, paths, strict=True):
            self.assertEqual(np.array(tokens)[mask[i]].tolist(), path)
            self.assertEqual(positions[i], len(path) - 1)

    def test_packed_picks_against_independent_questions(self):
        c = Config(2, 32, 4, 2, 8, 64, 128, 512, 10000., 1e-5)
        gain = np.ones(32, "f4").tobytes()
        vectors = {name: SimpleNamespace(codes=lambda *_: gain)
                   for name in ("norm", "0.in_norm", "0.post_norm", "1.in_norm", "1.post_norm")}
        model = SimpleNamespace(config=c, vectors=vectors)
        rng = np.random.default_rng(7)
        weights = {"head": rng.standard_normal((128, 32), dtype="f4")}
        for layer in range(2):
            for name, width in dict(q=32, k=16, v=16, o=32, up=64, gate=64, down=32).items():
                weights[f"{layer}.{name}"] = rng.standard_normal((width, 64 if name == "down" else 32), dtype="f4") * .1
        texts = [list(range(25)) + rng.integers(0, 128, size=i).tolist() for i in range(15, 30)]
        spans = [(len(t) - 4, len(t) - 1) for t in texts]
        with ThreadPoolExecutor(1) as pool:
            def read(rows, answers):
                return check_texts.chances(model, weights.__getitem__, weights["head"].__getitem__, rows, pool, lambda _: None, answers=answers)

            expected = [read([t], [s])[0] for t, s in zip(texts, spans)]
            found = read(texts[:1] + texts, spans)
            self.assertEqual(len(found[0]), len(texts[0]) - 1)
            self.assertEqual(found[1:], expected)
