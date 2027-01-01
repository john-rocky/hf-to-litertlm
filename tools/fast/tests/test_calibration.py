"""Small witnesses for the checks on text-rounded weights and their inputs."""
import unittest
import tempfile
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fast import by_inputs, check_expert_weights, check_model, check_products, check_rounding, expert_inputs, read_hf, report, text_inputs
from fast.expert_weights import Bank
from fast.mixtures import UngatedConfig
from fast.record import ExpertConfig, Mixture, NemotronConfig


def table(q, s):
    t = check_expert_weights.Table.__new__(check_expert_weights.Table)
    t.codes = ((q[:, :, ::2] & 15) | (q[:, :, 1::2] << 4)).transpose(1, 0, 2)
    t.scales = s.transpose(1, 0, 2)
    t.width = t.block = q.shape[2]
    t.bits = 4
    return t


class Rows(unittest.TestCase):
    def test_common_scale_search(self):
        from fast.expert_weights import Tables
        from fast.quantize import SQUARE

        x = np.array([[7.53125] + [2.578125] * 8 + [0] * 23], "f4") * SQUARE.minimum
        q, s = np.empty((1, 16), "i1"), np.empty((1, 1), "f2")
        Tables(SimpleNamespace(bits=4, block=32), None, 1).round_expert("up", x, q, s, 32, True)
        for codes, scales in ((q, s), expert_inputs.pack(x, None, "up", 32, True)):
            steps = scales.astype("f4")
            y = np.stack(((codes << 4) >> 4, codes >> 4), axis=2).reshape(x.shape) * steps
            self.assertIsNone(check_rounding._plain_rows("up", 4, 32, x, y, steps, SQUARE.minimum)[0])

    def test_reuse_expert_row(self):
        from fast.layers_from import close_row

        h = np.eye(32, dtype="f4")
        h[0, 0] = 1000
        w = np.random.default_rng(1).normal(0, .01, (32, 32)).astype("f4")
        q, s = expert_inputs.pack(w, expert_inputs.factor(h, 0), "down", 0)
        t = table(np.stack(((q << 4) >> 4, q >> 4), axis=2).reshape(1, 32, 32), s[None])
        self.assertIsNone(check_expert_weights._text_matrix(w, t, 0)[0])
        row = w[3:4], q[3].tobytes(), 4, 32, s[3].astype("f4"), True
        self.assertTrue(close_row(*row, t.minimum))
        self.assertFalse(close_row(*row))

    def test_zero_row_at_floor(self):
        from fast.quantize import SQUARE

        x = np.eye(32, dtype="f4") / 16
        x[0] = [.49, -.51] * 16
        x[0] *= SQUARE.minimum
        h = np.kron(np.eye(16), [[1, .6], [.6, 1]]).astype("f4")
        q, s = expert_inputs.pack(x, expert_inputs.factor(h, 32, True), "up", 32, True)
        self.assertFalse(q[0].any())
        t = table(np.stack(((q << 4) >> 4, q >> 4), axis=2).reshape(1, 32, 32), (s * SQUARE.up)[None])
        t.common, t.square = True, SQUARE
        self.assertIsNone(check_expert_weights._text_matrix(x, t, 0)[0])
        self.assertIn("lost row 0", check_rounding.lost_row(t, 0, lambda i, j: x[i:j]))
        t.scales[0] *= 2
        self.assertIn("lost row 0", check_expert_weights._text_matrix(x, t, 0)[0])

    def test_repeated_layer_views(self):
        def view():
            return SimpleNamespace(shape=(1, 2), bits=8, block=0, scale_bits=32, identity=(100, ((0, 1),), (1, 2)),
                                   codes=lambda i, n: b"ab", scales=lambda i, n: bytes(4))

        matrices = {"0.q": view(), "1.q": view()}
        writing = report.hashing(matrices)
        writing["0.q"].scales(0, 1)
        writing["0.q"].codes(0, 1)
        self.assertEqual(report.collected(writing), report.weights_hash(matrices))

    def test_before_writing(self):
        data = bytearray(b"abcd")
        m = SimpleNamespace(shape=(2, 2), bits=8, block=0, scale_bits=32, codes=lambda i, n: memoryview(data)[2*i:2*(i+n)], scales=lambda i, n: bytes(n*4))
        matrices = dict(embed=m, head=m)
        writing = report.hashing(matrices)
        writing["embed"].scales(0, 2)
        for i in range(2):
            writing["embed"].codes(i, 1)
        before = report.collected(writing)
        self.assertEqual(before, report.weights_hash(matrices))
        data[0] ^= 1
        self.assertNotEqual(before, report.weights_hash(matrices))

    def test_one_column(self):
        q = 7 * np.eye(1024, dtype="i1")
        pair = np.stack([q, np.roll(q, 1, axis=0)])
        s = np.full((2, 1024, 1), 1/128, "<f2")
        t = table(pair, s)
        for e in range(2):
            x = pair[e].astype("f4") / 128
            fault, times, _ = check_expert_weights._text_matrix(x, t, 1-e)
            self.assertTrue(fault)
            np.testing.assert_allclose(times, 1176)
        t.codes[1, 0] = 0
        fault, *_ = check_expert_weights._text_matrix(q.astype("f4") / 128, t, 0)
        self.assertIn("has lost row 1", fault)

    def test_clipped(self):
        h = np.eye(1024, dtype="f4") * 1e-7
        h[0, 0] = 1
        x = np.full((2, 1024), .04, "f4")
        x[0] = .073
        x[:, :2] = .00428, .1
        q, s = by_inputs.whole_rows(x, expert_inputs.factor(h, 0))
        for i in (0, 1):
            originals = np.repeat(x[i:i+1], 128, axis=0)
            codes = np.repeat(q[i:i+1], 128, axis=0)
            scales = np.repeat(s[i:i+1], 128, axis=0)
            if i == 0:
                originals[1:] = codes[1:] * scales[1:]
            t = table(codes[None], scales[None].astype("<f2"))
            fault, times, _ = check_expert_weights._text_matrix(originals, t, 0)
            self.assertGreater(times[0], 90 if i == 0 else 3)
            self.assertIsNone(fault)

    def test_negligible_rows(self):
        x = np.zeros((512, 32), "f4")
        x[0] = 1
        y = x.copy()
        y[-1, 3] = 1e-4
        self.assertLess(check_rounding.text_ratios(32, x, y).max(), .001)
        x[0] = 0
        self.assertFalse(check_rounding.text_ratios(32, x, x).any())
        self.assertTrue(np.isinf(check_rounding.text_ratios(32, x, y)[-1]))


class Products(unittest.TestCase):
    def test_mixed_stack(self):
        w = np.array([[7., .49, 1., 0.], [1., .49, 127., 0.]], "f4")
        x = np.array([[0., 1., 0., 0.]], "f4")
        stack = []
        for row, bits, block in zip(w, (4, 8), (2, 0)):
            y = check_rounding.plain(row[None], block, bits == 8)[0]
            stack.append(SimpleNamespace(rows=1, bits=bits, block=block, floats=lambda a, b, y=y: y[a:b]))
        p = check_products.Products.__new__(check_products.Products)
        name = "1.expert_router"
        for offset, start in ((1, 0), (0, 1), (0, 0)):
            p.stacks = {name: (stack, offset)}
            p.sums = {name: np.zeros((2, 2 - offset))}
            rows = w[offset + start:]
            p.add(name, start, rows, x, x @ rows.T)
            line = p.rounding()
            self.assertEqual(line.details["times_plain"], 1.)
            if offset or start:
                self.assertEqual(p.sums[name][1, -1], float(w[1, 1])**2)
            if offset:
                self.assertNotIn("the text helped", line.sentence)

    def test_nemotron_floor(self):
        # Both chosen experts receive 32 tokens. Half of each input is negative.
        m = Mixture(4, 2, 64, "sigmoid", bits=4, gate=False, bias=True, total=2.5)
        c = SimpleNamespace(mixture=m, activation="relu2", blocks=("E",))
        q = np.broadcast_to(7 * np.eye(64, dtype="i1"), (4, 64, 64))
        scales = np.full((4, 64, 1), .125, "<f2")
        tables = dict(up=table(q, scales / 16), gate=table(q, scales * 32), down=table(q, scales))
        bank = SimpleNamespace(expert=(q.astype("f4") / 8).__getitem__)
        bias = SimpleNamespace(codes=lambda i, n: np.array([0, 0, .2, .1], "<f4").tobytes())
        p = check_products.Products.__new__(check_products.Products)
        p.config = c
        p.original = SimpleNamespace(config=c, weights={"0.expert_up": bank, "0.expert_down": bank}, vectors={"0.expert_bias": bias})
        p.sums, p.reached, p.tables, p.file = {}, {}, {0: tables}, SimpleNamespace(map=None)
        x = np.tile(np.array([2, -2], "f4"), (32, 32))
        with ThreadPoolExecutor(2) as pool:
            answer = p.experts(0, x, np.zeros((32, 4), "f4"), pool)
        hidden = np.maximum(0, x * 7/8)**2
        np.testing.assert_array_equal(answer, 2.5 * hidden * 7/8)
        np.testing.assert_array_equal(p.reached["0.experts"], [0, 0, 32, 32])
        floor = .01 * 64 * .125**2 * np.square(1.25 * hidden, dtype="f8").sum() / 12
        np.testing.assert_allclose(p.sums["0.experts"][1], [0, 0, floor, floor])
        p.sums["0.experts"] = np.array([[0, 0, 2.4, 0], [0, 0, 1, 4]])
        self.assertTrue(p.line().passed)
        p.sums["0.experts"][0, 2] += .001
        self.assertFalse(p.line().passed)
        self.assertEqual(p.line().details["experts"]["0.experts"]["worst_expert"], 2)

    def check(self, weights, tables, x, scores):
        m = Mixture(scores.shape[1], 2, 64, bits=4)
        c = SimpleNamespace(mixture=m, activation="silu", blocks=())
        p = check_products.Products.__new__(check_products.Products)
        p.config = c
        banks = {"0.expert_" + part: SimpleNamespace(expert=w.__getitem__) for part, w in weights.items()}
        p.original = SimpleNamespace(config=c, weights=banks)
        p.sums, p.reached, p.tables, p.file = {}, {}, {0: tables}, SimpleNamespace(map=None)
        with ThreadPoolExecutor(2) as pool:
            p.experts(0, x, scores, pool)
        self.assertTrue(p.line().passed, p.line())
        return p

    def test_exact_plain(self):
        w = np.broadcast_to(np.eye(64, dtype="f4"), (4, 64, 64))
        weights = dict.fromkeys(expert_inputs.PARTS, w * .1)
        t = table(w.astype("i1"), np.full((4, 64, 1), .1, "<f2"))
        p = self.check(weights, dict.fromkeys(weights, t), np.ones((216, 64), "f4"), np.ones((216, 4), "f4"))
        self.assertGreater(p.sums["0.experts"][1, 0], 0)
        self.assertGreater(p.sums["0.experts"][0, 0], 0)

    def test_calibration(self):
        rng = np.random.default_rng(91)
        random = lambda *shape: rng.standard_normal(shape, dtype="f4")
        raw = random(2048, 6) @ random(6, 64)
        raw *= np.exp(random(2048, 1) * .7)
        x = raw / np.sqrt((raw * raw).mean(1, keepdims=True) + 1e-6)
        scores = x @ random(8, 64).T / 8
        order = np.argsort(-scores)[:, :2]
        shares = np.exp(np.take_along_axis(scores, order, axis=1))
        shares /= shares.sum(1, keepdims=True)
        weights = {part: random(8, 64, 64) / 8 for part in expert_inputs.PARTS}
        tables = {part: table(np.zeros_like(w, "i1"), np.ones((8, 64, 1), "<f2")) for part, w in weights.items()}

        def fit(e, source, inputs):
            tokens, places = np.nonzero(order == source)
            front, down = expert_inputs.statistics(inputs, inputs.T @ inputs, weights["gate"][e], weights["up"][e], "silu", tokens, shares[tokens, places])
            for part, w in weights.items():
                h = down if part == "down" else front
                q, s = expert_inputs.pack(w[e], expert_inputs.factor(h, 0), part, 0)
                t = tables[part]
                t.codes[:, e], t.scales[:, e] = q, s
                self.assertIsNone(check_expert_weights._text_matrix(w[e], t, e)[0])

        for e in range(7):
            fit(e, e, x)
        for source, inputs in ((7, x), (6, x), (7, raw), (7, random(2048, 6) @ random(6, 64))):
            fit(7, source, inputs)
            codes = np.concatenate([t.codes[:, 7] for t in tables.values()])
            p = self.check(weights, tables, x[:216], scores[:216])
            info = p.line().details["experts"]["0.experts"]
            self.assertEqual(info["reached"], 8)
            self.assertGreaterEqual(p.reached["0.experts"][7], 32)
            if inputs is x and source == 7:
                right = codes
            else:
                self.assertTrue((codes != right).any())

        # This much damage in a single expert can hide in the layer sum.
        errors = p.sums["0.experts"]
        errors[0] = 0
        errors[0, 7] = 3 * errors[1, 7]
        self.assertLess(errors[0].sum() / errors[1].sum(), check_products.LIMIT)
        self.assertFalse(p.line().passed)
        p.reached["0.experts"][7] = 31
        self.assertTrue(p.line().passed)


class Inputs(unittest.TestCase):
    def test_sums(self):
        for gated in (True, False):
            with self.subTest(gated=gated), tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
                self.compare(gated, folder, pool)

    def compare(self, gated, folder, pool):
        rng = np.random.default_rng(44)
        config = ExpertConfig if gated else UngatedConfig
        c = config(1, 16, 1, 1, 16, 8, 64, 64, 10000, 1e-5, expert_layers=(0,), mixture=Mixture(4, 2, 8, gate=gated))
        data = {name: rng.standard_normal(shape, dtype="f4") * .2 for name, shape in read_hf.shapes(c).items()}
        # A zero query gives a causal running mean. Attention still changes the input to the router.
        data["0.q"].fill(0)
        weights, vectors = {}, {}

        def matrix(x, offset=0):
            return SimpleNamespace(path="weights", offset=offset, shape=x.shape, rows=lambda i, n: x[i:i+n], pass_over=lambda: None)

        for name, x in data.items():
            if x.ndim == 1:
                x += 1
                vectors[name] = SimpleNamespace(codes=lambda i, n, x=x: x.tobytes())
            elif x.ndim == 2:
                weights[name] = matrix(x)
            else:
                weights[name] = Bank(matrix(w, e) for e, w in enumerate(x))
        original = read_hf.Original("sample", c, weights, vectors, [], None)
        pieces = rng.integers(0, 64, (3, 32))
        pieces[:, 0] = 1
        own, common = np.zeros((2, 16, 16))
        down, prior = np.zeros((2, 8, 8))
        expected = []
        for j, piece in enumerate(pieces):
            values = np.zeros(16)
            rows = []
            for i, token in enumerate(piece):
                h = data["embed"][token].astype("f8")
                before = h * data["0.in_norm"] / np.sqrt((h*h).mean() + c.norm_eps)
                values += data["0.v"] @ before
                h += data["0.o"] @ (values / (i+1))
                x = h * data["0.post_norm"] / np.sqrt((h*h).mean() + c.norm_eps)
                rows.append(x)
                scores = data["0.expert_router"] @ x
                top = np.argsort(-scores)[:2]
                up = data["0.expert_up"][1] @ x
                if gated:
                    gate = data["0.expert_gate"][1] @ x
                    g = gate / (1 + np.exp(-gate)) * up
                else:
                    g = np.maximum(up, 0)**2
                prior += np.outer(g, g)
                if 1 in top:
                    share = np.exp(scores[1]) / np.exp(scores[top]).sum()
                    expected.append((j * len(piece) + i, share))
                    own += np.outer(x * share, x * share)
                    down += np.outer(g * share, g * share)
            sizes = np.sqrt(np.square(rows).mean(1))
            median = np.median(sizes)
            for i, row in enumerate(rows):
                factor = 32 * (median / sizes[i])**2 if not i else min(1, 3 * median / sizes[i])**2
                common += factor * np.outer(row, row)

        reading = text_inputs.Reading(original, pieces, pool, lambda _: None, scratch=folder, threads=2)
        layer, total = next(value for _, group, value in reading if group == "experts")
        tokens, shares = layer.selected[1]
        self.assertTrue(0 < len(tokens) < pieces.size)
        np.testing.assert_array_equal(tokens, np.array(expected)[:, 0])
        np.testing.assert_allclose(shares, np.array(expected)[:, 1], rtol=1e-5)
        actual = np.memmap(layer.path, "f4", "r").reshape(-1, 16)
        gate = data["0.expert_gate"][1] if gated else None
        with patch.object(expert_inputs, "mixed", side_effect=lambda a, b, s: (a, b)):
            front, behind = expert_inputs.statistics(actual, total.whole(), gate, data["0.expert_up"][1], c.activation, tokens, shares)
        for a, b in zip((*front, *behind), (own, common, down, prior), strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)

    def test_busy_experts(self):
        rng = np.random.default_rng(18)
        x = rng.standard_normal((173, 16), dtype="f4")
        scores = rng.standard_normal((len(x), 4), dtype="f4")
        scores[:, 1] += 10
        router = SimpleNamespace(times=lambda _: scores)
        c = ExpertConfig(1, 16, 1, 1, 16, 8, 64, 64, 10000, 1e-5, expert_layers=(0,), mixture=Mixture(4, 2, 8, bits=4))
        weights = {}
        for name, shape in read_hf.shapes(c).items():
            if len(shape) == 3:
                data = rng.standard_normal(shape, dtype="f4")
                weights[name] = Bank(SimpleNamespace(path=name, offset=e, shape=w.shape, rows=lambda i, n, w=w: w) for e, w in enumerate(data))
        original = read_hf.Original("sample", c, weights, {}, [], None)
        with ThreadPoolExecutor(2) as pool:
            def answer():
                layer = expert_inputs.Layer(original, 0, [x], None)
                result = layer.ask(0, router, x)
                layer.answer(pool, 2)
                return result()

            expected = answer()
            weights["0.expert_down"].order.reverse()
            with patch.object(expert_inputs, "RUN", 32):
                # a run of another length may be added in another order: the last bits may differ
                np.testing.assert_allclose(answer(), expected, rtol=0, atol=1e-6 * np.abs(expected).max())


class CorrectedRouting(unittest.TestCase):
    """Follow two expert layers from the token table to the inputs actually used for rounding."""

    def test_nemotron_h(self):
        m = Mixture(4, 2, 8, "sigmoid", bits=4, gate=False, bias=True, total=2.5)
        self.compare(NemotronConfig(3, 16, 1, 1, 16, 8, 64, 64, 10000, 1e-5, blocks=("*", "E", "E"),
                                    expert_layers=(1, 2), mixture=m, activation="relu2", shared_width=16))

    def test_minicpm5(self):
        m = Mixture(4, 2, 8, "sigmoid", bits=4, bias=True, total=3.66)
        self.compare(ExpertConfig(3, 16, 1, 1, 16, 8, 64, 64, 5000000, 1e-6, channel_gates=True,
                                  expert_layers=(1, 2), shared_layers=(1, 2), mixture=m, shared_width=8))

    def compare(self, c):
        rng = np.random.default_rng(77)
        data = {name: rng.standard_normal(shape, dtype="f4") * .14 for name, shape in read_hf.shapes(c).items()}
        weights, vectors = {}, {}

        def matrix(name, x, offset=0):
            return SimpleNamespace(name=name, path=name, offset=offset, shape=x.shape, rows=lambda i, n: x[i:i+n], pass_over=lambda: None)

        for name, x in data.items():
            if name.endswith(".q"):
                x.fill(0)  # Uniform attention makes each value's contribution easy to calculate.
            if x.ndim == 1:
                if name.endswith(".expert_bias"):
                    x[:] = [.04, -.03, -.05, .06]
                else:
                    x += 1
                vectors[name] = SimpleNamespace(codes=lambda i, n, x=x: x.tobytes())
            elif x.ndim == 2:
                weights[name] = matrix(name, x)
            else:
                weights[name] = Bank(matrix(name, w, e) for e, w in enumerate(x))
        pieces = rng.integers(0, c.vocab, (3, 32))
        pieces[:, 0] = 1
        original = read_hf.Original("sample", c, weights, vectors, [], None)
        expected = self.forward(c, pieces, data)
        observed = set()
        statistics = expert_inputs.statistics

        def check(x, common, gate, up, activation, tokens, shares):
            # Identify the job by its weight, independently of the selection and the input file.
            layer, e = next((i, j) for i in c.expert_layers for j, w in enumerate(data[f"{i}.expert_up"]) if np.array_equal(w, up))
            observed.add((layer, e))
            rows, probabilities, hidden = expected[layer]
            wanted = probabilities[:, e]
            indices = np.flatnonzero(wanted)
            self.assertTrue(0 < len(indices) < pieces.size)
            np.testing.assert_array_equal(tokens, indices)
            np.testing.assert_allclose(shares, wanted[indices], rtol=2e-5)
            np.testing.assert_allclose(x, rows, rtol=2e-5, atol=2e-6)
            h = hidden[:, e]
            front, down = statistics(x, common, gate, up, activation, tokens, shares)
            prior = np.zeros_like(common, dtype="f8")
            for piece in rows.reshape(*pieces.shape, -1):
                sizes = np.sqrt(np.square(piece).mean(1))
                median = np.median(sizes)
                for j, row in enumerate(piece):
                    scale = 32 * (median / sizes[j])**2 if j == 0 else min(1, 3 * median / sizes[j])**2
                    prior += scale * np.outer(row, row)
            np.testing.assert_allclose(common, prior, rtol=3e-5, atol=3e-5)
            for actual, values, base in ((front, rows, prior), (down, h, h.T @ h)):
                own = sum(w**2 * np.outer(v, v) for w, v in zip(wanted, values))
                n = len(indices)
                mixed = (n * own + 4096 * base * (own.trace() / base.trace())) / ((n + 4096) * (wanted @ wanted))
                np.testing.assert_allclose(actual, mixed, rtol=3e-5, atol=3e-6)
            return front, down

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool, patch.object(expert_inputs, "statistics", check):
            by_inputs.rounded_by_inputs(original, pieces, pool, folder, lambda _: None, scales="row")
        self.assertEqual(observed, {(i, e) for i in c.expert_layers for e in range(4)})

    @staticmethod
    def forward(c, pieces, data):
        expected = {i: [] for i in c.expert_layers}

        def norm(x, name):
            return data[name] * x / np.sqrt((x*x).mean() + c.norm_eps)

        def intermediate(prefix, x):
            up = data[prefix + "up"] @ x
            if not c.mixture.gate:
                return np.maximum(up, 0)**2
            gate = data[prefix + "gate"] @ x
            return up * gate / (1 + np.exp(-gate))

        for piece in pieces:
            sums = np.zeros((c.layers, c.hidden))
            for j, token in enumerate(piece):
                h = data["embed"][token].astype("f8")
                for i in range(c.layers):
                    p = f"{i}."
                    x = norm(h, p + "in_norm")
                    if not c.blocks or c.blocks[i] == "*":
                        sums[i] += data[p + "v"] @ x
                        value = sums[i] / (j + 1)
                        if c.channel_gates:
                            value /= 1 + np.exp(-data[p + "channel_gate"] @ x)
                        h += data[p + "o"] @ value
                        if c.blocks:
                            continue
                        x = norm(h, p + "post_norm")
                    h += data[p + "down"] @ intermediate(p, x)
                    if i in expected:
                        scores = 1 / (1 + np.exp(-data[p + "expert_router"] @ x))
                        top = np.argsort(-(scores + data[p + "expert_bias"]))[:2]
                        shares = np.zeros(4)
                        shares[top] = c.mixture.total * scores[top] / scores[top].sum()
                        g = intermediate(p + "expert_", x)
                        expected[i].append((x, shares, g))
                        for e in top:
                            h += shares[e] * (data[p + "expert_down"][e] @ g[e])
        return {i: tuple(map(np.stack, zip(*answers))) for i, answers in expected.items()}


class Factors(unittest.TestCase):
    def test_replace(self):
        m = Mixture(4, 2, 32, inside=2)
        self.assertEqual(replace(m, bits=4).inside, 2)
        self.assertEqual(replace(m, inside=0).inside, 0)

    def test_search(self):
        h = np.eye(32, dtype="f4")
        w = np.ones((2, 32), "f4")
        for inputs in (expert_inputs.factor(h, 0), by_inputs.Inputs(h, 0, .1), by_inputs.Inputs(h, 0, .1, half=True)):
            with patch.object(by_inputs, "try_scales", wraps=by_inputs.try_scales) as trials:
                by_inputs.whole_rows(w, inputs)
            tried = trials.call_args.args[3]
            expected = tried[1] * np.array([[.9], [1], [1.1]], "f4")
            np.testing.assert_array_equal(tried, by_inputs.as_stored(expected) if inputs.half else expected)

    def test_common(self):
        rng = np.random.default_rng(12)
        for gated in (True, False):
            with self.subTest(gated=gated), tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
                c = SimpleNamespace(hidden=16, activation="silu" if gated else "relu2", mixture=Mixture(4, 1, 8, bits=4, gate=gated))
                x = rng.standard_normal((32, 16), dtype="f4")
                banks = {}
                for role in expert_inputs.PARTS:
                    shape = (16, 8) if role == "down" else (8, 16)
                    w = rng.standard_normal(shape, dtype="f4")
                    m = SimpleNamespace(name=role, path=role, offset=0, shape=shape, rows=lambda i, n, w=w: w)
                    banks["0.expert_" + role] = Bank([m]*4)
                layer = expert_inputs.Layer(SimpleNamespace(config=c, weights=banks), 0, [x], folder)
                layer.ask(0, SimpleNamespace(times=lambda _: np.zeros((32, 4), "f4")), x)
                layer.answer(pool, 2)
                total = text_inputs.Sum(16)
                total.add(x)
                with tempfile.TemporaryFile() as file, patch.object(expert_inputs, "factor", wraps=expert_inputs.factor) as factor:
                    expert_inputs.rounded(layer, total, 0, pool, 2, file)
                    self.assertEqual(sum(len(call.args[0]) == 16 for call in factor.call_args_list), 2)
                self.assertFalse(list(Path(folder).iterdir()))


class Cpu(unittest.TestCase):
    def test_input_grid(self):
        x = np.array([[0, 0, 0], [1, 100.6, 255], [-510, -3.5, 0], [-42, -.6, 213]], "f4")
        expected = [[0, 0, 0], [1, 101, 255], [-510, -4, 0], [-42, -1, 213]]
        np.testing.assert_array_equal(check_model.cpu_inputs(x), expected)
