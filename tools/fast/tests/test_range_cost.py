"""Time independent first-token products on a narrow random decoder."""
import os
import unittest
from time import process_time
from types import SimpleNamespace

import numpy as np

from fast import check_isolated as sweep
from fast.grouped_experts import grouped
from fast.half_products import ROLES
from fast.record import ExpertConfig, Mixture
from fast.reference import silu

N, WIDTH = 150_000, 16


class Matrix:
    def __init__(self, value):
        self.x, self.shape = value, value.shape

    def times(self, x):
        return x @ self.x.T

    def floats(self, e, start=0, stop=None):
        return self.x[e, start:stop]

    def release(self, file):
        pass


class Random:
    def __init__(self, heavy, seed=7):
        self.file = None
        self.original = self
        self.config = ExpertConfig(48, WIDTH, 1, 1, WIDTH, WIDTH, N, 256, 10000., 1e-6,
                                   expert_layers=tuple(range(48)), mixture=Mixture(4, 2, WIDTH, "sigmoid", total=2.5))
        rng = np.random.default_rng(seed)
        draw = (lambda size: rng.standard_t(4, size)) if heavy else (lambda size: rng.normal(size=size))

        def matrix(rows):
            x = draw((*rows, WIDTH)) * .012
            step = abs(x).max(-1, keepdims=True) / 127
            return Matrix((np.rint(x / step) * step).astype("f4"))

        self.embeddings = matrix((N,)).x
        self.weights, self.experts = {}, {}
        for i in range(48):
            for part in "qkvo":
                self.weights[f"{i}.{part}"] = matrix((WIDTH,))
            self.weights[f"{i}.expert_router"] = matrix((4,))
            self.experts[i] = {part: matrix((4, WIDTH)) for part in ("gate", "up", "down")}
            for part, w in self.experts[i].items():
                self.weights[f"{i}.expert_{part}"] = w

    def vectors(self, ids):
        return self.embeddings[ids]

    def __call__(self, name):
        if name.endswith("_norm"):
            return np.ones(WIDTH, "f4")
        if not name.endswith(".moe"):
            return self.weights[name]
        i = int(name.split(".")[0])

        def answer(x):
            scores = self.weights[f"{i}.expert_router"].times(x)
            return grouped(x, scores, self.config.mixture, silu, lambda p, e: self.experts[i][p].floats(e),
                           SimpleNamespace(map=map), stored=True)

        return answer


def trial(model, vocab, faulty):
    t = process_time()
    bounds, rows = sweep.directions(model)
    times = dict(bounds=round(process_time() - t, 3))
    t = process_time()
    stress = sweep.stress(model, rows, bounds)
    times["synthetic"] = stress, round(process_time() - t, 3)
    t = process_time()
    groups = sweep.candidates(lambda start, n: model.embeddings[start:start+n], N, WIDTH, vocab, rows)
    times["scan"] = round(process_time() - t, 3)
    timings = {}
    groups["union"] = sorted(set().union(*groups.values()))
    groups["first216"] = list(range(216))
    for name, ids in groups.items():
        t = process_time()
        peak = sweep.Probe(model, ROLES).run(np.array(ids), 48)
        timings[name] = len(ids), int((peak > 65504).sum()), round(process_time() - t, 3)
    depths = (2, 48) if faulty else (48,)
    for layers in depths:
        t = process_time()
        count = 0
        probe = sweep.Probe(model, ROLES)
        for start in range(0, N, 2048):
            ids = np.arange(start, min(start + 2048, N))
            count += int((probe.run(ids, layers) > 65504).sum())
        timings[layers] = N, count, round(process_time() - t, 3)
    result = sum(b <= 65504 for b in bounds.values()), times, timings
    if os.environ.get("FAST_MEASURE"):
        with open("range.log", "a") as log:
            print(result, file=log)
    return result


class Cost(unittest.TestCase):
    def test_sweep(self):
        vocab = SimpleNamespace(numbers={str(i): i for i in range(N)}, special={"mark": 42001}, beginning=[1])
        vocab.numbers["the longest word"] = 42002
        for heavy in (True, False):
            model = Random(heavy)
            safe, _, timing = trial(model, vocab, False)
            self.assertEqual(timing[48][1], 0)
            self.assertEqual(safe, 48)
        ids = [42000, 42001, 42002, 42003]
        model.embeddings[ids] = 0
        model.embeddings[ids, 0] = [32., .18, .18, .18]
        bank = model.experts[3]
        for part in ("gate", "up"):
            bank[part].x[:, 0] = 0
            bank[part].x[:, 0, 0] = 2.5
        bank["down"].x[:, :, 0] = 0
        bank["down"].x[:, 0, 0] = 320
        safe, readings, timing = trial(model, vocab, True)
        self.assertEqual(safe, 47)
        self.assertGreater(readings["synthetic"][0][3], 65504)
        for group, hits in dict(norm=4, coordinate=4, aligned=2, special=1, longest=1, union=4).items():
            self.assertEqual(timing[group][1], hits)
        self.assertEqual(timing[2][1], 0)
        self.assertEqual(timing[48][1], 4)
        self.assertEqual(timing["first216"][1], 0)
