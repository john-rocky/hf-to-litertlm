"""Measure one routed layer on Linux. Run from the tool folder with Python and one BLAS thread.

    python tests/profile_experts.py 30 avx2 4
    python tests/profile_experts.py 15 avx 2

A single worker uses a thread. Multiple workers inherit the random weights by fork. Use a fresh process for each measurement.
Times for nested calls overlap. The parent waits for ordered results while workers run.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import wraps
from multiprocessing import get_context
from pathlib import Path
from threading import local
from time import perf_counter
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast.loops import LOOPS

SHAPES = {30: (128, 2688, 1856, 6, False), 15: (160, 2048, 512, 16, True)}
WEIGHTS = {}


class Timers(local):
    """The caller can read the next matrix while the worker rounds the last one."""

    def __init__(self):
        self.seconds = Counter()


timers = Timers()


def timed(module, name):
    function = getattr(module, name)

    @wraps(function)
    def measure(*args, **kwargs):
        begin = perf_counter()
        result = function(*args, **kwargs)
        timers.seconds[name] += perf_counter() - begin
        return result

    setattr(module, name, measure)


class Weight:
    """Pass the index through the pool. The array itself stays in shared pages."""

    path = "bank"

    def __init__(self, name, shape, offset, index):
        self.name, self.shape, self.offset, self.index = name, shape, offset, index

    def rows(self, start, count):
        from fast import read_hf

        begin = perf_counter()
        raw = WEIGHTS[self.index][start:start + count]
        if hasattr(read_hf, "from_bfloat16"):
            result = read_hf.from_bfloat16(raw)
        else:
            full = raw.astype("<u4")
            full <<= 16
            result = read_hf.without_dust(full.view("<f4"))
        timers.seconds["conversion"] += perf_counter() - begin
        return result


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def work(function, job):
    timers.seconds.clear()
    begin = perf_counter()
    result = function(job)
    timers.seconds["worker"] = perf_counter() - begin
    return result, timers.seconds.copy(), peak()


class Profile:
    def __init__(self, pool):
        self.pool, self.seconds, self.peak = pool, Counter(), 0

    def map(self, function, jobs):
        pending = [self.pool.submit(work, function, job) for job in jobs]

        def results():
            for future in pending:
                begin = perf_counter()
                result, seconds, memory = future.result()
                self.seconds["wait"] += perf_counter() - begin
                self.seconds.update(seconds)
                self.peak = max(self.peak, memory)
                yield result

        return results()


def build(size, folder):
    import numpy as np
    from fast import expert_inputs, text_inputs
    from fast.expert_weights import Bank

    count, h, d, k, gate = SHAPES[size]
    rng = np.random.default_rng(2402 + size)

    def normal(rows, columns):
        return rng.standard_normal((rows, columns), dtype="f4")

    n = 24 * 512
    x = normal(n, h) * .7 + (normal(n, 6) * np.linspace(.45, .12, 6, dtype="f4")) @ normal(6, h)
    x[::512] = x[0]
    router = normal(count, h) / np.float32(h**.5)
    mixture = SimpleNamespace(experts=count, chosen=k, gate=gate, shares="sigmoid", total=1., bias=False, inside=0)
    config = SimpleNamespace(mixture=mixture, activation="silu" if gate else "relu2", hidden=h)
    banks = {}
    for i, part in enumerate(expert_inputs.PARTS if gate else expert_inputs.PARTS[1:]):
        shape = (h, d) if part == "down" else (d, h)
        name = "0.expert_" + part
        weights = []
        for j in range(count):
            a = normal(*shape) * np.float32(shape[1]**-.5)
            WEIGHTS[i, j] = (a.view("<u4") >> 16).astype("<u2")
            weights.append(Weight(name, shape, 3 * j + i, (i, j)))
        banks[name] = Bank(weights)
    pieces = x.reshape(-1, 512, h)
    layer = expert_inputs.Layer(SimpleNamespace(config=config, weights=banks), 0, pieces, folder)
    total = text_inputs.Sum(h)
    for i, piece in enumerate(pieces):
        layer.ask(i, SimpleNamespace(times=lambda y: y @ router.T), piece)
        total.add(piece)
    return layer, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=SHAPES)
    parser.add_argument("loops", choices=LOOPS)
    parser.add_argument("threads", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    os.environ.update(LOOPS[args.loops], OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import numpy as np
    from fast import by_inputs, expert_inputs

    for name in ("statistics", "factor", "pack", "read"):
        timed(expert_inputs, name)
    for name in ("whole_rows", "try_scales"):
        timed(by_inputs, name)
    timed(np, "matmul")
    with tempfile.TemporaryDirectory(dir=".") as folder, tempfile.TemporaryFile(dir=folder) as file:
        layer, total = build(args.size, folder)
        answer = layer.result
        begin = perf_counter()
        with ThreadPoolExecutor(args.threads) as pool:
            layer.answer(pool, args.threads)
        report = dict(vars(args), answer=perf_counter() - begin, conversion=timers.seconds["conversion"],
                      answer_sha256=hashlib.sha256(answer).hexdigest())
        del answer
        counts = [len(tokens) for tokens, _ in layer.selected]
        report.update(min_tokens=min(counts), median_tokens=float(np.median(counts)), max_tokens=max(counts))
        timers.seconds.clear()
        begin = perf_counter()
        workers = ThreadPoolExecutor(1) if args.threads == 1 else ProcessPoolExecutor(args.threads, mp_context=get_context("fork"))
        with workers as pool:
            profile = Profile(pool)
            expert_inputs.rounded(layer, total, 0, profile, args.threads, file)
        report.update(rounding=perf_counter() - begin, caller_conversion=timers.seconds["conversion"], caller_wait=profile.seconds.pop("wait"),
                      worker_seconds=profile.seconds, parent_mib=peak(), worker_mib=profile.peak)
        report.update(unoccupied=report["rounding"] - profile.seconds["worker"] / args.threads)
        file.flush()
        report.update(bytes=file.tell(), tables_sha256=hashlib.sha256(np.memmap(file, "u1", "r")).hexdigest())
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
