"""CPU calibration for selective dynamic-range quantization."""

from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path
import tempfile

import numpy as np

from .model import Error, Model, op_name, schema, shape, small_weights, staging, write_verified
from .accept import Gate, verify
from .runtime import CpuRunner, matched
from .transforms import INT8_PARAMETERS, _check_sidecars, _rewire_weights, convert_weights


@dataclass(frozen=True)
class Site:
    kind: str
    macs: int
    narrow: int


class Trials:
    """Pack once. Change only the filter tensor index between interpreters.

    Each trial opens a fresh interpreter, so the delegate repacks weights
    and dynamically quantizes activations exactly as for a real hybrid op.
    The public file is rebuilt from the source and checked separately.
    """

    def __init__(self, source, requested, path):
        model = source.model
        _check_sidecars(model)
        selected = set(requested or ['FULLY_CONNECTED'])
        if selected - INT8_PARAMETERS.keys():
            raise Error(f"Choose int8 operators from {', '.join(INT8_PARAMETERS)}")
        changes = {}
        _rewire_weights(model, False, selected, trials=changes)
        if not changes:
            raise Error("Choose a model with eligible dense weights")
        self.model = write_verified(path, model)
        self.sites = {}
        self.slots = {}
        packed = schema.Model.GetRootAs(self.model.data)
        for gi, graph in enumerate(model.subgraphs):
            indices = {id(op): j for j, op in enumerate(graph.operators)}
            for key, (op, full, quantized) in changes.items():
                if key[0] != gi:
                    continue
                kind = op_name(model, op)
                w = shape(graph.tensors[quantized])
                channels = w[INT8_PARAMETERS[kind][0]]
                result = shape(graph.tensors[op.outputs[0]])
                count = math.prod(result) // channels
                if kind == 'TRANSPOSE_CONV':
                    count = math.prod(shape(graph.tensors[op.inputs[2]])[:-1])
                self.sites[key] = Site(kind, max(count, 1) * math.prod(w), min(w[-1], channels))
                node = packed.Subgraphs(gi).Operators(indices[id(op)])
                # Inputs is the second field of Operator. Its index 1 is
                # the filter for all supported hybrid kernels.
                offset = node._tab.Vector(node._tab.Offset(6)) + 4
                self.slots[key] = (offset, full, quantized)
        self.table = np.memmap(path, dtype='<i4', mode='r+', shape=(len(self.model.data)//4,))

    def select(self, keys):
        keys = frozenset(keys)
        for key, (offset, full, quantized) in self.slots.items():
            self.table[offset//4] = quantized if key in keys else full
        return self.model


def probe_order(sites):
    """Cover both ends, narrow layers and expensive layers early."""
    keys = sorted(sites)
    return list(dict.fromkeys([keys[0], keys[-1],
                               *sorted(keys, key=lambda k: sites[k].narrow)[:3],
                               *sorted(keys, key=lambda k: -sites[k].macs)]))


def rank(sites, scores):
    # Approximate independent error powers. Within a 3 dB band prefer
    # keeping costly layers, then wide layers away from the endpoints.
    ends = {min(sites), max(sites)}
    def priority(k):
        db = scores[k]
        band = math.floor(db/3) if math.isfinite(db) else db
        return band, sites[k].macs, sites[k].narrow, k not in ends, db, k
    return sorted(scores, key=priority, reverse=True)


def choose(sites, measure, floor):
    """Search ranked prefixes then try recovering excluded ops, costliest first."""
    keys = frozenset(sites)
    cache = {}

    def score(subset):
        k = frozenset(subset)
        if k not in cache:
            result = measure(k)
            cache[k] = (result.db, result.fast_failure) if isinstance(result, Gate) else (result, None)
        return cache[k]

    def passes(subset):
        db, failure = score(subset)
        return db >= floor and not failure

    if passes(keys):
        return keys
    scores = {}
    for key in probe_order(sites):
        scores[key], failure = score([key])
        print(f"graph {key[0]} op {key[1]} {sites[key].kind} alone {scores[key]:.3f} dB "
              f"({sites[key].macs} MACs)" + (f" — {failure}" if failure else ""), flush=True)
    order = rank(sites, scores)
    if len(order) <= 8:
        # Exact cardinality optimum, breaking ties by saved arithmetic.
        for count in range(len(order)-1, 0, -1):
            subsets = combinations(order, count)
            for subset in sorted(subsets, key=lambda s: -sum(sites[k].macs for k in s)):
                if passes(subset):
                    return frozenset(subset)
        raise Error(f"No nonempty int8 selection reached {floor:g} dB")
    lo, hi = 0, len(order)
    while hi - lo > 1:
        mid = (lo + hi)//2
        if passes(order[:mid]):
            lo = mid
        else:
            hi = mid
    best = frozenset(order[:lo])
    for key in sorted(keys - best, key=lambda k: (-sites[k].macs, k)):
        if passes(best | {key}):
            best = best | {key}
    if not best:
        raise Error(f"No nonempty int8 selection reached {floor:g} dB")
    return best


def calibrated(src, dst, requested, cases, floor, *, held=()):
    with staging(dst, [src, *(c.path for c in cases)]) as out, tempfile.TemporaryDirectory() as root:
        model = Model(src)
        samples = matched(model, cases)
        dual = small_weights(model.model)
        refs = []
        for key, pairs in samples.items():
            if not pairs:
                raise Error(f"Supply calibration cases for signature {key}")
            if not model.signatures[key].outputs:
                raise Error(f"Supply outputs for calibration of signature {key}")
            runner = CpuRunner(model, model.signatures[key], reference=True)
            fast = CpuRunner(model, model.signatures[key]) if dual else None
            for case, values in pairs:
                expected = runner.call(values)
                if any(a.dtype.kind in "fc" and not np.isfinite(a).all() for a in expected.values()):
                    raise Error(f"Nonfinite original output on {case.path}")
                refs.append((key, case.path, values, expected, fast.call(values) if fast else None))
        del runner, fast
        trials = Trials(model, requested, Path(root)/'trials.tflite')

        def worst(candidate):
            runners = {}
            gate = Gate(floor)
            for key, path, values, expected, old_fast in refs:
                if key not in runners:
                    sig = candidate.signatures[key]
                    runners[key] = CpuRunner(candidate, sig, reference=dual), CpuRunner(candidate, sig) if dual else None
                runner, fast = runners[key]
                gate.compare(model.signatures[key], path, expected, runner.call(values),
                             fast=(old_fast, fast.call(values)) if dual else None)
            return gate

        keep = choose(trials.sites, lambda keys: worst(trials.select(keys)), floor)
        path = out.with_name('selected.tflite')
        result = convert_weights(src, path, 'int8', requested, only=keep)
        candidate = Model(path)
        gate = worst(candidate)
        db = gate.db
        if gate.fast_failure:
            gate.require("int8")
        if held:
            verify(Model(src), candidate, held, floor, command="int8", required=(), reference=False)
        if not db >= floor:
            raise Error(f"Final int8 model reached only {db:.3f} dB on calibration")
        print(f"Selected {len(keep)}/{len(trials.sites)} operators, worst calibration {db:.3f} dB.")
        print("Kept original (graph/op):", " ".join(f"{g}/{j}" for g, j in sorted(trials.sites.keys()-keep)) or "none")
        path.replace(out)
        return result
