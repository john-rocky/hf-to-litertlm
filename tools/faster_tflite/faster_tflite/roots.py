"""Measure and protect CPU half-precision operands before they can flush."""
from collections import Counter, defaultdict
from copy import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ai_edge_litert import schema_py_generated as S

from .half_cpu import NORMAL, RSQRT_LIMIT
from .model import (OP, TYPE, Error, append_buffer, append_tensor, items, name, op_name,
                    operation, shape, write_verified, PRECISION_KEY)
from .norm import Matcher, _constant, _kind, _plain
from .runtime import CpuRunner, FLOAT_TYPES, FP16_MAX
from .weights import execution_model


def sites(model, graph):
    for op in graph.operators:
        kind = _kind(model, op)
        if kind in (OP.RSQRT, OP.SQRT, OP.LOG, OP.DIV):
            index = int(op.inputs[int(kind == OP.DIV)])
            if graph.tensors[index].type in FLOAT_TYPES:
                yield op, kind, index


def _numerator(match, site):
    """Match the two uses of x. Leave unrelated users at the original scale."""
    terminal = match.only_user(site.recip)
    if not _plain(terminal) or len(terminal.inputs) != 2 or len(site.operands) != 1:
        return None
    root = int(site.recip.outputs[0])
    if _kind(match.model, site.recip) == OP.SQRT:
        if _kind(match.model, terminal) != OP.DIV or terminal.inputs[1] != root:
            return None
    elif _kind(match.model, terminal) != OP.MUL:
        return None
    other = [int(i) for i in terminal.inputs if i != root]
    if len(other) != 1:
        return None
    x = other[0]
    operand, = site.operands
    if operand == x:
        return x, site.square, terminal
    mask = match.producer.get(operand)
    if (_kind(match.model, mask) == OP.MUL and _plain(mask) and list(mask.inputs).count(x) == 1
            and match.only_user(mask) is site.square):
        return x, mask, terminal
    return None


class Repair:
    def __init__(self, model, number, buffers):
        self.model, self.number, self.buffers = model, number, buffers
        self.graph = g = model.subgraphs[number]
        self.match = Matcher(model, g)
        self.paths = {}
        self.sensitive = {i for _, _, i in sites(model, g)}
        self.watch = set(self.sensitive)
        self.denominators = {i for _, kind, i in sites(model, g) if kind == OP.DIV}
        self.zeros = set()
        for square in g.operators:
            site = self.match.square_path(square, cpu=True)
            if site is None:
                continue
            pair = _numerator(self.match, site)
            self.paths[id(site.recip)] = site, pair
            self.watch.update((*site.operands, *site.path))
            if pair:
                self.watch.add(pair[0])
        self.ranges = {}
        self.before, self.after = defaultdict(list), defaultdict(list)
        self.constants = {}
        for op, _, i in sites(model, g):
            producer = self.match.producer.get(i)
            if id(op) not in self.paths and _kind(model, producer) in (OP.MUL, OP.DIV, OP.ADD, OP.SUB):
                self.watch.update(producer.inputs)
                self.sensitive.update(producer.inputs)

    def observe(self, runner):
        for i in self.watch:
            v = runner.tensor_view(i)
            if not v.size:
                raise Error(f"Empty operand in graph {self.number} tensor {i}")
            low, high = float(v.min()), float(v.max())
            if not math.isfinite(low) or not math.isfinite(high):
                raise Error(f"Supply finite inputs for graph {self.number} tensor {i}")
            lo, peak, positive = self.ranges.get(i, (math.inf, 0, math.inf))
            if low > 0 or high < 0:
                minimum = min(abs(low), abs(high))
            elif i in self.sensitive:
                if i in self.denominators and np.any(v == 0):
                    self.zeros.add(i)
                minimum = float(np.min(np.abs(v), where=v != 0, initial=np.inf))
            else:
                minimum = math.inf
            self.ranges[i] = min(lo, low), max(peak, abs(low), abs(high)), min(positive, minimum)

    def const(self, i):
        return _constant(self.model, self.graph, i, TYPE.FLOAT32, "<f4")

    def scalar(self, value):
        return self.constant(np.asarray(value, dtype="<f4"))

    def constant(self, value):
        key = value.shape, value.tobytes()
        if key not in self.buffers:
            self.buffers[key] = append_buffer(self.model, value)
        if key not in self.constants:
            self.constants[key] = append_tensor(self.graph, f"cpu16/constant/{len(self.constants)}",
                                                TYPE.FLOAT32, value.shape, self.buffers[key])
        return self.constants[key]

    def temp(self, i):
        t = self.graph.tensors[i]
        if t.type != TYPE.FLOAT32:
            raise Error(f"Need float32 storage to repair graph {self.number} tensor {i}")
        new = append_tensor(self.graph, f"cpu16/{i}/{len(self.graph.tensors)}", t.type, shape(t))
        self.graph.tensors[new].shapeSignature = t.shapeSignature
        return new

    def scale(self, i, power, op):
        value = self.const(i)
        if value is not None:
            scaled = np.ldexp(value, power)
            if not np.all((scaled == 0) | ((np.abs(scaled) >= NORMAL) & (np.abs(scaled) <= FP16_MAX))):
                raise Error(f"No safe scale for graph {self.number} constant tensor {i}")
            return self.constant(scaled)
        j = self.temp(i)
        self.before[id(op)].append(operation(self.model, OP.MUL, [i, self.scalar(2.**power)], [j], S.MulOptionsT()))
        return j

    def correct(self, op, power, log=False):
        i = int(op.outputs[0])
        raw = self.temp(i)
        op.outputs = [raw]
        if log:
            correction = operation(self.model, OP.SUB, [raw, self.scalar(power * math.log(2))], [i], S.SubOptionsT())
        else:
            correction = operation(self.model, OP.MUL, [raw, self.scalar(2.**power)], [i], S.MulOptionsT())
        self.after[id(op)].append(correction)

    @staticmethod
    def replace(op, old, new):
        op.inputs = [new if i == old else int(i) for i in op.inputs]

    def lift(self, site, pair, minimum, label, report):
        eps = self.const(site.epsilon) if site.epsilon is not None else None
        measured = minimum
        if eps is not None:
            minimum = min(minimum, float(eps.min()))
            # A later SUM can accumulate many copies of the epsilon change.
            measured = min(measured, self.ranges[site.add.outputs[0]][0])
        if minimum >= NORMAL:
            return 0, 0
        required = max(1, math.ceil(math.log2(NORMAL / minimum) / 2))
        peak = max(self.ranges[i][1] for i in site.path)
        xpeak = max(self.ranges[i][1] for i in site.operands)
        if pair:
            xpeak = max(xpeak, self.ranges[pair[0]][1])
        # The operand of RSQRT has a lower ceiling than other numbers.
        root, top = 0, FP16_MAX
        if _kind(self.model, site.recip) == OP.RSQRT:
            root, top = self.ranges[site.recip.inputs[0]][1], RSQRT_LIMIT
        # Prefer |2**k x| <= 120 and k <= 5, which leaves room for larger inputs.
        # If only epsilon needs another bit, apply that bit after the mean
        # and to the numerator, so a large outlier cannot overflow SQUARE.
        k = next((p for p in range(max(5, min(15, required)), 0, -1)
                  if xpeak * 2**p <= 120 and peak * 4**p <= FP16_MAX / 4 and root * 4**p <= top / 4), 0)
        # A small operand needs more bits: go on with one bit of headroom instead of two.
        k = next((p for p in range(min(5, required), k, -1)
                  if xpeak * 2**p <= 180 and peak * 4**p <= FP16_MAX / 2 and root * 4**p <= top / 2), k)
        if not k and xpeak * 2 <= 240 and peak * 4 <= 240**2 and root * 4 <= top / 2:
            k = 1  # Use the remaining headroom for the first bit only.
        total = max(k, required)
        if (not k or total > 15 or xpeak * 2**total > FP16_MAX or
                (not pair and k > 14 and _kind(self.model, site.recip) == OP.SQRT) or
                (total > k and (not pair or not site.reductions or site.add is None or
                                site.add.outputs[0] != site.recip.inputs[0] or total - k > 7 or
                                self.ranges[site.recip.inputs[0]][1] * 4**total > top / 4))):
            if eps is None or NORMAL / 4**k - float(eps.min()) > 5.e-3 * measured:
                raise Error(f"{label} has no safe k before SQUARE (peak {xpeak:.7g}, minimum including epsilon "
                            f"{minimum:.7g}, need {required} bit(s))")
            # Only the epsilon is too small. Raise it to the smallest number that survives if
            # that moves the reciprocal root by at most 0.25 %. Silence stays finite.
            total = k
            raised = np.maximum(np.ldexp(eps, 2 * k), NORMAL)
            if np.any(raised > FP16_MAX):
                raise Error(f"{label} has no safe scale for epsilon")
            self.replace(site.add, site.epsilon, self.constant(raised))
            report(f"{label}: minimum epsilon {float(eps.min()):.7g} could flush to zero. "
                   f"Raised to {NORMAL / 4**k:.7g} before scaling.")
            if not k:
                return 0, 0
        elif eps is not None:
            self.replace(site.add, site.epsilon, self.scale(site.epsilon, 2 * total, site.add))
        if pair:
            x, first, terminal = pair
            scaled = self.scale(x, k, first)
            self.replace(first, x, scaled)
            if total > k:
                variance = next(int(i) for i in site.add.inputs if i in site.path)
                self.replace(site.add, variance, self.scale(variance, 2 * (total-k), site.add))
                scaled = self.scale(x, total, terminal)
            self.replace(terminal, x, scaled)
        else:
            for i in site.operands:
                self.replace(site.square, i, self.scale(i, k, site.square))
            self.correct(site.recip, k if _kind(self.model, site.recip) == OP.RSQRT else -k)
        return k, 2 * total

    def standalone(self, op, kind, i, minimum, label):
        # A MUL on an already flushed edge would multiply zero. Move the
        # scale into a constant or the producer, leaving other readers alone.
        bits = math.ceil(math.log2(NORMAL / minimum))
        if kind in (OP.SQRT, OP.RSQRT):
            bits += bits % 2
        fail = Error(f"{label}: no safe scale to prevent precision loss if this operand "
                     "becomes 0 on an ARM CPU. Use float32 for this model")
        if (bits > 14 or self.ranges[i][1] * 2**bits > (RSQRT_LIMIT / 4 if kind == OP.RSQRT else FP16_MAX)
                or not _plain(op)):
            raise fail
        if self.const(i) is not None:
            scaled = self.scale(i, bits, op)
        else:
            producer = self.match.producer.get(i)
            if not _plain(producer) or len(producer.outputs) != 1:
                raise fail
            clone = copy(producer)
            clone.inputs = list(producer.inputs)
            kind_in = _kind(self.model, producer)
            if kind_in in (OP.MUL, OP.DIV):
                ports = [0]
                if kind_in == OP.MUL and self.const(clone.inputs[1]) is not None:
                    ports = [1]
            elif kind_in in (OP.ADD, OP.SUB):
                ports = [0, 1]
            else:
                raise fail
            for port in ports:
                j = int(clone.inputs[port])
                if self.const(j) is None and (self.ranges[j][1] * 2**bits > FP16_MAX or self.ranges[j][2] < NORMAL):
                    raise fail
                clone.inputs[port] = self.scale(j, bits, op)
            scaled = self.temp(i)
            clone.outputs = [scaled]
            self.before[id(op)].append(clone)
        op.inputs = list(op.inputs)
        op.inputs[int(kind == OP.DIV)] = scaled
        power = {OP.SQRT: -bits//2, OP.RSQRT: bits//2, OP.DIV: bits, OP.LOG: bits}[kind]
        self.correct(op, power, kind == OP.LOG)
        return bits

    def apply(self, report):
        histogram = Counter()
        for op, kind, i in sites(self.model, self.graph):
            lo, peak, positive = self.ranges[i]
            if kind == OP.DIV and i in self.zeros:
                raise Error(f"graph {self.number} DIV tensor {i} has a zero denominator in float32")
            minimum = positive if kind in (OP.SQRT, OP.DIV) else lo
            label = f"graph {self.number} {op_name(self.model, op)} tensor {i} minimum {minimum:.7g}"
            if lo < 0 and kind != OP.DIV or minimum <= 0:
                raise Error(f"{label} is outside the safe domain")
            # A single bad reciprocal can be hidden by larger, correct outputs.
            if kind == OP.RSQRT and (peak >= RSQRT_LIMIT or np.float16(peak) >= RSQRT_LIMIT):
                advice = ("It is an input of the file, so run fit16 with --inputs-dir, --out-dir and "
                          "--print-scales on a file with this signature alone, and multiply this input in your app by the "
                          "factor it prints"
                          if i in self.graph.inputs else "Run fit16 on the model first, then cpu16 on the new file")
                raise Error(f"graph {self.number} RSQRT tensor {i} reaches {peak:.7g} (at least 16384 after rounding). "
                            f"In 16-bit floats, ARM CPUs return 1.5 times the right answer from 16384 on. {advice}")
            if minimum < NORMAL:
                report(f"{label}: precision loss if this operand becomes 0 on an ARM CPU")
            bits = 0
            if id(op) in self.paths:
                site, pair = self.paths[id(op)]
                k, bits = self.lift(site, pair, minimum, label, report)
                if k:
                    histogram[k] += 1
            elif minimum < NORMAL:
                bits = self.standalone(op, kind, i, minimum, label)
            if kind == OP.RSQRT and np.float16(peak * 2**bits) >= RSQRT_LIMIT / 4:
                report(f"graph {self.number} RSQRT tensor {op.inputs[0]} reaches {peak * 2**bits:.7g} before rounding. "
                       "From 16384 on, ARM CPUs return 1.5 times the right answer in 16-bit floats, "
                       "so include your largest inputs")
        self.graph.operators = [node for op in self.graph.operators
                                for node in (*self.before[id(op)], op, *self.after[id(op)])]
        return histogram


def _observed_model(source, path, watched):
    # Expose just the operands as extra outputs. Keeping all activations live
    # would take over 11 GiB on a long vocoder input, even before scratch space.
    model = copy(source.model)
    model.metadata = [e for e in items(model.metadata) if name(e.name) != PRECISION_KEY]
    model.subgraphs = [copy(g) for g in model.subgraphs]
    model.signatureDefs = [copy(s) for s in items(model.signatureDefs)]
    for gi, indices in watched.items():
        g = model.subgraphs[gi]
        extra = sorted(indices.difference(g.outputs))
        g.outputs = [*g.outputs, *extra]
        for sig in model.signatureDefs:
            if sig.subgraphIndex == gi:
                sig.outputs = [*sig.outputs, *(S.TensorMapT(name=f"observe/{i}".encode(), tensorIndex=i)
                                              for i in extra)]
    return write_verified(path, model)


def protect(source, picked, unmeasured=False, *, references=None, report=print):
    """Measure all real cases before mutating the model that will be marked."""
    missing = [key for key, cases in picked.items() if not cases]
    if missing:
        msg = f"Signature(s) {', '.join(missing)} have no cases and were not measured."
        if not unmeasured:
            raise Error(msg + " Supply inputs or use --unmeasured")
        report(msg)
    buffers = {}
    graphs = {source.signatures[k].graph for k, cases in picked.items() if cases}
    repairs = {gi: Repair(source.model, gi, buffers) for gi in sorted(graphs)}
    watched = {gi: r.watch for gi, r in repairs.items()}
    with TemporaryDirectory() as work:
        ref = execution_model(source, "cpu16")
        observed = _observed_model(ref, Path(work) / "observed.tflite", watched) if any(watched.values()) else ref
        for key, cases in picked.items():
            sig = source.signatures[key]
            if not cases or not watched[sig.graph] and references is None:
                continue
            repair = repairs[sig.graph]
            runner = CpuRunner(observed, sig, reference=True)
            for case, values in cases:
                runner.invoke(values)
                if references is not None:
                    references[key, case.path] = {label: runner.tensor(i) for label, i in sig.outputs.items()}
                repair.observe(runner)
            report(f"{key}: measured {len(repair.sensitive)} sensitive operands on {len(cases)} case(s).")
            del runner
    counts = Counter()
    for repair in repairs.values():
        counts.update(repair.apply(report))
    report(f"Scaled {sum(counts.values())} paths before squaring. "
           f"Path counts by power of two {dict(sorted(counts.items()))}.")
