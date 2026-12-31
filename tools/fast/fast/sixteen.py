"""Follow the decode graph with the same tokens in three precisions."""
import copy
import gc
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from . import check_definitions, embedder, lift, moe, precision, progress, simulate
from .check_file import Line, Matrix
from .check_run import look_up
from .container import Container
from .errors import Refused, Unusable
from .inplace import find_decoder
from .old_graph import Model, OUTSIDE, constant
from .report import peak_memory
from .sixteen_ops import CACHE, DELTA, LOOKUP, MOVES, PRODUCT, SDPA, STATE, Kernels, cache_scores, experts
from .sixteen_product import half, project
from .sixteen_read import Reading, sample_positions, samples, same_file
from .stored import StoredFilter, StoredMatrix
from .template_render import TemplateError

LIMITS = dict(mean_kl=0.001, worst_kl=0.05, changed_share=0.05)
MODES = ("fp32", "fp16", "fp16_fp32_accum")


def decoder(container, plan=None):
    """Read either the file or the exact pieces waiting to be written, including lifts."""
    section = find_decoder(container)
    if plan is None:
        return Model(container.source, section.begin, lambda group: container.weights_of(group.partition(":")[2].lower() or section.model_type))
    if hasattr(plan, "old"):
        sections = plan.parts if plan.lifts else plan._parts()
        pieces = {kind: list(data()) for kind, _, data in sections if kind in ("TFLiteModel", "TFLiteWeights")}
    else:
        pieces = {s.kind: data if isinstance(data, list) else [data]
                  for s, (_, _, data) in zip(container.sections, plan.plan.sections, strict=True) if s.model_type == section.model_type}
    groups = {OUTSIDE: pieces.get("TFLiteWeights", [])}
    for s in container.sections:
        if s.kind == "TFLiteWeights" and s.model_type != section.model_type:
            groups[f"{OUTSIDE}:{s.items['model_type']}"] = [container.data(s)]
    return lift.assembled(pieces["TFLiteModel"], groups).places


class MissingDecode(Refused):
    pass


def decode_call(model):
    if "decode" not in model.signature_names:
        raise MissingDecode("The model has no decode signature. Use a model with a decode signature.")
    call = model.signature("decode")
    if "mask" not in call.inputs:
        raise MissingDecode("The decode signature has no mask input. Use a model with a decode mask.")
    return call


class Broken(Exception):
    pass


class Weight:
    """Give the check's row reader the codes of a matrix in the file or the planned graph."""

    floats = Matrix.floats
    bias = None

    def __init__(self, stored, walk, gpu=True):
        self.rows, self.columns = stored.shape
        self.bits, self.scales, self.raised = stored.bits, None, None
        self.codes = np.frombuffer(stored.codes(0, self.rows), "u1").reshape(self.rows, -1)
        if stored.scale_bits:
            scales = np.frombuffer(stored.scales(0, self.rows), "<f2" if stored.scale_bits == 16 else "<f4")
            self.scales = scales.reshape(self.rows, -1)
            self.inspect(walk, gpu)
            if gpu and walk.where["operator"] == LOOKUP:
                self.raised = copy.copy(self)
                scales = self.scales.astype("f4")
                if walk.coarse:
                    scales = np.where(scales > 0, np.maximum(scales, lift.LINE), scales)
                self.raised.scales = half(scales)

    @classmethod
    def expert(cls, walk, codes, scales, width, bits):
        w = cls.__new__(cls)
        w.rows, w.columns, w.bits = len(codes), width, bits
        w.codes, w.scales = codes, scales
        if not scales.shape[1] or width % scales.shape[1]:
            raise Refused("invalid expert block")
        w.inspect(walk, True)
        return w

    def inspect(self, walk, gpu):
        if not np.isfinite(self.scales).all() or self.scales.min() < 0:
            raise Refused("invalid weight scale")
        if gpu and walk.coarse and self.scales.min() < lift.LINE:
            blocks = self.codes.reshape(self.rows, self.scales.shape[1], -1)
            low, small = None, set()
            for first in range(0, self.rows, 512):
                group = self.scales[first:first+512]
                rows, cols = np.where((group > 0) & (group < lift.LINE))
                rows += first
                live = np.flatnonzero(blocks[rows, cols].any(-1))
                if len(live) and low is None:
                    low = int(rows[live[0]]), int(cols[live[0]])
                small.update(rows[live].tolist())
            if small:
                r, c = low
                walk.both("failure", walk.where | dict(reason="weight scale below 2^-14", value=float(self.scales[r, c]), row=r, block=c,
                                                       rows=len(small), of=self.rows))


class Walk(Kernels):
    widen, wide, ablation = frozenset(), False, ""

    def __init__(self, call, pieces, pool, container=None, coarse=True):
        self.call, self.pool, self.container = call, pool, container
        self.coarse, self.saved = coarse, {}
        self.slots = call.inputs["mask"].shape[-1]
        self.compact = cache_scores(call.graph.operators, self.slots, call.inputs["mask"])
        self.masked, self.cache = {call.inputs["mask"]}, {}
        self.pieces, self.ranges = pieces, {}
        start = 0
        for name, ids in pieces.items():
            end = start + len(ids) - 1
            self.ranges[name] = slice(start, end)
            start = end
        self.n = start
        if any(s.stop - s.start > self.slots for s in self.ranges.values()):
            raise Refused("piece exceeds the cache")
        self.tokens, self.next = (np.concatenate([ids[s] for ids in pieces.values()]).astype("i4") for s in (slice(None, -1), slice(1, None)))
        self.pos = np.concatenate([np.arange(len(ids) - 1, dtype="i4") for ids in pieces.values()])
        self.where, self.peaks, self.details = {}, {}, {"limits": LIMITS}
        self.details["by_operator"] = self.peaks
        self.reports = [None, self.details, dict(limits=LIMITS, by_operator={})]
        self.overflow = [None] * 3
        self.elapsed = 0.
        self.more = False
        self.probe = False
        # A graph can spell a recurrence out in ordinary operators. Feed its state ports back one call at a time.
        hidden = {t for op in call.graph.operators if op.kind in STATE for t in op.inputs}
        self.feedback = {call.outputs[k]: t for k, t in call.inputs.items()
                         if k.startswith("kv_cache_") and not k.startswith(("kv_cache_k_", "kv_cache_v_"))
                         and k in call.outputs and t not in hidden}

    def both(self, field, value):
        for d in self.reports[1:]:
            d.setdefault(field, value)

    def fail(self, why, value, **more):
        fault = self.where | dict(reason=why, value=value if np.isfinite(value) else str(value)) | more
        self.both("failure", fault)
        raise Broken(failure(self.details["failure"]))

    def check(self, x, small, rounded=False, mask=False):
        if x.dtype.kind != "f":
            return x
        x = x.astype("f4", copy=False)
        observed = np.where(np.arange(x.shape[-1]) <= self.pos.reshape(-1, 1, 1, 1, 1), x, 0) if mask else x
        lo, hi = float(observed.min()), float(observed.max())
        peak = max(-lo, hi)
        if not small or self.wide:
            if not np.isfinite(peak):
                self.fail("not finite in 32 bits", peak)
            return x
        d, kind = self.reports[small], self.where["operator"]
        if not np.isfinite(peak) or peak > precision.LARGEST:
            bad = ~np.isfinite(observed) | (np.abs(observed) > precision.LARGEST)
            i = int(bad.argmax())
            at = i // (x.size // self.n) if x.shape[:1] == (self.n,) else 0
            name = next(name for name, s in self.ranges.items() if s.start <= at < s.stop)
            v = float(observed.flat[i])
            fault = self.where | dict(reason="outside 16 bits", value=v if np.isfinite(v) else str(v),
                                      piece=name, position=int(self.pos[at]), index=i)
            # An exponential may overflow on the way to a saturation or an unused branch.
            if not np.isfinite(half(np.array(peak))):
                if kind == "EXP" and np.isfinite(peak):
                    self.overflow[small] = fault
                elif not self.overflow[small] or np.isfinite(peak):
                    d.setdefault("failure", fault)
        if np.isfinite(peak):
            peaks = d["by_operator"]
            peaks[kind] = max(peaks.get(kind, 0.), peak)
            if peak > d.get("largest", {}).get("value", -1):
                d["largest"] = self.where | dict(value=peak, share=peak / precision.LARGEST)
        return x if rounded else half(x)

    def inputs(self):
        values = {}
        for name, t in self.call.inputs.items():
            if t in self.feedback.values():
                values[t] = self.saved[t] if self.pos[0] else (np.zeros((1, *t.shape), "f4"),) * 3
                continue
            if name.startswith("kv_cache_"):
                x = None
            elif name == "input_pos":
                x = self.pos
            elif name == "param_tensor":
                x = np.zeros((self.n, 7), "i4")
                x[:, :3] = np.stack([self.pos, self.pos + 1, self.pos + 1], 1)
            elif name == "mask":
                allowed = np.arange(self.slots) <= self.pos[:, None]
                x = allowed if t.type == "BOOL" else np.where(allowed, 0., -np.inf).astype("f4")
            elif name == "tokens":
                x = self.tokens
            elif name == "embeddings":
                shape = SimpleNamespace(vocab=self.call.outputs["logits"].shape[-1], hidden=t.shape[-1])
                x = look_up(Weight(embedder.table_of(self.container, shape), self, False), self.tokens)
                self.where = dict(operator="embeddings", layer=0)
                x = x.reshape(self.n, *t.shape)
                values[t] = x, self.check(x, 1), self.check(x, 2)
                continue
            else:
                raise Refused(f"input {name}")
            x = None if x is None else x.reshape(self.n, *t.shape)
            if name == "mask" and x.dtype.kind == "f":
                m = np.maximum(x, -45824)
                values[t] = x, m, m
            else:
                values[t] = x, x, x
        return values

    def run(self, size=None):
        """Carry the last unfinished piece across the cut. Keys are visits, even for shared layers."""
        n, ranges, pos, tokens, targets = self.n, self.ranges, self.pos, self.tokens, self.next
        size = 1 if self.feedback else size or min(128, max(1, 524288 // self.slots))
        results = []
        for start in range(0, n, size):
            end = min(start + size, n)
            self.n = end - start
            self.ranges = {k: slice(max(s.start, start)-start, min(s.stop, end)-start)
                           for k, s in ranges.items() if s.stop > start and s.start < end}
            self.pos, self.tokens, self.next = pos[start:end], tokens[start:end], targets[start:end]
            self.more = end < n and pos[end] > 0
            self.used = min(self.slots, (int(self.pos.max()) // 128 + 1) * 128)
            path = "coarser" if self.coarse else "wider"
            progress.part(f"{path} kernels, positions {start+1} to {end} of {n}")
            results.append(self.part())
        self.n, self.ranges, self.pos, self.tokens, self.next = n, ranges, pos, tokens, targets
        if isinstance(results[0], tuple):
            return tuple(np.concatenate(group, axis=-1) for group in zip(*results))
        return np.concatenate(results)

    def part(self):
        steps = self.steps()
        result = None
        while True:
            try:
                xs, shape = steps.send(result)
            except StopIteration as done:
                return done.value
            result = self.product(xs, shape)

    def steps(self):
        """Pause at each matrix so several trials can read it together."""
        graph = self.call.graph
        last = {t: op for op in graph.operators for t in op.inputs}
        origins = {}
        self.wide = False
        values = self.inputs()
        positions = {self.call.inputs[name] for name in ("input_pos", "param_tensor") if name in self.call.inputs}
        layer = 0
        for index, op in enumerate(graph.operators):
            progress.place(index + 1, len(graph.operators))
            kind = op.kind
            self.wide = op in self.widen and not (self.ablation == "softmax" and kind != "SOFTMAX")
            for t in op.inputs:
                if t and (m := re.search(r"(?:^(?:weight:)?|DecoderLayer_|layers[._])(\d+)[./]", t.name)):
                    layer = int(m[1])
            self.where = dict(operator=kind, layer=layer, number=op.at if not op.added else -1)
            if kind not in STATE and kind not in simulate.COPIED and op.body is None:
                raise Refused("unknown operator")
            if kind not in CACHE | STATE and not op.added and op.outputs[0] is not self.call.outputs["logits"]:
                if any(self.n * math.prod(t.shape) > 150_000_000 for t in op.outputs):
                    raise Refused("result too large for this check")
            xs = []
            for i, t in enumerate(op.inputs):
                if kind == moe.MOE and i == 3:
                    break
                if t is None:
                    pair = None, None, None
                elif t in values:
                    pair = values[t]
                    if pair[0] is None and kind not in CACHE | STATE and not op.added:
                        raise Refused("unknown use of a state")
                    if t in self.cache and kind not in ("BATCH_MATMUL", "odml.runtime_bmm", "odml.sdpa_transposed", SDPA) and not op.added:
                        raise Refused("unknown use of a cache")
                elif not constant(graph, t):
                    raise Refused(f"{kind} has an unknown input")
                elif kind in (PRODUCT, LOOKUP) and i == 1:
                    w = Weight(StoredMatrix(graph, t), self)
                    pair = w, w.raised or w, w.raised or w
                else:
                    if math.prod(t.shape) > 64_000_000:
                        raise Refused("constant too large for this check")
                    if kind == "DEPTHWISE_CONV_2D" and i == 1 and t.type == "INT8":
                        x = StoredFilter(graph, t).floats().reshape(t.shape)
                    else:
                        x = t.values()
                    if x.dtype.kind == "f":
                        x = x.astype("f4", copy=False)
                        y = half(x)
                        bad = np.isinf(y)
                        if bad.any():
                            value = float(x.flat[np.where(bad, np.abs(x), 0).argmax()])
                            self.both("failure", self.where | dict(reason="constant outside 16 bits", value=value))
                            self.both("invalid", True)
                        if self.wide:
                            y = x
                        pair = x, y, y
                        if (kind == "ADD" and x.size == 1 and x.item() > 0 and not pair[1].item()
                                and op.outputs[0] in last and last[op.outputs[0]].kind == "RSQRT"):
                            self.both("failure", self.where | dict(reason="epsilon rounds to zero", value=float(x.item())))
                    else:
                        pair = x, x, x
                xs.append(pair)
            # Follow an overflow only along edges that still carry an infinity or NaN.
            for i in (1, 2):
                self.overflow[i] = next((origins[t, i] for t in op.inputs if (t, i) in origins), None)
            if kind in DELTA:
                self.decay(xs[4], xs[6][0] if len(xs) > 6 else None)
            if kind == moe.MOE:
                out = [experts(self, op, xs, Weight)]
            elif kind == PRODUCT:
                if op.option(1, "b"):
                    raise Refused("shuffled weights")
                fused = op.option(0, "b")
                logits, factors = op.outputs[0] is self.call.outputs["logits"], None
                if logits:
                    if index + 1 != len(graph.operators):
                        raise Refused(f"another operator after the scores ({graph.operators[index + 1].kind})")
                elif index + 2 == len(graph.operators):
                    end = graph.operators[-1]
                    if (end.kind == "MUL" and end.inputs[0] is op.outputs[0] and end.outputs[0] is self.call.outputs["logits"]
                            and constant(graph, end.inputs[1]) and end.inputs[1].name.startswith(lift.PREFIX.decode() + "factor_")
                            and end.inputs[1].shape == (xs[1][0].rows,) and not end.option(0, "b")):
                        factors = end.inputs[1]
                if logits or factors is not None:
                    if fused:
                        raise Refused("The final FULLY_CONNECTED has a fused activation. Use a model with an unfused output projection.")
                    return (yield from (self.scores(xs) if logits else self.scores(xs, factors.values())))
                out = [simulate.BUILT_IN[fused]((yield xs, op.outputs[0].shape))]
            else:
                columns = []
                for i, inputs in enumerate(zip(*xs)):
                    if i and self.reports[i].get("invalid"):
                        columns.append(columns[0])
                    else:
                        columns.append(self.compute(op, list(inputs), 0 if self.wide and self.ablation != "attention" else i))
                out = zip(*columns, strict=True)

            for t, triple in zip(op.outputs, out, strict=True):
                a, b, c = triple
                if op.added:
                    values[t] = triple
                    continue
                if kind in CACHE:
                    self.cache[t] = op
                if t.type.startswith("INT") and positions.intersection(op.inputs):
                    positions.add(t)
                if kind == "CAST" and t.type == "FLOAT32" and op.inputs[0] in positions:
                    lost = b != half(b)
                    direct = b.size == self.n and np.array_equal(b.ravel(), self.pos)
                    if lost.any() or self.probe and direct and self.slots > 2049:
                        value = float(b.flat[lost.argmax()]) if lost.any() else 2049.
                        self.both("failure", self.where | dict(reason="inexact integer", value=value))
                if kind in STATE and t is op.outputs[1]:
                    if t in last:
                        raise Refused("another reader of the state")
                    continue
                masked = len(t.shape) == 4 and t.shape[-1] == self.slots and any(u in self.masked for u in op.inputs) and kind != "SOFTMAX"
                if masked:
                    self.masked.add(t)
                checked = tuple(a if i and self.reports[i].get("invalid") else self.check(y, i, kind in MOVES, masked)
                                for i, y in enumerate(triple))
                for i in (1, 2):
                    if self.overflow[i] and not np.isfinite(checked[i]).all():
                        origins[t, i] = self.overflow[i]
                if t in self.feedback and self.more:
                    self.saved[self.feedback[t]] = tuple(y.copy() for y in checked)
                if t in last:
                    if last[t].kind in ("LOG", "RSQRT"):
                        for i in (1, 2):
                            lost = (a > 0) & (checked[i] == 0)
                            if lost.any():
                                self.reports[i].setdefault("failure", self.where | dict(
                                    reason=f"rounded to zero before {last[t].kind}", value=float(a.flat[lost.argmax()])))
                    values[t] = checked
            for t in op.inputs:
                if last[t] is op:
                    values.pop(t, None)
        raise Refused("unknown output")

    def decay(self, inputs, count=None):
        """A saturated log decay is harmless only when the retained fraction would round to zero anyway."""
        for i in (1, 2):
            d = self.reports[i]
            if self.overflow[i]:
                steps = np.arange(inputs[0].shape[-1])
                live = (self.pos[:, None] > 0) | (steps > 0)
                if count is not None:
                    live &= steps < count.reshape(self.n, 1)
                lost = np.isneginf(inputs[i]) & (half(np.exp(inputs[0])) > 0) & live[:, None, None, :]
                if lost.any():
                    j = lost.argmax()
                    d.setdefault("failure", self.overflow[i] | dict(retained=float(np.exp(inputs[0].flat[j])), reader=self.where))

    def product(self, xs, shape):
        start = time.monotonic()
        y = project(xs[0], xs[1][0], self.pool, self.coarse, self.wide).reshape(3, self.n, *shape)
        if len(xs) > 2 and xs[2][0] is not None:
            for z, bias in zip(y, xs[2]):
                z += bias
        self.elapsed += time.monotonic() - start
        return y

    def scores(self, xs, factors=None):
        """Combine full-vocabulary softmax denominators and KL numerators in strips."""
        w = xs[1][0]
        top = np.full((3, self.n), -np.inf)
        total, gap = np.zeros_like(top), np.zeros_like(top[1:])
        chosen, predicted = np.empty_like(top), np.zeros_like(top, dtype=int)
        if self.next.min() < 0 or self.next.max() >= w.rows:
            raise Refused("token outside the vocabulary")
        for first in range(0, w.rows, 4096):
            progress.place(first + 1, w.rows, "vocabulary row")
            s = slice(first, first + 4096)
            part = copy.copy(w)
            part.total_rows = w.rows
            part.codes = w.codes[s]
            part.rows = len(part.codes)
            if w.scales is not None:
                part.scales = w.scales[s]
            strip = [xs[0], (part,) * 3]
            if len(xs) > 2 and xs[2][0] is not None:
                strip.append([x[s] for x in xs[2]])
            ys = yield strip, (part.rows,)
            inside = (self.next >= first) & (self.next < s.stop)
            for i, y in enumerate(ys):
                y[:] = self.check(y, i)
                if factors is not None:
                    y *= factors[s]
                    if i:
                        y[:] = half(y)
                if i and not np.isfinite(y).all():
                    d = self.reports[i]
                    d.setdefault("failure", self.overflow[i] or self.where | dict(reason="invalid logits", value="nonfinite"))
                    d["invalid"] = True
                    y[:] = ys[0]
                chosen[i, inside] = y[inside, self.next[inside] - first]
                high = y.max(1)
                better = high > top[i]
                predicted[i, better] = first + y[better].argmax(1)
                new = np.maximum(top[i], high)
                factor = np.exp(top[i] - new)
                prob = np.exp(y - new[:, None])
                total[i] = total[i] * factor + prob.sum(1)
                if i == 0:
                    p, gap = prob, gap * factor
                else:
                    gap[i-1] += (p * (ys[0].astype("f8") - y)).sum(1)
                top[i] = new
        logz = top + np.log(total)
        return chosen - logz, np.maximum(0., gap / total[0] + logz[1:] - logz[0]), predicted[0] != predicted[1:]


def location(place):
    return f"{place['operator']} in layer {place['layer']}"


def failure(fault):
    if "rows" in fault:
        return (f"{fault['reason']}, which a GPU raises, in {fault['rows']:,} of {fault['of']:,} rows of the weights "
                f"at {location(fault)} (row {fault['row']:,}: {fault['value']:.3g})")
    return f"{fault['reason']} at {location(fault)} ({fault['value']})"


def numbers(logs, kl, changed, s):
    return dict(tokens=len(kl[s]), logp32=float(logs[0, s].mean()), logp16=float(logs[1, s].mean()),
                mean_kl=float(kl[s].mean()), worst_kl=float(kl[s].max()), changed=int(changed[s].sum()), changed_share=float(changed[s].mean()))


def column(walk, logs, kl, changed, i):
    d = walk.reports[i]
    if d.get("invalid"):
        return Line(False, failure(d["failure"]), d)
    logs, kl, changed = logs[[0, i]], kl[i-1], changed[i-1]
    d.update(numbers(logs, kl, changed, slice(None)))
    d["pieces"] = {name: numbers(logs, kl, changed, s) | {"ids": walk.pieces[name]} for name, s in walk.ranges.items()}
    d["windows"] = {name: [numbers(logs, kl, changed, slice(i, min(s.stop, i + 512))) for i in range(s.start, s.stop, 512)]
                    for name, s in walk.ranges.items() if s.stop - s.start > 512}
    p = d["largest"]
    worst = int(kl.argmax())
    piece = next(name for name, s in walk.ranges.items() if s.start <= worst < s.stop)
    d["worst_at"] = dict(piece=piece, position=int(walk.pos[worst]))
    text = (f"{p['value']:.6g} ({p['share']:.2%} of 65,504) after {location(p)}, "
            f"mean KL {d['mean_kl']:.3g}, worst {d['worst_kl']:.3g}, {d['changed']} of {d['tokens']} likeliest tokens change")
    if "failure" in d:
        return Line(False, failure(d["failure"]) + ", " + text, d)
    if any(d[k] > v for k, v in LIMITS.items()):
        return Line(False, f"next-token chances differ too much, worst KL at {piece} position {walk.pos[worst]}, " + text, d)
    return Line(True, text, d)


def allowed_modes(walk):
    # A short sample cannot establish that a long conversation is safe with half sums.
    note = find_decoder(walk.container).items.get(precision.NOTE) if walk.container else None
    wide = precision.for_room(walk.slots) or note == precision.NOTES[precision.ACCUM]
    return MODES[2:] if wide else MODES[1:]


def judge(walk, logs, kl, changed, wanted=None):
    lines = {MODES[i]: column(walk, logs, kl, changed, i) for i in (1, 2)}
    allowed = allowed_modes(walk)
    best = next((name for name in allowed if lines[name].passed), "fp32")
    key = wanted or (best if best != "fp32" else allowed[0])
    line = lines[key]
    details = line.details | dict(recommended=best, columns={k: v._asdict() for k, v in lines.items()}, product_seconds=walk.elapsed)
    label = best if key == best else f"{best} recommended, {key} checked"
    if key not in allowed:
        return Line(False, "This file needs sums in 32 bits.", details)
    return Line(line.passed, f"{label}, {line.sentence}", details)


def check(container, threads, plan=None, wanted=None, pieces=None, reading=None):
    progress.step("checking 16-bit activations" + (" in the planned graph" if plan else ""))
    walk = None
    try:
        call = decode_call(decoder(container, plan))
        precision.check_cache(call)
        standard = pieces is None
        if standard:
            pieces = sample_positions(container, call.inputs["mask"].shape[-1])
        with ThreadPoolExecutor(threads) as pool, np.errstate(all="ignore"):
            def measure(coarse):
                nonlocal walk
                walk = Walk(call, pieces, pool, container, coarse)
                walk.probe = standard
                scores = walk.run()
                if reading and coarse:
                    reading.collect(walk, scores[0], MODES)
                return judge(walk, *scores, wanted)

            line = measure(True)
            first = line.details["columns"][wanted or allowed_modes(walk)[0]]
            fault = first["details"].get("failure", {})
            if not first["passed"] and (not fault or fault.get("reason") == "weight scale below 2^-14"
                                        or fault.get("operator") in ("LOGISTIC", PRODUCT, "odml.sdpa_transposed")):
                other = measure(False)
                line.details["alternative"] = other._asdict()
                if other.passed != line.passed or other.details["recommended"] != line.details["recommended"]:
                    return Line(line.passed, f"{line.sentence}. With contracted weights and wider kernels, {other.sentence}", line.details)
            return line
    except (precision.ByteCache, MissingDecode):
        raise
    except Broken as error:
        return Line(False, str(error), walk.details)
    except (Refused, TemplateError, ValueError, KeyError, IndexError, TypeError, check_definitions.Disagree) as error:
        if walk and "failure" in walk.details:
            return Line(False, failure(walk.details["failure"]), walk.details)
        where = walk.where if walk else {}
        return Line(None, (location(where) + ", " if where else "") + " ".join(str(error).split()), where)


def words(line):
    return "16 bits  " + {True: "ok", False: "failed", None: "cannot tell"}[line.passed] + "  " + line.sentence


def proposed(path, threads, pieces=None):
    """Use the writer's selection and lifts. The resulting plan cannot be written."""
    from .plans import graph_plan

    try:
        call = decode_call(decoder(Container(path)))
        form = precision.for_room(call.inputs["mask"].shape[-1]) or precision.FORM
        plan = graph_plan(path, [form], None, None, False, False, False, for_check=True)
        container = plan.old.container if hasattr(plan, "old") else plan.container
        return check(container, threads, plan, pieces=pieces)
    except (Refused, Unusable) as error:
        return Line(False, "no proposed file, " + " ".join(str(error).split()), {"refused": True})


def run(args):
    from .new_file import whole_or_none

    if args.ablate:
        from . import sixteen_ablate
        return sixteen_ablate.run(args)
    if args.graph_only:
        from . import sixteen_graph
        return sixteen_graph.run(args)
    if args.file.startswith("https://"):
        raise Unusable("sixteen needs a local file")
    if bool(args.pieces) != bool(args.reading):
        raise Unusable("give --pieces and --reading together")
    start = time.monotonic()
    container = Container(args.file)
    opened = container.source.stat
    same_file(args.file, opened)
    current = find_decoder(container).items.get(precision.NOTE, "fp16")
    ids = None
    if args.reading:
        with whole_or_none(args.reading) as out:
            call = decode_call(decoder(container))
            precision.check_cache(call)
            slots = call.inputs["mask"].shape[-1]
            del call
            reading = Reading(args.file, args.pieces, container, slots)
            ids = reading.ids
            line = check(container, args.threads, pieces=ids, reading=reading)
            same_file(args.file, opened)
            if not reading.logs:
                raise Unusable(line.sentence)
            reading.write(out)
    else:
        line = check(container, args.threads)
    same_file(args.file, opened)
    report = line._asdict() | dict(seconds=time.monotonic() - start, peak_memory_bytes=peak_memory(), warning=precision.WARNING)
    if not args.json:
        print("file     ", words(line), flush=True)
    if not line.passed:
        start = time.monotonic()
        # Release the first mapping and cyclic graph objects before the planner opens the file again.
        del container
        gc.collect()
        planned = proposed(args.file, args.threads, ids)
        same_file(args.file, opened)
        report["planned"] = planned._asdict() | dict(seconds=time.monotonic() - start, peak_memory_bytes=peak_memory())
        if not args.json:
            print("planned  ", words(planned))
    report["next"] = precision.next_step(report, current)
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print("next     ", report["next"])
    return 0


def add_command(parsers):
    from .sixteen_read import arguments

    arguments(parsers, run)
