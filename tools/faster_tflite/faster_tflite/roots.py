"""Measure and protect CPU half-precision operands before they can flush."""
from collections import Counter, defaultdict
from copy import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ai_edge_litert import schema_py_generated as S

from .half_cpu import NORMAL, RSQRT_LIMIT, PERIOD_LIMITS
from .model import (OP, TYPE, Error, Model, append_buffer, append_tensor, fixed, items, name, op_name,
                    operation, shape, write_verified, PRECISION_KEY)
from .norm import Matcher, _constant, _kind, _plain
from .stable import stabilize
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
        self.angles = [op for op in g.operators if _kind(model, op) in PERIOD_LIMITS
                       and g.tensors[op.inputs[0]].type == TYPE.FLOAT32]
        self.watch.update(int(op.inputs[0]) for op in self.angles)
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

    def finite_masks(self, report):
        """Only replace fills on private mask -> ADD -> SOFTMAX paths."""
        def additive(i):
            users = self.match.users[i]
            return users and all(_kind(self.model, op) == OP.ADD and _plain(op) and
                                 _kind(self.model, self.match.only_user(op)) == OP.SOFTMAX
                                 for op in users)

        changed = 0
        for op in self.graph.operators:
            kind = _kind(self.model, op)
            if kind in (OP.SELECT, OP.SELECT_V2) and additive(op.outputs[0]):
                candidates = op.inputs[1:]
            elif kind == OP.ADD:
                candidates = [i for i in op.inputs if additive(i)]
            else:
                continue
            for i in candidates:
                value = self.const(i)
                if (value is None or not np.any(value < -32768) or
                        not np.all((value == 0) | (value <= -32768))):
                    continue
                if kind != OP.ADD:
                    other = self.const(op.inputs[1 if i == op.inputs[2] else 2])
                    if other is None or np.any(other != 0):
                        continue
                self.replace(op, i, self.constant(np.maximum(value, -32768.)))
                changed += 1
        if changed:
            report(f"graph {self.number}: set {changed} additive SOFTMAX mask fill(s) to -32768.")

    def center_norms(self, report):
        """Reuse x - mean instead of rounding x*r and mean*r separately."""
        match = self.match
        replacements, remove = {}, set()

        def is_op(op, kind):
            return _kind(self.model, op) == kind and _plain(op) and len(op.outputs) == 1

        def dims(i):
            t = self.graph.tensors[i]
            if fixed(t) and t.type == TYPE.FLOAT32 and not t.isVariable:
                return shape(t)

        for site, _ in self.paths.values():
            if len(site.operands) != 1 or not is_op(site.recip, OP.RSQRT):
                continue
            centered, = site.operands
            sub = match.producer.get(centered)
            if not is_op(sub, OP.SUB):
                continue
            x, view = sub.inputs
            average = match.producer.get(view)
            if not is_op(average, OP.RESHAPE):
                continue
            mean = average.inputs[0]
            reduction = match.producer.get(mean)
            if not is_op(reduction, OP.MEAN) or reduction.inputs[0] != x:
                continue
            r = site.recip.outputs[0]
            for product in match.users[r]:
                if not is_op(product, OP.MUL) or set(product.inputs) != {mean, r}:
                    continue
                neg = match.only_user(product)
                if not is_op(neg, OP.SUB) or neg.inputs[1] != product.outputs[0]:
                    continue
                zero = self.const(neg.inputs[0])
                offset = match.only_user(neg)
                if zero is None or zero.size != 1 or zero.item() != 0 or not is_op(offset, OP.RESHAPE):
                    continue
                add = match.only_user(offset)
                if not is_op(add, OP.ADD):
                    continue
                linear = match.producer.get(add.inputs[int(add.inputs[0] == offset.outputs[0])])
                if not is_op(linear, OP.MUL) or match.only_user(linear) is not add or x not in linear.inputs:
                    continue
                scale = linear.inputs[int(linear.inputs[0] == x)]
                broadcast = match.producer.get(scale)
                if not is_op(broadcast, OP.RESHAPE) or broadcast.inputs[0] != r:
                    continue
                if not (dims(centered) == dims(x) == dims(add.outputs[0]) and
                        dims(r) == dims(mean) == dims(product.outputs[0]) == dims(neg.outputs[0]) and
                        dims(view) is not None and dims(view) == dims(scale) == dims(offset.outputs[0])):
                    continue
                remove.update(map(id, (linear, product, neg, offset)))
                replacements[id(add)] = operation(self.model, OP.MUL, [centered, scale], list(add.outputs),
                                                  S.MulOptionsT())
        if replacements:
            self.graph.operators = [replacements.get(id(op), op) for op in self.graph.operators if id(op) not in remove]
            report(f"graph {self.number}: reused centered values in {len(replacements)} normalizations.")

    def mixed_mean(self, site, eps, down, label, report):
        """Use separate scales for quiet and loud rows of a mean square."""
        mean, = site.reductions
        x, = site.operands
        axes = self.match.mean_axes(mean)
        root = site.recip
        if (not axes or mean.inputs[0] != site.square.outputs[0] or
                any(_kind(self.model, self.match.producer[i]) not in (OP.ADD, OP.MAXIMUM, OP.RESHAPE)
                    for i in site.path[2:]) or (eps is not None and eps.size != 1)):
            return None
        low = self.ranges[site.path[-1]][0] if eps is None else float(eps.item())
        up = max(0, math.ceil(math.log2(NORMAL / low) / 2))
        if up > 14 or down < -14:
            return None
        dims = shape(self.graph.tensors[x])
        rows = tuple(1 if j in axes else d for j, d in enumerate(dims))
        if math.prod(rows) != math.prod(shape(self.graph.tensors[site.path[-1]])):
            return None

        def row(tag, dtype=TYPE.FLOAT32):
            return append_tensor(self.graph, f"cpu16/{x}/{tag}", dtype, rows)

        # A single factor per reduction group commutes with its mean.
        absolute, largest = self.temp(x), row("largest")
        quiet, factor, scaled = row("quiet", TYPE.BOOL), row("factor"), self.temp(x)
        nodes = self.before[id(site.square)]
        nodes.extend([
            operation(self.model, OP.ABS, [x], [absolute]),
            operation(self.model, OP.REDUCE_MAX, [absolute, mean.inputs[1]], [largest],
                      S.ReducerOptionsT(keepDims=True)),
            operation(self.model, OP.LESS_EQUAL, [largest, self.scalar(32. / 2**up)], [quiet]),
            operation(self.model, OP.SELECT_V2, [quiet, self.scalar(2.**up), self.scalar(2.**down)], [factor]),
            operation(self.model, OP.MUL, [x, factor], [scaled], S.MulOptionsT()),
        ])
        self.replace(site.square, x, scaled)

        def view(i, like):
            target = shape(self.graph.tensors[like])
            if target == rows:
                return i
            j = self.temp(like)
            nodes.append(operation(self.model, OP.RESHAPE, [i], [j], S.ReshapeOptionsT(newShape=list(target))))
            return j

        if eps is not None:
            adjusted = row("epsilon")
            nodes.append(operation(self.model, OP.SELECT_V2,
                                   [quiet, self.scalar(low * 4.**up), self.scalar(max(NORMAL, low * 4.**down))],
                                   [adjusted]))
            self.replace(site.add, site.epsilon, view(adjusted, site.add.outputs[0]))
        out = root.outputs[0]
        raw = self.temp(out)
        root.outputs = [raw]
        self.after[id(root)].append(operation(self.model, OP.MUL, [raw, view(factor, out)], [out], S.MulOptionsT()))
        report(f"{label}: scaled rows by 2^{up} or 2^{down} before square")
        return down

    def lower(self, site, peak, xpeak, eps, measured, top, label, report):
        # Scale only the square branch. A variance followed by epsilon can
        # regain some bits after the last reduction, subject to the root limit.
        split = (site.add is not None and self.match.positions[id(site.reductions[-1])]
                 < self.match.positions[id(site.add)])
        root = self.ranges[site.path[-1]][1]
        before = min(0, math.floor(math.log2(FP16_MAX / 2 / peak) / 2))
        desired = 0
        if eps is not None:
            desired = max(0, math.ceil(math.log2(NORMAL / float(eps.min())) / 2))
        if split:
            variance = next(int(i) for i in site.add.inputs if i in site.path)
            reduced = max(root, self.ranges[variance][1])
            desired = min(desired, before + 7, math.floor(math.log2(FP16_MAX / 2 / reduced) / 2))
        else:
            desired = before
        for limit in (top / 4, top / 2):
            power = min(desired, math.floor(math.log2(limit / root) / 2))
            floor = NORMAL / 4.**power
            if min(before, power) < -14 or xpeak > FP16_MAX:
                continue
            if eps is None:
                if measured < floor:
                    continue
            elif floor - float(eps.min()) > 5.e-3 * measured:
                continue
            break
        else:
            if (top == RSQRT_LIMIT and root >= top and xpeak <= FP16_MAX and
                    len(site.reductions) == len(site.operands) == 1):
                down = min(before, math.floor(math.log2(top / 4 / root) / 2))
                result = self.mixed_mean(site, eps, down, label, report)
                if result is not None:
                    return result, 2 * result
            raise Error(f"{label} has no safe k for the reduced variance (peak {peak:.7g})")

        before = min(before, power)
        for i in site.operands:
            self.replace(site.square, i, self.scale(i, before, site.square))
        if power > before:
            self.replace(site.add, variance, self.scale(variance, 2 * (power - before), site.add))
        if eps is not None:
            if floor > float(eps.min()):
                report(f"{label}: epsilon {float(eps.min()):.3g} would become 0. Raised to {floor:.3g}")
            adjusted = np.maximum(np.ldexp(eps, 2 * power), NORMAL)
            self.replace(site.add, site.epsilon, self.constant(adjusted))
        if power:
            self.correct(site.recip, power if _kind(self.model, site.recip) == OP.RSQRT else -power)
        report(f"{label}: peak {peak:.7g}, scaled by 2^{before} before square, root input by 4^{power}")
        return before, 2 * power

    def split_root(self, op):
        # The lifted variance fits float16 but dividing the whole tensor by
        # four would flush epsilon on silent rows. Divide only large entries.
        i, out = int(op.inputs[0]), int(op.outputs[0])
        large = append_tensor(self.graph, f"cpu16/{i}/large", TYPE.BOOL, shape(self.graph.tensors[i]))
        factor, squared, scaled, raw = self.temp(i), self.temp(i), self.temp(i), self.temp(out)
        self.before[id(op)].extend([
            operation(self.model, OP.GREATER, [i, self.scalar(RSQRT_LIMIT / 4)], [large]),
            operation(self.model, OP.SELECT_V2, [large, self.scalar(.5), self.scalar(1.)], [factor]),
            operation(self.model, OP.SQUARE, [factor], [squared]),
            operation(self.model, OP.MUL, [i, squared], [scaled], S.MulOptionsT()),
        ])
        op.inputs, op.outputs = [scaled], [raw]
        self.after[id(op)].insert(0, operation(self.model, OP.MUL, [raw, factor], [out], S.MulOptionsT()))

    def lift(self, site, pair, minimum, label, report):
        eps = self.const(site.epsilon) if site.epsilon is not None else None
        measured = minimum
        if eps is not None:
            minimum = min(minimum, float(eps.min()))
            # A later SUM can accumulate many copies of the epsilon change.
            measured = min(measured, self.ranges[site.add.outputs[0]][0])
        peak = max(self.ranges[i][1] for i in site.path)
        xpeak = max(self.ranges[i][1] for i in site.operands)
        if pair:
            xpeak = max(xpeak, self.ranges[pair[0]][1])
        # The operand of RSQRT has a lower ceiling than other numbers.
        root, top = 0, FP16_MAX
        if _kind(self.model, site.recip) == OP.RSQRT:
            root, top = self.ranges[site.recip.inputs[0]][1], RSQRT_LIMIT
        if site.reductions and (peak > 240**2 or root > top / 4):
            return self.lower(site, peak, xpeak, eps, measured, top, label, report)
        if minimum >= NORMAL:
            return 0, 0
        required = max(1, math.ceil(math.log2(NORMAL / minimum) / 2))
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
        # A reshape between epsilon and the root is transparent. A reduction
        # there is not: its input may need more headroom than its output.
        tail = site.path[site.path.index(int(site.add.outputs[0]))+1:] if site.add else ()
        reshape_only = all(_kind(self.model, self.match.producer[i]) == OP.RESHAPE for i in tail)
        if (total > 15 or xpeak * 2**total > FP16_MAX or
                (not k and (peak > FP16_MAX or eps is None or
                            self.ranges[site.path[-1]][0] < NORMAL + float(eps.max()))) or
                (not pair and k > 14 and _kind(self.model, site.recip) == OP.SQRT) or
                (total > k and (not site.reductions or site.add is None or
                                not reshape_only or total - k > 7 or
                                self.ranges[site.recip.inputs[0]][1] * 4**total > FP16_MAX / 4))):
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
        if total > k:
            variance = next(int(i) for i in site.add.inputs if i in site.path)
            self.replace(site.add, variance, self.scale(variance, 2 * (total-k), site.add))
        if pair:
            x, first, terminal = pair
            scaled = self.scale(x, k, first) if k else x
            self.replace(first, x, scaled)
            if total > k:
                scaled = self.scale(x, total, terminal)
            self.replace(terminal, x, scaled)
        else:
            if k:
                for i in site.operands:
                    self.replace(site.square, i, self.scale(i, k, site.square))
            self.correct(site.recip, total if _kind(self.model, site.recip) == OP.RSQRT else -total)
        if total > k and root * 4**total > RSQRT_LIMIT / 4:
            self.split_root(site.recip)
            return total, 2 * (total - 1)
        return total, 2 * total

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

    def frequency_pair(self, x, report):
        """For sin and cos of position times fixed frequencies, split off
        whole blocks of positions before rounding the product. Use a table
        for each block's rotation and evaluate only the small remaining angle.
        """
        match, g = self.match, self.graph
        uses = match.users[x]
        if len(uses) != 2 or {_kind(self.model, op) for op in uses} != {OP.SIN, OP.COS}:
            return False
        mul = match.producer.get(x)
        copies = 1
        if _kind(self.model, mul) == OP.CONCATENATION:
            concat = mul
            copies = len(concat.inputs)
            if (not _plain(concat) or len(set(concat.inputs)) != 1
                    or concat.builtinOptions.axis not in (-1, len(shape(g.tensors[x]))-1)
                    or len(match.users[concat.inputs[0]]) != copies):
                return False
            mul = match.producer.get(concat.inputs[0])
        if _kind(self.model, mul) != OP.MUL or not _plain(mul):
            return False
        pos, weights = mul.inputs
        freq = self.const(weights)
        if freq is None:
            return False
        dims = shape(g.tensors[pos])
        if (not dims or dims[-1] != 1 or freq.size == 0 or freq.size > 4096
                or freq.shape[-1:] != (freq.size,) or not fixed(g.tensors[pos])
                or shape(g.tensors[x]) != (*dims[:-1], freq.size*copies)
                or np.max(np.abs(freq)) > 1 or copies * freq.size > 4096):
            return False
        # The table spans -2048..2048. Clamp its index for out-of-range
        # positions and still account for the remainder in the live product.
        nodes = self.before[id(mul)]
        def emit(kind, ins, out, opts=None):
            nodes.append(operation(self.model, kind, ins, [out], opts))
            return out

        scaled = emit(OP.MUL, [pos, self.scalar(1/32)], self.temp(pos), S.MulOptionsT())
        block = emit(OP.ROUND, [scaled], self.temp(pos))
        floor = emit(OP.MAXIMUM, [block, self.scalar(-64)], self.temp(pos), S.MaximumMinimumOptionsT())
        block = emit(OP.MINIMUM, [floor, self.scalar(64)], self.temp(pos), S.MaximumMinimumOptionsT())
        origin = emit(OP.MUL, [block, self.scalar(32)], self.temp(pos), S.MulOptionsT())
        residual = emit(OP.SUB, [pos, origin], self.temp(pos), S.SubOptionsT())
        mul.inputs = [residual, weights]
        index = emit(OP.ADD, [block, self.scalar(64)], self.temp(pos), S.AddOptionsT())
        ids = append_tensor(g, f"angle/{x}/block", TYPE.INT32, dims)
        emit(OP.CAST, [index], ids, S.CastOptionsT(inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32))
        phase = np.arange(-64,65)[:,None] * 32 * np.tile(freq.ravel(), copies)
        def lookup(fn):
            table = self.constant(fn(phase).astype("<f4"))
            values = append_tensor(g, f"angle/{x}/{fn.__name__}", TYPE.FLOAT32, (*dims, phase.shape[1]))
            emit(OP.GATHER, [table, ids], values, S.GatherOptionsT(axis=0))
            return emit(OP.RESHAPE, [values], self.temp(x), S.ReshapeOptionsT(newShape=list(shape(g.tensors[x]))))

        s, c = lookup(np.sin), lookup(np.cos)
        nodes = self.before[id(uses[0])]
        sin = emit(OP.SIN, [x], self.temp(x))
        cos = emit(OP.COS, [x], self.temp(x))
        for op in uses:
            is_cos = _kind(self.model, op) == OP.COS
            a = emit(OP.MUL, [cos if is_cos else sin, c], self.temp(x), S.MulOptionsT())
            b = emit(OP.MUL, [sin if is_cos else cos, s], self.temp(x), S.MulOptionsT())
            new = operation(self.model, OP.SUB if is_cos else OP.ADD, [a,b], list(op.outputs),
                            S.SubOptionsT() if is_cos else S.AddOptionsT())
            op.opcodeIndex, op.inputs = new.opcodeIndex, new.inputs
            op.builtinOptions, op.builtinOptionsType = new.builtinOptions, new.builtinOptionsType
        report(f"graph {self.number}: split position and frequency product at tensor {x}.")
        return True

    def reduce_angles(self, report):
        """Use double-angle identities where half trigonometric kernels lose range."""
        for op in self.angles:
            kind, x, y = _kind(self.model, op), int(op.inputs[0]), int(op.outputs[0])
            if kind not in PERIOD_LIMITS:
                continue
            peak = self.ranges[x][1]
            if peak >= 320 and self.frequency_pair(x, report):
                continue
            # Allow headroom for rounding and variation between examples.
            if peak < PERIOD_LIMITS[kind] * 0.875:
                if peak >= PERIOD_LIMITS[kind] / 4:
                    report(f"graph {self.number} {op_name(self.model, op)} tensor {x} reaches {peak:.7g}. From {PERIOD_LIMITS[kind]:g} on, "
                           "ARM CPUs can be far off in 16-bit floats, so include your largest inputs")
                continue
            if peak > FP16_MAX:
                raise Error(f"Angle in graph {self.number} exceeds half storage. Run fit16 first")
            power = max(1, math.ceil(math.log2(peak / (PERIOD_LIMITS[OP.COS] * 0.875))))
            report(f"graph {self.number} {op_name(self.model, op)} peak {peak:.7g}, "
                   f"reducing angle by 2^{power}")
            angle = self.scale(x, -power, op)
            nodes = self.before[id(op)]

            def emit(fn, inputs, opts=None):
                out = self.temp(y)
                nodes.append(operation(self.model, fn, inputs, [out], opts))
                return out

            sine = emit(OP.SIN, [angle])
            cosine = emit(OP.COS, [angle]) if power > 1 or kind == OP.SIN else None
            for _ in range(power - 1):
                twice = emit(OP.ADD, [sine, sine], S.AddOptionsT())
                product = emit(OP.MUL, [sine, twice], S.MulOptionsT())
                sine = emit(OP.MUL, [cosine, twice], S.MulOptionsT())
                cosine = emit(OP.SUB, [self.scalar(1), product], S.SubOptionsT())
            twice = emit(OP.ADD, [sine, sine], S.AddOptionsT())
            if kind == OP.COS:
                product = emit(OP.MUL, [sine, twice], S.MulOptionsT())
                new = operation(self.model, OP.SUB, [self.scalar(1), product], [y], S.SubOptionsT())
            else:
                new = operation(self.model, OP.MUL, [cosine, twice], [y], S.MulOptionsT())
            op.opcodeIndex, op.inputs = new.opcodeIndex, new.inputs
            op.builtinOptions, op.builtinOptionsType = new.builtinOptions, new.builtinOptionsType

    def apply(self, report):
        histogram = Counter()
        self.finite_masks(report)
        self.center_norms(report)
        self.reduce_angles(report)
        for op, kind, i in sites(self.model, self.graph):
            lo, peak, positive = self.ranges[i]
            if kind == OP.DIV and i in self.zeros:
                raise Error(f"graph {self.number} DIV tensor {i} has a zero denominator in float32")
            minimum = positive if kind in (OP.SQRT, OP.DIV) else lo
            label = f"graph {self.number} {op_name(self.model, op)} tensor {i} minimum {minimum:.7g}"
            if lo < 0 and kind != OP.DIV or minimum <= 0:
                raise Error(f"{label} is outside the safe domain")
            # A single bad reciprocal can be hidden by larger, correct outputs.
            if (kind == OP.RSQRT and (peak >= RSQRT_LIMIT or np.float16(peak) >= RSQRT_LIMIT)
                    and (id(op) not in self.paths or not self.paths[id(op)][0].reductions)):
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
    """Stabilize formulas, then measure all real cases before choosing scales."""
    missing = [key for key, cases in picked.items() if not cases]
    if missing:
        msg = f"Signature(s) {', '.join(missing)} have no cases and were not measured."
        if not unmeasured:
            raise Error(msg + " Supply inputs or use --unmeasured")
        report(msg)
    buffers = {}
    graphs = {source.signatures[k].graph for k, cases in picked.items() if cases}
    stable = stabilize(source.model, graphs, report)
    repairs = {gi: Repair(source.model, gi, buffers) for gi in sorted(graphs)}
    watched = {gi: r.watch for gi, r in repairs.items()}
    with TemporaryDirectory() as work:
        if stable and references is not None:
            original = execution_model(Model(source.path), "cpu16")
            for key, cases in picked.items():
                if cases:
                    runner = CpuRunner(original, original.signatures[key], reference=True)
                    for case, values in cases:
                        references[key, case.path] = runner.call(values)
                    del runner
            references = None
        if stable:
            rewritten = write_verified(Path(work) / "stable.tflite", source.model)
            ref = execution_model(rewritten, "cpu16")
        else:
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
