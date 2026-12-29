"""Fit measured float tensors to half precision using integer power-of-two scales."""

from collections import Counter, defaultdict
from copy import copy
import math
from time import monotonic
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np

from .model import (
    OP, TYPE, Error, Model, append_buffer, append_tensor, items, op_name, operation,
    payload_size, shape, staging, storage, write_verified,
)
from .norm import Matcher, _kind, trace
from .stable import stabilize
from .weights import execution_model, weight_session
from .accept import check_trace as _check, fitted_peak, mask_fills, simulate_cases, verify
from .runtime import FP16_MAX, NUMPY_TYPES, matched
from .transforms import isolate_signatures

NORMAL = 2 ** -14
SAME = {
    OP.RESHAPE, OP.TRANSPOSE, OP.SLICE, OP.STRIDED_SLICE, OP.SQUEEZE, OP.EXPAND_DIMS,
    OP.PACK, OP.UNPACK, OP.CONCATENATION, OP.PAD, OP.MIRROR_PAD, OP.SPLIT, OP.SPLIT_V,
    OP.TILE, OP.BROADCAST_TO, OP.GATHER, OP.GATHER_ND, OP.SUM, OP.MEAN, OP.REDUCE_MAX,
    OP.REDUCE_MIN, OP.MAX_POOL_2D, OP.AVERAGE_POOL_2D, OP.L2_POOL_2D, OP.RESIZE_BILINEAR,
    OP.RESIZE_NEAREST_NEIGHBOR, OP.NEG, OP.ABS, OP.RELU, OP.LEAKY_RELU, OP.PRELU,
    OP.ADD, OP.SUB, OP.MAXIMUM, OP.MINIMUM, OP.SELECT, OP.SELECT_V2,
    OP.DEPTH_TO_SPACE, OP.SPACE_TO_DEPTH, OP.SPACE_TO_BATCH_ND, OP.BATCH_TO_SPACE_ND,
    OP.REVERSE_V2,
}
LINEAR = {OP.FULLY_CONNECTED, OP.CONV_2D, OP.DEPTHWISE_CONV_2D, OP.TRANSPOSE_CONV}


def _lower(peak, margin):
    return max(-127, math.ceil(math.log2(peak / FP16_MAX) + margin)) if peak else -127


def _upper(minimum):
    return min(127, math.floor(math.log2(minimum / NORMAL))) if math.isfinite(minimum) else 127


def _minimum(values):
    absolute = np.abs(values)
    return float(np.min(absolute, where=absolute >= NORMAL, initial=np.inf))


class Program:
    """Homogeneous equations on ports. A wire can break equality at the cost of a MUL."""

    def __init__(self, margin=2):
        self.factor_max = math.floor(math.log2(FP16_MAX) - margin)
        self.bounds = []
        self.equations = []
        self.wires = []
        self.penalty = set()

    def variable(self, low=-127, high=127, *, count=True):
        index = len(self.bounds)
        self.bounds.append([low, high])
        if count:
            self.penalty.add(index)
        return index

    def pin(self, *indices):
        for i in indices:
            lo, hi = self.bounds[i]
            self.bounds[i] = [max(lo, 0), min(hi, 0)]

    def equal(self, a, b):
        if a != b:
            self.equations.append({a: 1, b: -1})

    def components(self):
        # A pinned zero is a boundary, so two branches of a graph input are independent.
        links = defaultdict(list)
        for row in [*self.equations, *((a, b) for a, b, _ in self.wires)]:
            active = [i for i in row if self.bounds[i] != [0, 0]]
            for i in active[1:]:
                links[active[0]].append(i)
                links[i].append(active[0])
        seen = set()
        for i, (low, high) in enumerate(self.bounds):
            if low <= 0 <= high or i in seen:
                continue
            group = {i}
            todo = [i]
            while todo:
                for j in links[todo.pop()]:
                    if j not in group:
                        group.add(j)
                        todo.append(j)
            seen.update(group)
            yield group

    def solve(self, label):
        if all(lo <= 0 <= hi for lo, hi in self.bounds):
            return [0] * len(self.bounds)
        # Native HiGHS failures (including SIGABRT) must not kill the CLI.
        from .worker import isolated
        try:
            return isolated(self._solve_components, label, timeout=100)
        except (Error, OSError, RuntimeError) as exc:
            if str(exc).startswith("Use gpu32"):
                raise
            raise Error(f"fit16 solver failed for {label} ({exc})") from exc

    def _solve_components(self, label):
        values = [0] * len(self.bounds)
        for group in self.components():
            if any(self.bounds[i][0] > self.bounds[i][1] for i in group):
                raise Error(f"Use gpu32 because {label} cannot meet the float16 bounds at a fixed scale")
            equations = [{i: c for i, c in row.items() if i in group}
                         for row in self.equations if not group.isdisjoint(row)]
            wires = [(a, b, n) for a, b, n in self.wires if a in group or b in group]
            answer = None
            if len(group) > 500:
                # A wire can always be cut within the factor bounds. First
                # leave healthy operators at unity, propagating only across
                # mandatory equations. Fall back if a longer route is needed.
                local = {i for i in group if not self.bounds[i][0] <= 0 <= self.bounds[i][1]}
                previous = 0
                while previous != len(local):
                    previous = len(local)
                    for eq in equations:
                        if not local.isdisjoint(eq):
                            local.update(eq)
                if len(local) < len(group):
                    active = [eq for eq in equations if not local.isdisjoint(eq)]
                    edges = [(a, b, n) for a, b, n in wires if a in local or b in local]
                    answer = self._solve(local, active, edges, True)
            if answer is None:
                answer = self._solve(group, equations, wires, False)
            if answer is None:
                answer = self._solve(group, equations, wires, True)
            if answer is None:
                raise Error(f"Use gpu32 because {label} has no feasible float16 scaling")
            for i, value in answer.items():
                values[i] = value
        return values

    def _solve(self, group, equations, wires, cuts):
        try:
            from scipy.optimize import Bounds, LinearConstraint, milp
            from scipy.sparse import coo_array
        except ImportError as exc:
            raise Error("Install scipy with scipy.optimize.milp to use fit16") from exc

        ids = {i: j for j, i in enumerate(sorted(group))}
        bounds = [self.bounds[i] for i in ids]
        cost = [0] * len(ids)
        rows, cols, data, lower, upper = [], [], [], [], []

        def row(terms, lo=0, hi=0):
            for i, c in terms:
                rows.append(len(lower))
                cols.append(i)
                data.append(c)
            lower.append(lo)
            upper.append(hi)

        for eq in equations:
            row((ids[i], c) for i, c in eq.items())
        for a, b, size in wires:
            terms = [(ids[i], c) for i, c in ((a, 1), (b, -1)) if i in ids]
            if not cuts:
                row(terms)
            else:
                bit = len(bounds)
                bounds.append((0, 1))
                cost.append(size)
                # The inserted factor 2**(a-b) must itself fit with the margin.
                row(terms + [(bit, -self.factor_max)], -np.inf, 0)
                row(terms + [(bit, 14)], 0, np.inf)
        absolute = []
        for i in sorted(group & self.penalty):
            j = len(bounds)
            bounds.append((0, 127))
            cost.append(0)
            absolute.append(j)
            for sign in (-1, 1):
                row([(ids[i], sign), (j, -1)], -np.inf, 0)

        def optimize():
            matrix = coo_array((data, (rows, cols)), shape=(len(lower), len(cost))).tocsc()
            constraints = LinearConstraint(matrix, lower, upper)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Unrecognized options.*threads")
                result = milp(cost, integrality=1, bounds=Bounds(*zip(*bounds)),
                              constraints=constraints, options={"threads": 1, "mip_rel_gap": 0.0, "time_limit": 45})
            if result.status == 2:
                return None
            if not result.success:
                raise Error(f"Could not solve the fit16 scales ({result.message})")
            return np.rint(result.x).astype(int)

        if cuts:
            solution = optimize()
            if solution is None:
                return None
            if len(wires) > 500:
                # A dense knapsack constraint connecting thousands of binary
                # variables makes the secondary optimization intractable.
                # Retain this minimum-cost placement and optimize its scales.
                for i, c in enumerate(cost):
                    if c:
                        bounds[i] = (solution[i], solution[i])
            else:
                total = int(np.dot(cost, solution))
                row([(i, c) for i, c in enumerate(cost) if c], total, total)
            cost = [0] * len(bounds)
        for j in absolute:
            cost[j] = 1
        solution = optimize()
        return None if solution is None else {i: int(solution[j]) for i, j in ids.items()}


def _peaks(model, graph, stats):
    peaks = {i: r.maximum for i, r in stats.ranges.items() if i < len(graph.tensors)}
    for op in graph.operators:
        if _kind(model, op) in (OP.SUM, OP.MEAN):
            i = int(op.outputs[0])
            if i in peaks:
                peaks[i] = max(peaks[i], stats.reductions.get(i, 0))
    return peaks


MASK_SHAPES = {OP.RESHAPE, OP.TRANSPOSE, OP.BROADCAST_TO, OP.TILE, OP.EXPAND_DIMS,
               OP.SQUEEZE, OP.SLICE, OP.STRIDED_SLICE, OP.PACK, OP.UNPACK, OP.SPLIT,
               OP.SPLIT_V, OP.CONCATENATION, OP.GATHER, OP.PAD, OP.DEQUANTIZE}


def _mask_paths(match, stats, constants, disabled):
    """Propagate score bounds separately from mask contributions, even at joins."""
    paths, scores, rejected = {}, {}, set()
    for i in constants:
        r = stats.ranges.get(i)
        t = match.graph.tensors[i]
        if not r or r.nonfinite or r.minimum > -1000 or t.type not in (TYPE.FLOAT16, TYPE.FLOAT32):
            continue
        data = _array(match.model, t)
        if np.all((data == 0) | (data <= -1000)):
            paths[i] = (0., Counter({i: 1}))
    for op in match.graph.operators:
        inputs = [i for i in op.inputs if i in paths]
        if not inputs:
            continue
        kind = _kind(match.model, op)
        sources = set().union(*(paths[i][1] for i in inputs))
        if kind == OP.SOFTMAX:
            for i in sources:
                scores[i] = max(scores.get(i, 0), paths[inputs[0]][0])
            continue
        if kind == OP.MUL and len(inputs) == 1 and inputs[0] in constants:
            r = stats.ranges.get(next(i for i in op.inputs if i != inputs[0]))
            if not r or r.minimum < 0 or r.maximum > 1:
                rejected.update(sources)
                continue
            bound = paths[inputs[0]]
        elif (kind in MASK_SHAPES | {OP.ADD, OP.SUB, OP.SELECT, OP.SELECT_V2}
              and not getattr(op.builtinOptions, "fusedActivationFunction", 0)):
            score, counts = 0., Counter()
            for i in op.inputs:
                if i not in stats.ranges:
                    continue
                value, masks = paths.get(i, (stats.ranges[i].maximum, Counter()))
                if kind in (OP.ADD, OP.SUB):
                    score += value
                    counts += masks
                else:
                    score = max(score, value)
                    counts |= masks
            bound = score, counts
        else:
            rejected.update(sources)
            continue
        for i in op.outputs:
            paths[i] = bound
    for i, (_, counts) in paths.items():
        if not match.users[i] or None in match.users[i]:
            rejected.update(counts)
    masks = {}
    for i in scores.keys() - rejected:
        peak = stats.ranges[i].maximum
        target = 2. ** math.ceil(math.log2(2 * scores[i] + 40))
        if i in disabled or target >= peak:
            if peak <= FP16_MAX:
                continue
            target = 10000.
        masks[i] = -target
    peaks = {i: score + sum(n * abs(masks.get(j, stats.ranges[j].maximum)) for j, n in counts.items())
             for i, (score, counts) in paths.items() if masks.keys() & counts.keys()}
    return masks, peaks


def _array(model, tensor):
    return np.frombuffer(model.buffers[tensor.buffer].data, NUMPY_TYPES[tensor.type].newbyteorder("<"))


def _constant_bounds(model, tensor):
    """Largest safe downshift, with and without the half normal threshold."""
    if tensor.type in (TYPE.INT8, TYPE.INT4):
        values = np.asarray(tensor.quantization.scale, dtype=np.float32)
        # A nonzero integer offset is at least one. For a subnormal scale
        # an offset greater than one can still put a weight above NORMAL.
        upper = _upper(_minimum(values))
        if np.any(values < NORMAL):
            upper = 0
        return upper, 127
    values = _array(model, tensor)
    high = exact = 127
    for start in range(0, values.size, 1 << 20):
        part = values[start:start + (1 << 20)]
        if tensor.type == TYPE.FLOAT16:
            # Positive half bit patterns are ordered by magnitude. Any odd
            # subnormal already fixes the scale. Avoid half arithmetic here.
            bits = part.view("<u2") & 0x7fff
            if np.any((bits < 1024) & ((bits & 1) != 0)):
                return 0, 0
            minimum = int(bits.min(initial=0x7c00, where=bits >= 1024))
            high = min(high, (minimum >> 10) - 1)
            if high == 0:
                # A normal with an odd significand in the first binade
                # also cannot move down even one bit.
                if np.any((bits < 2048) & ((bits & 1) != 0)):
                    return 0, 0
            small = bits.min(initial=0x7c00, where=bits > 0)
            if small == 0x7c00:
                continue
            power = max(0, (int(small) >> 10) - 1)
            while power < exact:
                shifted = np.ldexp(part, -(power + 1))
                if not np.array_equal(np.ldexp(shifted, power + 1), part):
                    break
                power += 1
            exact = min(exact, power)
        else:
            high = min(high, _upper(_minimum(part)))
    return min(high, exact), exact


class Plan:
    def __init__(self, model, number, stats, roots, margin, shared, disabled=()):
        self.model = model
        self.graph = g = model.subgraphs[number]
        self.stats = stats
        self.matcher = match = Matcher(model, g)
        self.margin = margin
        self.shared = shared
        self.roots = roots
        self.number = number
        self.peaks = _peaks(model, g, stats)
        self.before = max(self.peaks.values(), default=0.)
        self.trouble = {}
        self.masks = {}
        masks = mask_fills(model, g, stats)
        for i, peak in self.peaks.items():
            if stats.ranges[i].nonfinite and i not in masks:
                raise Error(f"Supply finite CPU ranges for graph {number} tensor {i}")
            if _lower(peak, margin) <= 0:
                continue
            producer = match.producer.get(i)
            kind = op_name(model, producer) if producer else "input" if i in g.inputs else "constant"
            self.trouble[i] = f"graph {number} tensor {i} ({kind}) peaked at {peak:.7g}"

        self.constants = {i for i, t in enumerate(g.tensors)
                          if t.type in (TYPE.FLOAT16, TYPE.FLOAT32, TYPE.INT8, TYPE.INT4)
                          and payload_size(model.buffers[t.buffer].data) and not t.isVariable
                          and i not in g.inputs and i not in match.producer and t.sparsity is None
                          and (t.type not in (TYPE.INT8, TYPE.INT4) or (t.quantization and len(items(t.quantization.scale))))}
        self.tiny = {}
        self.small_products = {}
        for op in g.operators:
            if _kind(model, op) != OP.MUL:
                continue
            for i in op.inputs:
                if i not in self.constants or g.tensors[i].type != TYPE.FLOAT32:
                    continue
                peak = self.peaks.get(i, 0)
                if 0 < peak < 2 ** -24:
                    self.tiny[i] = _upper(peak)
                    self.trouble[i] = f"graph {number} tensor {i} tiny multiplier {peak:.7g}"
                # A normalization can compute epsilon * (1 / max**2).
                # Here it is the product, not the stored epsilon, that
                # vanishes. Scale the reciprocal and fold its compensation
                # into epsilon. Keep that scale at the following addition.
                y = int(op.outputs[0])
                other = op.inputs[1] if op.inputs[0] == i else op.inputs[0]
                div = match.producer.get(other)
                if (y in self.peaks and _kind(model, div) == OP.DIV and 0 < peak < NORMAL
                        and 0 < stats.ranges[y].minimum < 2 ** -24
                        and any(_kind(model, user) == OP.ADD for user in match.users[y])):
                    self.tiny[i] = _upper(peak)
                    # Reserve four subnormal bits without consuming all the
                    # headroom of the other summand for extreme outliers.
                    self.small_products[y] = max(-12, _upper(stats.ranges[y].minimum) + 8)
                    self.trouble[y] = f"graph {number} tensor {y} small product {stats.ranges[y].minimum:.7g}"
        # A finite negative mask can still erase the score differences in an
        # all-masked row. Check these independently of overflow. A mask-only
        # rewrite with feasible zero exponents never starts HiGHS.
        if not any(_kind(model, op) == OP.SOFTMAX for op in g.operators):
            return
        self.masks, bounds = _mask_paths(match, stats, self.constants, disabled)
        self.peaks.update(bounds)
        for i in self.masks:
            self.trouble.setdefault(i, f"graph {number} tensor {i} mask peaked at {stats.ranges[i].maximum:g}")

    def build(self, relaxed=False, *, program=None, interfaces=None):
        g, match = self.graph, self.matcher
        self.program = p = program or Program(self.margin)
        interfaces = interfaces or {}

        def boundary(i, v):
            if i not in interfaces:
                p.pin(v)
            elif interfaces[i] is not None:
                low, high = p.bounds[v]
                p.bounds[v] = [max(low, interfaces[i]), min(high, interfaces[i])]
        self.ports, self.values, self.external = {}, {}, {}
        self.guards = {}
        bounds = {}
        large = {}
        for i, peak in sorted(self.peaks.items()):
            tensor = g.tensors[i]
            if i in self.constants and i not in g.outputs:
                continue
            v = self.values[i] = p.variable(_lower(peak, self.margin), self.small_products.get(i, 127))
            if tensor.isVariable or tensor.type != TYPE.FLOAT32 or i in self.stats.unread:
                p.pin(v)
            elif i in g.inputs:
                boundary(i, v)
            elif i not in match.producer:
                p.pin(v)
            if i in g.outputs:
                output = self.external[i] = p.variable(_lower(self.stats.ranges[i].maximum, self.margin))
                boundary(i, output)
                p.wires.append((v, output, max(1, math.prod(shape(tensor)))))
        for k, op in enumerate(g.operators):
            kind = _kind(self.model, op)
            outputs = [self.values[i] for i in op.outputs if i in self.values]
            ports = {}
            for pos, index in enumerate(items(op.inputs)):
                i = int(index)
                if i < 0:
                    continue
                t = g.tensors[i]
                if i in self.constants and i not in self.values:
                    if t.type in (TYPE.INT8, TYPE.INT4) and kind not in LINEAR | {OP.DEQUANTIZE, OP.BATCH_MATMUL}:
                        continue
                    if i not in bounds:
                        bounds[i] = _constant_bounds(self.model, t)
                    normal, exact = bounds[i]
                    if i in large:
                        v = large[i]
                    else:
                        v = p.variable(_lower(self.peaks.get(i, 0), self.margin), exact if relaxed else normal)
                        if payload_size(self.model.buffers[t.buffer].data) > 65536 and t.type not in (TYPE.INT8, TYPE.INT4):
                            large[i] = v
                            if t.buffer in self.shared:
                                p.pin(v)
                        self.guards[v] = normal
                    if i in self.masks:
                        p.pin(v)
                    if kind == OP.MUL and i in self.tiny:
                        p.bounds[v][1] = min(p.bounds[v][1], self.tiny[i])
                elif i in self.values:
                    if i in ports and kind in (OP.MUL, OP.SQUARED_DIFFERENCE):
                        v = ports[i]
                    else:
                        peak = min(self.peaks[i], self.stats.ranges[i].maximum)
                        high = self.small_products.get(i, 127) if kind == OP.ADD else 127
                        v = p.variable(_lower(peak, self.margin), high, count=False)
                        if t.type == TYPE.FLOAT32 and not t.isVariable:
                            p.wires.append((self.values[i], v, max(1, math.prod(shape(t)))))
                        else:
                            p.equal(self.values[i], v)
                else:
                    continue
                self.ports[k, pos] = ports[i] = v
                if kind in (OP.SQRT, OP.RSQRT):
                    high = _upper(self.roots.get((self.number, i), math.inf))
                    self.guards[v] = high
                    if not relaxed:
                        p.bounds[v][1] = min(p.bounds[v][1], high)
            args = {j: self.ports[k, j] for j in range(len(items(op.inputs))) if (k, j) in self.ports}
            self.rule(op, kind, args, outputs)
            for i in items(op.intermediates):
                if i in self.values:
                    p.pin(self.values[i])

    def rule(self, op, kind, args, outputs):
        p = self.program
        # Fused RELU is homogeneous, unlike RELU6 and the other clamps.
        fused = getattr(op.builtinOptions, "fusedActivationFunction", 0)
        if fused not in (0, 1) or not outputs:
            p.pin(*args.values(), *outputs)
            return
        y = outputs[0]

        def product(a, b, sign=1):
            eq = Counter({y: -1})
            eq[a] += 1
            eq[b] += sign
            p.equations.append(dict(eq))

        if kind == OP.PADV2 and op.inputs[2] in self.constants and not self.peaks.get(op.inputs[2]):
            p.equal(y, args[0])
            p.pin(args[2])
        elif kind in SAME:
            for j, v in args.items():
                if kind == OP.PRELU and j == 1:
                    p.pin(v)
                else:
                    p.equal(y, v)
            for other in outputs[1:]:
                p.equal(y, other)
        elif kind in (OP.MUL, OP.DIV, OP.BATCH_MATMUL) and len(args) == 2:
            product(args[0], args[1], -1 if kind == OP.DIV else 1)
        elif kind in (OP.SQUARE, OP.SQUARED_DIFFERENCE) and 0 in args:
            if kind == OP.SQUARED_DIFFERENCE:
                p.equal(args[0], args[1])
            product(args[0], args[0])
        elif kind in (OP.SQRT, OP.RSQRT) and 0 in args:
            p.equations.append({args[0]: 1, y: -2 if kind == OP.SQRT else 2})
        elif kind == OP.DEQUANTIZE and 0 in args and op.inputs[0] in self.constants:
            p.equal(y, args[0])
        elif kind in LINEAR and 1 in args and self.weight(op.inputs[1]):
            x, bias = (2, 3) if kind == OP.TRANSPOSE_CONV else (0, 2)
            if x in args:
                product(args[x], args[1])
                if bias in args:
                    p.equal(y, args[bias])
            else:
                p.pin(y, *args.values())
        else:
            p.pin(*args.values(), *outputs)

    def weight(self, i):
        op = self.matcher.producer.get(i)
        return i in self.constants or (_kind(self.model, op) == OP.DEQUANTIZE and op.inputs[0] in self.constants)

    def structure(self):
        # The scale equations ignore shape constants and sequence length.
        # Require exactly the same float ports, dependencies and scale rules.
        p = self.program
        return (tuple(self.values.items()), tuple(self.ports.items()), tuple(self.external.items()),
                tuple(_kind(self.model, op) for op in self.graph.operators),
                tuple(tuple(eq.items()) for eq in p.equations),
                tuple((a, b) for a, b, _ in p.wires), len(p.bounds))

    def solve(self, others=()):
        plans = [self, *others]
        for plan in plans:
            for i in (*items(plan.graph.inputs), *items(plan.graph.outputs)):
                if i in plan.trouble and _lower(plan.stats.ranges[i].maximum, plan.margin) > 0:
                    raise Error(f"Use gpu32 because {plan.trouble[i]} and must keep a fixed scale at the graph boundary, outside the float16 bounds")
        label = self.trouble[max(self.trouble, key=self.peaks.get)]
        for relaxed in (False, True):
            if relaxed:
                for plan in plans:
                    plan.build(relaxed=True)
            # Solve on the first graph using the intersection of all measured
            # bounds. A scale safe on a short input alone need not fit a long one.
            merged = copy(self.program)
            merged.bounds = [[max(lo), min(hi)] for limits in zip(*(p.program.bounds for p in plans), strict=True)
                             for lo, hi in [zip(*limits)]]
            try:
                answer = merged.solve(label)
                break
            except Error as exc:
                if relaxed or "Use gpu32" not in str(exc):
                    raise
        for plan in plans:
            plan.answer = answer
        return any(answer[i] > bound for plan in plans for i, bound in plan.guards.items())

    def apply(self):
        model, g = self.model, self.graph
        exps = self.answer
        nodes = []
        rewritten = 0
        variants = defaultdict(set)
        for (k, pos), v in self.ports.items():
            i = int(g.operators[k].inputs[pos])
            if i not in self.values:
                variants[i].add(exps[v])
        constants = {}
        replaced = set()
        for i, powers in variants.items():
            original = copy(g.tensors[i])
            for j, e in enumerate(sorted(powers, key=abs)):
                index = i
                if j:
                    index = len(g.tensors)
                    g.tensors.append(copy(original))
                    g.tensors[index].name = f"fit16/{i}/{e}".encode()
                constants[i, e] = index
                if not e and i not in self.masks:
                    continue
                t = g.tensors[index]
                if t.type in (TYPE.INT8, TYPE.INT4):
                    t.quantization = copy(original.quantization)
                    t.quantization.scale = _shift(original.quantization.scale, e)
                else:
                    values = _array(model, original)
                    if i in self.masks:
                        values = np.where(values <= -1000, self.masks[i], values)
                    replaced.add(original.buffer)
                    t.buffer = append_buffer(model, _shift(values, e))
                rewritten += 1
        storage(model, replaced)

        factors = {}
        scaled = {}
        added = 0

        def new(index):
            t = g.tensors[index]
            dest = append_tensor(g, f"fit16/{index}/{len(g.tensors)}", TYPE.FLOAT32, shape(t))
            g.tensors[dest].shapeSignature = t.shapeSignature
            return dest

        def multiply(i, power, out=None):
            nonlocal added
            if (i, power) in scaled and out is None:
                return scaled[i, power]
            if power not in factors:
                buffer = append_buffer(model, np.array(2. ** power, dtype="<f4"))
                factors[power] = append_tensor(g, f"fit16/factor/{power}", TYPE.FLOAT32, (), buffer)
            if out is None:
                out = new(i)
                scaled[i, power] = out
            nodes.append(operation(model, OP.MUL, [i, factors[power]], [out]))
            added += 1
            return out

        raw = {i: new(i) for i, out in self.external.items() if exps[self.values[i]] != exps[out]}
        for k, op in enumerate(g.operators):
            inputs = list(items(op.inputs))
            for pos, i in enumerate(inputs):
                if (k, pos) not in self.ports:
                    continue
                e = exps[self.ports[k, pos]]
                if i in self.values:
                    source = raw.get(i, i)
                    power = exps[self.values[i]] - e
                    inputs[pos] = multiply(source, power) if power else source
                else:
                    inputs[pos] = constants[i, e]
            op.inputs = inputs
            op.outputs = [raw.get(i, i) for i in items(op.outputs)]
            nodes.append(op)
        for i, source in raw.items():
            multiply(source, exps[self.values[i]] - exps[self.external[i]], i)
        g.operators = nodes
        return rewritten, added


def _shift(values, exponent):
    with np.errstate(over="ignore", under="ignore"):
        shifted = np.ldexp(values, -exponent)
        if not np.isfinite(shifted).all() or not np.array_equal(np.ldexp(shifted, exponent), values):
            raise Error("Use gpu32 because a weight cannot be scaled exactly")
    return shifted


def _measure(source, picked):
    references, roots = {}, {}

    def observe(key, case, runner, available):
        sig = source.signatures[key]
        references.setdefault((key, case.path), {}).update(
            (k, runner.tensor(i)) for k, i in sig.outputs.items() if available is None or i in available)
        for op in source.model.subgraphs[sig.graph].operators:
            if _kind(source.model, op) in (OP.SQRT, OP.RSQRT):
                i = int(op.inputs[0])
                if available is not None and i not in available:
                    continue
                roots[sig.graph, i] = min(roots.get((sig.graph, i), math.inf), _minimum(runner.tensor_view(i)))

    stats = trace(source, picked, sums=True, observe=observe)
    return stats, references, roots


HALF_FALLBACK = ("These answers passed when only rounded to 16-bit floats, but not in the simulation of an ARM CPU, "
                 "which also turns very small numbers into zero and gets some operators wrong. "
                 "A GPU can be right where that CPU is not.")


@weight_session()
def fit16(src, dst, cases, margin=2, *, check_cases=(), unmeasured=False):
    if not math.isfinite(margin) or margin < 0:
        raise Error("Supply a finite nonnegative margin for fit16")
    original, source = src, Model(src)
    if source.model.externalBuffers or source.model.externalBufferGroups:
        raise Error("Export weights into the TFLite file before using fit16")
    picked = matched(source, cases)
    missing = [key for key, selected in picked.items() if not selected]
    if missing and (not unmeasured or len(missing) == len(picked)):
        raise Error(f"Signature(s) {', '.join(missing)} have no cases and were not measured. "
                    "Supply inputs or use --unmeasured")
    for key, selected in picked.items():
        for case, values in selected:
            for label, value in values.items():
                if value.dtype.kind != "f":
                    continue
                peak = float(np.abs(value).max(initial=0))
                if not math.isfinite(peak) or _lower(peak, margin) > 0:
                    raise Error(f"Use gpu32 because {key} input {label!r} peaked at {peak:.7g} "
                                f"in {case.path} and must keep a fixed scale")
    with TemporaryDirectory() as work, staging(dst, [src, *(case.path for case in cases)]) as temporary:
        count = len(source.model.subgraphs)
        isolate_signatures(source, {key for key, selected in picked.items() if selected})
        if len(source.model.subgraphs) > count:
            # A signature without cases keeps its own graph and ranges.
            src = Path(work) / "isolated.tflite"
            source = write_verified(src, source.model, source.archive())
        reference = execution_model(source, "cpu16")
        measurements = _measure(reference, picked)
        if check_cases:
            # The reference may be source itself. Read it before any rewrites.
            held = matched(source, check_cases)
            truth = _measure(reference, held)[1]
        stable = stabilize(source.model, set(measurements[0]))
        if stable:
            before = max(max((r.maximum for r in stats.ranges.values()), default=0.)
                         for stats in measurements[0].values())
            before = max(before, *(max(stats.reductions.values(), default=0.) for stats in measurements[0].values()))
            src = Path(work) / "stable.tflite"
            source = write_verified(src, source.model, source.archive())
            stats, _, roots = _measure(execution_model(source, "cpu16"), picked)
            measurements = stats, measurements[1], roots
        try:
            result = _fit(source, temporary, picked, margin, *measurements, stable=stable)
        except MaskMismatch as failure:
            # Retry one at a time against the original answers. Keep earlier
            # successes while reverting only masks that lose agreement.
            disabled = set(failure.masks)
            result = None
            for mask in sorted(failure.masks):
                disabled.remove(mask)
                try:
                    result = _fit(Model(src), temporary, picked, margin, *measurements, disabled, stable=stable)
                except Error:
                    disabled.add(mask)
                    result = None
            if result is None:
                result = _fit(Model(src), temporary, picked, margin, *measurements, disabled, stable=stable)
        if stable:
            result["before"] = before
        candidate = execution_model(Model(temporary), "cpu16")
        if check_cases:
            checked, answers, _ = _measure(candidate, held)
            _check(truth, answers, 60, "held CPU float32", candidate.signatures)
            repaired = {candidate.signatures[key].graph for key in picked if key not in missing}
            for index, stats in checked.items():
                if index in repaired:
                    fitted_peak(candidate.model, index, stats, {i: r.maximum for i, r in stats.ranges.items()}, 0)
        result.update(simulate_cases(candidate, (picked, measurements[1]), (held, truth) if check_cases else None))
        if missing:
            verify(Model(original), Model(temporary), reference=True, command="fit16", mapping={key: key for key in missing})
        result["unmeasured"] = missing
    return result


class MaskMismatch(Error):
    def __init__(self, masks, message):
        super().__init__(message)
        self.masks = masks


def _fit(source, temporary, picked, margin, measured, references, roots, disabled=(), *, stable=False):
    model = source.model
    uses = Counter(t.buffer for g in model.subgraphs for t in g.tensors)
    uses.update(m.buffer for m in items(model.metadata))
    uses.update(items(model.metadataBuffer))
    shared = {i for i, count in uses.items() if count > 1}
    plans = [Plan(model, j, s, roots, margin, shared, {i for n, i in disabled if n == j}) for j, s in measured.items()]
    trouble = [line for plan in plans for line in plan.trouble.values()]
    if not trouble and not stable:
        raise Error("Supply representative cases that require rescaling because all measured tensors fit float16. No solve needed")
    before = max(plan.before for plan in plans)
    constants = added = 0
    relaxed = False
    masks = []
    start = monotonic()
    groups = defaultdict(list)
    for plan in plans:
        if plan.trouble:
            plan.build()
            groups[plan.structure()].append(plan)
    reused = 0
    for first, *others in groups.values():
        try:
            relaxed |= first.solve(others)
            reused += len(others)
        except Error as exc:
            if not others or "Use gpu32" not in str(exc):
                raise
            # Different feasible intervals may not have a common scale.
            for plan in [first, *others]:
                plan.build()
                relaxed |= plan.solve()
    seconds = monotonic() - start
    for plan in plans:
        if plan.trouble:
            changed, count = plan.apply()
            constants += changed
            added += count
            masks.extend(f"graph {plan.number} tensor {i} mask changed to {value:g}" for i, value in plan.masks.items())
    output = write_verified(temporary, model, source.archive())
    size = len(output.data)
    # A GPU keeps the activations of a layer with int8 or int4 weights in floats, so check with float weights.
    output = execution_model(output, "cpu16")
    verified, candidates, _ = _measure(output, picked)
    after = 0
    for j, stats in verified.items():
        peaks = _peaks(output.model, output.model.subgraphs[j], stats)
        after = max(after, fitted_peak(output.model, j, stats, peaks, margin))
    try:
        db = _check(references, candidates, 60 if masks else 100, "CPU float32", output.signatures)
    except Error as exc:
        changed = {(plan.number, i) for plan in plans for i in plan.masks} - set(disabled)
        if changed:
            raise MaskMismatch(changed, str(exc)) from exc
        raise
    return dict(bytes=size, trouble=trouble, masks=masks, constants=constants, added=added,
                before=before, after=after, seconds=seconds, db=db, relaxed=relaxed, reused=reused)
