"""Measure float tensor ranges and rewrite recognized normalization subgraphs."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np

from .model import (
    OP, TYPE, Error, Model, append_buffer, append_tensor, code, fixed, items, name, op_name,
    operation, payload_size, shape, staging, write_verified,
)
from .weights import execution_model, weight_session
from .runtime import CpuRunner, FLOAT_TYPES, FP16_MAX, NUMPY_TYPES, matched, output_metrics

from .segments import invocations

MIN_ROOT_INPUT = 1.6e-5  # Existing norm/GPU margin. ARM CPU checks use the half normal limit.


@dataclass
class Range:
    maximum: float = 0.0
    minimum: float = math.inf
    nonfinite: int = 0
    worst_case: Path | None = None

    @property
    def room(self):
        if self.nonfinite:
            return -math.inf
        return math.log2(FP16_MAX / self.maximum) / 2 if self.maximum else math.inf

    def add(self, array, case=None):
        previous_max, previous_bad = self.maximum, self.nonfinite
        if not array.size:
            self.minimum = min(self.minimum, 0)
            return
        flat = array.reshape(-1)
        for start in range(0, flat.size, 1 << 20):
            part = flat[start:start + (1 << 20)]
            if part.dtype.kind == "V":  # bfloat16
                part = part.astype(np.float32)
            lo, hi = float(part.min()), float(part.max())
            if not (math.isfinite(lo) and math.isfinite(hi)):
                finite = np.isfinite(part)
                self.nonfinite += int(part.size - np.count_nonzero(finite))
                lo = float(np.min(part, where=finite, initial=np.inf))
                hi = float(np.max(part, where=finite, initial=-np.inf))
            self.maximum = max(self.maximum, -lo, hi)
            self.minimum = min(self.minimum, lo)
        if not previous_bad and (self.worst_case is None or self.nonfinite or self.maximum > previous_max):
            self.worst_case = case


@dataclass
class Trace:
    ranges: dict = field(default_factory=dict)
    reductions: dict = field(default_factory=dict)
    unread: set = field(default_factory=set)


def _kind(model, op):
    return code(model.operatorCodes[op.opcodeIndex]) if op is not None else -1


def _constant(model, graph, index, tensor_type, dtype):
    if index < 0 or index in items(graph.inputs):
        return None
    tensor = graph.tensors[index]
    data = model.buffers[tensor.buffer].data
    if tensor.type != tensor_type or tensor.isVariable or not payload_size(data):
        return None
    return np.frombuffer(data, dtype=dtype).reshape(shape(tensor))


def _axes(model, graph, op):
    if _kind(model, op) not in (OP.MEAN, OP.SUM) or len(op.inputs) != 2 or len(op.outputs) != 1:
        return None
    axes = _constant(model, graph, op.inputs[1], TYPE.INT32, "<i4")
    if axes is None:
        axes = _constant(model, graph, op.inputs[1], TYPE.INT64, "<i8")
    if axes is None or not axes.size:
        return None
    return tuple(int(i) for i in axes.flat)


def _normalized_axes(axes, rank):
    if axes is None or any(i < -rank or i >= rank for i in axes):
        return None
    return tuple(sorted({i % rank for i in axes}))


def trace(source, cases_by_signature, *, sums=False, observe=None):
    results = defaultdict(Trace)
    for key, cases in cases_by_signature.items():
        if not cases:
            continue
        signature = source.signatures[key]
        graph = source.model.subgraphs[signature.graph]
        reductions = {}
        for op in graph.operators:
            kind = _kind(source.model, op)
            if kind != OP.MEAN and not (sums and kind == OP.SUM):
                continue
            axes = _axes(source.model, graph, op)
            # Both inputs are available in the block that produces the result.
            reductions[int(op.outputs[0])] = (int(op.inputs[0]), axes, int(op.inputs[1]))
        stats = results[signature.graph]
        graph_inputs = set(items(graph.inputs))
        constants = {}
        live = []
        for index, tensor in enumerate(graph.tensors):
            if tensor.type not in FLOAT_TYPES:
                continue
            dtype = NUMPY_TYPES.get(tensor.type)
            data = source.model.buffers[tensor.buffer].data
            if (dtype is not None and payload_size(data)
                    and not tensor.isVariable and index not in graph_inputs):
                constants[index] = np.frombuffer(data, dtype=dtype.newbyteorder("<"))
            else:
                live.append(index)
        for index, value in constants.items():
            stats.ranges.setdefault(index, Range()).add(value)
        for case, runner, indices, available in invocations(source, signature, cases, live):
            if observe is not None:
                observe(key, case, runner, available)
            for index in indices:
                try:
                    value = runner.tensor_view(index)
                except (ValueError, RuntimeError):
                    stats.unread.add(index)
                    continue
                stats.ranges.setdefault(index, Range()).add(value, case.path)
                if index in reductions:
                    operand, axes, axis_index = reductions[index]
                    value = runner.tensor_view(operand)
                    if axes is None:
                        axes = tuple(map(int, runner.tensor(axis_index).flat))
                    axes = _normalized_axes(axes, value.ndim)
                    if axes:
                        # Absolute sum bounds any accumulation order in the reduction.
                        subtotal = np.sum(np.abs(value), axis=axes, dtype=np.float64)
                        bound = float(subtotal.max(initial=0))
                        stats.reductions[index] = max(stats.reductions.get(index, 0), bound)
                del value
            del runner
    return results


def _plain(op):
    return op is not None and not getattr(op.builtinOptions, "fusedActivationFunction", 0)


@dataclass
class Norm:
    square: object
    variance: object
    add: object
    recip: object
    terminal: object
    base: int
    center: object | None
    subtract: object | None
    numerator: int
    epsilon: int

    @property
    def kind(self):
        return "LayerNorm" if self.center is not None else "RMSNorm"

    @property
    def reductions(self):
        return (self.variance,)


@dataclass
class RootPath:
    square: object
    recip: object
    operands: tuple
    path: tuple
    reductions: tuple  # a GroupNorm can take its mean in more than one step
    add: object | None
    epsilon: int | None

    kind = "Square-to-root"


class Matcher:
    def __init__(self, model, graph):
        self.model = model
        self.graph = graph
        self.producer = {}
        self.users = defaultdict(list)
        self.positions = {}
        for position, op in enumerate(graph.operators):
            self.positions[id(op)] = position
            for index in items(op.outputs):
                self.producer[index] = op
            for index in items(op.inputs):
                self.users[index].append(op)
            for index in items(op.intermediates):
                self.users[index].append(None)
        for index in items(graph.outputs):
            self.users[index].append(None)

    def square_input(self, op):
        kind = _kind(self.model, op)
        if kind not in (OP.SQUARE, OP.MUL, OP.POW, OP.SQUARED_DIFFERENCE) or len(items(op.outputs)) != 1:
            return None
        count = len(items(op.inputs))
        if (kind == OP.SQUARE and count == 1 or
                kind == OP.MUL and count == 2 and op.inputs[0] == op.inputs[1]):
            return int(op.inputs[0])
        if kind == OP.POW and count == 2:
            exponent = _constant(self.model, self.graph, op.inputs[1], TYPE.FLOAT32, "<f4")
            if exponent is not None and exponent.size == 1 and float(exponent.item()) == 2:
                return int(op.inputs[0])
        if kind == OP.SQUARED_DIFFERENCE and count == 2:
            return int(op.inputs[0])
        return None

    def only_user(self, op):
        if len(op.outputs) != 1:
            return None
        users = self.users[op.outputs[0]]
        return users[0] if len(users) == 1 else None

    def mean_axes(self, op):
        graph = self.graph
        if _kind(self.model, op) != OP.MEAN:
            return None
        axes = _axes(self.model, graph, op)
        source = graph.tensors[op.inputs[0]]
        if not fixed(source):
            return None
        return _normalized_axes(axes, len(shape(source)))

    def reciprocal_inputs(self, sites=()):
        matched_roots = {id(site.recip) for site in sites}
        for op in self.graph.operators:
            kind = _kind(self.model, op)
            if kind == OP.RSQRT or (kind == OP.SQRT and (id(op) in matched_roots or any(
                _kind(self.model, user) in (OP.DIV, OP.FLOOR_DIV) and user.inputs[1] == op.outputs[0]
                for user in self.users[op.outputs[0]]
            ))):
                yield op, int(op.inputs[0])

    def norms(self):
        for op in self.graph.operators:
            site = self.match(op)
            if site is not None:
                yield site

    def was_scaled(self, site):
        tag = self.square_tag(site.square)
        base = site.operands[0] if isinstance(site, RootPath) else site.base
        scale = self.producer.get(base)
        return (_kind(self.model, scale) == OP.MUL and
                name(self.graph.tensors[base].name) in (tag + "/scaled", tag + "/scaled_0") and
                name(self.graph.tensors[scale.inputs[1]].name) == tag + "/factor")

    def square_tag(self, square):
        index = square.outputs[0]
        return name(self.graph.tensors[index].name) or f"square_{index}"

    def match(self, square):
        return self._match_full(square) or self.square_path(square)

    def _match_full(self, square):
        model, graph = self.model, self.graph
        numerator = self.square_input(square)
        if numerator is None or not _plain(square) or len(square.outputs) != 1:
            return None
        variance = self.only_user(square)
        axes = self.mean_axes(variance)
        if not axes:
            return None
        add = self.only_user(variance)
        if _kind(model, add) != OP.ADD or not _plain(add) or len(add.inputs) != 2:
            return None
        eps_arguments = [int(i) for i in add.inputs if i != variance.outputs[0]]
        if len(eps_arguments) != 1:
            return None
        epsilon = eps_arguments[0]
        eps = _constant(model, graph, epsilon, TYPE.FLOAT32, "<f4")
        if eps is None or eps.size != 1 or not 0 < float(eps.item()) < math.inf:
            return None
        recip = self.only_user(add)
        recip_kind = _kind(model, recip)
        if recip_kind not in (OP.RSQRT, OP.SQRT):
            return None
        terminal = self.only_user(recip)
        if not _plain(terminal) or len(terminal.inputs) != 2 or len(terminal.outputs) != 1:
            return None
        inverse = int(recip.outputs[0])
        if recip_kind == OP.RSQRT and _kind(model, terminal) == OP.MUL:
            values = [int(i) for i in terminal.inputs if i != inverse]
            if len(values) != 1:
                return None
            value = values[0]
        elif recip_kind == OP.SQRT and _kind(model, terminal) == OP.DIV and terminal.inputs[1] == inverse:
            value = int(terminal.inputs[0])
        else:
            return None

        center = subtract = None
        base = numerator
        if _kind(model, square) == OP.SQUARED_DIFFERENCE:
            if value not in self.producer:
                return None
            subtract = self.producer[value]
        elif _kind(model, self.producer.get(value)) == OP.SUB:
            possible_subtract = self.producer[value]
            if _kind(model, self.producer.get(possible_subtract.inputs[1])) == OP.MEAN:
                subtract = possible_subtract
        if subtract is not None:
            if _kind(model, subtract) != OP.SUB or not _plain(subtract) or len(subtract.inputs) != 2:
                return None
            base, center_value = map(int, subtract.inputs)
            center = self.producer.get(center_value)
            if self.mean_axes(center) != axes or center.inputs[0] != base:
                return None
            if _kind(model, square) == OP.SQUARED_DIFFERENCE:
                if set(square.inputs) != {base, center_value}:
                    return None
                expected_center_users = {id(square), id(subtract)}
                expected_sub_users = {id(terminal)}
            else:
                if value != numerator:
                    return None
                expected_center_users = {id(subtract)}
                expected_sub_users = {id(square), id(terminal)}
            if {id(o) for o in self.users[center_value]} != expected_center_users:
                return None
            if {id(o) for o in self.users[value]} != expected_sub_users:
                return None
        elif value != numerator:
            return None

        nodes = [square, variance, add, recip, terminal]
        if center is not None:
            nodes.extend([center, subtract])
        indices = {base, epsilon} | {i for op in nodes for i in (*op.inputs, *op.outputs)}
        for index in indices - {variance.inputs[1], center.inputs[1] if center else -1}:
            tensor = graph.tensors[index]
            if tensor.type != TYPE.FLOAT32 or tensor.isVariable or not fixed(tensor):
                return None
        return Norm(square, variance, add, recip, terminal, base, center, subtract, value, epsilon)

    def _other_constant(self, op, index):
        other = [int(i) for i in items(op.inputs) if i != index]
        if len(op.inputs) != 2 or len(other) != 1:
            return None, None
        return other[0], _constant(self.model, self.graph, other[0], TYPE.FLOAT32, "<f4")

    def square_path(self, square, *, cpu=False):
        model, graph = self.model, self.graph
        first = self.square_input(square)
        if first is None or not _plain(square):
            return None
        operands = (first,)
        if _kind(model, square) == OP.SQUARED_DIFFERENCE and square.inputs[1] != first:
            operands += (int(square.inputs[1]),)
        path, reductions = [], []
        add = epsilon = None
        pending_sum = False
        previous = square
        while True:
            index = int(previous.outputs[0])
            path.append(index)
            op = self.only_user(previous)
            if (not _plain(op) or len(items(op.outputs)) != 1 or
                    self.positions[id(op)] <= self.positions[id(previous)]):
                return None
            kind = _kind(model, op)
            if kind == OP.RESHAPE and op.inputs[0] == index:
                pass
            elif cpu and reductions and add is None and kind == OP.MUL and list(op.inputs).count(index) == 1:
                # A mask correction (total length / valid length) can be dynamic.
                pending_sum = False
            elif pending_sum:
                if kind != OP.MUL:
                    return None
                _, factor = self._other_constant(op, index)
                if factor is None or not np.isfinite(factor).all():
                    return None
                pending_sum = False
            elif kind in (OP.MEAN, OP.SUM) and op.inputs[0] == index:
                if not _normalized_axes(_axes(model, graph, op), len(shape(graph.tensors[index]))):
                    return None
                reductions.append(op)
                pending_sum = kind == OP.SUM
            elif kind in (OP.ADD, OP.MAXIMUM) and add is None:
                epsilon, eps = self._other_constant(op, index)
                if eps is None or not (np.isfinite(eps) & (eps > 0)).all():
                    return None
                add = op
            elif kind in (OP.RSQRT, OP.SQRT) and len(op.inputs) == 1:
                if not cpu and None in self.users[op.outputs[0]]:
                    return None
                break
            else:
                return None
            previous = op

        for index in (*operands, *path, int(op.outputs[0])):
            tensor = graph.tensors[index]
            if tensor.type != TYPE.FLOAT32 or tensor.isVariable or not fixed(tensor):
                return None
        return RootPath(square, op, operands, tuple(path), tuple(reductions), add, epsilon)

    def root_route(self, square):
        queue = deque([square])
        previous = {id(square): None}
        while queue:
            op = queue.popleft()
            if _kind(self.model, op) in (OP.RSQRT, OP.SQRT):
                chain = []
                while op is not square:
                    chain.append(op_name(self.model, op))
                    op = previous[id(op)]
                return "path to root: " + " -> ".join(reversed(chain))
            for output in items(op.outputs):
                for user in self.users[output]:
                    if user is not None and id(user) not in previous:
                        previous[id(user)] = op
                        queue.append(user)
        return "no root downstream"


@dataclass
class Bounds:
    linear: tuple
    quadratic: tuple
    adjusted: int
    root: int
    linear_sums: tuple = ()
    quadratic_sums: tuple = ()
    raw_root: int | None = None

    def measure(self, stats, message):
        roots = (self.root,) if self.raw_root is None else (self.root, self.raw_root)
        indices = (*self.linear, *self.quadratic, *roots)
        sums = (*self.linear_sums, *self.quadratic_sums)
        if (any(i not in stats.ranges or i in stats.unread or stats.ranges[i].nonfinite for i in indices)
                or any(i not in stats.reductions for i in sums)):
            raise Error(message)
        linear = max(*(stats.ranges[i].maximum for i in self.linear),
                     *(stats.reductions[i] for i in self.linear_sums), 0)
        quadratic = max(*(stats.ranges[i].maximum for i in self.quadratic),
                        *(stats.reductions[i] for i in self.quadratic_sums), 0)
        return linear, quadratic


def _bounds(site):
    adjusted, root = int(site.recip.inputs[0]), int(site.recip.outputs[0])
    reductions = tuple(int(op.outputs[0]) for op in site.reductions)
    if isinstance(site, RootPath):
        epsilon = () if site.epsilon is None else (site.epsilon,)
        return Bounds(site.operands, site.path + epsilon, adjusted, root, quadratic_sums=reductions)
    centers = () if site.center is None else (int(site.center.outputs[0]),)
    square = int(site.square.outputs[0])
    return Bounds((site.base, site.numerator) + centers, (square, *reductions, adjusted),
                  adjusted, root, centers, reductions)


def _exponent(stats, square, adjusted, linear, quadratic, margin, prefer_overflow, label):
    # Scaling the input by 2**e costs e bits of square headroom.
    room = stats.ranges[square].room
    upper = min(room - margin, math.log2(FP16_MAX / linear) if linear else math.inf,
                math.log2(FP16_MAX / quadratic) / 2 if quadratic else math.inf)
    minimum = stats.ranges[adjusted].minimum
    lower = math.floor((math.log2(MIN_ROOT_INPUT) - math.log2(minimum)) / 2) + 1 if minimum > 0 else math.inf
    if (upper < lower or lower == math.inf) and not prefer_overflow:
        raise Error(f"{label} cannot keep {margin:g} bits of square room and a root input above {MIN_ROOT_INPUT:g}. "
                    "Use --prefer-overflow to keep the margin despite the small root input")
    power = min(max(0, lower), upper)
    return math.floor(power) if math.isfinite(power) else 0


def _factor(model, graph, exponent, tag):
    if not -149 <= exponent <= 127:
        raise Error("Use gpu32 because the normalization scale is outside float32 range")
    buffer = append_buffer(model, np.array(math.ldexp(1.0, exponent), dtype="<f4"))
    return append_tensor(graph, tag, TYPE.FLOAT32, (), buffer)


def _scaled_epsilon(model, graph, site, exponent, tag):
    original = _constant(model, graph, site.epsilon, TYPE.FLOAT32, "<f4")
    value = np.ldexp(original.astype(np.float64), 2 * exponent)
    if (value > np.finfo(np.float32).max).any() or (value.astype("<f4") != value).any():
        raise Error("Use gpu32 because the normalization epsilon cannot be scaled exactly in float32")
    epsilon = append_tensor(graph, tag + "/epsilon", TYPE.FLOAT32, value.shape,
                            append_buffer(model, value.astype("<f4")))
    site.add.inputs = [epsilon if i == site.epsilon else int(i) for i in site.add.inputs]
    return epsilon


def _scale_tensor(model, graph, index, multiplier, tag, nodes):
    scaled = append_tensor(graph, tag, TYPE.FLOAT32, shape(graph.tensors[index]))
    nodes.append(operation(model, OP.MUL, [index, multiplier], [scaled]))
    return scaled


def _rewrite(model, graph, site, bounds, exponent, before, after, tag):
    multiplier = _factor(model, graph, exponent, tag + "/factor")
    if site.epsilon is not None:
        epsilon = _scaled_epsilon(model, graph, site, exponent, tag)
    if isinstance(site, RootPath):
        scaled = {index: _scale_tensor(model, graph, index, multiplier, f"{tag}/scaled_{i}",
                                       before[id(site.square)]) for i, index in enumerate(site.operands)}
        inputs = list(site.square.inputs)
        if _kind(model, site.square) == OP.POW:
            inputs[0] = scaled[inputs[0]]
        else:
            inputs = [scaled.get(i, int(i)) for i in inputs]
        site.square.inputs = inputs
        bounds.linear = tuple(scaled.values())
        if site.epsilon is not None:
            bounds.quadratic = (*site.path, epsilon)

        # The correction keeps the original tensor index for all root readers.
        correction = multiplier
        if _kind(model, site.recip) == OP.SQRT:
            correction = _factor(model, graph, -exponent, tag + "/root_factor")
        raw = append_tensor(graph, tag + "/uncorrected_root", TYPE.FLOAT32, shape(graph.tensors[bounds.root]))
        site.recip.outputs = [raw]
        after[id(site.recip)].append(operation(model, OP.MUL, [raw, correction], [bounds.root]))
        bounds.raw_root = raw
        return

    entry = site.center if site.center is not None else site.square
    scaled = _scale_tensor(model, graph, site.base, multiplier, tag + "/scaled", before[id(entry)])

    # Both the numerator and sqrt(variance + epsilon) acquire the same
    # positive factor. They cancel in the existing MUL/RSQRT or DIV/SQRT.
    affected = [site.center, site.subtract, site.square] if site.center is not None else [site.square, site.terminal]
    for op in affected:
        is_power = op is site.square and _kind(model, op) == OP.POW
        op.inputs = [scaled if i == site.base and (j == 0 or not is_power) else int(i)
                     for j, i in enumerate(op.inputs)]
    bounds.linear = tuple(scaled if i == site.base else i for i in bounds.linear)


@weight_session()
def normalize(src, dst, cases, margin=2, prefer_overflow=False, *, check_cases=()):
    source = Model(src)
    if source.model.externalBuffers or source.model.externalBufferGroups:
        raise Error("Export weights into the TFLite file before using norm")
    picked = matched(source, cases)
    reference_model = execution_model(source, "cpu16")
    measured = trace(reference_model, picked, sums=True)
    summaries, checks = [], []
    explicit_squares = 0
    with staging(dst, [src, *(case.path for case in cases)]) as temporary:
        for index, graph in enumerate(source.model.subgraphs):
            matcher = Matcher(source.model, graph)
            stats = measured[index]
            before, after = defaultdict(list), defaultdict(list)
            candidates = [op for op in graph.operators if matcher.square_input(op) is not None]
            explicit_squares += len(candidates)
            for square in candidates:
                square_index = int(square.outputs[0])
                measurement = stats.ranges.get(square_index)
                if measurement is None or square_index in stats.unread:
                    raise Error(f"Supply a CPU case that executes {op_name(source.model, square)} at tensor {square_index} in graph {index}")
                tag = matcher.square_tag(square)
                label = f"graph {index} tensor {tag}"
                site = matcher.match(square)
                if site is None:
                    if measurement.room < 0:
                        raise Error(f"Use gpu32 for {label} because its overflowing {op_name(source.model, square)} "
                                    f"has no recognized normalization pattern ({matcher.root_route(square)})")
                    continue
                bounds = _bounds(site)
                linear, quadratic = bounds.measure(stats, f"Supply finite CPU ranges for the normalization at {label}")
                inputs = site.operands if isinstance(site, RootPath) else (site.base,)
                if any(stats.ranges[i].maximum > FP16_MAX for i in inputs):
                    raise Error(f"Use gpu32 because the normalization input already exceeds finite float16 range at {label}")
                exponent = _exponent(stats, square_index, bounds.adjusted, linear, quadratic, margin,
                                     prefer_overflow, label)
                row = {"graph": index, "tensor": tag, "kind": site.kind, "exponent": exponent,
                       "method": "square-to-root" if isinstance(site, RootPath) else "full pattern",
                       "before": measurement, "root_before": stats.ranges[bounds.adjusted].minimum}
                summaries.append(row)
                if exponent:
                    _rewrite(source.model, graph, site, bounds, exponent, before, after, tag)
                checks.append((square_index, bounds))
            graph.operators = [node for op in graph.operators for node in (*before[id(op)], op, *after[id(op)])]
        if not explicit_squares:
            raise Error("Export decomposed LayerNorm or RMSNorm because norm found no explicit square pattern")
        if not any(row["exponent"] for row in summaries):
            details = ", ".join(f"graph {row['graph']} {row['tensor']} has {row['before'].room:.2f} bits "
                                f"of square room (worst case {row['before'].worst_case})" for row in summaries)
            suffix = f" ({details})" if details else ""
            raise Error("Supply representative cases that require rescaling a normalization" + suffix)
        output = write_verified(temporary, source.model, source.archive())
        size = len(output.data)
        output = execution_model(output, "cpu16")
        verified = trace(output, matched(output, cases), sums=True)
        for row, (square, bounds) in zip(summaries, checks):
            stats = verified[row["graph"]]
            message = (f"Use gpu32 because the rewritten normalization at graph {row['graph']} tensor "
                       f"{row['tensor']} missed its float16 bounds")
            linear, quadratic = bounds.measure(stats, message)
            row["after"] = stats.ranges[square]
            row["root_after"] = stats.ranges[bounds.adjusted].minimum
            if (row["after"].room < margin or linear > FP16_MAX or quadratic > FP16_MAX
                    or (bounds.raw_root is not None and
                        max(stats.ranges[i].maximum for i in (bounds.root, bounds.raw_root)) > FP16_MAX) or
                    (row["root_after"] <= MIN_ROOT_INPUT and not prefer_overflow)):
                raise Error(message)
        for key, selected in matched(source, [*cases, *check_cases]).items():
            if not selected:
                continue
            before = CpuRunner(reference_model, source.signatures[key], reference=True)
            after = CpuRunner(output, output.signatures[key], reference=True)
            for _, values in selected:
                references, candidates = before.call(values), after.call(values)
                for label, reference in references.items():
                    db, _, _, _, _ = output_metrics(reference, candidates[label])
                    if db < 60:
                        raise Error(f"Keep the source because norm changed output {label!r} below 60 dB")
    return {"bytes": size, "norms": summaries}
