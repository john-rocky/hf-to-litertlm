"""One acceptance policy for staged files, live runs and cached traces."""

from copy import copy
from dataclasses import dataclass
import filecmp
from itertools import zip_longest
import math
import os
import struct

import numpy as np

from .model import (
    Error, NO_FUSED, NO_PAIR, OP, Signature, code, equal_payloads, fused_attention, has_cpu16, items, schema, shape,
    small_weights,
)


def compatible(model):
    if has_cpu16(model) and small_weights(model):
        raise Error(f"{NO_PAIR}. Use int8 or cpu16, not both on one file")
    if has_cpu16(model) and fused_attention(model):
        raise Error(f"{NO_FUSED}. Use fuse or cpu16, not both on one file")


def require_copy(source, temporary):
    if not filecmp.cmp(source, temporary, shallow=False):
        raise Error("Retry the write because the copy differs from the checked file")


def publish_all(pending, publish):
    """No-clobber links keep the staged names available for identity checks on rollback."""
    for path in pending.values():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    attempted = []
    try:
        for dst, path in pending.items():
            attempted.append((dst, path))
            publish(path, dst)
    except BaseException:
        for dst, path in reversed(attempted):
            try:
                if os.path.samestat(dst.lstat(), path.stat()):
                    dst.unlink()
            except FileNotFoundError:
                pass
        raise


def worst_db(scores):
    worst = min((-math.inf if math.isnan(x) else x for x in scores), default=None)
    if worst is None:
        raise Error("Supply at least one output to compare")
    return worst


def energy(reference, candidate):
    """Diagnostic pooled energy, accumulated in bounded chunks."""
    signal = error = np.longdouble(0)
    a, b = reference.reshape(-1), candidate.reshape(-1)
    for begin in range(0, a.size, 1 << 19):
        x = a[begin:begin + (1 << 19)].astype(np.longdouble)
        delta = x - b[begin:begin + (1 << 19)]
        signal += np.sum(x*x)
        error += np.sum(delta*delta)
    return signal, error


def energy_db(signal, error):
    if not np.isfinite(signal) or not np.isfinite(error):
        return -math.inf
    if not error:
        return math.inf
    return float(10 * (np.log10(signal) - np.log10(error))) if signal else -math.inf


def output_metrics(reference, candidate):
    if not reference.size:
        raise Error("Supply nonempty output arrays to compare")
    if reference.shape != candidate.shape:
        raise Error(f"Use models with equal output shapes (got {reference.shape} and {candidate.shape})")
    if reference.dtype.kind in "OSU" or candidate.dtype.kind in "OSU":
        equal = np.array_equal(reference, candidate)
        return float("inf") if equal else -float("inf"), float(not equal), 0, 0, None
    a_finite, b_finite = np.isfinite(reference), np.isfinite(candidate)
    a_bad, b_bad = int(reference.size - a_finite.sum()), int(candidate.size - b_finite.sum())
    if np.iscomplexobj(reference) or np.iscomplexobj(candidate):
        dtype = np.clongdouble
    elif any(v.dtype.kind in "uib" or v.dtype.itemsize >= 8 for v in (reference, candidate)):
        dtype = np.longdouble
    else:
        dtype = np.float64
    a, b = reference.astype(dtype), candidate.astype(dtype)
    # Scale before subtraction when longdouble has only binary64 range.
    # A finite difference can exceed the return type of the display statistic.
    scale = 1
    if not (a_bad or b_bad) and np.finfo(dtype).maxexp == 1024 and any(
            np.max(np.abs(v.real)) > np.finfo(np.float64).max / 4 for v in (a, b)):
        scale = 4
        a, b = a / scale, b / scale
    delta = np.abs(a - b) if not (a_bad or b_bad) else None
    maximum = delta.max() if delta is not None else math.inf
    # Whole numbers of 32 or 64 bits are often indices, where a near number is another answer.
    whole = any(v.dtype.kind == "b" or v.dtype.kind in "ui" and v.itemsize >= 4
                for v in (reference, candidate))
    if whole and not maximum and np.finfo(dtype).nmant < 63 and any(
        v.dtype.kind in "ui" and v.itemsize == 8 for v in (reference, candidate)
    ):
        # Some platforms have only 53 bits of precision even in longdouble.
        if reference.dtype == candidate.dtype:
            equal = np.array_equal(reference, candidate)
        else:
            equal = np.array_equal(reference.astype(object), candidate.astype(object))
        if not equal:
            return -math.inf, math.inf, a_bad, b_bad, None
    if a_bad or b_bad or (whole and maximum):
        db = -float("inf")
    elif not maximum:
        db = float("inf")
    else:
        signal = np.abs(a).max(initial=0)
        if not signal:
            db = -float("inf")
        else:
            db = float(20 * (np.log10(signal) - np.log10(maximum)) +
                       10 * np.log10(np.sum((np.abs(a) / signal) ** 2) / np.sum((delta / maximum) ** 2)))
    argmax = None
    if a.ndim and a.size:
        rows = (a_finite & b_finite).all(axis=-1)
        if rows.any():
            argmax = float(np.mean((np.argmax(a, axis=-1) == np.argmax(b, axis=-1))[rows]))
    return db, float(maximum) * scale, a_bad, b_bad, argmax


class ComparisonFailed(Error):
    """The candidate did not meet the requested rule."""
    broken = False  # whether an answer that was finite is NaN or infinite now


@dataclass
class FastCheck:
    """What the kernels of an app still have to meet if only the plain ones reach the limit."""

    baseline: float
    db: float

    def failure(self, minimum):
        limit = min(minimum, self.baseline - 6)
        # Even a silent reference can give a floor of -inf. Never accept invalid answers.
        if self.db > -math.inf and self.db >= limit:
            return None
        return (f"answers differ on the fast kernels ({self.db:.2f} dB, limit {limit:.2f} dB, "
                f"old plain vs fast {self.baseline:.2f} dB)")


def two_kernels(plain, fast, score=output_metrics):
    """Compare (old, new) on both kernels. By default, an app uses the fast ones, so their agreement is enough.

    With only the length changed, the plain ones alone can give other answers.
    """
    slow, used = score(*plain), score(*fast)
    if used[0] >= slow[0]:
        return used, None
    return slow, FastCheck(score(plain[0], fast[0])[0], used[0])


def settled(old, new, prefix=None, valid=None):
    """Whether the fast kernels give the same finite answers. The plain ones, which can be slow, then add nothing."""
    if old.keys() != new.keys() or nonfinite(old):
        return False
    pairs = (prefix(k, a, new[k], valid) if prefix else (a, new[k]) for k, a in old.items())
    return all(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b) for a, b in pairs)


def fast_failure(metrics, minimum):
    # Cuts keep both scores until the caller chooses a limit.
    if len(metrics) > 5 and metrics[0] >= minimum:
        return metrics[5].failure(minimum)


class Gate:
    """Compare complete calls. Streaming callers need not retain any output arrays."""

    def __init__(self, minimum):
        self.minimum = minimum
        self.scores = []
        self.failures = []
        self.broken = False
        self.fast_failure = None

    def compare(self, signature, case, expected, actual, *, prefix=None, valid=None, exact=(), stage=None, fast=None):
        if not signature.outputs or expected.keys() != signature.outputs.keys() or actual.keys() != expected.keys():
            raise Error(f"Supply matching nonempty outputs for signature {signature.key} on {case}")
        if fast and any(outputs.keys() != expected.keys() for outputs in fast):
            raise Error(f"Missing fast outputs for signature {signature.key} on {case}")
        rows = {}
        for label, a in expected.items():
            b = actual[label]
            if prefix:
                a, b = prefix(label, a, b, valid)
            if label in exact and a.dtype.kind in "iub" and not np.array_equal(a, b):
                raise ComparisonFailed(f"Linked integer output {stage}/{label} changed on {case}. No files written")
            check = None
            if fast:
                old, new = fast[0][label], fast[1][label]
                if prefix:
                    old, new = prefix(label, old, new, valid)
                metrics, check = two_kernels((a, b), (old, new))
                self.broken |= nonfinite({label: new}) > nonfinite({label: old})
            else:
                metrics = output_metrics(a, b)
            self.broken |= metrics[3] > metrics[2]
            db = metrics[0]
            rows[label] = (*metrics, check) if check else metrics
            if check and self.minimum is not None and not self.fast_failure:
                failure = fast_failure(rows[label], self.minimum)
                if failure:
                    self.fast_failure = f"{signature.key}/{label} on {case}: {failure}, plain {db:.2f} dB"
            self.scores.append(db)
            if self.minimum is not None and not db >= self.minimum:
                self.failures.append((signature.key, case, label, db))
        return rows

    def handoff(self, stage, case, references, values):
        restored = dict(values)
        for label, i in stage.sig.outputs.items():
            if stage.scales.get(i):
                restored[label] = np.ldexp(values[label], stage.scales[i])
        self.compare(stage.sig, case, references[stage.file, case], restored,
                     exact=stage.outgoing - stage.allowed, stage=stage.file)

    @property
    def db(self):
        return worst_db(self.scores)

    @property
    def passed(self):
        return self.db >= self.minimum and not self.fast_failure

    def require(self, command):
        if self.fast_failure and not self.failures:
            failed = ComparisonFailed(f"Keep the source after {command}. {self.fast_failure}. Nothing written")
            failed.broken = self.broken
            raise failed
        if not self.passed:
            key, case, label, db = self.failures[0]
            failed = ComparisonFailed(f"Keep the source because {command} changed output {label!r} of signature {key} "
                                      f"on {case} ({key}/{label}, {db:.2f} dB), below {self.minimum:g} dB. Nothing written")
            failed.broken = self.broken
            raise failed
        return self.db


def nonfinite(outputs):
    return any(a.dtype.kind in "fc" and not np.isfinite(a).all() for a in outputs.values())


def _same_fields(a, b):
    """Compare unpacked schema fields, including the bits of floating point options."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and equal_payloads(a.view(np.uint8), b.view(np.uint8))
    if isinstance(a, float):
        return struct.pack("d", a) == struct.pack("d", b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_fields(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dict__"):
        return vars(a).keys() == vars(b).keys() and all(_same_fields(v, vars(b)[k]) for k, v in vars(a).items())
    return a == b


def same_form(source, left, output, right, checked):
    """Number graphs and tensors in order of use. Resolve code and buffer references by value."""
    from .transforms import _map_subgraphs

    def walk(model, sig):
        pending = [sig.graph]
        graphs = {sig.graph: 0}

        def child(i):
            if i not in graphs:
                graphs[i] = len(pending)
                pending.append(i)
            return graphs[i]

        for number in pending:
            graph = model.subgraphs[number]
            ids = {}

            def tensor(i):
                return -1 if i < 0 else ids.setdefault(int(i), len(ids))

            yield (graph.name, graph.debugMetadataIndex)
            yield list(map(tensor, items(graph.inputs))), list(map(tensor, items(graph.outputs)))
            if number == sig.graph:
                for ports in (sig.inputs, sig.outputs):
                    yield [(k, tensor(i)) for k, i in sorted(ports.items())]
            yield len(graph.operators)
            for node in graph.operators:
                op = copy(node)
                for side in ("inputs", "outputs", "intermediates"):
                    setattr(op, side, list(map(tensor, items(getattr(op, side)))))
                op.builtinOptions, op.builtinOptions2 = copy(op.builtinOptions), copy(op.builtinOptions2)
                for options in (op.builtinOptions, op.builtinOptions2):
                    _map_subgraphs(options, child)
                opcode = model.operatorCodes[op.opcodeIndex]
                op.opcodeIndex = 0
                yield opcode, op
            yield len(ids)
            for i in ids:
                yield graph.tensors[i]

    if has_cpu16(source.model) != has_cpu16(output.model):
        return False
    for a, b in zip_longest(walk(source.model, left), walk(output.model, right)):
        if isinstance(a, schema.TensorT) and isinstance(b, schema.TensorT):
            if a.externalBuffer or b.externalBuffer:
                return False
            pair = a.buffer, b.buffer
            if pair not in checked:
                x, y = source.model.buffers[a.buffer].data, output.model.buffers[b.buffer].data
                if not equal_payloads(b"" if x is None else x, b"" if y is None else y):
                    return False
                checked.add(pair)
            a, b = copy(a), copy(b)
            a.buffer = b.buffer = 0
        if not _same_fields(a, b):
            return False
    return True


def verify(source, output, cases=(), minimum=60, *, held=(), command="rewrite", reference=False,
           mapping=None, half=False, large=(), required=None, undecided=None):
    """Run each candidate form against its source on both sets. Probe forms without captures."""
    from .half_cpu import runner
    from .probe import random_values
    from .runtime import CpuRunner, matched

    compatible(output.model)
    mapping = mapping or {key: key for key in source.signatures}
    retained = command in ("cut", "bundle")
    dual = not half and command != "cpu16" and small_weights(source.model)
    checked = set()
    samples = matched(source, [*cases, *held], set(mapping.values()), partial=retained)
    rows = []
    gate = Gate(minimum)
    rounded = Gate(30) if half else None
    for target, key in mapping.items():
        left, right = source.signatures[key], output.signatures[target]
        if left.inputs.keys() != right.inputs.keys() or left.outputs.keys() != right.outputs.keys():
            raise Error(f"Changed input or output names for signature {key}")
        if (retained or command == "fit16") and same_form(source, left, output, right, checked):
            rows.append(f"Signature {key} has identical graph and weight bytes. No output comparison needed.")
            if command == "cut":
                print(rows[-1])
            gate.scores.append(math.inf)
            continue
        # Constant graphs can return multi-GiB weights. Compare their complete
        # payloads directly without materializing interpreter output copies.
        graph, other = source.model.subgraphs[left.graph], output.model.subgraphs[right.graph]
        if not graph.operators and not other.operators and not left.inputs and left.outputs:
            for label, i in left.outputs.items():
                a, b = graph.tensors[i], other.tensors[right.outputs[label]]
                if (a.type != b.type or shape(a) != shape(b) or not equal_payloads(
                        items(source.model.buffers[a.buffer].data), items(output.model.buffers[b.buffer].data))):
                    raise Error(f"Constant output {label} changed")
                gate.scores.append(math.inf)
            continue
        selected = [(c.path.name, v) for c, v in samples[key]]
        if not selected:
            if cases and (retained or required is None or key in required):
                raise Error(f"Supply a matching case with --inputs for signature {key}")
            selected = [(f"random {i+1}", random_values(source, left, seed=i)) for i in range(2)]
        plain = dual or reference and left.graph not in large
        fast = (CpuRunner(source, left), CpuRunner(output, right)) if dual else None
        before = CpuRunner(source, left, reference=plain or command in ("int8", "half"))
        after = CpuRunner(output, right, reference=plain)
        sim = runner(output, right, arm=False) if half else None
        for name, values in selected:
            extra = (fast[0].call(values), fast[1].call(values)) if fast else None
            if extra and settled(*extra):
                metrics = gate.compare(left, name, *extra)
                rows.extend(f"{key} {name} {label}  {m[0]:.2f} dB" for label, m in metrics.items())
                continue
            truth = before.call(values)
            if retained and nonfinite(truth):
                if cases or undecided is None:
                    raise Error(f"The source has non-finite output for signature {key} on {name}")
                undecided.append(key)
                continue
            metrics = gate.compare(left, name, truth, after.call(values), fast=extra)
            rows.extend(f"{key} {name} {label}  {m[0]:.2f} dB" for label, m in metrics.items())
            if half:
                rounded.compare(left, name, truth, sim.call(values))
        del before, after, sim, fast
    if gate.scores or not (retained and undecided):
        gate.require(command)
    if half:
        rounded.require(f"{command} in simulated 16-bit floats")
    return rows


def random_gate(source, sig, call, minimum, command, *, half=False, fast_call=None):
    """Check a complete call, including both stages of a split pipeline."""
    from .probe import binary_inputs, index_ranges, random_values
    from .runtime import CpuRunner
    from .transforms import constant

    graph = source.model.subgraphs[sig.graph]
    sizes, unknown = index_ranges(source.model, graph)
    if unknown:
        return False
    computed = [k for k, i in sig.outputs.items() if i in graph.inputs or not constant(source.model, graph.tensors[i])]
    before = CpuRunner(source, sig, reference=half or fast_call is not None)
    fast = CpuRunner(source, sig) if fast_call else None

    def prefix(label, a, b, valid):
        if a.ndim != b.ndim or any(n > m for m, n in zip(a.shape, b.shape)):
            raise Error(f"Unexpected shape of split output {label}")
        return a[tuple(map(slice, b.shape))], b

    gate, first = Gate(minimum), None
    decided = bool(computed)
    for seed in range(3 if half else 2):
        values = random_values(source, sig, seed=seed)
        if seed == 2:
            # Small unit-scale inputs alone can hide overflow (e.g. x * 500).
            masks = binary_inputs(source.model, graph, sig)
            for k, value in values.items():
                if value.dtype.kind == "f" and sig.inputs[k] not in masks and sig.inputs[k] not in sizes:
                    values[k] = value * 256
        truth = before.call(values)
        if nonfinite(truth):
            decided = False
            continue
        actual = call(values)
        # Real inputs may never be as large as the third set, so a miss there only leaves the question open.
        judge = Gate(minimum) if seed == 2 else gate
        metrics = judge.compare(sig, f"random {seed + 1}", truth, actual,
                                prefix=None if half else prefix,
                                fast=(fast.call(values), fast_call(values)) if fast else None)
        if seed == 2 and worst_db(m[0] for m in metrics.values()) < minimum:
            print(f"{sig.key}: 16-bit floats fail on random numbers up to a few hundred. Are yours as large?")
            decided = False
            continue
        judge.require(command)
        if half:
            print(f"{sig.key} random {seed + 1}  {worst_db(m[0] for m in metrics.values()):.2f} dB")
        if first is None:
            first = truth, values
        elif seed == 1:
            decided &= all(not np.array_equal(first[0][k], truth[k]) for k in computed)
            decided &= all(not np.array_equal(first[1][k], values[k]) for k, i in sig.inputs.items() if sizes.get(i, 1) > 1)
    return decided


def check_trace(references, candidates, limit, backend, signatures=None):
    """Use complete outputs from range traces without invoking a second interpreter."""
    gate = Gate(limit)
    if references.keys() != candidates.keys():
        raise Error(f"Missing comparisons on {backend}")
    for (key, path), answers in references.items():
        sig = signatures[key] if signatures is not None else Signature(key, 0, {}, dict.fromkeys(answers))
        gate.compare(sig, path, answers, candidates[key, path])
    return gate.require(f"fit16 on {backend}")


def check_ranges(original, candidate, verified):
    """Rewrites keep tensor indices. Follow replaced operators forward, not into sibling branches."""
    from .runtime import FLOAT_TYPES, FP16_MAX

    def wiring(op):
        return op.opcodeIndex, tuple(items(op.inputs)), tuple(items(op.outputs))

    for index, stats in verified.items():
        graph = candidate.model.subgraphs[index]
        old = {wiring(op) for op in original.model.subgraphs[index].operators}
        touched, downstream = set(), set()
        for op in graph.operators:
            changed = wiring(op) not in old
            if changed:
                touched.update(i for i in op.inputs if i >= 0)
            if changed or downstream.intersection(op.inputs):
                downstream.update(op.outputs)
        safe = mask_fills(candidate.model, graph, stats)
        for i in sorted(touched | downstream):
            if graph.tensors[i].type in FLOAT_TYPES:
                r = stats.ranges.get(i)
                if i in stats.unread or r is None or (r.nonfinite and i not in safe) or r.maximum > FP16_MAX:
                    raise Error(f"Use gpu32 because graph {index} tensor {i} is not verified within finite float16 range")


def _joint_extent(model, sig, axes, valid):
    """Bound live positions for simultaneous cuts, where valid covers only the first length.

    Unknown operators, other inputs and broadcasts of live scalars cover the
    entire output. Only operators with a known dependency map can narrow it.
    """
    from .cut import BROADCAST, UNARY
    from .model import TYPE, op_name, payload_size
    from .transforms import constant

    graph = model.subgraphs[sig.graph]
    dims = [shape(t) for t in graph.tensors]
    live = {i: tuple(valid if a in axes[k] else n for a, n in enumerate(dims[i]))
            for k, i in sig.inputs.items()}

    def ints(i):
        t = graph.tensors[i]
        if i not in live and t.type == TYPE.INT32 and payload_size(model.buffers[t.buffer].data):
            return np.frombuffer(model.buffers[t.buffer].data, "<i4").tolist()
        return []

    for op in graph.operators:
        kind, ins = op_name(model, op), list(items(op.inputs))
        for y in items(op.outputs):
            out = dims[y]
            bound = out
            if kind in UNARY:
                bound = live.get(ins[0], out)
            elif kind in BROADCAST - {"SELECT"}:
                dynamic = [i for i in ins if i in live or not constant(model, graph.tensors[i])]
                if dynamic and all(dims[i] == out for i in dynamic):
                    bound = tuple(map(max, zip(*(live.get(i, out) for i in dynamic))))
            elif kind == "PAD" and ins[0] in live:
                pads = ints(ins[1])
                if len(pads) == 2 * len(out):
                    bound = tuple(n + p for n, p in zip(live[ins[0]], pads[::2]))
            elif kind == "STRIDED_SLICE" and ins[0] in live:
                opts = op.builtinOptions
                if (not (opts.ellipsisMask or opts.newAxisMask or opts.shrinkAxisMask)
                        and ints(ins[3]) == [1] * len(out) and len(ints(ins[1])) == len(out)):
                    # Unit positive strides can only move entries earlier.
                    bound = live[ins[0]]
            elif kind == "TRANSPOSE_CONV" and ins[2] in live and all(
                    constant(model, graph.tensors[i]) for i in ins if i >= 0 and i != ins[2]):
                opts = op.builtinOptions
                _, h, w, _ = live[ins[2]]
                _, kh, kw, _ = dims[ins[1]]
                # Ignoring left cropping only enlarges the dependency bound.
                bound = (out[0], (h-1)*opts.strideH + kh, (w-1)*opts.strideW + kw, out[3])
            live[y] = bound
    return {k: live.get(i, dims[i]) for k, i in sig.outputs.items()}


def rate_entries(valid, before, after, old, new):
    """The fewest and the most of `new` entries that can be real when `valid` of `after` are.

    The full form has `old` and `before`.
    """
    if new * before == old * after:
        entries = -(-valid * new // after)  # a partial group is live
        return entries, entries
    # The rate has an offset too, as in (frames - 8) / 2. Two lengths do not settle where a group ends, so these
    # are the bounds over every floor((frames + offset) / step) that gives both of them.
    change, gap, missing = old - new, before - after, after - valid
    return (max(0, new + -missing * (change + 1) // gap),
            max(0, new - missing * (change - 1) // gap))


class CutComparison:
    def __init__(self, full, left, small, right, primary, linked=(), random=False):
        graph, short = full.model.subgraphs[left.graph], small.model.subgraphs[right.graph]
        self.inputs = {k: shape(short.tensors[right.inputs[k]]) for k in left.inputs}
        pairs = {k: list(zip(shape(graph.tensors[i]), self.inputs[k], strict=True)) for k, i in left.inputs.items()}
        self.crop = {k: tuple(slice(b if a != b else None) for a, b in dims) for k, dims in pairs.items()}
        # Several inputs (including masks) can share one length change.
        changes = {(a, b) for dims in pairs.values() for a, b in dims if a != b}
        self.linked = {(a, b) for a, b in changes if a in linked}
        independent = changes - self.linked
        leading = {(a, b) for a, b in independent if primary in (None, a)}
        self.fit = min((b for _, b in leading), default=None)
        self.random = random
        self.single = next(iter(leading), None) if len(independent) == 1 else None
        self.joint = ()
        if not self.single and len(leading) == 1:
            # A secondary axis can shrink in exactly the same proportion as the first.
            axes = {k: {i for i, pair in enumerate(dims) if pair in leading} for k, dims in pairs.items()}
            self.joint = (full.model, left, axes), (small.model, right, axes)
            self.cache = {}

    def prefix(self, label, truth, answer, valid):
        if valid is not None and self.joint and valid not in self.cache:
            self.cache[valid] = [_joint_extent(*g, valid) for g in self.joint]
        slices = []
        for axis, (old, new) in enumerate(zip(truth.shape, answer.shape, strict=True)):
            if new > old:
                raise Error("An output grew in the shorter form")
            n = new
            if valid is not None and new < old:
                if self.single:
                    before, after = self.single
                    if (old, new) in self.linked or new * before == old * after:
                        fewest, most = rate_entries(valid, before, after, old, new)
                        # Generated masks hold the most. In a real case, an entry past the fewest can be padding.
                        n = max(1, most) if self.random else fewest
                elif self.joint:
                    n = min(new, max(v[label][axis] for v in self.cache[valid]))
            slices.append(slice(n))
        return truth[tuple(slices)], answer[tuple(slices)]


def passes(rows, minimum):
    return bool(rows) and all(m[0] >= minimum and not fast_failure(m, minimum) for _, _, m in rows)


def check_chain(chain, references, run, arm):
    """Compare every handoff as well as terminal outputs, in a single execution mode."""
    scores, previous, failures = {}, {}, []
    minimum = 60 if arm is None else 30
    for stage in chain.values():
        gate = Gate(minimum)
        for case, values in run(stage, previous, arm):
            previous[stage.file, case] = values
            gate.handoff(stage, case, references, values)
        scores[stage.file] = gate.db
        for _, case, label, db in gate.failures:
            port = f"{stage.file}/{label}"
            if arm is None:
                raise Error(f"Float32 output {port} reached {db:.2f} dB on {case}, below 60 dB. No files written")
            if arm is False:
                print(f"Below 30 dB at {port} on {case} ({db:.2f} dB).", flush=True)
            if label not in stage.allowed:
                failures.append(db)
    if failures:
        raise Error(f"Pipeline output reached only {worst_db(failures):.2f} dB. No files written")
    return scores


def probe_ranges(source, left, candidate, right):
    """Random indices must exercise the original domain, including each ND coordinate."""
    from .probe import index_ranges
    original, reduced = [], []
    sizes, unknown = index_ranges(source.model, source.model.subgraphs[left.graph], original)
    new_sizes, new_unknown = index_ranges(candidate.model, candidate.model.subgraphs[right.graph], reduced)
    if unknown or new_unknown or original != reduced or any(
            sizes.get(i) != new_sizes.get(right.inputs[k]) for k, i in left.inputs.items()):
        return None
    return sizes


def mask_fills(model, graph, stats):
    """Recognize negative infinity in a stored mask and its masked softmax logits."""
    from .model import payload_size
    negative = {i for i, r in stats.ranges.items() if r.nonfinite and r.nonfinite == r.negative_inf}
    if not negative:
        return set()
    stored = {i for i in negative if i not in graph.inputs and payload_size(model.buffers[graph.tensors[i].buffer].data)}
    logits = {op.inputs[0] for op in graph.operators if code(model.operatorCodes[op.opcodeIndex]) == OP.SOFTMAX}
    safe = stored & logits
    for op in graph.operators:
        if code(model.operatorCodes[op.opcodeIndex]) in (OP.ADD, OP.SELECT, OP.SELECT_V2):
            masked = stored.intersection(op.inputs)
            if masked and op.outputs[0] in logits:
                safe.update(masked)
                safe.update(negative.intersection(op.outputs))
    return safe


def fitted_peak(model, index, stats, peaks, margin):
    from .runtime import FP16_MAX
    safe = mask_fills(model, model.subgraphs[index], stats)
    for i, peak in peaks.items():
        if (stats.ranges[i].nonfinite and i not in safe) or peak > FP16_MAX * 2.**(-margin):
            raise Error(f"Use gpu32 because graph {index} tensor {i} missed its float16 bounds after fit16 ({peak:g})")
    return max(peaks.values(), default=0.)


def simulate_cases(output, calibration, held):
    """A fallback must recheck the complete set with the same rounding mode."""
    from .half_cpu import runner

    def score(picked, references, arm):
        gate = Gate(30)
        for key, selected in picked.items():
            if selected:
                sig = output.signatures[key]
                half = runner(output, sig, arm=arm)
                for case, values in selected:
                    gate.compare(sig, case.path, references[key, case.path], half.call(values))
        return gate.require("fit16 in simulated 16-bit floats")

    for arm in (True, False):
        try:
            result = dict(half=score(*calibration, arm), arm=arm)
            if held:
                result["held"] = score(*held, arm)
            return result
        except (ValueError, RuntimeError):
            if not arm:
                raise
