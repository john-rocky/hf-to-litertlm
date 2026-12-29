"""Replace transposed convolutions with one low-resolution convolution over all phases."""

from copy import copy
from dataclasses import dataclass
from math import prod

import numpy as np

from .model import (
    OP, TYPE, Error, Model, append_buffer, append_tensor, code, fixed, items, operation,
    schema as S, shape, staging, storage, write_verified,
)
from .probe import random_values
from .runtime import CpuRunner, NUMPY_TYPES, matched, output_metrics
from .transforms import _check_sidecars, constant


def multiply_adds(model, dimensions=None):
    """Count dense MACs once per graph, optionally with measured tensor shapes."""
    total = transposed = 0
    for gi, graph in enumerate(model.subgraphs):
        def dims(i):
            return dimensions.get((gi, i), shape(graph.tensors[i])) if dimensions else shape(graph.tensors[i])

        for op in graph.operators:
            kind = code(model.operatorCodes[op.opcodeIndex])
            if kind not in (OP.CONV_2D, OP.DEPTHWISE_CONV_2D, OP.TRANSPOSE_CONV,
                            OP.FULLY_CONNECTED, OP.BATCH_MATMUL):
                continue
            out, w = dims(op.outputs[0]), dims(op.inputs[1])
            if not out or not w or min(*out, *w) <= 0:
                continue
            if kind == OP.TRANSPOSE_CONV:
                cost = prod(dims(op.inputs[2])[:3]) * prod(w)
                transposed += cost
            elif kind == OP.FULLY_CONNECTED:
                cost = prod(out) * w[-1]
            elif kind == OP.BATCH_MATMUL:
                cost = prod(out) * w[-1 if getattr(op.builtinOptions, "adjY", False) or len(w) == 1 else -2]
            else:
                cost = prod(out[:3]) * prod(w)
            total += cost
    return transposed, total


class Unsupported(Exception):
    pass


class ComparisonFailed(Error):
    """The candidate did not meet the requested dB threshold."""


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


@dataclass(frozen=True)
class Axis:
    taps: int
    shift: int
    before: int
    after: int
    begin: int
    length: int

    @property
    def same(self):
        return self.before == (self.taps - 1) // 2 and self.after == self.taps // 2


def axis(n, k, s, output, same):
    """Map output m to input floor((m + crop) / s), then reverse the taps.

    A whole phase group of crop comes off the input padding. If the unused
    filter slots suffice, shift the kernel to absorb a fractional group too.
    For a runtime size, retain the full grid and crop with the original size.
    """
    taps = (k + s - 1) // s
    if output is None:
        # VALID permits up to s-1 additional samples of output padding.
        extra = 0 if same else (k + s - 2) // s + 1 - taps
        return Axis(taps, 0, taps - 1, taps - 1 + extra, 0, n + taps - 1 + extra)
    raw = (n - 1) * s + k
    require((n - 1) * s < output <= n * s if same else raw <= output < raw + s,
            "output size incompatible with kernel, padding and stride")
    crop = max(0, raw - output) // 2 if same else 0
    shift = (-crop) % s
    if shift + k > taps * s:
        shift = 0
    groups, begin = divmod(crop + shift, s)
    length = (output + begin + s - 1) // s
    return Axis(taps, shift, taps - 1 - groups, length - n + groups, begin, length)


def phases(w, rows, cols, sh, sw):
    """OHWI -> [row phase, column phase, O, reversed H, reversed W, I]."""
    co, kh, kw, ci = w.shape
    padded = np.zeros((co, rows.taps * sh, cols.taps * sw, ci), w.dtype)
    padded[:, rows.shift:rows.shift + kh, cols.shift:cols.shift + kw] = w
    grid = padded.reshape(co, rows.taps, sh, cols.taps, sw, ci)
    return np.ascontiguousarray(grid.transpose(2, 4, 0, 1, 3, 5)[:, :, :, ::-1, ::-1]).reshape(
        sh * sw * co, rows.taps, cols.taps, ci)


class Rewrite:
    def __init__(self, model, graph, shared):
        self.model, self.graph, self.shared = model, graph, shared
        self.tensors = graph.tensors
        self.producers = {i: op for op in graph.operators for i in items(op.outputs)}
        self.retired = set()
        self.nodes = []

    def dense(self, i, role):
        t = self.tensors[i]
        require(i not in self.graph.inputs and i not in self.producers and constant(self.model, t),
                f"{role} is not constant")
        require(not t.sparsity and fixed(t) and t.type in NUMPY_TYPES, f"unsupported {role} format")
        data = np.frombuffer(self.model.buffers[t.buffer].data, NUMPY_TYPES[t.type])
        require(data.size == prod(shape(t)), f"invalid {role} size")
        return data.reshape(shape(t))

    def parameter(self, i, role):
        op = self.producers.get(i)
        if op and code(self.model.operatorCodes[op.opcodeIndex]) == OP.DEQUANTIZE:
            i = op.inputs[0]
            require(self.tensors[i].type in (TYPE.FLOAT16, TYPE.INT8), f"unsupported {role} conversion")
        else:
            op = None
        return i, op, self.dense(i, role)

    def tensor(self, tag, dims, dtype=TYPE.FLOAT32, buffer=0):
        return append_tensor(self.graph, self.prefix + tag, dtype, dims, buffer)

    def ints(self, tag, values):
        data = np.asarray(values, dtype="<i4")
        return self.tensor(tag, data.shape, TYPE.INT32, append_buffer(self.model, data))

    def emit(self, kind, inputs, out, options, version=1):
        self.nodes.append(operation(self.model, kind, inputs, [out], options, version))
        return out

    def packed(self, tag, parameter, repeats, layout=()):
        i, dq, data = parameter
        t = self.tensors[i]
        # Signatures can share packed weights even at different sequence lengths.
        packing = tuple((a.taps, a.shift) for a in layout[:2]) + layout[2:]
        key = (t.buffer, t.type, data.shape, repeats, packing)
        if key not in self.shared:
            value = phases(data, *layout) if layout else np.tile(data, repeats)
            self.shared[key] = value.shape, append_buffer(self.model, value)
        dims, buf = self.shared[key]
        new = self.tensor(tag, dims, t.type, buf)
        if t.type == TYPE.INT8:
            q = copy(t.quantization)
            for attr in ("scale", "zeroPoint", "min", "max"):
                values = getattr(q, attr)
                if len(items(values)) == data.shape[0]:
                    setattr(q, attr, np.tile(values, repeats))
            self.tensors[new].quantization = q
        if dq:
            out = self.tensor(tag + "_float", dims)
            return self.emit(OP.DEQUANTIZE, [new], out, dq.builtinOptions,
                             self.model.operatorCodes[dq.opcodeIndex].version)
        return new

    def bias(self, i, parameter, co, repeats):
        if i < 0:
            zeros = np.zeros(co * repeats, "<f4")
            return self.tensor("bias", zeros.shape, buffer=append_buffer(self.model, zeros))
        if repeats == 1:
            return i
        if parameter:
            return self.packed("bias", parameter, repeats)
        return self.emit(OP.TILE, [i, self.ints("copies", [repeats])],
                         self.tensor("bias", [co * repeats]), S.TileOptionsT())

    def runtime_crop(self, grid, size, excess):
        # The forward SAME padding is half the uncovered extent, rounded down.
        def vector(label):
            return self.tensor(label, [4], TYPE.INT32)
        dims = self.emit(OP.SHAPE, [grid], vector("full"), S.ShapeOptionsT(outType=TYPE.INT32))
        delta = self.emit(OP.SUB, [dims, size], vector("delta"), S.SubOptionsT())
        if any(excess):
            delta = self.emit(OP.SUB, [delta, self.ints("excess", excess)], vector("raw"), S.SubOptionsT())
        positive = self.emit(OP.MAXIMUM, [delta, self.ints("zero", [0])], vector("crop"), S.MaximumMinimumOptionsT())
        return self.emit(OP.FLOOR_DIV, [positive, self.ints("two", [2])], vector("begin"), S.FloorDivOptionsT())

    def site(self, op, number, force, observed):
        require(len(op.inputs) in (3, 4) and min(op.inputs[:3]) >= 0 and len(op.outputs) == 1,
                "unexpected TRANSPOSE_CONV inputs")
        size, wi, x = op.inputs[:3]
        y = op.outputs[0]
        bi = op.inputs[3] if len(op.inputs) == 4 else -1
        a = op.builtinOptions
        require(isinstance(a, S.TransposeConvOptionsT) and min(a.strideH, a.strideW) > 0
                and a.padding in (S.Padding.SAME, S.Padding.VALID), "unsupported stride or padding")
        sh, sw = a.strideH, a.strideW
        same = a.padding == S.Padding.SAME
        tx, ty = self.tensors[x], self.tensors[y]
        require(tx.type == ty.type == TYPE.FLOAT32, "full integer (int8) requantization is not guaranteed exact")
        weight = self.parameter(wi, "filter")
        t = self.tensors[weight[0]]
        require(self.tensors[wi].type in (TYPE.FLOAT32, TYPE.INT8) and len(shape(t)) == len(shape(tx)) == 4,
                "expected NHWC float input and dense OHWI filter")
        co, kh, kw, ci = shape(t)
        batch, ih, iw, channels = shape(tx)
        require(channels == ci and min(co, kh, kw, ci, batch, ih, iw) > 0, "unsupported input or filter shape")
        if t.type == TYPE.INT8:
            q = t.quantization
            require(q and not q.details and q.quantizedDimension == 0 and len(items(q.scale)) in (1, co)
                    and len(items(q.zeroPoint)) in (1, co) and not any(q.zeroPoint),
                    "need symmetric int8 scales on output channels")
            if self.tensors[wi].type == TYPE.INT8:
                # These hybrid CONV_2D paths round the float input differently
                # from TRANSPOSE_CONV, even with identical packed weights.
                require(np.any(q.scale != q.scale[0]),
                        "equal int8 scales change input rounding on plain CPU kernels")
                require(kh > sh or kw > sw,
                        "packing into a 1x1 int8 filter changes input rounding on XNNPACK")
        bias = None
        if bi >= 0:
            require(self.tensors[bi].type == TYPE.FLOAT32 and shape(self.tensors[bi]) == (co,),
                    "expected one float bias per channel")
            producer = self.producers.get(bi)
            if producer and code(self.model.operatorCodes[producer.opcodeIndex]) == OP.DEQUANTIZE:
                raw = self.tensors[producer.inputs[0]]
                if raw.type == TYPE.FLOAT16 and constant(self.model, raw):
                    bias = self.parameter(bi, "bias")
            elif not producer and bi not in self.graph.inputs and constant(self.model, self.tensors[bi]):
                bias = self.parameter(bi, "bias")
        require(self.tensors[size].type == TYPE.INT32 and shape(self.tensors[size]) == (4,),
                "expected four int32 output dimensions")
        dynamic = size in self.producers or size in self.graph.inputs
        free = {j for t in (tx, ty) for j, d in enumerate(items(t.shapeSignature)) if d < 0}
        require(free <= {0, 1, 2}, "free channel count or unknown rank")
        require(not free or dynamic, "free input length with fixed output size")
        if dynamic:
            # At unit stride the legal output length is unique even at runtime.
            oh = (ih if same else ih + kh - 1) if sh == 1 else None
            ow = (iw if same else iw + kw - 1) if sw == 1 else None
        else:
            b, oh, ow, c = map(int, self.dense(size, "output shape"))
            require(b == batch and c == co, "inconsistent output batch or channels")
        h, w = axis(ih, kh, sh, oh, same), axis(iw, kw, sw, ow, same)
        repeats = sh * sw
        bh, bw = h.length, w.length
        costs = []
        for b, height, width, _ in sorted(observed.get(x, {shape(tx)})):
            before = b * height * width * co * kh * kw * ci
            after = b * (height + bh - ih) * (width + bw - iw) * repeats * co * h.taps * w.taps * ci
            costs.append((before, after))
        counts = ", ".join(f"{before:,} -> {after:,} MACs" for before, after in costs)
        if free:
            counts += " on supplied inputs" if x in observed else " at declared shape"
        require(force or all(2 * new <= 3 * old for old, new in costs), counts + ", over 1.5x (use --all)")
        simple = sh == 1 or bw == 1 and 2 not in free
        require(sh == sw or len(free) <= 1, "free dimensions need more than one inferred reshape axis")
        if dynamic and sh != sw and not free:
            require(all(fixed(self.tensors[i]) for i in self.graph.inputs),
                    "cannot identify the free reshape axis at this site")

        self.prefix = f"deconv/{number}/"
        self.retired.update([size, wi, bi])
        filt = self.packed("filter", weight, repeats, (h, w, sh, sw))
        offset = self.bias(bi, bias, co, repeats)
        padding = S.Padding.SAME if h.same and w.same else S.Padding.VALID
        if padding == S.Padding.VALID:
            pad = self.ints("padding", [[0, 0], [h.before, h.after], [w.before, w.after], [0, 0]])
            padded = self.tensor("padded", [batch, bh + h.taps - 1, bw + w.taps - 1, ci])
            x = self.emit(OP.PAD, [x, pad], padded, S.PadOptionsT())
        crop = (bh * sh, bw * sw) != (oh, ow)
        dims = [batch, bh * sh, bw * sw, co]
        grid = self.tensor("grid", dims) if crop else y
        conv = self.tensor("conv", [batch, bh, bw, repeats * co]) if repeats > 1 else grid
        opts = S.Conv2DOptionsT(padding=padding, strideH=1, strideW=1,
                                fusedActivationFunction=a.fusedActivationFunction)
        self.emit(OP.CONV_2D, [x, filt, offset], conv, opts, 5 if self.tensors[wi].type == TYPE.INT8 else 1)
        if repeats > 1:
            if sh == sw:
                self.emit(OP.DEPTH_TO_SPACE, [conv], grid, S.DepthToSpaceOptionsT(blockSize=sh))
            else:
                # Infer the same axis in both reshapes so a free length survives
                # the transpose.
                inferred = next(iter(free), None)
                if not simple:
                    # [B,H,W,sh,sw*C] -> [B,H,sh,W,sw*C]
                    split = [batch, bh, bw, sh, sw * co]
                    packed = self.tensor("split", split)
                    if inferred is not None:
                        split[inferred] = -1
                    self.emit(OP.RESHAPE, [conv, self.ints("split_shape", split)], packed, S.ReshapeOptionsT())
                    conv = self.tensor("interleaved", [batch, bh, sh, bw, sw * co])
                    self.emit(OP.TRANSPOSE, [packed, self.ints("order", [0, 1, 3, 2, 4])], conv, S.TransposeOptionsT(), 4)
                if inferred is not None:
                    dims[inferred] = -1
                self.emit(OP.RESHAPE, [conv, self.ints("shape", dims)], grid, S.ReshapeOptionsT())
        if crop:
            if dynamic and same:
                begin = self.runtime_crop(grid, size, [0, h.taps * sh - kh, w.taps * sw - kw, 0])
            else:
                begin = self.ints("begin", [0, h.begin, w.begin, 0])
            self.emit(OP.SLICE, [grid, begin, size], y, S.SliceOptionsT())
        return counts

    def finish(self):
        # Retire only parameters of replaced sites, respecting shared tensors.
        def consumed(ops):
            return {i for op in ops for side in (op.inputs, op.intermediates) for i in items(side)}

        dead = set()
        for i in self.retired - consumed(self.nodes):
            op = self.producers.get(i)
            if not op or code(self.model.operatorCodes[op.opcodeIndex]) != OP.DEQUANTIZE:
                continue
            if i in items(self.graph.outputs):
                # XNNPACK can drop a standalone half decode with no internal
                # consumer. Expose that constant directly at the same output ID.
                if self.tensors[op.inputs[0]].type != TYPE.FLOAT16:
                    continue
                data = self.dense(op.inputs[0], "half parameter").astype("<f4")
                self.tensors[i].buffer = append_buffer(self.model, data)
            dead.add(op)
        self.graph.operators = [op for op in self.nodes if op not in dead]
        retired = self.retired | {op.inputs[0] for op in dead}
        public = set(items(self.graph.outputs)) | set(items(self.graph.inputs))
        for i in retired - consumed(self.graph.operators) - public - {-1}:
            self.tensors[i].buffer = 0


def measured_shapes(source, cases):
    """Free lengths are often exported with a placeholder of just one frame."""
    measured = {}
    for key, samples in matched(source, cases).items():
        sig = source.signatures[key]
        graph = source.model.subgraphs[sig.graph]
        inputs = {op.inputs[2] for op in graph.operators
                  if code(source.model.operatorCodes[op.opcodeIndex]) == OP.TRANSPOSE_CONV
                  and len(op.inputs) >= 3 and not fixed(graph.tensors[op.inputs[2]])}
        if not inputs or not samples:
            continue
        # Delegates may leave internal tensor shapes at their placeholder sizes.
        runner = CpuRunner(source, sig, reference=True)
        shapes = measured.setdefault(sig.graph, {})
        for _, values in samples:
            runner.invoke(values)
            for i in inputs:
                details = runner.interpreter._get_tensor_details(i, sig.graph)
                shapes.setdefault(i, set()).add(tuple(map(int, details["shape"])))
    return measured


def rewrite(source, force=False, cases=()):
    model = source.model
    _check_sidecars(model)
    observed = measured_shapes(source, cases) if cases else {}
    changed, skipped, shared = [], [], {}
    for gi, graph in enumerate(model.subgraphs):
        builder = Rewrite(model, graph, shared)
        for number, op in enumerate(graph.operators):
            if code(model.operatorCodes[op.opcodeIndex]) == OP.TRANSPOSE_CONV:
                label = f"Graph {gi} TRANSPOSE_CONV #{number}"
                try:
                    counts = builder.site(op, number, force, observed.get(gi, {}))
                    changed.append(f"{label} -> CONV_2D, {counts}")
                    continue
                except Unsupported as exc:
                    skipped.append(f"{label} unchanged ({exc})")
            builder.nodes.append(op)
        builder.finish()
    storage(model, set(range(1, len(model.buffers))))
    return changed, skipped


def verify(source, output, cases, minimum):
    picked = matched(source, cases) if cases else {}
    rows = []
    for key, sig in source.signatures.items():
        samples = ([(case.path.name, values) for case, values in picked[key]] if cases else
                   [(f"random {seed + 1}", random_values(source, sig, seed=seed)) for seed in range(2)])
        if not samples or not sig.outputs:
            raise Error(f"Supply a matching case with --inputs and outputs for signature {key}")
        original = CpuRunner(source, sig)
        candidate = CpuRunner(output, output.signatures[key])
        for label, values in samples:
            truth, answers = original.call(values), candidate.call(values)
            for name, value in truth.items():
                db, *_ = output_metrics(value, answers[name])
                row = f"{key} {label} {name}  {db:.2f} dB"
                if not db >= minimum:
                    raise ComparisonFailed(f"{row} below {minimum:g} dB. Nothing written")
                rows.append(row)
        del original, candidate
    return rows


def deconv(src, dst, *, force=False, cases=(), minimum=60):
    source = Model(src)
    changed, skipped = rewrite(source, force, cases)
    if not changed:
        return changed, skipped, [], 0
    with staging(dst, [src, *(case.path for case in cases)]) as temporary:
        output = write_verified(temporary, source.model, source.archive())
        rows = verify(Model(src), output, cases, minimum)
    return changed, skipped, rows, len(output.data)
