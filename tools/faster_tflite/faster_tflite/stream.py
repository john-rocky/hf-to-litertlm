"""Convert a fixed float decoder into a stateful chunk signature."""
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import cache
import json
from math import ceil, isfinite, prod
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from .accept import ComparisonFailed, compatible, energy, energy_db, two_kernels
from .cut import UNARY, BROADCAST, NORMALIZE, REDUCE, RESHAPE
from .model import (
    OP, TYPE, Error, Model, Signature, append_buffer, append_tensor, ensure_destination,
    fixed, flatbuffer, items, name, op_name, operation, schema as S, shape, signatures, small_weights, staging, storage,
)
from .runtime import NUMPY_TYPES, load_cases, matched
from .transforms import _signature_entry, constant, _check_sidecars, subgraph_references

KEY = "faster_tflite.stream"

# How a graph can turn the number of real frames into a mask.
COUNTING = {
    "LESS": np.less, "LESS_EQUAL": np.less_equal, "GREATER": np.greater, "GREATER_EQUAL": np.greater_equal,
    "EQUAL": np.equal, "NOT_EQUAL": np.not_equal, "LOGICAL_AND": np.logical_and, "LOGICAL_OR": np.logical_or,
    "LOGICAL_NOT": np.logical_not, "SIGN": np.sign, "ADD": np.add, "SUB": np.subtract, "MUL": np.multiply,
    "FLOOR_DIV": np.floor_divide, "FLOOR_MOD": np.mod, "MINIMUM": np.minimum, "MAXIMUM": np.maximum,
    "SELECT": np.where, "SELECT_V2": np.where, "CAST": np.asarray,
}


def require(ok, reason):
    if not ok:
        raise Error(reason)


def changed(d, a, n):
    d = list(d)
    d[a] = n
    return d


@dataclass(frozen=True)
class Flow:
    axis: int
    n: int                         # advances this many positions per invocation
    left: int = 0                  # deferred constant padding
    start: float = 0.
    repeat: int = 1                # provenance of a nearest-neighbor repeat
    zeros: int = 1                 # spacing after verified zero insertion
    right: int = 0
    delay: int = 0
    rates: tuple = ()


def advance(frames, rates):
    # Round at each layer, including before a later upsampling.
    for up, down, extra in rates:
        frames = max(0, (frames*up + extra + down-1)//down)
    return frames


def resample(f, up=1, down=1, extra=0):
    if up == down and not extra:
        return f.rates
    return (*f.rates, (up, down, extra))


def stream_metadata(model):
    for e in items(model.metadata):
        if name(e.name) == KEY:
            try:
                info = json.loads(bytes(model.buffers[e.buffer].data))
                if isinstance(info, dict) and isinstance(info.get("signature", "stream"), str):
                    return info
            except (TypeError, ValueError):
                pass
            raise Error("Invalid stream metadata")
    return None


def frame_count(graph, sig):
    """The input that holds how many frames are real, or None."""
    counts = [label for label, i in sig.inputs.items()
              if graph.tensors[i].type in (TYPE.INT32, TYPE.INT64) and prod(shape(graph.tensors[i])) == 1]
    return counts[0] if len(counts) == 1 < len(sig.inputs) else None


class Plan:
    def __init__(self, source, chunk, signature=None, axis=None, keep=False, verbose=False, lookahead=False):
        self.src, self.chunk, self.keep, self.verbose = source, chunk, keep, verbose
        require(chunk > 0, "Choose a positive chunk")
        previous = stream_metadata(source.model)
        self.previous = previous.get("signature", "stream") if previous is not None else None
        if signature is None:
            require(len(source.signatures) == 1, "Select a decoder with --signature")
            signature = next(iter(source.signatures))
        require(signature in source.signatures, "Select an existing signature")
        require(signature != self.previous, "Select the original decoder to rebuild a stream signature")
        self.sig = source.signatures[signature]
        self.m = copy(source.model)
        self.m.buffers = list(self.m.buffers)
        self.m.operatorCodes = list(self.m.operatorCodes)
        self.old = self.m.subgraphs[self.sig.graph]
        self.g = deepcopy(self.old)
        self.g.name, self.g.operators = b"stream", []
        self.t = self.g.tensors
        self.flows, self.states, self.dq = {}, [], {}
        self.axis = axis
        self.allow_delay = lookahead
        self.tables = []
        self.count, self.counted = frame_count(self.old, self.sig), {}

    def log(self, *args):
        if self.verbose:
            print(*args)

    def array(self, i):
        if i in self.dq:
            return self.array(self.dq[i]).astype(np.float32)
        t = self.t[i]
        require(constant(self.m, t) and not t.sparsity and t.type in NUMPY_TYPES,
                "needs a dense constant operand")
        return np.frombuffer(self.m.buffers[t.buffer].data, NUMPY_TYPES[t.type]).reshape(shape(t))

    def const(self, v, dtype=TYPE.INT32):
        v = np.ascontiguousarray(v, dtype=NUMPY_TYPES[dtype])
        return append_tensor(self.g, f"const_{len(self.t)}", dtype, v.shape, append_buffer(self.m, v))

    def emit(self, kind, ins, dims, opt=None, out=None, version=1):
        if out is None:
            out = append_tensor(self.g, f"temp_{len(self.t)}", TYPE.FLOAT32, dims)
        self.g.operators.append(operation(self.m, kind, ins, [out], opt, version))
        return out

    def take(self, x, a, begin, n, out=None, step=1):
        d = shape(self.t[x])
        start = changed([0]*len(d), a, begin)
        size = changed(d, a, n)
        if step == 1:
            return self.emit(OP.SLICE, [x, self.const(start), self.const(size)], size, out=out)
        strides = changed([1]*len(d), a, step)
        return self.emit(OP.STRIDED_SLICE, [x, self.const(start), self.const(d), self.const(strides)],
                         size, S.StridedSliceOptionsT(), out)

    def history(self, x, a, count, value=0.):
        if count == 0:
            return x
        d = shape(self.t[x])
        dims = changed(d, a, count)
        tag = f"state_{len(self.states)}"
        i = append_tensor(self.g, tag+"_in", TYPE.FLOAT32, dims)
        self.inputs[tag+"_in"] = i
        joined = self.emit(OP.CONCATENATION, [i, x], changed(d, a, count+d[a]),
                           S.ConcatenationOptionsT(axis=a))
        # The tail can be longer than a piece.
        step = d[a]
        j = self.take(joined, a, step, count)
        self.t[j].name = (tag+"_out").encode()
        self.outputs[tag+"_out"] = j
        self.states.append(dict(input=tag+"_in", output=tag+"_out", shape=dims, start=value,
                                axis=a, advance=step))
        self.log(f"  {tag} {dims} {prod(dims)/256:.3f} KB start {value}")
        return joined

    def original(self, i):
        return shape(self.old.tensors[i])

    def infer(self, label, i):
        d = self.original(i)
        candidates = [a for a, n in enumerate(d) if n > 1 and (a or len(d) < 3)]
        for op in self.old.operators:
            if i not in items(op.inputs):
                continue
            k = op_name(self.m, op)
            if k in ("PAD", "PADV2", "MIRROR_PAD") and constant(self.m, self.t[op.inputs[1]]):
                padded = [a for a, pair in enumerate(self.array(op.inputs[1])) if any(pair)]
                if len(padded) == 1 and d[padded[0]] > 1:
                    return padded[0]
            if k in ("CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV", "RESIZE_NEAREST_NEIGHBOR"):
                candidates = [a for a in (1, 2) if d[a] > 1]
            if k == "FULLY_CONNECTED":
                candidates = [a for a in candidates if a != len(d)-1]
            break
        if len(d) == 4 and len([a for a in candidates if a in (1, 2)]) == 1:
            return next(a for a in candidates if a in (1, 2))
        if len(candidates) > 1:
            wave = self.original(self.y)
            matches = [a for a in candidates if d[a] in wave]
            if len(matches) == 1:
                return matches[0]
            if len(d) == 3 and candidates == [1, 2] and d[1] != d[2]:
                return max(candidates, key=d.__getitem__)
        require(len(candidates) == 1, f"Input time axis is ambiguous, specify --axis {label}:AXIS")
        return candidates[0]

    def set_flow(self, y, f):
        t = self.t[y]
        t.shape = changed(self.original(y), f.axis, f.n)
        t.shapeSignature = None
        self.flows[y] = f
        return t.shape

    def ahead(self, amount, n):
        if amount > 0 and not self.allow_delay:
            frames = ceil(amount*self.chunk/n)
            unit = "frame" if frames == 1 else "frames"
            raise Error(f"needs {frames} input {unit} of lookahead which is disabled")

    def phases(self, op, x, y, f, k, result):
        # Pack each output phase into a channel group. Only the first
        # position of each repeat can be nonzero.
        s = f.zeros
        w, b = op.inputs[1:3]
        wi = self.dq.get(w, w)
        wt = self.t[wi].type
        data = self.array(wi)
        co, _, _, ci = data.shape
        data = data.reshape(co, k//s, s, ci)[:, :, ::-1].transpose(2, 0, 1, 3)
        w = self.const(data.reshape(s*co, k//s, 1, ci), wt)
        if wt == TYPE.FLOAT16:
            w = self.emit(OP.DEQUANTIZE, [w], shape(self.t[w]), version=2)
        b = self.const(np.tile(self.array(b), s), TYPE.FLOAT32)
        x = self.take(x, 1, 0, f.n//s, step=s)
        x = self.history(x, 1, k//s-1)
        dims = self.set_flow(y, result)
        z = self.emit(OP.CONV_2D, [x, w, b], [dims[0], f.n//s, 1, co*s], op.builtinOptions)
        self.emit(OP.RESHAPE, [z, self.const(dims)], dims, out=y)
        return f"zero insertion x{s} to phase convolutions"

    def setup(self):
        self.y, = self.sig.outputs.values()
        ports = {k: i for k, i in self.sig.inputs.items() if k != self.count}
        specs = [self.axis] if isinstance(self.axis, str) else self.axis or []
        axes = {}
        for spec in specs:
            key, sep, arg = spec.rpartition(":")
            require(sep and key in ports and key not in axes, f"Specify --axis once per input ({spec})")
            rank = len(self.original(ports[key]))
            if arg == "none":
                axes[key] = None
            else:
                require(arg.lstrip("-").isdigit() and -rank <= int(arg) < rank, f"Invalid axis {spec}")
                axes[key] = int(arg) % rank
        if not axes:
            key, i = next(iter(ports.items()))
            axes[key] = self.infer(key, i)
            window = self.original(i)[axes[key]]
            for key, i in list(ports.items())[1:]:
                d = self.original(i)
                require(d.count(window) == 1, f"Specify --axis {key}:AXIS or {key}:none and all other axes")
                axes[key] = d.index(window)
        require(axes.keys() == ports.keys(), "Specify --axis for each input")
        self.inputs, self.outputs = {}, {"piece": self.y}
        self.specs, self.masks, self.lines = {}, {}, {}
        first = None
        for key, i in ports.items():
            a = axes[key]
            port = f"arg_{i}" if len(axes) > 1 else "chunk"
            self.inputs[port] = i
            d = self.original(i)
            if a is not None:
                if first is None:
                    first = key
                    self.window = d[a]
                require(d[a] == self.window > 0, f"INPUT {key} has a different rate or empty time axis")
                d = self.set_flow(i, Flow(a, self.chunk))
            self.specs[key] = dict(port=port, axis=a, shape=d)
            self.log(key, a, d)
        require(first is not None, "Select a time input")
        if self.count:
            i = self.sig.inputs[self.count]
            self.counted[i] = lambda n: np.full(self.original(i), n, NUMPY_TYPES[self.t[i].type])
        return first, axes[first], self.specs[first]["shape"]

    def counting(self, op, kind):
        """Keep how a value follows from the number of real frames. A mask over the samples is too long to store for each number."""
        y, = op.outputs
        ins = [i for i in items(op.inputs) if i >= 0]
        require((kind in RESHAPE or kind in COUNTING) and not getattr(op.builtinOptions, "fusedActivationFunction", 0),
                f"has no rule for the number of frames in {self.count}")
        rule = (lambda x, *_: x.reshape(self.original(y))) if kind in RESHAPE else COUNTING[kind]
        fixed_values = {i: self.array(i) for i in ins if i not in self.counted}

        def value(n):
            result = rule(*(fixed_values[i] if i in fixed_values else self.counted[i](n) for i in ins))
            return np.asarray(result, NUMPY_TYPES[self.t[y].type])

        self.counted[y] = cache(value) if prod(self.original(y)) == 1 else value
        return "number of frames"

    def real(self, op, kind):
        """Replace a mask over the real frames by one of the stream's own, which its host fills in."""
        ins, (y,) = list(map(int, op.inputs)), op.outputs
        frames, counts = [i for i in ins if i in self.flows], [i for i in ins if i in self.counted]
        require(len(frames) == len(counts) == 1, "mixes the number of frames with the frames")
        (x,), (mask,) = frames, counts
        if kind in ("SELECT", "SELECT_V2"):
            require(ins[0] in self.counted and x in ins[1:], "chooses by something else than the real frames")
            other, wanted = ins[3-ins.index(x)], ins.index(x) == 1
        else:
            require(kind == "MUL" and not op.builtinOptions.fusedActivationFunction, "mixes the number of frames with the frames")
            other, wanted = None, True
        f, d = self.flows[x], self.original(x)
        require(not (f.left or f.right) and self.original(y) == d, "cannot mask pending temporal padding")
        rest = np.unique(self.array(other)) if other is not None else np.zeros(1)
        require(rest.size == 1 and np.isfinite(rest[0]), "fills the rest with more than one value")
        line = np.arange(d[f.axis]).reshape(changed([1]*len(d), f.axis, d[f.axis]))
        for n in range(1, self.window+1):
            value = self.counted[mask](n)
            require(np.all((value == wanted) == (line < advance(n, f.rates))),
                    f"does not mask the frames after the first {self.count}")
        self.set_flow(y, f)
        self.boundary(x, replace(f, start=float(rest[0])), y)
        return "real frames"

    def lag(self, x, f, amount):
        if not amount:
            return x
        key = x, amount
        if key not in self.lines:
            self.lines[key] = self.take(self.history(x, f.axis, amount), f.axis, 0, f.n)
        return self.lines[key]

    def boundary(self, x, f, out=None):
        # Mask after any bias/activation and before saving the next history.
        d = shape(self.t[x])
        dims = changed([1]*len(d), f.axis, f.n)
        key = (tuple(dims), f.delay, f.rates)
        if key not in self.masks:
            port = f"valid_{len(self.masks)}"
            self.inputs[port] = append_tensor(self.g, port, TYPE.BOOL, dims)
            self.masks[key] = dict(port=port, shape=dims, delay=f.delay, rates=f.rates)
        mask = self.inputs[self.masks[key]["port"]]
        return self.emit(OP.SELECT_V2, [mask, x, self.const([f.start], TYPE.FLOAT32)], d, out=out)

    def conv(self, op, kind, x, y, f):
        a, n = f.axis, f.n
        require(a in (1, 2), "needs a spatial time axis")
        o = op.builtinOptions
        w = op.inputs[1]
        require(self.t[w].type in (TYPE.FLOAT16, TYPE.FLOAT32),
                "scales its input over the whole window because its weights are quantised")
        k = self.original(w)[a]
        stride = (o.strideH, o.strideW)[a-1]
        same = o.padding == S.Padding.SAME
        if kind == "TRANSPOSE_CONV":
            require(not (f.left or f.right), "cannot absorb a separate input pad")
            diff = self.original(y)[a] - self.original(x)[a]*stride
            require(diff == (0 if same else k-stride) or k < stride and diff == 0,
                    "has a nonstandard output shape")
            crop = max(0, k-stride)//2 if same else 0
            self.ahead(crop, n*stride)
            # Restore zeros even when virtual frames have picked up a bias.
            gap = max(0, -diff)
            h = max((k-1)//stride, int(gap > 0))
            op.inputs[2] = self.history(self.boundary(x, f), a, h)
            delay = f.delay*stride+crop+gap
            rates = resample(f, up=stride, extra=diff)
            dims = self.set_flow(y, Flow(a, n*stride, delay=delay, rates=rates))
            # A narrow kernel may leave a gap before the next row.
            raw = changed(dims, a, (n+h)*stride+max(0, diff))
            op.inputs[0] = self.const(raw)
            z = append_tensor(self.g, f"overlap_{y}", TYPE.FLOAT32, raw)
            op.outputs = [z]
            self.g.operators.append(op)
            self.take(z, a, h*stride-crop-gap, n*stride, y)
            return "stream transposed convolution"
        require(n % stride == 0, f"requires a piece divisible by stride {stride}")
        dilation = (o.dilationHFactor, o.dilationWFactor)[a-1]
        span = dilation*(k-1)
        left, right = f.left, f.right
        if same and span:
            require(not (left or right) and self.original(w)[3-a] == 1,
                    "cannot combine spatial or explicit padding with temporal SAME")
            def leading(size):
                return max(0, span - (size-1) % stride)//2

            left = leading(self.original(x)[a])
            if stride > 1 and span > 1:
                # Clamping intermediate lengths to zero takes the maximum
                # of a constant floor and the unclamped rate calculation.
                # The latter gains exactly n per chunk, divisible by stride.
                for frames in range(1, self.chunk+1):
                    raw = frames
                    for up, down, extra in f.rates:
                        raw = (raw*up + extra + down-1)//down
                    size = advance(frames, f.rates)
                    require(leading(raw) == left and (not size or leading(size) == left),
                            "has length-dependent SAME padding, use fixed explicit padding")
            o.padding = S.Padding.VALID
        future = span-left
        self.ahead(future, n)
        delay = max(0, (f.delay+future+stride-1)//stride)
        history = delay*stride+left-f.delay
        delta = 0 if same and span else left+right-span
        rates = resample(f, down=stride, extra=delta)
        result = Flow(a, n//stride, delay=delay, rates=rates)
        if history or left or right or span:
            x = self.boundary(x, f)
        if (kind == "CONV_2D" and not self.keep and not f.delay and f.zeros > 1 and not f.start and
                f.left == k-1 and k % f.zeros == 0 and stride == dilation == 1 and a == 1
                and shape(self.t[x])[2] == self.original(w)[2] == self.original(y)[2] == 1
                and len(op.inputs) == 3 and op.inputs[2] >= 0
                and self.t[self.dq.get(w, w)].type in (TYPE.FLOAT16, TYPE.FLOAT32)
                and self.original(w)[3] == shape(self.t[x])[3]):
            return self.phases(op, x, y, f, k, result)
        z = self.history(x, a, history, f.start)
        op.inputs[0] = self.take(z, a, 0, n+span) if history > span else z
        self.set_flow(y, result)
        self.g.operators.append(op)
        return f"convolution stride {stride} dilation {dilation} delay {delay}"

    def pad(self, op, kind, x, y, f):
        a = f.axis
        value = 0.
        if kind == "CONCATENATION":
            require(not op.builtinOptions.fusedActivationFunction, "has a fused pad activation")
            left = right = 0
            for i in op.inputs[:op.inputs.index(x)]:
                require(not np.any(self.array(i)), "has a nonzero prefix")
                left += self.original(i)[a]
            for i in op.inputs[op.inputs.index(x)+1:]:
                require(not np.any(self.array(i)), "has a nonzero suffix")
                right += self.original(i)[a]
            pads = np.zeros((len(self.original(x)), 2), np.int32)
        else:
            pads = self.array(op.inputs[1]).copy()
            left, right = map(int, pads[a])
            if kind == "PADV2":
                value = float(self.array(op.inputs[2]).item())
                require(isfinite(value), "has a nonfinite pad value")
        pads[a] = 0
        require(not f.left and not f.right, "cannot combine nested temporal pads")
        if (right and not left) or (left and y in self.materialize):
            # Shift the masked input by the left pad. The same fill value
            # initializes the history and supplies the tail during flush.
            x = self.boundary(x, replace(f, start=value))
            if left:
                x = self.take(self.history(x, a, left, value), a, 0, f.n)
            op.inputs[0] = x
            f = Flow(a, f.n, delay=f.delay, rates=resample(f, extra=left+right))
            left = right = 0
        dims = self.set_flow(y, replace(f, left=left, right=right, start=value if left else 0.,
                                        zeros=1 if np.any(pads) else f.zeros))
        if np.any(pads):
            op.inputs[1] = self.const(pads)
            self.g.operators.append(op)
        else:
            self.emit(OP.RESHAPE, [x, self.const(dims)], dims, out=y)
        return f"defer {left} left frames"

    def table(self, op, slot, a, f, mask):
        i = op.inputs[slot]
        if a < 0 or self.original(i)[a] == 1:
            return False
        v = self.array(i)
        first = np.take(v, [0], axis=a)
        s = f.repeat
        uniform = np.all(v == first)
        if uniform and v.dtype.kind == "f":
            uniform = np.all(np.signbit(v) == np.signbit(first))
        if uniform:
            v = np.repeat(first, f.n, axis=a)
        elif (mask and f.delay % s == 0 and s > 1 and f.n % s == 0 and v.shape[a] % s == 0 and
              np.all(np.moveaxis(v, a, -1).reshape(-1, s) == (np.arange(s) == 0))):
            op.inputs[slot] = self.const(np.take(v, np.arange(f.n) % s, axis=a), self.t[i].type)
            return True
        else:
            require(self.t[i].type == TYPE.FLOAT32 and not f.left, "needs a float32 time table")
            tag = f"table_{len(self.tables)}"
            length = f.n
            indices = append_tensor(self.g, tag, TYPE.INT32, [length])
            self.inputs[tag] = indices
            self.tables.append(dict(input=tag, delay=f.delay, size=length, length=v.shape[a]))
            dims = changed(v.shape, a, length)
            op.inputs[slot] = self.emit(OP.GATHER, [i, indices], dims, S.GatherOptionsT(axis=a))
            return False
        op.inputs[slot] = self.const(v, self.t[i].type)
        return False

    def node(self, op, kind):
        ins = op.inputs = list(map(int, items(op.inputs)))
        outs = list(map(int, items(op.outputs)))
        for i in ins+outs:
            if i >= 0:
                require(fixed(self.t[i]) and not self.t[i].isVariable, "uses dynamic shapes or variables")
        live = [i for i in ins if i in self.flows]
        if not live and kind in (UNARY | BROADCAST | RESHAPE | REDUCE | NORMALIZE |
                                 {"FULLY_CONNECTED", "TRANSPOSE", "CONCATENATION", "SLICE", "STRIDED_SLICE"}) - {"DEQUANTIZE"}:
            self.g.operators.append(op)
            return "static"
        if not live:
            require(kind == "DEQUANTIZE" and constant(self.m, self.t[ins[0]]),
                    "is not a supported constant operation")
            if self.t[ins[0]].type == TYPE.FLOAT16:
                self.dq[outs[0]] = ins[0]
            self.g.operators.append(op)
            return "constant weights"
        if any(s in kind.upper() for s in ("LSTM", "RNN", "GRU", "SVDF")):
            raise Error("is recurrent over time")
        if "ATTENTION" in kind.upper() or kind == "BATCH_MATMUL":
            raise Error("may mix time positions in attention")
        require(kind != "MIRROR_PAD", "uses reflected boundary samples")
        require(len(outs) == 1, "has multiple results")
        y, x = outs[0], live[0]
        require(self.t[y].type == TYPE.FLOAT32, "uses quantised or non-float activations")
        f = self.flows[x]
        a, n = f.axis, f.n
        d, out = self.original(x), self.original(y)
        opt = op.builtinOptions
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV"):
            require(len(live) == 1 and x == ins[2 if kind == "TRANSPOSE_CONV" else 0],
                    "has variable parameters")
            return self.conv(op, kind, x, y, f)
        rule = kind.lower()
        result = Flow(a, n, delay=f.delay, rates=f.rates)
        if kind in RESHAPE:
            require(len(live) == 1 and x == ins[0], "uses a dynamic shape")
            # A row-major reshape can regroup the suffix within each time step.
            axes = [b for b, size in enumerate(out) if prod(out[:b]) == prod(d[:a])
                    and size == d[a]]
            if axes:
                result = replace(f, axis=axes[0])
            else:
                axes = [b for b, size in enumerate(out) if prod(out[:b]) == prod(d[:a])
                        and size > 1 and size*n % d[a] == 0]
                require(axes and not (f.left or f.right), "mixes time with another axis")
                b = axes[0]
                require(f.delay*out[b] % d[a] == 0 and
                        all(advance(j, f.rates)*out[b] % d[a] == 0 for j in range(1, self.window+self.chunk+1)),
                        "has a fractional time grouping")
                result = Flow(b, out[b]*n//d[a], delay=f.delay*out[b]//d[a],
                              rates=resample(f, out[b], d[a]))
            dims = self.set_flow(y, result)
            self.emit(OP.RESHAPE, [x, self.const(dims)], dims, out=y)
            return f"reshape time to axis {result.axis}"
        if kind == "TRANSPOSE":
            result = replace(f, axis=self.array(ins[1]).tolist().index(a))
        elif kind in ("PAD", "PADV2") or (kind == "CONCATENATION" and opt.axis % len(d) == a):
            require(len(live) == 1, "concatenates several time sequences")
            return self.pad(op, kind, x, y, f)
        elif f.left or f.right:
            raise Error("cannot consume pending temporal padding")
        elif kind in UNARY | BROADCAST | {"CONCATENATION"}:
            b = a+len(out)-len(d)
            original_operands = tuple(ins)
            delay = max(self.flows[i].delay for i in live)
            for j, i in enumerate(original_operands):
                if i not in self.flows:
                    continue
                h = self.flows[i]
                original = self.original(i)
                require((h.axis+len(out)-len(original), h.n, h.left, h.right) ==
                        (b, n, 0, 0) and original[h.axis] == out[b], "combines misaligned time axes")
                ins[j] = self.lag(i, h, delay-h.delay)
                if h.rates != result.rates:
                    diffs = {advance(k, h.rates)-advance(k, result.rates)
                             for k in range(self.window, self.window+self.chunk)}
                    require(min(diffs) >= 0 or max(diffs) <= 0, "combines incompatible tails")
                    if min(diffs) < 0:
                        result = replace(result, rates=h.rates)
            result = replace(result, axis=b, delay=delay)
            rule = "pointwise"
            for j, i in enumerate(original_operands):
                if i >= 0 and i not in self.flows:
                    mask = kind == "MUL" and not getattr(opt, "fusedActivationFunction", 0)
                    if self.table(op, j, b+len(self.original(i))-len(out), replace(f, delay=delay), mask):
                        result = replace(result, zeros=f.repeat)
                        rule = f"zero insertion x{f.repeat}"
        elif kind == "RESIZE_NEAREST_NEIGHBOR":
            require(a in (1, 2) and not opt.alignCorners and out[a] % d[a] == 0,
                    "requires an integer repeat without aligned corners")
            s = out[a]//d[a]
            result = Flow(a, n*s, repeat=s, delay=f.delay*s, rates=resample(f, up=s))
            op.inputs[1] = self.const(changed(out[1:3], a-1, n*s))
            rule = f"repeat x{s}"
        elif kind == "FULLY_CONNECTED":
            require(len(live) == 1 and a < len(d)-1 and self.original(ins[1])[-1] == d[-1],
                    "must act on channels only")
            if len(out) == 2 and len(d) > 2:
                require(prod(d[:a]) == 1, "flattens batches together with time")
                scale = prod(d[a+1:-1])
                result = Flow(0, n*scale, delay=f.delay*scale, rates=resample(f, up=scale))
        elif kind in NORMALIZE:
            require(a != len(d)-1, "normalises over time")
        elif kind in REDUCE:
            axes = {int(v) % len(d) for v in self.array(ins[1]).flat}
            require(a not in axes, "reduces over time")
            if len(out) != len(d):
                result = replace(result, axis=a-sum(v < a for v in axes))
        elif kind in ("SLICE", "STRIDED_SLICE"):
            begin = self.array(ins[1]).copy()
            require(len(out) == len(d) == len(begin), "changes rank while slicing")
            start = int(begin[a])
            if kind == "STRIDED_SLICE":
                require(not (opt.ellipsisMask or opt.newAxisMask or opt.shrinkAxisMask)
                        and self.array(ins[3])[a] == 1, "requires unit time steps")
                if opt.beginMask & (1 << a):
                    start = 0
                opt.endMask &= ~(1 << a)
            require(start >= 0 or start == -d[a], "starts at a distance from the end of the window")
            start = max(0, start)
            if start and y != self.y:
                require(self.allow_delay, "has a start crop before another operation")
            removed = d[a]-out[a]
            rates = resample(f, extra=-removed)
            # Wait until each emitted position survives the end crop.
            delay = f.delay+start
            cycles = ceil(self.window/self.chunk)
            hold = max(0, n*cycles-advance(cycles*self.chunk, rates)-delay)
            if hold:
                ins[0] = self.lag(x, f, hold)
            result = Flow(a, n, delay=delay+hold, rates=rates)
            end = self.array(ins[2]).copy()
            begin[a], end[a] = 0, n
            op.inputs[1:3] = [self.const(begin), self.const(end)]
            rule = "end crop"
        else:
            raise Error("has no causal streaming rule")
        self.set_flow(y, result)
        self.g.operators.append(op)
        return rule

    def build(self):
        _check_sidecars(self.m)
        sig = self.sig
        for label, i in sig.inputs.items():
            t = self.t[i]
            require(fixed(t), f"INPUT {label} has a dynamic shape")
            require(t.type == TYPE.FLOAT32 or label == self.count,
                    f"INPUT {label} needs float32 frames instead of integer or quantised values")
        require(sig.inputs and len(sig.outputs) == 1, "Select a decoder with inputs and one result")
        label, a, dims = self.setup()
        window = self.window
        needed = {self.y}
        self.materialize = {self.y}
        for op in reversed(self.old.operators):
            if needed.intersection(items(op.outputs)):
                needed.update(i for i in items(op.inputs) if i >= 0)
                kind = op_name(self.m, op)
                # A view can pass a deferred pad on to a convolution.
                if kind in RESHAPE | {"TRANSPOSE"}:
                    if self.materialize.intersection(op.outputs):
                        self.materialize.add(op.inputs[0])
                elif kind not in {"CONV_2D", "DEPTHWISE_CONV_2D"}:
                    self.materialize.update(items(op.inputs))
        for j, op in enumerate(self.old.operators):
            if not needed.intersection(items(op.outputs)):
                continue
            k = op_name(self.m, op)
            try:
                if not self.counted.keys() & set(items(op.inputs)):
                    rule = self.node(deepcopy(op), k)
                elif self.flows.keys() & set(items(op.inputs)):
                    rule = self.real(op, k)
                else:
                    rule = self.counting(op, k)
            except Error as e:
                raise Error(f"{k} at operation {j} {e}") from e
            self.log(j, k, rule)
        require(self.y in self.flows, "OUTPUT is independent of the frame input")
        f = self.flows[self.y]
        require(not (f.left or f.right), "OUTPUT has an unconsumed PAD")
        length = self.original(self.y)[f.axis]
        require(advance(window, f.rates) == length, "OUTPUT length is inconsistent")
        self.delay = f.delay
        info = dict(axis=a, chunk=self.chunk, input=label, window=window, input_shape=dims,
                    output_axis=f.axis, output_shape=shape(self.t[self.y]), samples_per_frame=f.n/self.chunk,
                    advance=f.n, states=self.states, delay=f.delay, rates=f.rates,
                    drain=max(0, length+f.delay-ceil(window*f.n/self.chunk)),
                    inputs=self.specs, masks=list(self.masks.values()), tables=self.tables)
        if self.count:
            info["count"] = self.count
        self.log(f"{f.n} samples per piece, {len(self.states)} tails")
        self.g.inputs, self.g.outputs = list(self.inputs.values()), list(self.outputs.values())
        m = self.m
        if self.keep:
            signatures = [s for s in self.src.signatures.values() if s.key != self.previous]
            graphs = list(m.subgraphs)
            previous = self.src.signatures.get(self.previous)
            # Earlier conversions append a private, unreferenced stream graph.
            retained = {s.graph for s in signatures}
            retained.update(child for g in graphs for op in items(g.operators) for child in subgraph_references(op))
            if previous and previous.graph == len(graphs)-1 and previous.graph not in retained:
                graphs.pop()
            m.subgraphs = [*graphs, self.g]
            m.signatureDefs = [_signature_entry(s, s.key, 0) for s in signatures]
        else:
            m.subgraphs, m.signatureDefs = [self.g], []
        key = "stream"
        if self.keep:
            keys = {s.key for s in signatures}
            index = 2
            while key in keys:
                key = f"stream_{index}"
                index += 1
        info["signature"] = key
        stream = Signature(key, len(m.subgraphs)-1, self.inputs, self.outputs)
        m.signatureDefs.append(_signature_entry(stream, key, 0))

        encoded = json.dumps(info).encode()
        self.expected_info = json.loads(encoded)
        data = np.frombuffer(encoded, np.uint8)
        m.metadata = [e for e in items(m.metadata) if name(e.name) != KEY]
        m.metadata.append(S.MetadataT(name=KEY.encode(), buffer=append_buffer(m, data)))
        # Drop replaced shape tables and unused unpacked filters.
        users = {i for op in self.g.operators for i in op.inputs} | set(self.g.outputs)
        self.g.operators = [op for op in self.g.operators if op_name(m, op) != "DEQUANTIZE"
                            or op.outputs[0] in users]
        used = {i for op in self.g.operators for side in (op.inputs, op.outputs, op.intermediates)
                for i in items(side)} | set(self.g.inputs) | set(self.g.outputs)
        for i, t in enumerate(self.t):
            if i not in used:
                t.buffer = 0
        storage(m, set(range(1, len(m.buffers))))
        compatible(m)
        return m


def _chunks(model, graph, windows):
    preferred = min(16, min(windows) // 2)
    yield preferred
    # Strided convolutions can require a multiple of several strides.
    stride = 1
    for op in graph.operators:
        if op_name(model, op) in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            factor = op.builtinOptions.strideH * op.builtinOptions.strideW
            if factor > 1:
                stride *= factor
                if stride >= max(windows):
                    return
                if preferred % stride:
                    yield stride


def suggestion(source, sig):
    """Find a short piece for a decoder with a single waveform output."""
    if not sig.inputs or len(sig.outputs) != 1:
        return None
    graph = source.model.subgraphs[sig.graph]
    y, = sig.outputs.values()
    wave = shape(graph.tensors[y])
    count = frame_count(graph, sig)
    frames = [i for label, i in sig.inputs.items() if label != count]
    if sum(n != 1 for n in wave) != 1 or any(graph.tensors[i].type != TYPE.FLOAT32 for i in frames):
        return None

    # Rule out impossible lengths before copying a graph. The plan decides the actual axis.
    x = frames[0]
    windows = [n for n in shape(graph.tensors[x]) if 1 < n <= max(wave) // 8]
    if not windows:
        return None

    for chunk in _chunks(source.model, graph, windows):
        for lookahead in (False, True):
            plan = Plan(source, chunk, sig.key, lookahead=lookahead)
            try:
                plan.build()
            except Error:
                continue
            info = plan.expected_info
            # Padding can make a short window long without producing more samples per frame.
            if (chunk < info["window"] and wave[info["output_axis"]] >= 8 * info["window"]
                    and info["samples_per_frame"] >= 8):
                return info, lookahead
            return None


def pack(model):
    return bytes(flatbuffer.convert_object_to_bytearray(model))


def layout(path):
    m = flatbuffer.convert_bytearray_to_object(path) if isinstance(path, bytes) else Model(path).model
    info = stream_metadata(m)
    require(info is not None, "Missing stream metadata")
    return info


def part(x, a, start, end=None):
    return x[(slice(None),)*a+(slice(start, end),)]


class Stream:
    """Push any number of frames in source axis order. Flush ends and resets the stream."""

    def __init__(self, path, threads=1, *, plain=False):
        require(1 <= threads <= 4, "Choose one to four threads")
        self.info = layout(path)
        args = dict(model_content=path) if isinstance(path, bytes) else dict(model_path=str(path))
        if plain:
            args["experimental_op_resolver_type"] = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        self.engine = Interpreter(num_threads=threads, **args)
        self.run = self.engine.get_signature_runner(self.info.get("signature", "stream"))
        self.a, self.b = self.info["axis"], self.info["output_axis"]
        self.chunk = self.info["chunk"]
        self.reset()

    def reset(self):
        self.state = {s["input"]: np.full(s["shape"], s["start"], np.float32) for s in self.info["states"]}
        self.end = np.empty(changed(self.info["output_shape"], self.b, 0), np.float32)

        self.index, self.fixed = 0, {}
        self.queue = {k: np.empty(changed(s["shape"], s["axis"], 0), np.float32)
                      for k, s in self.info.get("inputs", {}).items() if s["axis"] is not None}

    def enqueue(self, frames):
        info, c = self.info, self.chunk
        specs = info["inputs"]
        values = frames if isinstance(frames, dict) else {info["input"]: frames}
        require(info.get("count") not in values, f"Leave out {info.get('count')}. The stream counts the frames")
        require(values.keys() == specs.keys(), "Supply all original inputs by name")
        sizes, update = set(), {}
        for key, spec in specs.items():
            a = spec["axis"]
            x = np.asarray(values[key], np.float32)
            if a is None:
                require(list(x.shape) == spec["shape"], f"Wrong shape for {key}")
                require(key not in self.fixed or np.array_equal(self.fixed[key], x), f"{key} changed")
            else:
                require(x.ndim == len(spec["shape"]) and changed(x.shape, a, c) == spec["shape"],
                        f"Use the original layout for {key}")
                sizes.add(x.shape[a])
            update[key] = x
        require(len(sizes) == 1, "Supply the same number of frames for all time inputs")
        if info["tables"]:
            count = self.index*c+self.queue[info["input"]].shape[self.a]+next(iter(sizes))
            require(count <= info["window"], "The input exceeds the window of a time-varying constant")
        for key, x in update.items():
            a = specs[key]["axis"]
            if a is None:
                self.fixed[key] = x.copy()
            else:
                self.queue[key] = np.concatenate([self.queue[key], x], a)

    def feed(self, finish=False, window=False):
        info, c = self.info, self.chunk
        specs = info["inputs"]
        count = self.queue[info["input"]].shape[self.a]
        total = self.index*c+count
        # A graph that counts its real frames ends there itself.
        valid = info["window"] if window and not info.get("count") else total
        require(valid >= total, "Real length exceeds the fixed window")
        n, delay = info["advance"], info["delay"]
        limit = delay+advance(total, info["rates"]) if total else 0
        steps = max(0, (limit+n-1)//n-self.index) if finish else count//c
        pieces = [self.end]
        for j in range(steps):
            args = {}
            for key, spec in specs.items():
                a = spec["axis"]
                if a is None:
                    x = self.fixed[key]
                else:
                    x = part(self.queue[key], a, j*c, (j+1)*c)
                    if x.shape[a] < c:
                        widths = changed([(0, 0)]*x.ndim, a, (0, c-x.shape[a]))
                        x = np.pad(x, widths)
                args[spec["port"]] = np.ascontiguousarray(x) if x.ndim else x
            for mask in info["masks"]:
                size = prod(mask["shape"])
                pos = self.index*size-mask["delay"]+np.arange(size)
                length = advance(valid, mask["rates"])
                args[mask["port"]] = ((pos >= 0) & (pos < length)).reshape(mask["shape"])
            for table in info["tables"]:
                size = table["size"]
                pos = self.index*size-table["delay"]+np.arange(size)
                args[table["input"]] = np.clip(pos, 0, table["length"]-1).astype(np.int32)
            r = self.run(**args, **self.state)
            self.state = {s["input"]: r[s["output"]] for s in info["states"]}
            start = self.index*n
            pieces.append(part(r["piece"], self.b, max(0, delay-start), max(0, min(n, limit-start))))
            self.index += 1
        if finish:
            self.reset()
        else:
            for key, x in self.queue.items():
                self.queue[key] = part(x, specs[key]["axis"], steps*c).copy()
        return np.concatenate(pieces, self.b)

    def push(self, frames):
        self.enqueue(frames)
        return self.feed()

    def flush(self, window=False):
        """Use the real boundary, or the real prefix of a zero-filled export window."""
        return self.feed(True, window)


def reference(source, sig, *, plain=False):
    resolver = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES if plain else OpResolverType.AUTO
    engine = Interpreter(model_content=bytes(source.data), num_threads=1, experimental_op_resolver_type=resolver)
    if sig.named:
        return engine.get_signature_runner(sig.key)
    engine.allocate_tensors()

    def call(**values):
        for label, i in sig.inputs.items():
            engine.set_tensor(i, values[label])
        engine.invoke()
        return {label: engine.get_tensor(i) for label, i in sig.outputs.items()}

    return call


def score(a, b):
    require(a.shape == b.shape and a.size, f"Output shapes differ or are empty ({a.shape}, {b.shape})")
    return energy_db(*energy(a, b)), a.dtype == b.dtype and a.tobytes() == b.tobytes()


def check_history(data, info, states):
    """Check the history recurrence even if it is unobservable in the source window."""
    require(info["states"] == states, "Stream history metadata differs from the plan")
    m = flatbuffer.convert_bytearray_to_object(data)
    sig = signatures(m)[info.get("signature", "stream")]
    g = m.subgraphs[sig.graph]
    producers = {i: op for op in items(g.operators) for i in items(op.outputs)}
    for state in states:
        tag = state["input"]
        message = f"Stream history for {tag} has an invalid update"
        require(tag in sig.inputs and state["output"] in sig.outputs, message)
        update = producers.get(sig.outputs[state["output"]])
        require(update is not None and op_name(m, update) == "SLICE", message)
        joined, begin, size = update.inputs
        cat = producers.get(joined)
        a, dims = state["axis"], state["shape"]
        require(cat is not None and op_name(m, cat) == "CONCATENATION" and
                cat.inputs[0] == sig.inputs[tag] and cat.builtinOptions.axis == a and
                not cat.builtinOptions.fusedActivationFunction, message)
        for i, wanted in ((begin, changed([0]*len(dims), a, state["advance"])), (size, dims)):
            t = g.tensors[i]
            require(t.type == TYPE.INT32 and constant(m, t) and
                    np.array_equal(np.frombuffer(m.buffers[t.buffer].data, np.int32), wanted), message)


def verify(plan, data, paths=(), minimum=100.):
    require(isfinite(minimum), "Choose a finite minimum dB")
    source, sig = plan.src, plan.sig
    cases = load_cases(paths)
    pairs = matched(source, cases, [sig.key])[sig.key]
    require(len(pairs) == len(cases), "Supply captures matching the selected signature")
    dual = small_weights(source.model)
    kernels = [(reference(source, sig, plain=plain), Stream(data, plain=plain)) for plain in ([True, False] if dual else [False])]
    stream = kernels[0][1]

    def answers(values, frames, window=False):
        return [(*whole(**values).values(), np.concatenate([s.push(frames), s.flush(window=window)], s.b)) for whole, s in kernels]

    def judge(tag, pairs, i=0, j=None):
        pairs = [tuple(part(v, stream.b, i, j) for v in pair) for pair in pairs]
        if not dual:
            return score(*pairs[0])
        result, check = two_kernels(*pairs, score)
        if check and (failure := check.failure(minimum)):
            raise ComparisonFailed(f"{tag}: {failure}")
        return result

    require(stream.info == plan.expected_info, "Stream timing metadata differs from the plan")
    rng = np.random.default_rng(42)
    count = plan.count

    def counted(values, n):
        if not count:
            return values
        i = sig.inputs[count]
        return {**values, count: np.full(plan.original(i), n, NUMPY_TYPES[plan.t[i].type])}

    def frames_of(values):
        """What the stream gets from the inputs of the source: the real frames, without their number."""
        n = int(values[count].item()) if count else plan.window
        require(0 < n <= plan.window, f"Supply a number of frames in {count} that fits the window")
        frames = {k: x if (a := plan.specs[k]["axis"]) is None else part(x, a, 0, n) for k, x in values.items() if k != count}
        return frames, advance(n, plan.flows[plan.y].rates)

    random = {k: rng.standard_normal(plan.original(i), dtype=np.float32) for k, i in sig.inputs.items() if k != count}
    worst, exact = float("inf"), True
    stress = {k: np.resize(np.array([8., -8., -8., 8.], np.float32), x.shape) for k, x in random.items()}
    probes = [("random", random), ("silence", {k: np.zeros_like(v) for k, v in random.items()}),
              ("stress", stress), ("negative stress", {k: -v for k, v in stress.items()})]
    for tag, values in [*((tag, counted(v, plan.window)) for tag, v in probes), *((c.path.name, v) for c, v in pairs)]:
        frames, length = frames_of(values)
        pairs = [(part(a, stream.b, 0, length), b) for a, b in answers(values, frames)]
        db, bits = judge(tag, pairs)
        # Each call returns the samples between two edges.
        width = stream.info["advance"]
        edges = sorted({0, length, *range(-stream.info["delay"] % width, length, width)})
        local = min(judge(tag, pairs, i, j)[0] for i, j in zip(edges, edges[1:]))
        print(f"{tag} {db:.2f} dB bitwise {bits}, worst piece {local:.2f} dB")
        worst, exact = min(worst, db, local), exact and bits
    check_history(data, stream.info, plan.states)
    c, w = plan.chunk, plan.window
    rng = np.random.default_rng(123)
    for n in sorted({1, c-1, c, c+1}):
        if not 0 < n < w:
            continue
        full, frames = {}, {}
        for k, i in plan.sig.inputs.items():
            if k == count:
                continue
            x = rng.standard_normal(plan.original(i), dtype=np.float32)
            axis = plan.specs[k]["axis"]
            if axis is not None:
                part(x, axis, n).fill(0)
            full[k] = x
            frames[k] = x if axis is None else part(x, axis, 0, n)
        pairs = answers(counted(full, n), frames, window=True)
        length = advance(n, plan.flows[plan.y].rates)
        require(all(y.shape[stream.b] == length for _, y in pairs), "Wrong partial window length")
        if length:
            db, bits = judge(f"Window prefix of {n} frames", pairs, 0, length)
            print(f"Window prefix of {n} frames {db:.2f} dB bitwise {bits}")
            worst, exact = min(db, worst), exact and bits
    print(f"Worst {worst:.2f} dB bitwise {exact}")
    if not worst >= minimum:
        raise ComparisonFailed(f"Stream failed the {minimum:g} dB limit")
    return worst, exact


def command(args):
    source = Model(args.old)
    plan = Plan(source, args.chunk, args.signature, args.axis, args.keep_whole, args.dry_run, args.lookahead)
    model = plan.build()
    for key, spec in plan.specs.items():
        a = spec["axis"]
        print(f"{key} stays the same." if a is None else
              f"{key} takes {plan.chunk} of {plan.window} frames per call along axis {a}.")
    print(f"Delay {plan.delay} output samples")
    if args.dry_run:
        return 0
    ensure_destination(args.new, [args.old])
    data = pack(model)
    archive = source.archive()
    if archive is not None:
        data += bytes(archive)
    try:
        verify(plan, data, args.inputs, args.min_db)
    except ComparisonFailed as error:
        print(f"{error}. No file written.", file=sys.stderr)
        return 1
    with staging(args.new, [args.old]) as tmp:
        tmp.write_bytes(data)
        require(tmp.read_bytes() == data, "Stream file did not verify")
    print(f"Wrote {args.new} ({len(data):,} bytes).")
    return 0


def register(parser):
    p = getattr(parser, "commands", parser).add_parser("stream", help="feed a fixed-window decoder a few frames per call")
    p.set_defaults(function=command)
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--chunk", type=int, required=True, help="input frames per call")
    p.add_argument("--signature", help="the decoder in a file that has several signatures")
    p.add_argument("--axis", action="append", metavar="INPUT:AXIS",
                   help="time axis of an input, or none if it stays the same. Repeat for every input")
    p.add_argument("--inputs", nargs="+", action="extend", default=[], help="also compare these NPZ files of whole windows")
    p.add_argument("--min-db", type=float, default=100., help="lowest agreement with the whole window (default %(default)s)")
    p.add_argument("--dry-run", action="store_true", help="print the plan and write nothing")
    p.add_argument("--keep-whole", action="store_true", help="keep the original signatures in the new file")
    p.add_argument("--lookahead", action="store_true",
                   help="accept a decoder that reads future frames. Its output comes that much later")
    return p
