"""Lower a validated opset-17 streaming graph directly to LiteRT built-ins."""

import json
import sys
from pathlib import Path

import flatbuffers
import numpy as np
import onnx
from ai_edge_litert import schema_py_generated as s

from patterns import ELEMENTWISE, Patterns, axes_for, classify, convolution, require, reshape
from stream import schedule

F, I, L, B, Q = (
    getattr(s.TensorType, k) for k in ("FLOAT32", "INT32", "INT64", "BOOL", "INT8")
)
dtypes = {"float32": F, "int32": I, "int64": L, "bool": B, "int8": Q}


def make(typ, **kw):
    obj = getattr(s, typ + "T")()
    for k, v in kw.items():
        assert hasattr(obj, k), k
        setattr(obj, k, v)
    return obj


class Graph:
    def __init__(self, model, config, mode):
        self.mode = mode
        self.width = max(c + h for c, h in schedule(config))
        graph = model.graph
        self.nodes = graph.node

        def describe(v):
            t = v.type.tensor_type
            return v.name, t.elem_type, [d.dim_value or None for d in t.shape.dim]

        inputs = list(map(describe, graph.input))
        outputs = list(map(describe, graph.output))
        classify(config, inputs, outputs, self.nodes)
        require(len(model.opset_import) == 1 and model.opset_import[0].version == 17,
                f"unsupported ONNX opset {model.opset_import}")
        require(not model.functions and not graph.sparse_initializer, "unsupported ONNX function or sparse tensor")
        onnx.checker.check_model(model)
        inferred = onnx.shape_inference.infer_shapes(model, data_prop=True, strict_mode=True).graph
        self.shapes = {v.name: describe(v)[2] for v in [*inferred.input, *inferred.value_info, *inferred.output]}
        self.outputs = {name: [1, None] if not i else inputs[i + 2][2]
                        for i, (name, _, _) in enumerate(outputs)}
        self.weights = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer}
        patterns = Patterns(self.nodes, self.weights, self.outputs)
        self.gelus, self.consumed = patterns.gelus()
        self.masks = patterns.masks()
        for name, value in self.weights.items():
            if value.dtype == np.int64 and np.any((value < -2147483647) | (value > 2147483647)):
                require(all(n.op_type == "Slice" and name in n.input[1:3] for n in patterns.users[name]),
                        f"unsupported int64 constant {name} outside int32 range")
        for name in self.masks:
            self.weights[name] = np.maximum(self.weights[name], np.float32(-1e4))
        self.vocoder = patterns.vocoder() if mode == "int8" else set()
        require(mode == "float32" or self.vocoder, "no supported vocoder projections")
        self.t = []
        self.ops = []
        self.codes = []
        self.buffers = [s.BufferT()]
        self.consts = {}
        self.filters = {}
        self.codes_by_id = {}
        self.ids = {}
        self.ix = "input"
        self.inputs = []
        for name, typ, shape in inputs:
            k = self.tensor(name, [d or -1 for d in shape], L if typ == 7 else F)
            self.inputs.append(k)
            self.ids[name] = self.cast(k, I) if typ == 7 else k

    def tensor(self, name, shape, dtype, buffer=0, quant=None):
        idx = len(self.t)
        self.t.append(
            make(
                "Tensor",
                name=name,
                type=dtype,
                buffer=buffer,
                hasRank=True,
                shape=[
                    d if d >= 0 else self.width if name == "phoneme_chunk" else 1 for d in shape
                ],
                shapeSignature=shape if -1 in shape else None,
                quantization=quant,
            )
        )
        return idx

    def const(self, a, name="", quant=None):
        a = np.asarray(a)
        if a.dtype == np.int64:
            # Slice uses INT64_MAX to denote the open end of an axis.
            a = np.clip(a, -2147483647, 2147483647).astype(np.int32)
        key = (a.dtype.str, a.shape, a.tobytes(), name if quant else "")
        if key not in self.consts:
            self.buffers.append(make("Buffer", data=np.frombuffer(key[2], np.uint8)))
            self.consts[key] = self.tensor(
                name or f"c{len(self.buffers) - 1}",
                list(a.shape),
                dtypes[str(a.dtype)],
                len(self.buffers) - 1,
                quant,
            )
        return self.consts[key]

    def val(self, name):
        if not name:
            return -1
        if name not in self.ids:
            self.ids[name] = self.const(self.weights[name], name)
        return self.ids[name]

    def emit(self, op, args, dtype=None, opt=None, ver=1, **kw):
        code = getattr(s.BuiltinOperator, op)
        if (code, ver) not in self.codes_by_id:
            self.codes_by_id[code, ver] = len(self.codes)
            self.codes.append(
                make(
                    "OperatorCode",
                    builtinCode=code,
                    deprecatedBuiltinCode=min(code, 127),
                    version=ver,
                )
            )
        if opt is None:
            opt = "".join(x.title() for x in op.split("_"))
        opt += "Options"
        options = {}
        if hasattr(s.BuiltinOptions, opt):
            options = dict(
                builtinOptionsType=getattr(s.BuiltinOptions, opt),
                builtinOptions=make(opt, **kw),
            )
        else:
            assert not kw, kw
        out = self.tensor(
            f"{self.ix}/{len(self.ops)}_{op}",
            [],
            self.t[args[0]].type if dtype is None else dtype,
        )
        self.ops.append(
            make(
                "Operator",
                opcodeIndex=self.codes_by_id[code, ver],
                inputs=args,
                outputs=[out],
                **options,
            )
        )
        return out

    def cast(self, x, typ):
        return self.emit("CAST", [x], typ, inDataType=self.t[x].type, outDataType=typ)

    def cat(self, items, axis=0):
        return (
            self.emit("CONCATENATION", items, axis=axis) if len(items) > 1 else items[0]
        )

    def weight(self, name, op, quant):
        key = name, op, quant
        if key in self.filters:
            return self.filters[key]
        w = self.weights[name]
        require(w.ndim == (3 if op == "Conv" else 2) and w.dtype == np.float32, f"invalid {op} weight {name}")
        if op == "MatMul":
            w = w.T
        if op == "Conv":
            w = w.transpose(0, 2, 1)[:, None, :, :]
        if quant:
            scales = np.maximum(abs(w.reshape(len(w), -1)).max(axis=1) / 127, np.float32(1e-20))
            q = np.rint(w / scales.reshape((-1,) + (1,) * (w.ndim - 1))).clip(-127, 127).astype(np.int8)
            qp = make(
                "QuantizationParameters",
                scale=scales,
                zeroPoint=np.zeros(len(w), np.int64),
                quantizedDimension=0,
            )
            idx = self.emit("DEQUANTIZE", [self.const(q, name, qp)], F, ver=5)
        else:
            idx = self.const(w, name)
        self.filters[key] = idx
        return idx

    def translate(self, n):
        typ = n.op_type
        a = {attr.name: onnx.helper.get_attribute_value(attr) for attr in n.attribute}
        W = self.weights
        names = n.input
        args = [self.val(t) for t in names]
        x = args[0]
        E = self.emit
        C = self.const
        shape = self.shapes[names[0]] if names[0] in self.shapes else W[names[0]].shape
        rank = len(shape)
        if typ == "Cast":
            return self.cast(x, {1: F, 7: I}[a["to"]])
        if typ == "Expand":
            # ONNX broadcasts in both directions. The sink dimensions can
            # exceed the requested singleton dimensions.
            require(names[0] in W and W[names[0]].ndim == 4 and self.shapes[names[1]] == [4],
                    "expected a rank-four Expand of constant K/V sinks")
            target = E("MAXIMUM", [args[1], C(list(shape))], opt="MaximumMinimum")
            return E("BROADCAST_TO", [x, target], ver=2)
        if typ == "Shape":
            require(not a.get("start") and "end" not in a, "partial Shape")
            return E("SHAPE", [x], I, outType=I)
        if typ == "ConstantOfShape":
            fill = onnx.numpy_helper.to_array(a["value"]).reshape(())
            return E("FILL", [x, C(fill)], self.t[C(fill)].type)
        if typ == "Concat":
            return self.cat(args, a["axis"] % (rank))
        if typ == "Reshape":
            require(not a.get("allowzero"), "Reshape allowzero")
            if names[1] in W:
                target = reshape(shape, W[names[1]].tolist())
                if target == [0, -1]:
                    batch = E("GATHER", [E("SHAPE", [x], I, outType=I), C([0])], axis=0)
                    args[1] = self.cat([batch, C([-1])])
                else:
                    args[1] = C(target)
            return E("RESHAPE", args)
        if typ == "Unsqueeze":
            for axis in axes_for(typ, W[names[1]].tolist(), rank):
                x = E("EXPAND_DIMS", [x, C(axis)])
            return x
        if typ == "Squeeze":
            return E("SQUEEZE", [x], squeezeDims=W[names[1]].tolist())
        if typ == "Transpose":
            return E("TRANSPOSE", [x, C(a["perm"])])
        if typ == "Gather":
            if names[1] in W and W[names[1]].min() < 0:
                require(W[names[1]].max() < 0, "Gather with mixed index signs")
                size = E(
                    "GATHER", [E("SHAPE", [x], I, outType=I), C(a["axis"])], axis=0
                )
                args[1] = E("ADD", [size, args[1]])
            return E("GATHER", args, axis=a["axis"])
        if typ == "Slice":
            axes = axes_for(typ, W[names[3]].tolist(), rank)
            require(W[names[4]].tolist() == [1] * len(axes), "Slice steps")

            def vec(j):
                if names[j] in W:
                    v = [0] * rank
                    for axis, value in zip(axes, W[names[j]].tolist(), strict=True):
                        v[axis] = value
                    return C(v)
                require(len(axes) == 1, "dynamic multi-axis Slice")
                axis = axes[0]
                return self.cat(
                    ([C([0] * axis)] if axis else [])
                    + [args[j]]
                    + ([C([0] * (rank - axis - 1))] if axis + 1 < rank else [])
                )

            mask = ((1 << rank) - 1) ^ sum(1 << axis for axis in axes)
            return E(
                "STRIDED_SLICE",
                [x, vec(1), vec(2), C([1] * rank)],
                beginMask=mask,
                endMask=mask,
            )
        if typ in ("MatMul", "Gemm"):
            if typ == "Gemm":
                require(a.get("transB") == 1 and not a.get("transA") and len(args) == 3
                        and a.get("alpha", 1) == a.get("beta", 1) == 1 and names[1] in W,
                        "expected Gemm with transposed constant B, bias and unit scales")
            if names[1] in W:
                w = self.weight(names[1], typ, n.output[0] in self.vocoder)
                return E(
                    "FULLY_CONNECTED",
                    [x, w, args[2] if typ == "Gemm" else -1],
                    keepNumDims=True,
                    ver=5,
                )
            return E("BATCH_MATMUL", args, opt="BatchMatMul")
        if typ == "LayerNormalization":
            require(a.get("axis", -1) == -1 and a.get("stash_type", 1) == 1, "LayerNormalization axis or type")
            axis = C([-1])

            def mean(y):
                return E("MEAN", [y, axis], opt="Reducer", keepDims=True)

            y = E("SUB", [x, mean(x)])
            var = mean(E("MUL", [y, y]))
            std = E("SQRT", [E("ADD", [var, C(np.float32(a["epsilon"]))])])
            return E("ADD", [E("MUL", [E("DIV", [y, std]), args[1]]), args[2]])
        if typ == "Softmax":
            require(a.get("axis", -1) == -1, "Softmax axis")
            return E("SOFTMAX", [x], beta=1.0)
        if typ == "Clip":
            for op, k in zip(["MAXIMUM", "MINIMUM"], args[1:]):
                if k >= 0:
                    x = E(op, [x, k], opt="MaximumMinimum")
            return x
        if typ == "Conv":
            require(rank == 3, "Conv rank")
            depthwise, dilation = convolution(a, W[names[1]].shape, W[names[2]].shape, shape[1])
            x = E("TRANSPOSE", [x, C([0, 2, 1])])
            x = E("EXPAND_DIMS", [x, C(1)])
            options = dict(strideW=1, strideH=1, padding=s.Padding.VALID, dilationWFactor=dilation)
            if depthwise:
                w = C(W[names[1]].transpose(1, 2, 0)[None, ...], names[1])
                x = E("DEPTHWISE_CONV_2D", [x, w, args[2]], opt="DepthwiseConv2D", ver=2,
                      depthMultiplier=1, **options)
            else:
                w = self.weight(names[1], typ, n.output[0] in self.vocoder)
                x = E("CONV_2D", [x, w, args[2]], opt="Conv2D", **options)
            return E("TRANSPOSE", [E("SQUEEZE", [x], squeezeDims=[1]), C([0, 2, 1])])
        if typ == "Pad":
            require(a.get("mode", b"constant") == b"constant" and (len(args) == 2 or not names[2] or W[names[2]].item() == 0)
                    and W[names[1]].min() >= 0, "Pad requires constant zero padding")
            return E("PAD", [x, C(W[names[1]].reshape(2, rank).T)])
        if typ == "ReduceMean":
            return E(
                "MEAN", [x, C(a["axes"])], opt="Reducer", keepDims=bool(a["keepdims"])
            )
        if typ == "ReduceSum":
            require(not a.get("noop_with_empty_axes"), "ReduceSum noop_with_empty_axes")
            if len(args) == 1:
                args.append(C(list(range(rank))))
            return E("SUM", args, opt="Reducer", keepDims=bool(a["keepdims"]))
        if typ == "Reciprocal":
            return E("DIV", [C(np.float32(1)), x])
        if typ == "CumSum":
            require(not a.get("exclusive") and not a.get("reverse"), "reverse or exclusive CumSum")
        if typ == "Mod":
            require(not a.get("fmod"), "Mod with fmod")
        if typ == "Pow" and names[1] in W and W[names[1]].item() == 2:
            return E("MUL", [x, x])
        op = ELEMENTWISE[typ]
        return E(
            op,
            args,
            B
            if typ in ("GreaterOrEqual", "LessOrEqual", "Equal", "And", "Greater")
            else self.t[args[1]].type
            if typ == "Where"
            else None,
        )

    def save(self, path):
        for self.ix, n in enumerate(self.nodes):
            key = n.output[0]
            if key in self.consumed:
                continue
            try:
                if key in self.gelus:
                    idx = self.emit("GELU", [self.val(self.gelus[key])], approximate=False)
                else:
                    idx = self.translate(n)
            except (KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
                raise ValueError(f"unsupported {n.op_type} at {key}: {exc}") from exc
            if key in self.outputs:
                if self.t[idx].type == I:
                    idx = self.cast(idx, L)
                self.t[idx].name = key
                self.t[idx].shape = [d or 1 for d in self.outputs[key]]
                if key == "audio_chunk":
                    self.t[idx].shapeSignature = [1, -1]
            self.ids[key] = idx
        outs = [self.ids[k] for k in self.outputs]
        # Drop unused constants, shape subgraphs and dead branches.
        live = set(outs + self.inputs)
        for op in reversed(self.ops):
            if op.outputs[0] in live:
                live.update(op.inputs)
        live.discard(-1)
        mapping = {u: i for i, u in enumerate(sorted(live))}

        def remap(x):
            return [mapping[i] if i != -1 else -1 for i in x]

        ops = [op for op in self.ops if op.outputs[0] in live]
        for op in ops:
            op.inputs = remap(op.inputs)
            op.outputs = remap(op.outputs)
        ts = [self.t[k] for k in sorted(live)]
        bs = [self.buffers[0]]
        for t in ts:
            if t.buffer:
                bs.append(self.buffers[t.buffer])
                t.buffer = len(bs) - 1
        sub = make(
            "SubGraph",
            name="stream",
            tensors=ts,
            inputs=remap(self.inputs),
            outputs=remap(outs),
            operators=ops,
        )
        model = make(
            "Model",
            version=3,
            operatorCodes=self.codes,
            subgraphs=[sub],
            buffers=bs,
            description="Chotu streaming " + self.mode,
        )
        b = flatbuffers.Builder(4000000)
        b.Finish(model.Pack(b), file_identifier=b"TFL3")
        Path(path).write_bytes(b.Output())
        print(path, len(ops), "ops", len(b.Output()), "bytes")


def export(path, folder, recipe):
    config = json.loads((folder / "config.json").read_text())
    model = onnx.load(path, load_external_data=False)
    require(not any(onnx.external_data_helper.uses_external_data(t) for t in model.graph.initializer),
            "external ONNX weights are unsupported")
    graph = Graph(model, config, recipe)
    graph.save(folder / "stream.tflite")
    details = dict(mask_fills=sorted(graph.masks), exact_gelus=len(graph.gelus),
                   int8_projections=sorted(graph.vocoder))
    (folder / "graph.json").write_text(json.dumps(details))


if __name__ == "__main__":
    try:
        export(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    except (ValueError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        (Path(sys.argv[2]) / "refusal.txt").write_text(str(exc))
        sys.exit(str(exc))
