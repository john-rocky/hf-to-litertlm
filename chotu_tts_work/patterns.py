"""Checks on ONNX-like node records, independent of the ONNX Python package."""

from collections import defaultdict
from math import prod

import numpy as np

ELEMENTWISE = {
    "Sigmoid": "LOGISTIC", "Where": "SELECT_V2", "LessOrEqual": "LESS_EQUAL",
    "GreaterOrEqual": "GREATER_EQUAL", "Mod": "FLOOR_MOD", "And": "LOGICAL_AND",
    **{op: op.upper() for op in ("Mul", "Add", "Sub", "Div", "Sqrt", "Pow", "Cos", "Range",
                                 "Exp", "Floor", "Sin", "Equal", "CumSum", "Round", "Tanh",
                                 "Log", "Greater", "Neg")},
}
SUPPORTED = ELEMENTWISE.keys() | {
    "Gather", "Slice", "Unsqueeze", "Concat", "MatMul", "Transpose", "Reshape", "Clip",
    "Shape", "ReduceSum", "LayerNormalization", "Expand", "ReduceMean", "Cast", "Softmax",
    "Gemm", "ConstantOfShape", "Conv", "Squeeze", "Pad", "Erf", "Reciprocal",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def classify(config, inputs, outputs, nodes):
    """Names, ONNX element types and shapes. Symbolic output dimensions use None."""
    pred = config.get("predictor_config", config)
    required = [("phoneme_chunk", 7, [1, None]), ("voice_vec", 1, [1, pred["voice_dim"]]),
                ("commit_len", 7, [1])]
    for i, item in enumerate(required):
        require(inputs[i:i + 1] == [item], f"expected input {item}, got {inputs[i:i + 1]}")
    require(outputs and outputs[0] in (("audio_chunk", 1, [1, None]), ("audio_chunk", 1, [None, None])),
            "expected float32 audio_chunk [1, samples]")
    states = dict(enc_kv=(1, 6), dec_kv=(1, 6), enc_pos=(7, 1), dec_pos=(7, 1),
                  stem_buf=(1, 3), conv_buf=(1, 3), phase_state=(1, 1), ola_tail=(1, 2), noise_pos=(7, 1))
    require(len(inputs) == len(states) + 3 and len(outputs) == len(states) + 1, "wrong state count")
    for (name, dtype, shape), (out, typ, dims) in zip(inputs[3:], outputs[1:], strict=True):
        require(states.pop(name, None) == (dtype, len(shape)), f"unexpected state {name}, type or rank")
        require(all(d and d > 0 for d in shape), f"dynamic state input {name}")
        require(out == "new_" + name and typ == dtype and len(shape) == len(dims)
                and all(d is None or d == size for d, size in zip(dims, shape)), f"unpaired state {name}: {out}")
        if name.endswith("_pos") or name == "phase_state":
            require(shape == [1], f"invalid counter shape {name}")
        elif name.endswith("_kv"):
            stem = name.split("_")[0]
            require(shape[1:3] == [2, 1] and shape[3] * shape[5] == pred.get(stem + "_dim")
                    and all(pred.get(stem + "_" + key, shape[i]) == shape[i]
                            for i, key in ((0, "loops"), (3, "heads"), (4, "window"))),
                    f"{name} dimensions disagree with config")
        else:
            require(shape[0] == 1, f"batch must be one for {name}")
            voc = config.get("vocoder_config", {})
            if name == "ola_tail":
                require(shape[1] == config.get(name, shape[1]), f"wrong {name} length")
            else:
                key = "dim" if name == "conv_buf" else "in_channels"
                require(shape[1] == voc.get(key, shape[1]), f"wrong {name} channels")
    seen = set()
    for n in nodes:
        require(n.domain in ("", "ai.onnx") and n.op_type in SUPPORTED and len(n.output) == 1,
                f"unsupported {n.domain} {n.op_type} with {len(n.output)} outputs")
        seen.add(n.op_type)
    for op in ("Softmax", "Round", "CumSum", "Conv", "MatMul"):
        require(op in seen, f"missing {op} in streaming graph")


def reshape(source, target):
    """ONNX zero copies an input dimension. Infer a dynamic leading axis only if the tail agrees."""
    if 0 not in target or target == [0, -1]:
        return target
    if (target[0] == 0 and source and all(source[1:]) and all(d > 0 for d in target[1:])
            and prod(source[1:]) == prod(target[1:])):
        return [-1, *target[1:]]
    raise ValueError(f"unsupported Reshape {source} -> {target}")


def axes_for(op, axes, rank):
    """Unsqueeze refers to output axes, Slice to input axes in the order supplied."""
    if op == "Unsqueeze":
        rank += len(axes)
    require(axes and all(-rank <= a < rank for a in axes), f"invalid {op} axes")
    normalized = [a % rank for a in axes]
    require(len(set(normalized)) == len(axes), f"repeated {op} axis")
    return sorted(normalized) if op == "Unsqueeze" else normalized


def convolution(attrs, kernel, bias, channels):
    groups = attrs.get("group", 1)
    require(len(kernel) == 3 and bias == (kernel[0],) and attrs.get("pads", [0, 0]) == [0, 0]
            and attrs.get("auto_pad", b"NOTSET") == b"NOTSET" and attrs.get("strides", [1]) == [1]
            and attrs.get("kernel_shape", [kernel[2]]) == [kernel[2]]
            and len(attrs.get("dilations", [1])) == 1, "unsupported Conv, expected 1D valid")
    require((groups == 1 and kernel[1] == channels)
            or (groups == channels and kernel[:2] == (channels, 1)), "unsupported Conv groups or channels")
    return groups != 1, attrs.get("dilations", [1])[0]


class Patterns:
    def __init__(self, nodes, constants, outputs):
        self.weights = constants
        self.outputs = set(outputs)
        self.producer = {n.output[0]: n for n in nodes}
        self.users = defaultdict(list)
        for n in nodes:
            for key in n.input:
                self.users[key].append(n)

    def only(self, name, op):
        users = self.users[name]
        require(name not in self.outputs and len(users) == 1 and users[0].op_type == op,
                f"unsupported Erf: expected a single {op} after {name}")
        return users[0]

    def scalar(self, name, value):
        a = self.weights.get(name)
        return a is not None and a.size == 1 and a.item() == np.float32(value)

    def gelus(self):
        """Match 0.5 * (x * (1 + erf(x / sqrt(2)))). Never drop a live Erf branch."""
        replacements, consumed = {}, set()
        for erf in self.producer.values():
            if erf.op_type != "Erf":
                continue
            div = self.producer.get(erf.input[0])
            require(div and div.op_type == "Div" and self.scalar(div.input[1], np.sqrt(2)),
                    "unsupported Erf: missing division by sqrt(2)")
            x = div.input[0]
            add = self.only(erf.output[0], "Add")
            mul = self.only(add.output[0], "Mul")
            half = self.only(mul.output[0], "Mul")
            require(any(self.scalar(k, 1.) for k in add.input) and x in mul.input
                    and any(self.scalar(k, .5) for k in half.input), "unsupported Erf: expected exact GELU")
            replacements[half.output[0]] = x
            consumed.update(n.output[0] for n in (erf, add, mul))
        return replacements, consumed

    def all_users(self, key, op):
        nodes = self.users[key]
        return key not in self.outputs and nodes and all(n.op_type == op for n in nodes)

    def masks(self):
        masks = set()
        for name, a in self.weights.items():
            if a.dtype.kind != "f" or not np.isfinite(a).all() or not np.any(a < -1e4):
                continue
            # A selected fill may feed several attention layers. Every use
            # of both the selection and the sum must stay on the mask path.
            def additive(key):
                return self.all_users(key, "Add") and all(
                    self.all_users(add.output[0], "Softmax") for add in self.users[key])

            if additive(name) or (self.all_users(name, "Where") and all(
                    name in where.input[1:] and additive(where.output[0]) for where in self.users[name])):
                masks.add(name)
        return masks

    def vocoder(self):
        """Only learned vocoder projections. Anonymous MatMul filters carry a named bias."""
        protected = {"new_enc_kv", "new_dec_kv", "new_enc_pos", "new_dec_pos"}
        for key, node in reversed(list(self.producer.items())):
            if key in protected or node.op_type == "Round" or any(k.startswith("pred.") for k in node.input):
                protected.update(node.input)
        result = set()
        # A convolutional vocoder can have fully anonymized initializers.
        # Its filters act downstream of the streaming stem or convolution cache.
        downstream = {"stem_buf", "conv_buf"}
        for key, node in self.producer.items():
            if downstream.intersection(node.input):
                downstream.add(key)
            if node.op_type not in ("Gemm", "MatMul", "Conv") or key in protected:
                continue
            weight = node.input[1]
            if weight not in self.weights or self.weights[weight].size < 1024 or weight in protected:
                continue
            if node.op_type == "Conv":
                if key in downstream and self.weights[weight].shape[1] > 1:
                    result.add(key)
            elif (weight.startswith("voc.") and weight.endswith(".weight")) or (
                    self.all_users(key, "Add") and all(
                        any(k.startswith("voc.") and k.endswith(".bias") for k in add.input)
                        for add in self.users[key])):
                result.add(key)
        return result
