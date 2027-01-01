"""A small builder for TFLite graphs: tensors, constants, operators, and composites with a body.

A composite is a named operator that carries a body made of ordinary operators. A runtime with a kernel for the name
uses the kernel; any other runtime runs the body, so the body has to compute the same thing.

A weight is a tensor named "weight:<name>" without data. Whoever packs the file binds it to the stored numbers.
"""
import math

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from .errors import Refused

OP = tfl.BuiltinOperator
FLOAT32, INT32, INT64, BOOL = (getattr(tfl.TensorType, k) for k in ("FLOAT32", "INT32", "INT64", "BOOL"))
NUMPY = {FLOAT32: "<f4", INT32: "<i4", INT64: "<i8", BOOL: "?"}
WEIGHT = "weight:"

ARITHMETIC = {OP.ADD, OP.SUB, OP.MUL, OP.DIV, OP.MINIMUM, OP.MAXIMUM, OP.GREATER, OP.LESS}
CONSTANT_INPUT_OPS = ARITHMETIC | {OP.CONCATENATION, OP.SELECT_V2}
TWO_TENSORS = {OP.SUB, OP.MINIMUM, OP.MAXIMUM, OP.GREATER, OP.LESS}  # a GPU refuses these with one tensor at both inputs
SIDE_BY_SIDE = ARITHMETIC | {OP.GREATER_EQUAL, OP.LESS_EQUAL, OP.EQUAL, OP.NOT_EQUAL, OP.LOGICAL_AND, OP.LOGICAL_OR, OP.FLOOR_DIV, OP.FLOOR_MOD, OP.SELECT_V2}

# Options that an operator carries even where all of them have their default values.
DEFAULT_OPTIONS = {
    OP.MUL: tfl.MulOptionsT,
    OP.ADD: tfl.AddOptionsT,
    OP.SUB: tfl.SubOptionsT,
    OP.SELECT_V2: tfl.SelectV2OptionsT,
}


def filled(options, **values):
    for name, value in values.items():
        setattr(options, name, value)
    return options


class Model:
    """Graphs that share operator codes and buffers. Buffer 0 is empty: a tensor that points to it has no data."""

    def __init__(self):
        self.schema = filled(tfl.ModelT(), version=3, buffers=[tfl.BufferT()], subgraphs=[], operatorCodes=[], signatureDefs=[])
        self.codes, self.stored = {}, {}

    def graph(self, name):
        sub = filled(tfl.SubGraphT(), name=name, tensors=[], operators=[])
        self.schema.subgraphs.append(sub)
        return Graph(self, sub, len(self.schema.subgraphs) - 1)

    def code(self, op, version=None):
        """The number of a kind of operator. One that is copied from another graph keeps the version that it has there."""
        version = version or (5 if op == OP.FULLY_CONNECTED else 1)
        if (op, version) not in self.codes:
            self.codes[op, version] = len(self.codes)
            self.schema.operatorCodes.append(
                filled(tfl.OperatorCodeT(), builtinCode=op, deprecatedBuiltinCode=min(op, 127), version=version)
            )
        return self.codes[op, version]

    def buffer(self, data):
        if data not in self.stored:
            self.stored[data] = len(self.schema.buffers)
            self.schema.buffers.append(filled(tfl.BufferT(), data=np.frombuffer(data, "u1")))
        return self.stored[data]

    def signature(self, graph, inputs, outputs):
        """Makes a graph callable by its name. The ports are listed by name, whatever the order in which they were made."""
        ports = lambda x: [filled(tfl.TensorMapT(), name=k, tensorIndex=v) for k, v in sorted(x.items())]
        graph.sub.inputs, graph.sub.outputs = list(inputs.values()), list(outputs.values())
        graph.whole_on_a_gpu()
        self.schema.signatureDefs.append(
            filled(tfl.SignatureDefT(), signatureKey=graph.sub.name, subgraphIndex=graph.index, inputs=ports(inputs), outputs=ports(outputs))
        )

    def serialize(self):
        return packed(self.schema, b"TFL3")


class Graph:
    """One graph. Its methods add operators and return the number of the tensor that holds the result."""

    def __init__(self, model, sub, index):
        self.model, self.sub, self.index = model, sub, index
        self.shapes, self.types, self.constants, self.weights = [], [], {}, {}

    def whole_on_a_gpu(self):
        """A GPU takes a graph whole or not at all, and the released path refuses some things that a CPU computes without a word: most operators whose inputs are
        all constants, arithmetic with a computed number that has no dimensions, and some operators with one tensor at two inputs. It lines up a constant list
        of floats with the last axes of the result, as a CPU does, but takes a list of whole numbers by its own shape, where a single axis is the batch."""
        made = set(self.sub.inputs)
        for o in self.sub.operators:
            inputs, kind = [x for x in o.inputs if x >= 0], self.model.schema.operatorCodes[o.opcodeIndex].builtinCode
            if inputs and kind not in CONSTANT_INPUT_OPS and not made.intersection(inputs):
                raise ValueError(f"{self.sub.name}: operator {kind} computes with constants only, which no GPU path takes")
            if kind in ARITHMETIC and any(x in made and not self.shapes[x] for x in inputs):
                raise ValueError(f"{self.sub.name}: operator {kind} takes a computed number without dimensions, which no GPU path takes")
            if kind in TWO_TENSORS and len(set(inputs)) < len(inputs):
                raise ValueError(f"{self.sub.name}: operator {kind} takes one tensor twice, which no GPU path takes")
            lists = [self.shapes[x] for x in inputs if x not in made and self.types[x] in (INT32, INT64, BOOL) and np.prod(self.shapes[x]) > 1]
            if kind in SIDE_BY_SIDE and any(shape[0] != 1 and len(shape) < len(self.shapes[o.outputs[0]]) for shape in lists):
                raise ValueError(f"{self.sub.name}: operator {kind} takes a list of whole numbers with fewer axes than its result, which a GPU lines up in another way")
            made.update(o.outputs)

    # Tensors

    def tensor(self, shape, type=FLOAT32, name=None):
        self.shapes.append(list(shape))
        self.types.append(type)
        t = filled(tfl.TensorT(), name=name or f"t{len(self.sub.tensors)}", type=type, hasRank=True, buffer=0)
        t.shape = np.array(shape, "<i4")  # an empty shape is written too, as the verifier of LiteRT asks for a scalar
        t.quantization = tfl.QuantizationParametersT()
        self.sub.tensors.append(t)
        return len(self.shapes) - 1

    def cache_scale(self, x, scale):
        t = self.sub.tensors[x]
        self.types[x] = t.type = tfl.TensorType.INT8
        t.quantization = filled(tfl.QuantizationParametersT(), scale=[single(scale)], zeroPoint=[0])
        return x

    def unpack_cache(self, x):
        if self.types[x] != tfl.TensorType.INT8:
            return x
        return self.op(OP.DEQUANTIZE, [x], self.shapes[x], version=2)

    def constant(self, values, shape, type=FLOAT32, shared=True, name=None):
        """A constant tensor; an equal one of this graph is used again unless `shared` is False."""
        data = np.asarray(values, NUMPY[type]).tobytes()
        key = type, tuple(shape), data
        if shared and key in self.constants:
            return self.constants[key]
        x = self.tensor(shape, type, name)
        self.sub.tensors[x].buffer = self.model.buffer(data)
        return self.constants.setdefault(key, x) if shared else x

    def number(self, value, shape=()):
        return self.constant([value], shape)

    def integers(self, values):
        return self.constant(values, [len(values)], INT32)

    def weight(self, name, shape):
        if name not in self.weights:
            self.weights[name] = self.tensor(shape, name=WEIGHT + name)
        return self.weights[name]

    # Operators

    def literal_shape(self, x, shape):
        """Share the bytes without changing the shape at other uses."""
        y = self.tensor(shape, self.types[x])
        self.sub.tensors[y].buffer = self.sub.tensors[x].buffer
        return y

    def op(self, code, inputs, shape, type=FLOAT32, options=None, version=None):
        inputs = list(inputs)
        # The GPU broadcasts two constants only when both have the rank of the result.
        if code in ARITHMETIC and all(x >= 0 and self.sub.tensors[x].buffer for x in inputs):
            for i, x in enumerate(inputs):
                missing = len(shape) - len(self.shapes[x])
                if missing > 0:
                    inputs[i] = self.literal_shape(x, [1] * missing + self.shapes[x])
        if code == OP.SELECT_V2:
            for i in (1, 2):
                x = inputs[i]
                dims = self.shapes[x]
                if self.sub.tensors[x].buffer and len(dims) > 1 and math.prod(dims) == 1 and dims != list(shape):
                    inputs[i] = self.literal_shape(x, [])
        y = self.tensor(shape, type)
        o = filled(tfl.OperatorT(), opcodeIndex=self.model.code(code, version), inputs=inputs, outputs=[y])
        if options is None and code in DEFAULT_OPTIONS:
            options = DEFAULT_OPTIONS[code]()
        if options is not None:
            o.builtinOptions = options
            o.builtinOptionsType = getattr(tfl.BuiltinOptions, options.__class__.__name__[:-1])
        self.sub.operators.append(o)
        return y

    def composite(self, name, inputs, shapes, attributes, body):
        """`body` gets a new graph and the numbers of its inputs, and returns its outputs in the order of `shapes`."""
        outputs = [self.tensor(s) for s in shapes]
        inner = self.model.graph(f"{name}.body_{len(self.model.schema.subgraphs)}")
        inner.sub.inputs = [inner.tensor(self.shapes[x], self.types[x]) for x in inputs]
        for x, y in zip(inputs, inner.sub.inputs):
            if self.types[x] == tfl.TensorType.INT8:
                inner.sub.tensors[y].quantization = self.sub.tensors[x].quantization
        inner.sub.outputs = list(body(inner, *inner.sub.inputs))
        for x, y in zip(inner.sub.outputs, outputs):
            if inner.types[x] == tfl.TensorType.INT8:
                self.cache_scale(y, inner.sub.tensors[x].quantization.scale[0])
        details = filled(
            tfl.StableHLOCompositeOptionsT(),
            name=name,
            decompositionSubgraphIndex=inner.index,
            compositeAttributes=np.frombuffer(encoded(attributes), "u1"),
        )
        o = filled(tfl.OperatorT(), opcodeIndex=self.model.code(OP.STABLEHLO_COMPOSITE), inputs=list(inputs), outputs=outputs)
        o.builtinOptions2Type, o.builtinOptions2 = tfl.BuiltinOptions2.StableHLOCompositeOptions, details
        self.sub.operators.append(o)
        return outputs

    def reshape(self, x, shape):
        if list(shape) == self.shapes[x]:
            return x
        return self.op(OP.RESHAPE, [x, self.integers(shape)], shape, self.types[x])

    def gather(self, table, places, axis=0):
        shape = self.shapes[table]
        shape = shape[:axis] + self.shapes[places] + shape[axis + 1 :]
        return self.op(OP.GATHER, [table, places], shape, options=filled(tfl.GatherOptionsT(), axis=axis))

    def transpose(self, x, order):
        return self.op(OP.TRANSPOSE, [x, self.integers(order)], [self.shapes[x][i] for i in order], self.types[x])

    def slice(self, x, start, size):
        return self.op(OP.SLICE, [x, self.integers(start), self.integers(size)], size, self.types[x])

    def concat(self, parts, axis):
        shape = list(self.shapes[parts[0]])
        shape[axis] = sum(self.shapes[x][axis] for x in parts)
        return self.op(OP.CONCATENATION, parts, shape, self.types[parts[0]], filled(tfl.ConcatenationOptionsT(), axis=axis))

    def add(self, x, y):
        return self.op(OP.ADD, [x, y], self.shapes[x], self.types[x])

    def subtract(self, x, y):
        return self.op(OP.SUB, [x, y], self.shapes[x], self.types[x])

    def multiply(self, x, y):
        return self.op(OP.MUL, [x, y], self.shapes[x], self.types[x])

    def update(self, x, part, start):
        """x with `part` written over it from the position `start` on."""
        return self.op(OP.DYNAMIC_UPDATE_SLICE, [x, part, start], self.shapes[x], self.types[x])

    def pack(self, numbers):
        """Scalars as one vector."""
        return self.op(OP.PACK, numbers, [len(numbers)], self.types[numbers[0]], filled(tfl.PackOptionsT(), valuesCount=len(numbers)))

    def select(self, condition, x, otherwise):
        return self.op(OP.SELECT_V2, [condition, x, otherwise], self.shapes[x], self.types[x])

    def cast(self, x, type=FLOAT32):
        return self.op(OP.CAST, [x], self.shapes[x], type)

    def each(self, code, x, options=None):
        """An operator on every element, such as OP.COS."""
        return self.op(code, [x], self.shapes[x], options=options)

    def softmax(self, x):
        return self.op(OP.SOFTMAX, [x], self.shapes[x], options=filled(tfl.SoftmaxOptionsT(), beta=1.0))

    def product(self, a, b):
        """a times b transposed, over the last two axes."""
        return self.op(OP.BATCH_MATMUL, [a, b], self.shapes[a][:-1] + [self.shapes[b][-2]], options=filled(tfl.BatchMatMulOptionsT(), adjY=True))

    def linear(self, x, weight, bias=-1):
        shape = self.shapes[x][:-1] + [self.shapes[weight][0]]
        return self.op(OP.FULLY_CONNECTED, [x, weight, bias], shape, options=filled(tfl.FullyConnectedOptionsT(), keepNumDims=True))


def encoded(attributes):
    """Composite attributes in the FlexBuffers format. The Python type decides the stored type."""
    b = flexbuffers.Builder()
    with b.Map():
        for name, value in attributes.items():
            {bool: b.Bool, int: b.Int, float: b.Float, str: b.String}[type(value)](name, value)
    return bytes(b.Finish())


def single(x):
    """The number as 32 bits store it."""
    return float(np.float32(x))


def erf(x):
    """The error function of every number of x, which numpy does not have."""
    return np.fromiter(map(math.erf, x.ravel().tolist()), "f8", x.size).reshape(x.shape)


def frequencies(theta, width):
    """The rotary frequencies of a head: 1 / theta^(2 i / width), each step rounded to 32 bits."""
    return np.array([np.float32(1) / np.float32(math.pow(theta, 2.0 * i / width)) for i in range(width // 2)], "<f4")


class Builder(flatbuffers.Builder):
    """Starts every data vector at a multiple of 16 bytes, as the format asks."""

    def CreateNumpyVector(self, x):
        if x.dtype.itemsize > 1:
            return super().CreateNumpyVector(x)
        self.StartVector(1, x.size, 16)
        self.head = self.Head() - x.size
        self.Bytes[self.Head() : self.Head() + x.size] = x.tobytes()
        self.vectorNumElems = x.size
        return self.EndVector()


def packed(item, identifier=None):
    try:
        b = Builder(1 << 20)
        b.Finish(item.Pack(b), file_identifier=identifier)
    except flatbuffers.builder.BuilderSizeError:
        raise Refused("The graph exceeds the 2 GiB limit. Try fewer prompt graphs or larger blocks of weights per scale.") from None
    return bytes(b.Output())
