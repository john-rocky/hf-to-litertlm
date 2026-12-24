"""Runs the graphs of a finished file on a CPU, with every matrix product in 32-bit floats.

Why floats: the usual kernels for 4-bit and 8-bit matrices round their input to 8 bits first. Two graphs that compute the same
thing in another order then differ by percents, and a real fault can hide behind that. With floats they agree to about six digits.

How: a graph is cut at its products. What lies between two products runs in the released interpreter. The products are computed
here, a few rows of a matrix at a time and for all questions at once, so that no matrix is ever unpacked as a whole."""
import copy
from collections import defaultdict

import flatbuffers
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

from .check_file import TYPE, Refused

AT_ONCE = 512  # so many rows of a matrix a thread unpacks and multiplies at once


class Product:
    """A matrix at work: y = x W^T + bias, or the rows of a table."""

    def __init__(self, program, op):
        tensors = program.sub.tensors
        self.matrix, self.table = program.graph.matrix(program.sub, op), program.graph.name(op) == "EMBEDDING_LOOKUP"
        self.source, self.target = int(op.inputs[0]), int(op.outputs[0])
        self.key = self.matrix.identity  # the same matrix in another graph of the file has the same key
        self.shape = [int(n) for n in tensors[self.target].shape]
        if getattr(op.builtinOptions, "fusedActivationFunction", 0):
            raise Refused(f"{program.graph.file.path}: a product with an activation of its own; these checks do not know that.")


class Program:
    """One signature of a graph, cut at its products. `slots` is the length of its cache, which may replace the length in the file."""

    def __init__(self, graph, signature, slots=None):
        self.graph, self.signature, self.sub = graph, signature, graph.subgraph(signature)
        self.inputs, self.outputs = graph.ports(signature)
        self.spelled = int(self.sub.tensors[self.inputs["mask"]].shape[-1]) if "mask" in self.inputs else -1
        self.slots = slots or self.spelled
        self.count = int(np.prod(self.sub.tensors[self.inputs["input_pos"]].shape)) if "input_pos" in self.inputs else 0
        self._sort()
        self.ready = None, None  # a depth, and the interpreter for it

    def _sort(self):
        """Gives every operator its depth: how many products lie one behind the other before it. Operators of one depth run together,
        then the products of that depth. Tokens and vectors differ by one lookup, so that all graphs of a file count alike."""
        depth = {i: 0 for i in self.inputs.values()} | ({self.inputs["embeddings"]: 1} if "embeddings" in self.inputs else {})
        operators, products, attentions = defaultdict(list), defaultdict(list), defaultdict(list)
        for op in self.sub.operators:
            d = max((depth[int(i)] for i in op.inputs if int(i) in depth), default=0)
            if self.graph.name(op) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP") and self.has_matrix(op):
                products[d].append(Product(self, op))
                d += 1
            else:
                operators[d].append(op)
                if self.graph.name(op) == "odml.sdpa_transposed":
                    attentions[d].append((op, bool(attributes(op).get("is_causal"))))
            depth.update({int(i): d for i in op.outputs})
        read = {int(i) for some in operators.values() for op in some for i in op.inputs}  # a product widens its matrix by itself
        operators[0] = [op for op in operators[0] if self.graph.name(op) != "DEQUANTIZE" or int(op.outputs[0]) in read]
        self.attentions = attentions
        self.products, self.operators, self.depths = products, operators, max([*products, *operators]) + 1
        self.last_use = {}
        for d in range(self.depths):
            self.last_use.update({int(i): d for op in operators[d] for i in op.inputs})
            self.last_use.update({p.source: max(d, self.last_use.get(p.source, 0)) for p in products[d]})

    def has_matrix(self, op):
        """Whether the numbers that it works with are stored."""
        return op.inputs[1] not in self.sub.inputs and self.graph.stored(self.graph.source(self.sub, op.inputs[1])) is not None

    def constant(self, sub, i):
        return None if i in sub.inputs else self.graph.stored(sub.tensors[i])

    def resized(self, numbers):
        """The numbers with the other length of the cache, which also changes its multiples: the runtime does it so."""
        if self.slots == self.spelled:
            return [int(n) for n in numbers]
        return [int(n) // self.spelled * self.slots if n > 0 and n % self.spelled == 0 else int(n) for n in numbers]

    def reach(self):
        """How many positions the graph has numbers for: one for every slot, or fewer if a table that is read by position is shorter."""
        positions, rows = {self.inputs["input_pos"]}, [self.spelled]
        for op in self.sub.operators:
            name, inputs = self.graph.name(op), [int(i) for i in op.inputs]
            if name in ("RESHAPE", "CAST", "SQUEEZE", "EXPAND_DIMS") and inputs[0] in positions:
                positions.add(int(op.outputs[0]))
            table, index = {"GATHER": inputs[:2], "EMBEDDING_LOOKUP": inputs[1::-1]}.get(name, (None, None))
            if index in positions and self.constant(self.sub, table) is not None:
                rows.append(int(self.sub.tensors[table].shape[op.builtinOptions.axis if name == "GATHER" else 0]))
        return min(rows)

    def port(self, name):
        tensor = self.sub.tensors[self.inputs[name]]
        return tensor.type, self.resized(tensor.shape)

    def needs(self, d):
        """The tensors that the operators of a depth take from outside."""
        made = {int(i) for op in self.operators[d] for i in op.outputs}
        read = dict.fromkeys(int(i) for op in self.operators[d] for i in op.inputs if i >= 0 and i not in made)
        return [i for i in read if self.constant(self.sub, i) is None]

    def gives(self, d):
        """The tensors that something else needs."""
        ends = set(self.outputs.values()) | {p.source for p in self.products[d]}
        ends |= {int(i) for op, _ in self.attentions[d] for i in op.inputs[:4]}  # for check_limits
        return [int(i) for op in self.operators[d] for i in op.outputs if self.last_use.get(int(i), -1) > d or i in ends]

    def run(self, d, values, threads):
        """{tensor: value} of what the operators of a depth give."""
        if not self.operators[d]:
            return {}
        if self.ready[0] != d:  # only one at a time: the memory of all of them together would be that of a much larger model
            self.ready = d, Interpreter(model_content=_Copy(self, d).serialize(), num_threads=threads)
        out = self.ready[1].get_signature_runner("run")(**{f"t{i}": values[i] for i in self.needs(d)})
        return {int(name[1:]): value for name, value in out.items()}


def attributes(op):
    """What a composite operator is told, as a dictionary."""
    data = getattr(op.builtinOptions2, "compositeAttributes", None)
    return {} if data is None or not len(data) else flexbuffers.Loads(np.asarray(data, "u1").tobytes())


def multiply(matrix, x, pool):
    """x W^T + bias in 32-bit floats, for rows x. Every thread unpacks some rows of W and multiplies with them at once."""
    x = x.reshape(-1, matrix.columns)
    y = np.empty((len(x), matrix.rows), "f4")

    def some(start):
        y[:, start : start + AT_ONCE] = x @ matrix.floats(start, start + AT_ONCE).T

    list(pool.map(some, range(0, matrix.rows, AT_ONCE)))
    return y if matrix.bias is None else y + matrix.bias.reshape(-1)


def look_up(matrix, ids):
    ids = ids.reshape(-1)
    if np.array_equal(ids, np.arange(ids[0], ids[0] + len(ids))):
        return matrix.floats(int(ids[0]), int(ids[0]) + len(ids))
    return np.concatenate([matrix.floats(i, i + 1) for i in ids])


class _Copy:
    """A model of its own for the operators of one depth of a program."""

    def __init__(self, program, d):
        self.program, self.bodies, self.shared = program, {}, {}
        self.model = tfl.ModelT()
        self.model.version, self.model.operatorCodes = 3, program.graph.model.operatorCodes
        self.model.buffers, self.model.subgraphs, self.model.signatureDefs = [tfl.BufferT()], [], []
        self._add(d)

    def serialize(self):
        builder = _Builder(1 << 20)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        return bytes(builder.Output())

    def _add(self, d):
        needs, gives, number = self.program.needs(d), self.program.gives(d), len(self.model.subgraphs)
        self.model.subgraphs.append(None)  # the bodies of its operators come behind it
        self.model.subgraphs[number], places = self._subgraph(self.program.sub, self.program.operators[d], needs, gives)
        signature = tfl.SignatureDefT()
        signature.signatureKey, signature.subgraphIndex = "run", number
        signature.inputs, signature.outputs = ([_port(i, places[i]) for i in ports] for ports in (needs, gives))
        self.model.signatureDefs.append(signature)

    def _subgraph(self, sub, operators, inputs, outputs):
        """(a subgraph with these operators, the new number of every tensor)."""
        places, new = {}, tfl.SubGraphT()
        new.name, new.tensors, new.operators = b"", [], []

        def place(i):
            if i < 0:
                return -1
            if i not in places:
                places[i] = len(new.tensors)
                new.tensors.append(self._tensor(sub, i))
            return places[i]

        new.inputs = np.array([place(int(i)) for i in inputs], "i4")
        for op in operators:
            op = copy.copy(op)
            op.inputs, op.outputs = (np.array([place(int(i)) for i in ports], "i4") for ports in (op.inputs, op.outputs))
            if getattr(op.builtinOptions, "newShape", None) is not None:
                op.builtinOptions = copy.copy(op.builtinOptions)
                op.builtinOptions.newShape = np.array(self.program.resized(op.builtinOptions.newShape), "i4")
            if op.builtinOptions2 is not None:
                op.builtinOptions2 = copy.copy(op.builtinOptions2)
                op.builtinOptions2.name = b"the body of " + op.builtinOptions2.name  # odml.rms_norm and others run by their name here, and by their body in the runtime
                op.builtinOptions2.decompositionSubgraphIndex = self._body(op.builtinOptions2.decompositionSubgraphIndex)
            new.operators.append(op)
        new.outputs = np.array([place(int(i)) for i in outputs], "i4")
        return new, places

    def _body(self, index):
        """The number of the copy of a body, the graph that a composite operator stands for."""
        if index not in self.bodies:
            self.bodies[index] = len(self.model.subgraphs)
            self.model.subgraphs.append(None)
            sub = self.program.graph.model.subgraphs[index]
            self.model.subgraphs[self.bodies[index]], _ = self._subgraph(sub, sub.operators, sub.inputs, sub.outputs)
        return self.bodies[index]

    def _tensor(self, sub, i):
        old, new = sub.tensors[i], tfl.TensorT()
        new.name, new.type, new.hasRank, new.buffer = b"t%d" % i, old.type, old.hasRank, 0
        shape, data = [] if old.shape is None else [int(n) for n in old.shape], self.program.constant(sub, i)
        if data is None:
            shape = self.program.resized(shape)
        else:
            if old.type == TYPE.INT32 and data.size <= 32:  # a shape or a size that is spelled with the length of the cache
                data = np.array(self.program.resized(data.view("<i4")), "<i4").view("u1")
            new.buffer = self._buffer(data)
        new.shape = np.array(shape, "i4")
        return new

    def _buffer(self, data):
        key = data.tobytes()
        if key not in self.shared:
            self.shared[key] = len(self.model.buffers)
            buffer = tfl.BufferT()
            buffer.data = data
            self.model.buffers.append(buffer)
        return self.shared[key]


class _Builder(flatbuffers.Builder):
    """Constants must begin at multiples of 16; the generated code asks for 1."""

    def StartVector(self, size, count, alignment):
        return super().StartVector(size, count, 16 if size == 1 else alignment)


def _port(i, place):
    port = tfl.TensorMapT()
    port.name, port.tensorIndex = f"t{i}", place
    return port
