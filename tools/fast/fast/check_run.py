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

from .check_experts import project
from .check_file import TYPE, Refused, dense_gates, follows_positions
from .check_ties import boundaries

AT_ONCE = 512  # so many rows of a matrix a thread unpacks and multiplies at once
HISTORY = ("kv_cache_c_", "kv_cache_lc_", "kv_cache_mc_")
RUNNING = ("kv_cache_r_", "kv_cache_lr_", "kv_cache_mr_")


class Product:
    """A matrix at work: y = x W^T + bias, or the rows of a table."""

    def __init__(self, program, op):
        tensors = program.sub.tensors
        self.matrix, self.table = program.graph.matrix(program.sub, op), program.graph.name(op) == "EMBEDDING_LOOKUP"
        self.source, self.target = int(op.inputs[0]), int(op.outputs[0])
        self.router = program.routers.get(self.target)
        path = program.gates.get(id(op))
        self.packed_gate = None
        self.gate = None
        if path:
            layer = program.mixtures[path.moe.outputs[0]]
            self.gate = layer, self.matrix.rows - 4 if self.router is not None else 0
            if path.inside and self.router is None:
                self.packed_gate = layer, path.moe.inputs[0]
        self.key = self.matrix.identity  # the same matrix in another graph of the file has the same key
        self.shape = [int(n) for n in tensors[self.target].shape]
        self.relu = self.target in program.graph.repeated(program.signature) or getattr(op.builtinOptions, "fusedActivationFunction", 0) == 1
        if getattr(op.builtinOptions, "fusedActivationFunction", 0) and not self.relu:
            raise Refused(f"{program.graph.file.path}: a product with an activation of its own; these checks do not know that.")


class Program:
    """One signature cut at its products. `slots` counts usable positions, excluding any draft block."""

    def __init__(self, graph, signature, slots=None):
        self.graph, self.signature, self.sub = graph, signature, graph.subgraph(signature)
        self.inputs, self.outputs = graph.ports(signature)
        self.routers, self.mixtures = boundaries(self)
        self.gates = dense_gates(graph, self.sub, check_input=False, joined=True) if self.mixtures else {}
        self.spelled = int(self.sub.tensors[self.inputs["mask"]].shape[-1]) if "mask" in self.inputs else -1
        self.slots = slots or self.spelled
        layout = graph.cache_layout
        self.capacities = {self.outputs[n]: self.resized([length])[0] for n, length in layout.lengths.items()}
        self.blocks = {self.outputs[n]: rows for n, rows in layout.blocks.items()} if signature == "verify" else {}
        self.count = int(np.prod(self.sub.tensors[self.inputs["input_pos"]].shape)) if "input_pos" in self.inputs else 0
        # For an open convolution keep the concatenation too: it shows every row that passed through the short state.
        self.histories = {name: int(op.outputs[0]) for name, i in self.inputs.items() if name.startswith(HISTORY)
                          for op in self.sub.operators if graph.name(op) == "CONCATENATION" and op.inputs[0] == i}
        self._sort()
        self.ready = None, None  # a depth, and the interpreter for it
        self._needed, self.input_names = {}, {i: name for name, i in self.inputs.items()}

    def empty_token(self):
        """The token by which the graph knows an empty place of a prompt, or None where it goes by something else."""
        numbers = [self.graph.constant(self.sub.tensors[op.inputs[1]]) for op in self.sub.operators
                   if self.graph.name(op) == "NOT_EQUAL" and op.inputs[0] == self.inputs.get("tokens")]
        return int(numbers[0].item()) if numbers else None

    def _steps(self, depth):
        """Return the steps in file order and leave the depth of every result in depth."""
        steps = []
        for op in getattr(self.sub, "execution", self.sub.operators):
            d = max((depth[int(i)] for i in op.inputs if int(i) in depth), default=0)
            product = self.graph.name(op) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP") and self.has_matrix(op)
            steps.append((op, d, product))
            depth.update({int(i): d + int(product) for i in op.outputs})
        return steps

    def _sort(self):
        """Gives every operator its depth: how many products lie one behind the other before it. Operators of one depth run together,
        then the products of that depth. Tokens and vectors differ by one lookup, so that all graphs of a file count alike."""
        depth = {i: 0 for i in self.inputs.values()} | ({self.inputs["embeddings"]: 1} if "embeddings" in self.inputs else {})
        if self.histories:
            # Questions run one depth at a time. A short prompt can take slices directly from the old state.
            # They must wait until the preceding prompt has written that layer, just as the concatenation does.
            ready = depth.copy()
            self._steps(ready)
            depth.update({self.inputs[name]: ready[i] for name, i in self.histories.items()})
            # A reshape of the running state can stand far ahead of the layer that updates it.
            for name, i in self.histories.items():
                state = name.replace("c_", "r_")
                if state in self.inputs:
                    depth[self.inputs[state]] = ready[i]
        operators, products, attentions = defaultdict(list), defaultdict(list), defaultdict(list)
        for op, d, product in self._steps(depth):
            if product:
                products[d].append(Product(self, op))
            else:
                operators[d].append(op)
                if self.graph.name(op) == "odml.sdpa_transposed":
                    attentions[d].append((op, bool(attributes(op).get("is_causal"))))
        read = {int(i) for some in operators.values() for op in some for i in op.inputs}  # a product widens its matrix by itself
        operators[0] = [op for op in operators[0] if self.graph.name(op) != "DEQUANTIZE" or int(op.outputs[0]) in read]
        self.attentions = attentions
        self.bodies = {}
        for op in self.sub.operators:
            if self.graph.name(op) == "odml.gated_delta_block":
                body = self.graph.model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex]
                if any(self.graph.name(step) == "CUSTOM" for step in body.operators):
                    self.bodies[id(op)] = body
        self.custom = {d for d, group in operators.items()
                       if any(id(op) in self.bodies or self.graph.name(op) in ("CUSTOM", "gated_delta_update") for op in group)}
        self.sums = {}
        if any(n.startswith("kv_cache_mr_") for n in self.inputs):
            for d, group in operators.items():
                self._large_products(d, group)
        self.products, self.operators, self.depths = products, operators, max([*products, *operators]) + 1
        self.last_use = {}
        for d in range(self.depths):
            self.last_use.update({int(i): d for op in operators[d] for i in op.inputs})
            self.last_use.update({p.source: max(d, self.last_use.get(p.source, 0)) for p in products[d]})
        # A copied draft uses the same four-column layout as a picture counter,
        # but writes token digits even in text-only calls.
        beside = self.graph.counter(self.signature)
        if beside and getattr(self.graph.file, "copied", False):
            beside = set()
        self.cache_writes = {name: depth[i] for name, i in self.outputs.items() if name.startswith("kv_cache_") and name not in beside}
        self.counted = [self.outputs[name] for name in beside]
        # The answer window reads the marker keys. Picture counters read only values.
        self.markers = {op.inputs[1] for op in self.sub.operators if self.graph.name(op) == "odml.runtime_bmm"
                        and op.inputs[1] in self.counted and not attributes(op).get("is_src")}
        self.document_mask = bool(self.markers)
        # The comparison needs the original state as well as the rows that were written.
        cache_inputs = {self.inputs[name]: d for name, d in self.cache_writes.items()}
        for i, d in cache_inputs.items():
            self.last_use[i] = max(d, self.last_use.get(i, -1))
        self.cache_in_step = all(cache_inputs.get(i, d) == d for d, group in operators.items() for op in group for i in op.inputs)

    def _large_products(self, d, group):
        """Granite spells a batch product as a broadcast multiply and a sum.
        A copy of that intermediate for every prompt would take tens of GB."""
        made = {i: op for op in group for i in op.outputs}
        for total in group[:]:
            if self.graph.name(total) != "SUM" or getattr(total.builtinOptions, "keepDims", False):
                continue
            i = total.inputs[0]
            op = made.get(i)
            shape = self.sub.tensors[i].shape
            if op is None or self.graph.name(op) != "MUL" or len(shape) != 6 or np.prod(shape) < 1 << 22:
                continue
            if getattr(op.builtinOptions, "fusedActivationFunction", 0) or i in self.sub.outputs or sum(i in step.inputs for step in self.sub.operators) != 1:
                continue
            axes = self.graph.constant(self.sub.tensors[total.inputs[1]])
            if axes is None or axes.size != 1:
                continue
            product = copy.copy(op)
            product.outputs = total.outputs
            group[group.index(op)] = product
            self.sums[id(product)] = int(axes.item()), total.outputs[0]
            self.custom.add(d)
            group.remove(total)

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
            if follows_positions(self.graph, self.sub, op, positions):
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
        if d not in self._needed:
            made = {int(i) for op in self.operators[d] for i in op.outputs}
            read = dict.fromkeys(int(i) for op in self.operators[d] for i in op.inputs if i >= 0 and i not in made)
            self._needed[d] = [i for i in read if self.constant(self.sub, i) is None]
        return self._needed[d]

    def gives(self, d):
        """The tensors that something else needs."""
        ends = set(self.outputs.values()) | set(self.histories.values()) | {p.source for p in self.products[d]}
        ends.update(self.mixtures)  # compare the mixture before it goes into the residual sum
        ends |= {int(i) for op, _ in self.attentions[d] for i in op.inputs[:4]}  # for check_limits
        ends |= {int(op.inputs[1]) for op in self.operators[d] if self.graph.name(op) == "odml.gated_delta_block"}
        ends |= {int(op.inputs[0]) for op in self.operators[d] if self.graph.name(op) == "odml.short_conv_step"}  # its rows go into the state
        return [int(i) for op in self.operators[d] for i in op.outputs if self.last_use.get(int(i), -1) > d or i in ends]

    def model_content(self, d):
        return _Copy(self, d).serialize()

    def run(self, d, values, threads):
        """{tensor: value} of what the operators of a depth give."""
        if not self.operators[d]:
            return {}
        if d in self.custom:
            return self.custom_layer(d, values, threads)
        if self.ready[0] != d:  # only one at a time: the memory of all of them together would be that of a much larger model
            interpreter = Interpreter(model_content=self.model_content(d), num_threads=threads)
            self.ready = d, interpreter.get_signature_runner("run")
        out = self.ready[1](**{f"t{i}": values[i] for i in self.needs(d)})
        return self.uncounted({int(name[1:]): value for name, value in out.items()})

    def uncounted(self, made):
        """The questions of these checks are texts: no token of theirs may be counted as one of a picture."""
        for i in self.markers.intersection(made):
            rows = made[i].reshape(-1, 4)
            marked = rows[rows.any(axis=1)]
            if marked.shape != (1, 4) or not np.all(marked == 1):
                raise ValueError("the decode call must mark one slot")
        if any(made[i].any() for i in self.counted if i in made and i not in self.markers):
            raise ValueError("a token of a text moves the positions behind it")
        return made

    def custom_layer(self, d, values, threads, packed=None, compare_cache=None):
        """Run custom updates and mixtures by their definitions, keeping
        the operators on either side in the interpreter."""
        if self.ready[0] != d:
            self.ready = d, {}  # reuse the interpreters of this depth across questions
        return self.uncounted(self._parts(self.operators[d], self.gives(d), values.copy(), threads, packed, compare_cache))

    def _parts(self, ops, ends, have, threads, packed=None, compare_cache=None):
        from . import check_experts, gated_delta
        from .check_kernels import _run

        cuts = {"CUSTOM"} if packed is None else {"CUSTOM", "DEPTHWISE_CONV_2D", "odml.short_conv_step"}
        cuts.add("gated_delta_update")
        if compare_cache:
            cuts.add("odml.cache_update")
        while ops:
            at = next((i for i, op in enumerate(ops) if id(op) in self.bodies or id(op) in self.sums or self.graph.name(op) in cuts), len(ops))
            part, ops = ops[:at], ops[at:]
            wanted = set(ends) | {i for op in ops for i in op.inputs}
            result = [int(i) for op in part for i in op.outputs if i in wanted]
            have.update(zip(result, _run(self, part, result, have, threads, self.ready[1]), strict=True))
            if ops:
                op, ops = ops[0], ops[1:]
                if compare_cache and self.graph.name(op) == "odml.cache_update":
                    outputs = _run(self, [op], list(op.outputs), have, threads, self.ready[1])
                    compare_cache(op, have, outputs)
                    have.update(zip(op.outputs, outputs))
                    continue
                if id(op) in self.sums:
                    axis, result = self.sums[id(op)]
                    have[result] = sum_product(*(have[i] for i in op.inputs), axis)
                    continue
                if id(op) in self.bodies:
                    have.update(self._block(op, have, threads))
                    continue
                if self.graph.name(op) == "odml.short_conv_step":
                    packed.convolution(self, op, have)
                    continue
                if self.graph.name(op) == "DEPTHWISE_CONV_2D":
                    have[op.outputs[0]] = packed.depthwise(self, op, have[op.inputs[0]])
                    continue
                if check_experts.is_moe(self.graph, op):
                    have[op.outputs[0]] = check_experts.compute(self, op, have, threads)
                    continue
                options = flexbuffers.Loads(op.customOptions.tobytes()) if op.customOptions is not None and len(op.customOptions) else {}
                custom = self.graph.model.operatorCodes[op.opcodeIndex].customCode
                plain = custom == b"gated_delta_update" and options.items() <= gated_delta.PLAIN.items()
                if self.graph.name(op) != "gated_delta_update" and not plain:
                    raise Refused("These checks need the ordinary token-by-token gated delta update.")
                update = gated_delta.custom_update if packed is None else packed.update
                out = update(op, *(have[i] if i in have else self.graph.constant(self.sub.tensors[i]) for i in op.inputs))
                have.update(zip(op.outputs, (x.astype("f4") for x in out), strict=True))
        return {i: have[i] for i in ends}

    def _block(self, op, have, threads):
        """The old file may put the update inside the block. Run the actual body, including both branches of the decay."""
        inner = copy.copy(self)
        body = inner.sub = self.bodies[id(op)]
        given = {}
        for i, j in zip(op.inputs, body.inputs, strict=True):
            tensor = self.sub.tensors[i]
            given[j] = have[i] if i in have else self.graph.constant(tensor).reshape(tensor.shape)
        found = inner._parts(body.operators, body.outputs, given, threads)
        return dict(zip(op.outputs, (found[j] for j in body.outputs), strict=True))


def sum_product(a, b, axis):
    """sum(a * b, axis) as a batch of dot products, with no outer product in memory."""
    shape = np.broadcast_shapes(a.shape, b.shape)
    axis %= len(shape)
    if a.ndim != b.ndim or a.shape[axis] != b.shape[axis]:
        keys = list(range(len(shape)))
        return np.einsum(np.broadcast_to(a, shape), keys, np.broadcast_to(b, shape), keys, keys[:axis] + keys[axis+1:])
    axes = [i for i in range(a.ndim) if i != axis]
    batch = [i for i in axes if a.shape[i] == b.shape[i]]
    left = [i for i in axes if a.shape[i] > b.shape[i]]
    right = [i for i in axes if a.shape[i] < b.shape[i]]
    sizes = [shape[i] for i in batch]
    x = a.transpose(batch + left + [axis] + right).reshape(*sizes, -1, shape[axis])
    y = b.transpose(batch + [axis] + right + left).reshape(*sizes, shape[axis], -1)
    order = batch + left + right
    return (x @ y).reshape([shape[i] for i in order]).transpose([order.index(i) for i in axes])


def attributes(op):
    """What a composite operator is told, as a dictionary."""
    data = getattr(op.builtinOptions2, "compositeAttributes", None)
    return {} if data is None or not len(data) else flexbuffers.Loads(np.asarray(data, "u1").tobytes())


def multiply(matrix, x, pool, router=False):
    """x W^T + bias in 32-bit floats, for rows x. Every thread unpacks some rows of W and multiplies with them at once."""
    x = x.reshape(-1, matrix.columns)
    y = np.empty((len(x), matrix.rows), "f4")

    def some(start):
        weights = matrix.floats(start, start + AT_ONCE)
        # Zero padding of a dense gate must not change the summation order of its one score.
        if not router and matrix.rows == 4 and not weights[1:].any():
            y[:, :1] = x @ weights[:1].T
            y[:, 1:] = 0
        else:
            y[:, start : start + AT_ONCE] = project(x, weights) if router else x @ weights.T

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
            filters = [1] if self.program.graph.name(op) == "DEPTHWISE_CONV_2D" and sub.tensors[op.inputs[1]].type == TYPE.INT8 else []
            wide = [self._widened(sub, int(op.inputs[n])) for n in filters]
            op.inputs, op.outputs = (np.array([place(int(i)) for i in ports], "i4") for ports in (np.delete(op.inputs, filters), op.outputs))
            if wide:
                op.inputs = np.insert(op.inputs, 1, len(new.tensors))
                new.tensors += wide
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
        if old.type == TYPE.INT8:
            new.quantization = old.quantization
        shape, data = [] if old.shape is None else [int(n) for n in old.shape], self.program.constant(sub, i)
        if data is None:
            shape = self.program.resized(shape)
        else:
            if old.type == TYPE.INT32 and data.size <= 32:  # a shape or a size that is spelled with the length of the cache
                data = np.array(self.program.resized(data.view("<i4")), "<i4").view("u1")
            if (opened := self.program.resized(shape)) != shape:  # the runtime cuts such a constant with the cache and keeps its front (LiteRT, magic_number_utils.cc)
                data, shape = data[: data.size * int(np.prod(opened)) // int(np.prod(shape))], opened
            new.buffer = self._buffer(data)
        new.shape = np.array(shape, "i4")
        if old.shapeSignature is not None and np.any(np.asarray(old.shapeSignature) < 0):  # a length that only a run knows, such as the used part of a cache
            new.shapeSignature = np.array([-1 if known < 0 else n for known, n in zip(old.shapeSignature, shape, strict=True)], "i4")
        return new

    def _widened(self, sub, i):
        """A convolution filter in 8 bits as floating point. With the 8 bits the interpreter would round the numbers that go through the filter to 8 bits as
        well. These checks leave that out for a matrix too, because no other backend does it."""
        new, q = self._tensor(sub, i), sub.tensors[i].quantization
        codes = self.program.constant(sub, i).view("i1").reshape(sub.tensors[i].shape)
        numbers = codes * q.scale.reshape([-1 if axis == q.quantizedDimension else 1 for axis in range(codes.ndim)])
        new.type, new.quantization, new.buffer = TYPE.FLOAT32, None, self._buffer(numbers.astype("<f4").reshape(-1).view("u1"))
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
