"""A router and its experts have one input from the layer and one result for it.

Walk back from the numbers and weights to the very tensor that moe reads.
Operators of other branches can occur anywhere in that order. A copy keeps
the order, edges and options, including those of the custom operator.
"""
from collections import defaultdict
from math import prod

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .errors import Refused
from .fields import content
from .graph import WEIGHT
from .moe import MOE, Projection, options
from .old_graph import BITS, constant
from .simulate import StandIn, gain, random, run
from .stored import StoredMatrix

PAIRS = tuple(part + "_" + kind for part in ("gate", "up", "down") for kind in ("codes", "scales"))
SMALL = 1 << 20


class Inside(StoredMatrix):
    """A constant of the graph. The codes and their scales are separate inputs."""

    inside = True
    scale_bits = block = 0

    @property
    def identity(self):
        # Two views of the same bytes may have different shapes.
        return self.at, self.tensor.place[1]

    def __init__(self, graph, t):
        if len(t.shape) == 2 and t.type == "INT8":
            super().__init__(graph, t)
            if self.block:
                raise Refused("Use a router with one scale per row.")
            return
        self.tensor, self.source = t, t.model.source
        self.bits = BITS[t.type]
        self.at, count, self.section = t.place
        self.shape = self._take(None, prod(t.shape[:-1])), t.shape[-1]
        if prod(self.shape) * self.bits != count * 8 or self.shape[-1] * self.bits % 8:
            raise Refused("The size of an expert weight does not fit its stored numbers.")


def branches(signature):
    graph = signature.graph
    found = [o for o in graph.operators if o.kind == MOE]
    if not found:
        return []
    makers = {t: o for o in graph.operators for t in o.outputs}
    readers = defaultdict(list)
    for o in graph.operators:
        for t in o.inputs:
            readers[t].append(o)
    return [Branch(graph, o, makers, readers) for o in found]


class Branch:
    def __init__(self, graph, moe, makers, readers):
        self.model, self.moe = graph.model, moe
        h, f, k, n = options(moe.attributes)
        if len(moe.inputs) != 10 or None in moe.inputs or len(moe.outputs) != 1:
            raise Refused("Give moe three pairs of codes and scales and one factor per expert.")
        x, w, ids, *pairs, factors = moe.inputs
        if len(x.shape) != 3 or x.shape[0] != 1 or x.shape[-1] != h or moe.outputs[0].shape != x.shape:
            raise Refused("Use experts that read and return the full hidden state.")
        if w.shape != (1, x.shape[1], k) or ids.shape != w.shape or ids.type != "INT32":
            raise Refused("The mixture-of-experts operator needs one routing weight and one INT32 index for each expert choice.")
        if any(t.type != "FLOAT32" for t in (x, w, factors, moe.outputs[0])) or factors.shape != (1, 1, 1, n):
            raise Refused("Use FLOAT32 for the hidden state, routing weights, expert factors and output, with one factor per expert.")
        self.weights = dict(zip(PAIRS, pairs, strict=True))
        for (rows, width), code, scale in zip(((f, h), (f, h), (h, f)), pairs[::2], pairs[1::2]):
            if code.shape != (rows, n, 1, width) or code.type.lower() != moe.attributes["weight_type"]:
                raise Refused("The expert codes do not fit the sizes and type given to moe.")
            if (len(scale.shape) != 4 or scale.shape[:-1] != code.shape[:-1] or scale.type not in ("FLOAT16", "FLOAT32")
                    or scale.shape[-1] < 1 or width % scale.shape[-1] or width // scale.shape[-1] not in (32, 128, width)):
                raise Refused("Give each expert one scale per row or per block of 32 or 128 numbers.")
            q = code.quantization
            if q and q.number(4, "B"):
                details, block = q.table(5), width // scale.shape[-1]
                if (q.number(4, "B") != 2 or not details or details.number(0) != scale.index or details.number(1) != -1
                        or details.number(2) != block or details.numbers(3).tolist() not in ([], [1, 1, 1, block])):
                    raise Refused("Each expert matrix must point to its own block scales.")
        if any(t in makers or t in graph.inputs for t in moe.inputs[3:]) or not constant(graph, factors):
            raise Refused("The expert codes, scales and factors must be constants.")
        if x not in makers or makers[x].kind not in ("odml.rms_norm", "MUL", "odml.layer_norm"):
            raise Refused("The experts must read the output of the norm of their layer.")
        wanted, own = {w, ids}, {moe}
        for o in reversed(graph.operators):
            if wanted.intersection(o.outputs):
                if o.body is not None or o.added or o is makers[x]:
                    raise Refused("The router must read only the norm given to moe and constants.")
                own.add(o)
                wanted.difference_update(o.outputs)
                wanted.update(t for t in o.inputs if t is not None and t is not x)
        self.operators = [o for o in graph.operators if o in own]
        products = [o for o in self.operators if o.kind == "FULLY_CONNECTED"]
        if len(products) != 1 or products[0].inputs[0] is not x or sum(o.kind == "TOPK_V2" for o in own) != 1:
            raise Refused("Use a router with one projection of the norm and one choice of the largest scores.")
        self.router = products[0]
        matrix = self.weights["router"] = self.router.inputs[1]
        if matrix.shape != (n, h) or matrix.type not in ("FLOAT32", "INT8") or matrix not in wanted:
            raise Refused("Give the router a float or signed byte matrix with one row per expert.")
        if any(not constant(graph, t) or t.place[1] > SMALL for t in wanted - {matrix}):
            raise Refused("Aside from its matrix and the shared normalized input, each router input must be a constant of at most 1 MiB.")
        for o in own - {moe}:
            for t in o.outputs:
                if t in graph.outputs or any(r not in own for r in readers[t]):
                    raise Refused("Another part of the graph reads a value inside the router.")
        self.inputs, self.outputs = [x], moe.outputs
        self.made = {id(t) for o in own for t in o.outputs} | {id(x)}
        self._sum(graph)

    def _sum(self, graph):
        """The result goes into the sum of the layer, sometimes through a change of shape or a split into two halves."""
        own = set(self.outputs)
        for o in graph.operators:
            if not own.intersection(o.inputs):
                continue
            other = [t for t in o.inputs if t not in own and not constant(graph, t)]
            if o.kind == "ADD" and other and not o.option(0, "b"):
                return
            if o.kind == "RESHAPE" or o.kind in ("MUL", "SUB", "ADD") and not other and not o.option(0, "b"):
                own.update(o.outputs)
        raise Refused("The result of moe must go into the sum of its layer.")

    def separate(self, rows, k):
        """A constant added before TOPK can be much larger than a sigmoid.
        Its rounding step alone can exceed the difference of two scores.
        Split the largest offsets between the two groups. Give each group
        room above the middle even after the sigmoid compresses the scores.
        """
        for o in self.operators:
            if o.kind != "ADD" or 2 * k > len(rows):
                continue
            for t in o.inputs:
                if t.place and t.type == "FLOAT32" and prod(t.shape) == len(rows):
                    order = np.argsort(-t.values().ravel(), kind="stable")
                    rows[order[2 * k:]] *= .04
                    rows[order[:2 * k:2]] = np.linspace(6, 10, k)
                    rows[order[1:2 * k:2]] = -np.linspace(6, 10, k)
                    return

    def plain(self, stand_in, x):
        """Decode is the reference for every prompt, one token at a time."""
        return np.vstack([run(self, [row.reshape(self.inputs[0].shape)], stand_in)[0].reshape(-1) for row in x])

    def copy(self, tables, g, x, prefix):
        graph = subgraph(tables, g.sub.name)
        known = {self.inputs[0]: x, None: -1}
        names = {t: WEIGHT + prefix + "expert_" + name for name, t in self.weights.items()}

        def take(t):
            if t not in known:
                stored = tfl.TensorT.InitFromObj(graph.Tensors(t.index))
                if stored.quantization and stored.quantization.detailsType:
                    if t not in self.moe.inputs[3:9:2]:
                        raise Refused("Only expert codes may have block scales inside a router.")
                    stored.quantization.details.scales = take(self.moe.inputs[self.moe.inputs.index(t) + 1])
                if stored.isVariable or stored.sparsity:
                    raise Refused("Use ordinary constant tensors for the router and experts.")
                index = known[t] = g.tensor(t.shape, stored.type, names.get(t))
                stored.name = g.sub.tensors[index].name
                stored.buffer = stored.externalBuffer = 0
                if id(t) not in self.made and t not in names:
                    stored.buffer = g.model.buffer(bytes(t.model.source.read(*t.place[:2])))
                g.sub.tensors[index] = stored
            return known[t]

        for o in self.operators:
            op = tfl.OperatorT.InitFromObj(graph.Operators(o.at))
            code = tfl.OperatorCodeT.InitFromObj(tables.model.OperatorCodes(op.opcodeIndex))
            if op.builtinOptions2 or op.largeCustomOptionsSize or np.any(op.mutatingVariableInputs) or op.intermediates is not None and len(op.intermediates):
                raise Refused("The router uses an operator with extra storage that this tool cannot copy.")
            key = code.customCode or max(code.builtinCode, code.deprecatedBuiltinCode), code.version
            if key not in g.model.codes:
                g.model.codes[key] = len(g.model.schema.operatorCodes)
                g.model.schema.operatorCodes.append(code)
            op.opcodeIndex, op.debugMetadataIndex = g.model.codes[key], -1
            op.inputs, op.outputs = list(map(take, o.inputs)), list(map(take, o.outputs))
            g.sub.operators.append(op)
        return known[self.outputs[0]]

    def description(self, tables, name):
        """Number values locally. Input order matters even for two equally shaped matrices."""
        graph = subgraph(tables, name)
        values = {self.inputs[0]: "norm", None: None} | {t: key for key, t in self.weights.items()}
        # A copied tensor keeps even its shape signature and quantization.
        # Branch already checked the link to the scales, whose index changes.
        def same(kind, field, value):
            if kind == "Tensor" and field == "shape" and value is None:  # a single number, with or without an empty shape
                return "<i4", b""
            return None if (kind, field) == ("BlockwiseQuantization", "scales") else value

        def tensor(t):
            if t is self.inputs[0]:
                return t.shape, t.type
            return content(graph.Tensors(t.index), same, omit=("name", "buffer", "externalBuffer"))

        result = []
        for i, o in enumerate(self.operators):
            op = graph.Operators(o.at)
            args = []
            for t in o.inputs:
                if t not in values:
                    values[t] = bytes(t.model.source.read(*t.place[:2]))
                args.append((values[t], tensor(t)) if t else None)
            values.update({t: (i, j) for j, t in enumerate(o.outputs)})
            code = tables.model.OperatorCodes(op.OpcodeIndex())
            result.append((o.kind, code.Version(), args, list(map(tensor, o.outputs)),
                           content(op, omit=("inputs", "outputs", "opcodeIndex", "debugMetadataIndex"))))
        return result


def subgraph(tables, name):
    return tables.model.Subgraphs(tables.signatures[name].SubgraphIndex())


class Experts:
    def __init__(self, model, tables, config):
        self.tables, self.parts, self.matrices, self.last = tables, {}, {}, config.layers - 1
        self.layers, self.gated = config.expert_layers, config.gated_shared
        for name in ["decode", *sorted(set(model.signature_names) - {"decode"})]:
            call = model.signature(name)
            parts = branches(call)
            layers = [i for i in self.layers if i < config.layers - 1 or "logits" in call.outputs or len(parts) == len(self.layers)]
            if len(parts) != len(layers):
                raise Refused(f"The graph {name} does not have the expert layers of decode.")
            self.parts[name] = dict(zip(layers, parts))
            for i, part in self.parts[name].items():
                original = self.parts["decode"][i]
                if part.moe.attributes != original.moe.attributes or not np.array_equal(part.moe.inputs[-1].values(), original.moe.inputs[-1].values()):
                    raise Refused(f"The options or factors of moe in layer {i} of {name} differ from decode.")
                for key, t in part.weights.items():
                    if not constant(call.graph, t) or t.place != original.weights[key].place or t.type != original.weights[key].type or t.shape != original.weights[key].shape:
                        raise Refused(f"The graph {name} must use the {key} of expert layer {i} of decode.")
                    if name == "decode":
                        self.matrices[f"{i}.expert_{key}"] = Inside(call.graph, t)
                    elif key == "router" and t.type == "INT8":
                        m = Inside(call.graph, t)
                        other = self.matrices[f"{i}.expert_router"]
                        if bytes(m.scales(0, m.shape[0])) != bytes(other.scales(0, m.shape[0])):
                            raise Refused("A prompt router must use the same scales as decode.")

    def stand_ins(self, weights):
        for name, m in self.matrices.items():
            layer = int(name.split(".")[0])
            part = self.parts["decode"][layer]
            if name.endswith("_codes"):
                h, f, _, _ = options(part.moe.attributes)
                value = Projection(name, m.tensor.shape, min(f // 2, h) if layer in self.gated else 0)
            elif name.endswith("_scales"):
                value = gain(name, (m.tensor.shape[1], m.tensor.shape[-1]))
            else:
                # A random direction with distinct row gains and a gap at either
                # cutoff. Rounding to half precision can change the last few bits
                # of every score, and must not replace a whole expert by chance.
                k = part.moe.attributes["num_active_experts"]
                n = m.shape[0]
                value = StandIn(name, m.shape)
                rows = np.linspace(-1., 1., n)
                rows[:k] -= .5
                rows[-k:] += .5
                value.rows = rows[random(name, n).argsort(), None]
                part.separate(value.rows[:, 0], k)
                value.columns = value.columns[:, :1]
            weights.made[weights.same[name]] = value

        # In the rows unique to each expert use the router direction for
        # the gate. Both groups then approach zero at a change of sign.
        profiles = {}
        for i in self.layers:
            prefix = f"{i}.expert_"
            router, gate, scales = (weights.made[weights.same[prefix + key]]
                                    for key in ("router", "gate_codes", "gate_scales"))
            if id(scales) not in profiles:
                blocks = profiles[id(scales)] = gain(prefix + "blocks", scales.shape[1])
                scales[:] = scales.mean(axis=1, keepdims=True) * blocks
            blocks = profiles[id(scales)]
            direction = router.columns / np.repeat(blocks, len(router.columns) // len(blocks))[:, None]
            gate.base.columns = direction  # one dot product, broadcast over the coefficients

    def compare(self, model, tables, named=False):
        for name, parts in self.parts.items():
            found = branches(model.signature(name))
            # A prompt that stops at the cache has no use for the last feed-forward part.
            expected = list(parts.items())
            if name != "decode" and "logits" not in model.signature(name).outputs and self.last in parts and len(found) + 1 == len(expected):
                expected = expected[:-1]
            if len(found) != len(expected):
                raise Refused(f"The number of expert layers changed in {name}.")
            for (i, old), new in zip(expected, found):
                if named and any(t.name != WEIGHT + f"{i}.expert_{key}" for key, t in new.weights.items()):
                    raise Refused(f"The expert weights of layer {i} changed places in {name}.")
                if old.description(self.tables, name) != new.description(tables, name):
                    raise Refused(f"The router or moe of layer {i} changed in {name}.")

