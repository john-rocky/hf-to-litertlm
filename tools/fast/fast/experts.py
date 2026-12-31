"""A router and its experts have one input from the layer and one result for it.

Walk back from the numbers and weights to the very tensor that moe reads.
Operators of other branches can occur anywhere in that order. A copy keeps
the order, edges and options, including those of the custom operator.
"""
from collections import defaultdict
from copy import copy
from math import prod

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .errors import Refused
from .fields import content
from .graph import WEIGHT
from .record import scheduled_layers
from .moe import MOE, Projection, options
from .old_graph import BITS, constant
from .simulate import StandIn, gain, number_type, random, run
from .squared_relu import LABEL, recover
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
    return [Branch(signature, o, makers, readers) for o in found]


class Branch:
    def __init__(self, signature, moe, makers, readers):
        graph, self.name = signature.graph, signature.name
        self.model, self.moe = graph.model, moe
        h, f, k, n = options(moe.attributes)
        if len(moe.inputs) != 10 or None in moe.inputs or len(moe.outputs) != 1:
            raise Refused("Give moe three pairs of codes and scales and one factor per expert.")
        x, w, ids, *pairs, factors = moe.inputs
        # The router and its sum meet the 32-bit sides of the casts.
        if x.type == moe.outputs[0].type == "FLOAT16":
            before, after = makers.get(x), readers[moe.outputs[0]]
            if not before or before.kind != "CAST" or len(after) != 1 or after[0].kind != "CAST":
                raise Refused("Put one CAST on either side of moe.")
            x = before.inputs[0]
            outputs = after[0].outputs
        else:
            outputs = moe.outputs
        if len(x.shape) != 3 or x.shape[0] != 1 or x.shape[-1] != h or moe.outputs[0].shape != x.shape:
            raise Refused("Use experts that read and return the full hidden state.")
        if w.shape != (1, x.shape[1], k) or ids.shape != w.shape or ids.type != "INT32":
            raise Refused("The mixture-of-experts operator needs one routing weight and one INT32 index for each expert choice.")
        if any(t.type != "FLOAT32" for t in (x, w, factors, outputs[0])) or factors.shape != (1, 1, 1, n):
            raise Refused("Use FLOAT32 for the hidden state, routing weights, expert factors and output, with one factor per expert.")
        self.weights = dict(zip(PAIRS, pairs, strict=True))
        tied = pairs[0] is pairs[2]
        if tied:
            del self.weights["gate_codes"]
            if pairs[1].shape != pairs[3].shape:
                raise Refused("Use the same block size for both scale tables of shared expert codes.")
        for (rows, width), code, scale in zip(((f, h), (f, h), (h, f)), pairs[::2], pairs[1::2]):
            if code.shape != (rows, n, 1, width) or code.type.lower() != moe.attributes["weight_type"]:
                raise Refused("The expert codes do not fit the sizes and type given to moe.")
            if (len(scale.shape) != 4 or scale.shape[:-1] != code.shape[:-1] or scale.type not in ("FLOAT16", "FLOAT32")
                    or scale.shape[-1] < 1 or width % scale.shape[-1] or width // scale.shape[-1] not in (32, 64, 128, width)):
                raise Refused("Give each expert one scale per row or per block of 32, 64 or 128 numbers.")
            q = code.quantization
            if q and q.number(4, "B"):
                details, block = q.table(5), width // scale.shape[-1]
                # Codes used twice have just one link, to the first of the two scale tables.
                linked = pairs[1] if tied and code is pairs[0] else scale
                if (q.number(4, "B") != 2 or not details or details.number(0) != linked.index or details.number(1) != -1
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
        self.inside = 0
        self.shared_gate = gate = None
        if ids in makers and makers[ids].kind == "CONCATENATION":
            joined = makers[ids]
            if (len(joined.inputs) != 2 or joined.option(0) not in (2, -1) or w not in makers or makers[w].kind != "CONCATENATION"
                    or makers[w].option(0) not in (2, -1)):
                raise Refused("Append the dense pieces to both the numbers and the shares of the chosen experts.")
            chosen, pieces = joined.inputs
            source = chosen
            cut = makers.get(source)
            if cut and cut.kind == "SLICE":
                source, start, size = cut.inputs
                if (not constant(graph, start) or not constant(graph, size) or np.any(start.values())
                        or not np.array_equal(size.values(), chosen.shape) or source.shape[:-1] != chosen.shape[:-1]
                        or source.shape[-1] != chosen.shape[-1] + (-chosen.shape[-1] % 4)):
                    raise Refused("Keep the first routed indices of each token.")
            if source not in makers or makers[source].kind != "TOPK_V2" or source is not makers[source].outputs[1] or len(chosen.shape) != 3:
                raise Refused("Choose the routed experts with TOPK before appending the dense pieces.")
            self.inside = count = k - chosen.shape[-1]
            n -= count
            if (not 0 < count < k or count > 4 or not constant(graph, pieces) or pieces.shape != (*ids.shape[:-1], count)
                    or pieces.type != "INT32" or pieces.place[1] > SMALL or not np.all(pieces.values() == np.arange(n, n + count))):
                raise Refused("Number the dense pieces in order after the routed experts for every token.")
            if len(products) == 2:
                self.shared_gate = products.pop()
                gate = self.shared_gate.inputs[1]
                if self.shared_gate.inputs[0] is not x or gate not in wanted or gate in graph.inputs or gate.shape != (1, h) or gate.type != "FLOAT32":
                    raise Refused("Give the dense part one gate that reads the same norm as the router.")
        if len(products) != 1 or products[0].inputs[0] is not x or sum(o.kind == "TOPK_V2" for o in own) != 1:
            if makers[x].kind == "MUL" and any(o.inputs[0] in makers[x].inputs for o in products):
                raise Refused("The experts read a scaled input that the router does not. Keep the original file or use an export with the same normalized input for both.")
            raise Refused(f"Use one FULLY_CONNECTED projection and one TOPK_V2 choice in the router of {self.name}.")
        self.router = products[0]
        matrix = self.weights["router"] = self.router.inputs[1]
        if matrix.shape != (n, h) or matrix.type not in ("FLOAT32", "INT8") or matrix not in wanted:
            raise Refused("Give the router a float or signed byte matrix with one row per expert.")
        if self.inside and matrix.place is not None:
            if (len(makers[w].inputs) < 2 or any(o.option(1, "b") for o in (joined, makers[w]))
                    or makers[source].inputs[0].shape != (*ids.shape[:-1], n) or chosen.shape[:-1] != ids.shape[:-1]):
                raise Refused("Append the dense numbers and shares after the choices without changing them.")
            shares, *extra = makers[w].inputs
            valid = shares.shape == chosen.shape and shares.type == "FLOAT32"
            if gate is None:
                valid &= (len(extra) == 1 and extra[0].shape == pieces.shape and extra[0].type == "FLOAT32"
                          and constant(graph, extra[0]) and np.all(extra[0].values() == 1))
            else:
                sigmoid = makers.get(extra[0])
                valid &= (extra == [extra[0]] * count and sigmoid is not None and sigmoid.kind == "LOGISTIC"
                          and sigmoid.inputs == self.shared_gate.outputs and extra[0].shape == (*w.shape[:-1], 1)
                          and extra[0].type == "FLOAT32" and not self.shared_gate.option(0, "b")
                          and not any(self.shared_gate.inputs[2:]))
            if not valid:
                raise Refused("Give every dense piece the sigmoid of its layer's gate or one when there is no gate.")
        # Keep the correction in the byte comparison, even though it only affects the ranking.
        self.makers = makers
        self.top = next(o for o in own if o.kind == "TOPK_V2")
        self.routed = (makers[w].inputs[0], chosen) if self.inside else (w, ids)
        rank = makers.get(self.source(self.top.inputs[0]))
        if rank and rank.kind == "ADD" and len(rank.inputs) == 2:
            _, correction = self.operands(rank)
            if correction in wanted and prod(correction.shape) == n and correction.type == "FLOAT32":
                self.weights["bias"] = correction
        # Before packing, the writer names the correction.
        pending = {t for o in own if o.kind == "ADD" for t in o.inputs if t in wanted and matrix.place is None and t.place is None
                   and t not in graph.inputs and n * 4 <= SMALL
                   and t.name == matrix.name.removesuffix("router") + "bias" and matrix.name.startswith(WEIGHT)
                   and matrix.name.endswith(".expert_router") and prod(t.shape) == n and t.type == "FLOAT32"}
        if gate and gate.place is None and matrix.place is None and gate.name == matrix.name.removesuffix("expert_router") + "shared_gate":
            pending.add(gate)
        if any(not constant(graph, t) or t.place[1] > SMALL for t in wanted - {matrix} - pending):
            raise Refused("Aside from its matrix and the shared normalized input, each router input must be a constant of at most 1 MiB.")
        for o in own - {moe}:
            for t in o.outputs:
                if t in graph.outputs or any(r not in own for r in readers[t]):
                    raise Refused("Another part of the graph reads a value inside the router.")
        self.inputs, self.outputs = [x], outputs
        self.made = {id(t) for o in own for t in o.outputs} | {id(x)}
        self.made.update(map(id, outputs))
        self._sum(graph)

    def source(self, t):
        """Pass through changes of shape and casts that preserve the kind of number."""
        while (op := self.makers.get(t)) and op.kind in ("RESHAPE", "SQUEEZE", "EXPAND_DIMS", "CAST"):
            x = op.inputs[0]
            if op.kind == "CAST" and number_type(x) != number_type(t):
                break
            if any(a in self.makers for a in op.inputs[1:]):
                raise Refused(f"Use a constant shape for {op.kind} in the router of {self.name}.")
            t = x
        return t

    def operands(self, op):
        """The computed input first, the constant second."""
        x, y = map(self.source, op.inputs)
        return (x, y) if x in self.makers else (y, x)

    def scale(self):
        """The last operation on the routed shares and their optional multiplier."""
        product = self.makers.get(self.source(self.routed[0]))
        if product and product.kind == "MUL":
            x, factor = self.operands(product)
            if factor.place and factor not in self.makers and prod(factor.shape) == 1 and factor.type == "FLOAT32":
                total = float(factor.values().item())
                if not 0 < total < np.inf:
                    raise Refused(f"Use a positive finite scale for MUL in the router of {self.name}.")
                return self.makers.get(x), total
        return product, None

    def nemotron(self, layer):
        if not self.second:
            raise Refused(f"Use the expert result as the second input of the sum in block {layer}.")
        name = f"{layer}.expert_bias"
        bias = self.weights.get("bias")
        if bias is None or bias.name not in (name, WEIGHT + name):
            raise Refused(f"Check the ADD of the router correction in block {layer} of {self.name}.")

    def _sum(self, graph):
        """The result goes into the sum of the layer, sometimes through a change of shape or a split into two halves."""
        own = set(self.outputs)
        for o in graph.operators:
            if not own.intersection(o.inputs):
                continue
            other = [t for t in o.inputs if t not in own and not constant(graph, t)]
            if o.kind == "ADD" and other and not o.option(0, "b"):
                self.second = o.inputs[1] in own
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
        branch = self
        if self.moe.inputs[0] is not self.inputs[0]:
            # Run the reference on the same full-width edges as the copier.
            branch, op = copy(self), copy(self.moe)
            op.inputs, op.outputs = [self.inputs[0], *op.inputs[1:]], self.outputs
            branch.operators = [*self.operators[:-1], op]
        return np.vstack([run(branch, [row.reshape(self.inputs[0].shape)], stand_in)[0].reshape(-1) for row in x])

    def short(self, tables, call, layer, x):
        """Rebuild scheduled routing with the stored router's INT8 scales."""
        from .moe_layer import write

        y = write(call, layer, x)
        g = call.g
        index = g.weights[f"{layer}.expert_router"]
        router = self.weights["router"]
        old = subgraph(tables, "decode").Tensors(router.index)
        new = g.sub.tensors[index]
        new.type = g.types[index] = old.Type()
        new.quantization = tfl.QuantizationParametersT.InitFromObj(old.Quantization())
        return y

    def copy(self, tables, g, x, prefix):
        graph = subgraph(tables, g.sub.name)
        known = {self.inputs[0]: x, None: -1}
        names = {t: WEIGHT + prefix + "expert_" + name for name, t in self.weights.items()}

        if self.moe.inputs[-1].name.startswith(LABEL):
            names[self.moe.inputs[-1]] = self.moe.inputs[-1].name
        if self.shared_gate:
            names[self.shared_gate.inputs[1]] = WEIGHT + prefix + "shared_gate"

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
            inputs, outputs = ([self.inputs[0], *o.inputs[1:]], self.outputs) if o is self.moe else (o.inputs, o.outputs)
            op.inputs, op.outputs = list(map(take, inputs)), list(map(take, outputs))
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
            for t in ([self.inputs[0], *o.inputs[1:]] if o is self.moe else o.inputs):
                if t not in values:
                    values[t] = bytes(t.model.source.read(*t.place[:2]))
                args.append((values[t], tensor(t)) if t else None)
            values.update({t: (i, j) for j, t in enumerate(o.outputs)})
            code = tables.model.OperatorCodes(op.OpcodeIndex())
            result.append((o.kind, code.Version(), args, list(map(tensor, self.outputs if o is self.moe else o.outputs)),
                           content(op, omit=("inputs", "outputs", "opcodeIndex", "debugMetadataIndex"))))
        return result


def subgraph(tables, name):
    return tables.model.Subgraphs(tables.signatures[name].SubgraphIndex())


def router_stand_in(name, shape, chosen):
    """Leave a gap for either sign of the projection so rounding cannot change which experts are chosen."""
    n = shape[0]
    value = StandIn(name, shape)
    rows = np.linspace(-1., 1., n)
    rows[:chosen] -= .5
    rows[-chosen:] += .5
    value.rows = rows[random(name, n).argsort(), None]
    value.columns = value.columns[:, :1]
    return value


class Experts:
    def __init__(self, model, tables, config):
        from .plain_experts import check_router

        self.tables, self.parts, self.matrices, self.last = tables, {}, {}, config.layers - 1
        self.layers, self.gated = config.expert_layers, config.gated_shared
        self.blocks = config.blocks
        if self.blocks:
            self.last = max(i for i, b in enumerate(self.blocks) if b in "M*")
        scale = None
        for name in ["decode", *sorted(set(model.signature_names) - {"decode"})]:
            call = model.signature(name)
            parts = branches(call)
            layers = [i for i in self.layers if i < config.layers - 1 or "logits" in call.outputs or len(parts) == len(self.layers)]
            if self.blocks:
                layers = scheduled_layers(self.blocks, "logits" in call.outputs)
            if len(parts) != len(layers):
                raise Refused(f"The graph {name} does not have the expert layers of decode.")
            self.parts[name] = dict(zip(layers, parts))
            for i, part in self.parts[name].items():
                # A changed last operation can hide the correction from the weight reader.
                corrected = any(o.kind == "ADD" and o.at < part.top.at for o in part.operators)
                gated = config.channel_gates and {"LOGISTIC", "DIV"} <= {o.kind for o in part.operators}
                if self.blocks or corrected or gated or scale is not None:
                    scale = check_router(part, i, config, scale)
                if self.blocks:
                    part.nemotron(i)
                original = self.parts["decode"][i]
                if self.blocks:
                    from .nemotron_file import routing

                    mixture = routing(part, config.mixture.square)
                    if mixture.total != config.mixture.total:
                        raise Refused(f"The MUL of the expert shares in layer {i} of {name} differs from decode.")
                    same = mixture == config.mixture
                else:
                    inputs = part.moe.inputs
                    values = inputs[-1].values()
                    same = np.array_equal(values, original.moe.inputs[-1].values())
                    if name == "decode" and inputs[3] is inputs[5] and part.moe.attributes["activation"] == "gelu_tanh":
                        if not np.all(values == values.flat[0]):
                            raise Refused("Use one squared ReLU factor for all experts.")
                        recover(inputs[4].values(), inputs[6].values(), float(values.flat[0]))
                if part.moe.attributes != original.moe.attributes or not same:
                    raise Refused(f"The options or factors of moe in layer {i} of {name} differ from decode.")
                if part.inside != original.inside or bool(part.shared_gate) != bool(original.shared_gate):
                    raise Refused(f"Use the same dense pieces and gate as decode in layer {i} of {name}.")
                if part.shared_gate and part.shared_gate.inputs[1].place != original.shared_gate.inputs[1].place:
                    raise Refused(f"Use the dense gate of layer {i} of decode in {name}.")
                if part.weights.keys() != original.weights.keys():
                    raise Refused(f"Use the same sharing of expert codes as decode in layer {i} of {name}.")
                for key, t in part.weights.items():
                    old = original.weights[key]
                    if name != "decode" and key == "bias" and constant(call.graph, t) and t.values().tobytes() == old.values().tobytes():
                        continue
                    if not constant(call.graph, t) or t.place != old.place or t.type != old.type or t.shape != old.shape:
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
            elif name.endswith("_bias"):
                value = m.tensor.values().astype("f8")
            elif name.endswith("_scales"):
                value = gain(name, (m.tensor.shape[1], m.tensor.shape[-1]))
            else:
                k = part.moe.attributes["num_active_experts"] - part.inside
                value = router_stand_in(name, m.shape, k)
                part.separate(value.rows[:, 0], k)
            weights.made[weights.same[name]] = value

        # In the rows unique to each expert use the router direction for
        # the gate. Both groups then approach zero at a change of sign.
        profiles = {}
        for i in self.layers:
            prefix = f"{i}.expert_"
            codes = "gate_codes" if prefix + "gate_codes" in self.matrices else "up_codes"
            router, gate, scales = (weights.made[weights.same[prefix + key]] for key in ("router", codes, "gate_scales"))
            if id(scales) not in profiles:
                blocks = profiles[id(scales)] = gain(prefix + "blocks", scales.shape[1])
                scales[:] = scales.mean(axis=1, keepdims=True) * blocks
            blocks = profiles[id(scales)]
            direction = router.columns / np.repeat(blocks, len(router.columns) // len(blocks))[:, None]
            gate.base.columns = direction  # one dot product, broadcast over the coefficients

    def compare(self, model, tables, named=False, short=False, proven=None, names=None):
        replacements = {}
        for name in names or self.parts:
            parts = self.parts[name]
            found = branches(model.signature(name))
            # A prompt that stops at the cache has no use for the last feed-forward part.
            expected = list(parts.items())
            if name != "decode" and "logits" not in model.signature(name).outputs and self.last in parts and len(found) + 1 == len(expected):
                expected = expected[:-1]
            if self.blocks and "logits" not in model.signature(name).outputs:
                expected = [(i, part) for i, part in expected if i < self.last]
            if len(found) != len(expected):
                raise Refused(f"The number of expert layers changed in {name}.")
            for (i, old), new in zip(expected, found):
                if self.blocks:
                    new.nemotron(i)
                if named and any(t.name != WEIGHT + f"{i}.expert_{key}" for key, t in new.weights.items()):
                    raise Refused(f"The expert weights of layer {i} changed places in {name}.")
                actual = new.description(tables, name)
                if short and name == "decode":
                    from .nemotron_file import routing

                    # Both graphs passed the reference proof. Keep this exact branch for the read back.
                    before = routing(old)
                    if (routing(new, before.square) != before or new.inside != old.inside or new.weights.keys() != old.weights.keys()
                            or actual[0] != old.description(self.tables, name)[0]):
                        raise Refused(f"The router weights or expert settings changed in layer {i}.")
                    replacements[i] = actual
                    continue
                wanted = proven[i] if proven and name == "decode" else old.description(self.tables, name)
                if wanted != actual:
                    raise Refused(f"The router or moe of layer {i} changed in {name}.")
        return replacements

