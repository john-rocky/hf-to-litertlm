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

from . import gate as dense_gate
from .check_choice import Choice
from .choice import by_rank as rank_indices
from .errors import Refused
from .fields import content
from .graph import WEIGHT
from .record import Mixture, scheduled_layers
from .moe import MOE, Projection, options
from .old_graph import BITS, constant
from .simulate import gain, number_type, router_stand_in, run, Stacked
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
        return super().identity if self.scale_bits else (self.at, self.tensor.place[1])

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


def branches(signature, grouped=False):
    graph = signature.graph
    if getattr(graph, "layer_ops", graph.operators) is not graph.operators:
        signature = copy(signature)
        graph = signature.graph = copy(graph)
        graph.operators = graph.layer_ops
    found = [o for o in graph.operators if o.kind == MOE]
    if not found:
        return []
    makers = {t: o for o in graph.operators for t in o.outputs}
    readers = defaultdict(list)
    for o in graph.operators:
        for t in set(o.inputs):
            readers[t].append(o)
    edges = dense_gate.Edges(makers)
    paths = dense_gate.paths(graph.operators, found, signature.name, signature.outputs, edges=edges)
    gates = {path.moe: path.steps for path in paths.values()}
    if len(gates) != len(paths):
        raise Refused("Use at most one gate for the dense part of each expert layer.")
    return [Branch(signature, o, edges, readers, gates.get(o, []), grouped) for o in found]


class Branch:
    def __init__(self, signature, moe, edges, readers, steps, grouped=False):
        graph, self.name = signature.graph, signature.name
        self.makers = makers = edges.makers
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
        self.block = 0
        for (rows, width), code, scale in zip(((f, h), (f, h), (h, f)), pairs[::2], pairs[1::2]):
            if code.shape != (rows, n, 1, width) or code.type.lower() != moe.attributes["weight_type"]:
                raise Refused("The expert codes do not fit the sizes and type given to moe.")
            if (len(scale.shape) != 4 or scale.shape[:-1] != code.shape[:-1] or scale.type not in ("FLOAT16", "FLOAT32")
                    or scale.shape[-1] < 1 or width % scale.shape[-1] or width // scale.shape[-1] not in (32, 64, 128, width)):
                raise Refused("Give each expert one scale per row or per block of 32, 64 or 128 numbers.")
            if scale.shape[-1] > 1:
                self.block = width // scale.shape[-1]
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
        # A cast to 16 bits stays outside, since the products of the dense part can read it too.
        full, x = x, edges.source(x)
        if x not in makers or makers[x].kind not in ("odml.rms_norm", "MUL", "odml.layer_norm"):
            raise Refused("The experts must read the output of the norm of their layer.")
        wanted, own = {w, ids, full} - {x}, {moe}
        for o in reversed(graph.operators):
            if wanted.intersection(o.outputs):
                if o.body is not None or o.added or o is makers[x]:
                    raise Refused("The router must read only the norm given to moe and constants.")
                own.add(o)
                wanted.difference_update(o.outputs)
                wanted.update(t for t in o.inputs if t is not None and t is not x)
        self.operators = [o for o in graph.operators if o in own]
        products = [o for o in self.operators if o.kind == "FULLY_CONNECTED"]
        source = chosen = ids
        self.inside = 0
        self.shared_gate = steps[0] if steps else None
        self.gate_steps = []
        gate = None
        if joined := edges.maker(ids, "CONCATENATION"):
            w = edges.source(w)
            if (len(joined.inputs) != 2 or joined.option(0) not in (2, -1) or w not in makers or makers[w].kind != "CONCATENATION"
                    or makers[w].option(0) not in (2, -1)):
                raise Refused("Append the dense pieces to both the numbers and the shares of the chosen experts.")
            source = chosen = joined.inputs[0]
            pieces = joined.inputs[1]
            cut = makers.get(source)
            if cut and cut.kind == "SLICE":
                source, start, size = cut.inputs
                if (not constant(graph, start) or not constant(graph, size) or np.any(start.values())
                        or not np.array_equal(size.values(), chosen.shape) or source.shape[:-1] != chosen.shape[:-1]
                        or source.shape[-1] != chosen.shape[-1] + (-chosen.shape[-1] % 4)):
                    raise Refused("Keep the first routed indices of each token.")
            piece_shape, pieces = pieces.shape, edges.source(pieces)
            if source not in makers or len(chosen.shape) != 3:
                raise Refused("Choose the routed experts before appending the dense pieces.")
            self.inside = count = k - chosen.shape[-1]
            n -= count
            if (not 0 < count < k or count > 4 or not constant(graph, pieces) or piece_shape != (*ids.shape[:-1], count)
                    or pieces.type != "INT32" or pieces.place[1] > SMALL or not np.all(pieces.values().reshape(-1, count) == np.arange(n, n + count))):
                raise Refused("Number the dense pieces in order after the routed experts for every token.")
            if len(products) == 2:
                if self.shared_gate not in products:
                    raise Refused("Give the dense pieces the sigmoid of the first gate score.")
                self.gate_steps = steps
                products.remove(self.shared_gate)
                if (gate := self.shared_gate.inputs[1]) not in wanted or gate in graph.inputs:
                    raise Refused("Give the dense part one gate that reads the same norm as the router.")
        self.n = n
        choice = self.choice = Choice(makers, source, n)
        tops = [o for o in self.operators if o.kind == "TOPK_V2"]
        pair = grouped and len(tops) == 2 and tops[0].inputs[0].shape[-1] * 2 == n  # a group of two holds both terms of its sum
        expected = (2 if pair else 3) if grouped else 1
        if len(products) != 1 or edges.source(products[0].inputs[0]) is not x or len(tops) != expected - choice.by_rank or self.inside and choice.scores is None:
            if makers[x].kind == "MUL" and any(edges.source(o.inputs[0]) in makers[x].inputs for o in products):
                raise Refused("The experts read a scaled input that the router does not. Keep the original file or use an export with the same normalized input for both.")
            raise Refused(f"Use one FULLY_CONNECTED projection and one choice of the largest scores in the router of {self.name}.")
        self.top = tops[-1] if tops else None
        self.router = products[0]
        matrix = self.weights["router"] = self.router.inputs[1]
        self.with_gate = matrix.shape == (n + 4, h)
        gate_cut = choice.gate(self.router, graph.operators) if self.with_gate else None
        if matrix.shape not in ((n, h), (n + 4, h)) or matrix.type not in ("FLOAT32", "INT8") or matrix not in wanted:
            raise Refused("Give the router a float or signed byte matrix with one row per expert.")
        if self.inside and matrix.place is not None:
            if (len(makers[w].inputs) < 2 or any(o.option(1, "b") for o in (joined, makers[w]))
                    or self.top and self.top.inputs[0].shape[-1] != n or chosen.shape[:-1] != ids.shape[:-1]):
                raise Refused("Append the dense numbers and shares after the choices without changing them.")
            shares, *extra = makers[w].inputs
            extra = list(map(edges.source, extra))
            valid = shares.shape == chosen.shape and shares.type == "FLOAT32"
            if gate_cut:
                sigmoid = makers.get(extra[0])
                valid &= (extra == [extra[0]] * count and sigmoid is not None and sigmoid.kind == "LOGISTIC" and sigmoid.inputs == gate_cut.outputs)
            elif gate is None:
                valid &= (len(extra) == 1 and extra[0].shape == pieces.shape and extra[0].type == "FLOAT32"
                          and constant(graph, extra[0]) and np.all(extra[0].values() == 1))
            else:
                valid &= extra == self.gate_steps[-1].outputs * count
            if not valid:
                raise Refused("Give every dense piece the sigmoid of its layer's gate or one when there is no gate.")
        self.routed = (makers[w].inputs[0], chosen) if self.inside else (w, ids)
        correction, pending = choice.correction, set()
        rank = makers.get(self.source(self.top.inputs[0])) if self.top else None
        if correction is None and rank and rank.kind == "ADD" and len(rank.inputs) == 2:  # the scores can also pass casts on their way to TOPK
            _, constant_input = self.operands(rank)
            if prod(constant_input.shape) == n and constant_input.type == "FLOAT32":
                correction = constant_input
        if correction in wanted:
            self.weights["bias"] = correction
            # Before packing, the writer names the correction.
            if (matrix.place is None and correction.place is None and correction not in graph.inputs and n * 4 <= SMALL
                    and correction.name == matrix.name.removesuffix("router") + "bias" and matrix.name.startswith(WEIGHT)
                    and matrix.name.endswith(".expert_router")):
                pending.add(correction)
        if gate and gate.place is None and matrix.place is None and gate.name == matrix.name.removesuffix("expert_router") + "shared_gate":
            pending.add(gate)
        rank_constants = {t for o in own if id(o) in choice.steps for t in o.inputs if t in wanted}
        if any(not constant(graph, t) or t.place[1] > SMALL for t in wanted - {matrix} - pending - rank_constants):
            raise Refused("Aside from its matrix and the shared normalized input, each router input must be a constant of at most 1 MiB.")
        for o in own - {moe}:
            for t in o.outputs:
                if t in graph.outputs or any(r not in own and r is not gate_cut for r in readers[t]):
                    raise Refused("Another part of the graph reads a value inside the router.")
        self.inputs, self.outputs = [x], outputs
        self.made = {id(t) for o in own for t in o.outputs} | {id(x)}
        self.made.update(map(id, outputs))
        self._sum(graph, edges)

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

    def _sum(self, graph, edges):
        """The result goes into the sum of the layer, sometimes through a change of shape or a split into two halves."""
        own = set(self.outputs)
        for o in graph.operators:
            if not own.intersection(o.inputs):
                continue
            other = [t for t in o.inputs if t not in own and not constant(graph, t)]
            if o.kind == "ADD" and other and not o.option(0, "b"):
                self.second = o.inputs[1] in own
                return
            if edges.source(o.outputs[0]) in own or o.kind in ("MUL", "SUB", "ADD") and not other and not o.option(0, "b"):
                own.update(o.outputs)
        raise Refused("The result of moe must go into the sum of its layer.")

    def separate(self, rows, k):
        """A constant added before TOPK can be much larger than a sigmoid.
        Its rounding step alone can exceed the difference of two scores.
        Split the largest offsets between the two groups. Give each group
        room above the middle even after the sigmoid compresses the scores.
        """
        bias = self.weights.get("bias")
        if bias and bias.place and 2 * k <= len(rows) and prod(bias.shape) == len(rows):
            order = np.argsort(-bias.values().ravel(), kind="stable")
            rows[order[2 * k:]] *= .04
            rows[order[:2 * k:2]] = np.linspace(6, 10, k)
            rows[order[1:2 * k:2]] = -np.linspace(6, 10, k)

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

    def copy(self, tables, call, x, prefix):
        g = call.g
        graph = subgraph(tables, g.sub.name)
        known = {self.inputs[0]: x, None: -1}
        names = {t: WEIGHT + prefix + "expert_" + name for name, t in self.weights.items()}

        if self.moe.inputs[-1].name.startswith(LABEL):
            names[self.moe.inputs[-1]] = self.moe.inputs[-1].name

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

        change = call.form.choice == "by_rank" and not self.choice.by_rank
        for o in self.operators:
            if o in self.gate_steps:
                if o is self.shared_gate:
                    known[self.gate_steps[-1].outputs[0]] = call.dense_gate(x, prefix)
                continue
            if change and self.with_gate and o.kind == "SLICE" and o.inputs[0] is self.router.outputs[0] and o.outputs[0].shape[-1] == self.n:
                # The full product can go straight into the comparisons. Normalization still needs the old width.
                source = take(o.inputs[0])
                known[o.outputs[0]] = source if self.choice.scores is o.outputs[0] else g.gather(source, g.integers(range(self.n)), axis=2)
                continue
            if change and o is self.top:
                scores, count = o.inputs
                values, ids = o.outputs
                k = ids.shape[-1]
                if (scores.shape not in ((1, self.n), (1, 1, self.n)) or self.choice.ids is not ids or not count.place or count.values().size != 1
                        or count.values().item() != k or k != self.moe.attributes["num_active_experts"] - self.inside):
                    raise Refused("Use experts.by_rank with a router that chooses a fixed number of experts directly from one row.")
                used = any(values in step.inputs for step in self.operators)
                line, known[ids] = rank_indices(g, take(scores), self.n, k, used, corrected="bias" in self.weights, real=self.choice.real)
                if used:
                    known[values] = g.gather(take(scores), line, axis=len(scores.shape) - 1)
                continue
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
        if self.with_gate:
            g.router_scores = known[self.router.outputs[0]]
        return known[self.outputs[0]]

    def description(self, tables, name, changed=False):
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
        for o in self.operators:
            if o in self.gate_steps:
                # Both paths have already proved the cut, sigmoid and zero rows.
                values[self.gate_steps[-1].outputs[0]] = "dense gate"
                continue
            # When replacing TOPK compare the consumers of both outputs, including which one supplies shares.
            if changed:
                if self.with_gate and o.kind in ("SLICE", "GATHER") and o.inputs[0] is self.router.outputs[0] and o.outputs[0].shape[-1] == self.n:
                    values[o.outputs[0]] = values[o.inputs[0]]
                    continue
                if o is self.top:
                    values.update(zip(o.outputs, ("values", "indices")))
                    result.append(("choice", values[o.inputs[0]]))
                    continue
                if id(o) in self.choice.steps:
                    if o.outputs[0] is self.choice.ids:
                        result.append(("choice", values[self.choice.scores]))
                        values[self.choice.ids] = "indices"
                    continue
                if o.kind == "RESHAPE" and o.inputs[0] is self.choice.best:
                    values[o.outputs[0]] = "vector"
                    continue
                if (o.kind == "GATHER" and values.get(o.inputs[1]) == "vector" and o.inputs[0] is self.choice.scores
                        and o.option(0) == len(o.inputs[0].shape) - 1 and not o.option(1)):
                    values[o.outputs[0]] = "values"
                    continue
            i = len(result)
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


class Experts:
    def __init__(self, model, tables, config, decoded):
        from .plain_experts import check_router

        self.tables, self.parts, self.matrices, self.last = tables, {}, {}, config.layers - 1
        self.layers, self.gated = config.expert_layers, config.gated_shared
        self.blocks = config.blocks
        if self.blocks:
            self.last = max(i for i, b in enumerate(self.blocks) if b in "M*")
        self.awake, scale = False, None
        for name in ["decode", *sorted(set(model.signature_names) - {"decode"})]:
            call = model.signature(name)
            parts = decoded if name == "decode" else branches(call)
            self.awake |= call.graph.layer_ops is not call.graph.operators
            layers = [i for i in self.layers if i < config.layers - 1 or "logits" in call.outputs or len(parts) == len(self.layers)]
            if self.blocks:
                layers = scheduled_layers(self.blocks, "logits" in call.outputs)
            if len(parts) != len(layers):
                raise Refused(f"The graph {name} does not have the expert layers of decode.")
            self.parts[name] = dict(zip(layers, parts))
            for i, part in self.parts[name].items():
                # A changed last operation can hide the correction from the weight reader.
                corrected = any(o.kind == "ADD" and o.at < part.top.at for o in part.operators) if part.top else "bias" in part.weights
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
                if part.moe.attributes != original.moe.attributes or part.choice.real != original.choice.real or not same:
                    raise Refused(f"The options or factors of moe in layer {i} of {name} differ from decode.")
                if part.with_gate != original.with_gate or part.inside != original.inside or bool(part.shared_gate) != bool(original.shared_gate):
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

        self.routing = None
        if scale and scale[0] == "corrected":
            part = next(iter(self.parts["decode"].values()))
            attrs = part.moe.attributes
            self.routing = Mixture(part.n, attrs["num_active_experts"] - part.inside, attrs["hidden_dim"],
                                   "corrected", bias=True, minimum=scale[1])
        elif scale and scale[2] == 1e-6:
            # The extra softmax entry identifies the denominator even without the checkpoint.
            part = next(iter(self.parts["decode"].values()))
            attrs = part.moe.attributes
            self.routing = Mixture(part.n, attrs["num_active_experts"], attrs["hidden_dim"], "sigmoid", bias=True, total=scale[1], epsilon=scale[2])

    def rank_warning(self, changes=None):
        for layer, part in self.parts["decode"].items():
            if not part.choice.by_rank and "bias" in part.weights:
                row = (changes or {}).get(f"{layer}.expert_bias")
                correction = np.frombuffer(row.codes(0, 1), "<f4") if row else part.weights["bias"].values()
                if not np.max(np.abs(correction)) <= 7:
                    return (f"Keeping the original expert choice because the largest absolute correction "
                            f"in layer {layer} plus one exceeds 8.")

    def stand_ins(self, weights):
        for name, m in self.matrices.items():
            layer = int(name.split(".")[0])
            part = self.parts["decode"][layer]
            if name.endswith("_codes"):
                h, f, _, _ = options(part.moe.attributes)
                shared = min(f // 2, h) if layer in self.gated else 0
                value = Projection(name, m.tensor.shape, shared, weights.low.get(f"{layer}.down", 1.))
            elif name.endswith("_bias"):
                value = m.tensor.values().astype("f8")
            elif name.endswith("_scales"):
                value = gain(name, (m.tensor.shape[1], m.tensor.shape[-1]))
            else:
                k = part.moe.attributes["num_active_experts"] - part.inside
                value = router_stand_in(name, m.shape, k)
                part.separate(value.rows[:part.n, 0], k)
                if part.with_gate:
                    weights.made[f"{layer}.shared_gate"] = Stacked([(value, part.n, 1)])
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
                if named and new.shared_gate and new.shared_gate.inputs[1].name != WEIGHT + f"{i}.shared_gate":
                    raise Refused(f"Use the dense gate of layer {i} in {name}.")
                changed = name == "decode" and new.choice.by_rank and not old.choice.by_rank
                actual = new.description(tables, name, changed)
                if short and name == "decode":
                    from .nemotron_file import routing

                    # Both graphs passed the reference proof. Keep this exact branch for the read back.
                    before = routing(old)
                    if (routing(new, before.square) != before or new.inside != old.inside or new.weights.keys() != old.weights.keys()
                            or actual[0] != old.description(self.tables, name)[0]):
                        raise Refused(f"The router weights or expert settings changed in layer {i}.")
                    replacements[i] = actual
                    continue
                wanted = proven[i] if proven and name == "decode" else old.description(self.tables, name, changed)
                if wanted != actual:
                    raise Refused(f"The router or moe of layer {i} changed in {name}.")
        return replacements
