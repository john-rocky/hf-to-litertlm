"""Identify decoder weights by following the flow of numbers through the graph."""
import re

import numpy as np
from google.protobuf.message import DecodeError
from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata

from . import basis
from .errors import Refused, Unusable
from .moe import MOE
from .norm_gains import ends_norm, gains, products
from .record import back_mode
from .rotation import angles, given, looked_up
from .stored import row_parts
from .simulate import COMPUTE

STATE = re.compile(r"kv_cache_l?c_(\d+)$")
RUNNING = re.compile(r"kv_cache_(l?)r_(\d+)$")
PORT = re.compile(r"kv_cache_([kv])_(\d+)$")
AXES = {"k": 2, "v": 3}  # along which axis the caches of the new graph grow
ACTIVATIONS = {"LOGISTIC", "GELU", "RELU", "TANH"}
GATES = {"LOGISTIC": "silu", "GELU": "gelu"}  # by this operator the gate of a feed-forward part is told from the other matrix
MOVES = {"RESHAPE", "TRANSPOSE", "SLICE", "STRIDED_SLICE", "SPLIT", "SPLIT_V", "SQUEEZE", "EXPAND_DIMS"}  # operators that only move numbers


def is_matrix(flow, step):
    return step.kind == "FULLY_CONNECTED" and step.inputs[1] in flow.fixed and len(flow.tensors[step.inputs[1]].shape) == 2


def first_state(flow):
    """The hidden state in front of layer 0: the value that the attention of layer 0 is added to. In most graphs it is the vector of the token. A model
    that reads pictures may get more than that for a token, and cuts the vector out. None where the graph is built in another way."""
    matrices = products(flow)
    keys = [x for x, name in flow.outputs.items() if name == "kv_cache_k_0"]
    readers = flow.forward(keys, matrices)[1] if keys else []
    if len(readers) != 1:
        return None
    steps, _, behind = flow.forward(readers[0].outputs, matrices)
    for s in sorted(steps, key=lambda s: s.index):
        others = [x for x in s.inputs if x not in behind and x not in flow.fixed] if s.kind == "ADD" else []
        if others:
            seen = flow.forward(others[:1])[2]
            first = not flow.backward(others[:1], matrices)[1] and all(seen.intersection(m.inputs) for m in flow.backward(keys, matrices)[1])
            return others[0] if first else None
    return None


def hidden_values(flow):
    """All values that depend on the hidden state, and those that depend on the positions but not on it. What a graph makes of the input `embeddings`
    beside the hidden state belongs to the second: it says where in a picture a token stands, or is a further vector of a picture."""
    of_tokens = flow.forward([flow.inputs[n] for n in ("tokens", "embeddings") if n in flow.inputs])[2]
    hidden = first_state(flow)
    tokens = of_tokens if hidden is None else flow.forward([hidden])[2] | flow.backward([hidden])[2] & of_tokens
    return tokens, (flow.forward([flow.inputs["input_pos"]])[2] | of_tokens) - tokens


def constant_norm(flow, step):
    """The constant on a normalized row, including a query scale, or None for a learned gain."""
    if not step or step.kind != "MUL" or not flow.tensors[step.outputs[0]].shape:
        return None
    width = flow.tensors[step.outputs[0]].shape[-1]
    for x in step.inputs:
        if x in flow.fixed and flow.size(x) == width and ends_norm(flow, step, x):
            row = flow.values(x)
            if row.size and np.all(row == row.flat[0]):
                return float(row.flat[0])


def channel_gate(flow, soft, matrices):
    """Find the sigmoid projection that multiplies the attention result just before its output matrix."""
    steps, outputs, _ = flow.forward(soft.outputs, matrices)
    if len(outputs) != 1 or not any(s.kind == "BATCH_MATMUL" for s in steps):
        return None
    gate = flow.maker.get(outputs[0].inputs[0])
    if gate and gate.kind == "MUL":
        for x in gate.inputs:
            sigmoid = flow.maker.get(x)
            if sigmoid and sigmoid.kind == "LOGISTIC" and flow.tensors[x].shape == flow.tensors[gate.outputs[0]].shape:
                projection = flow.maker.get(sigmoid.inputs[0])
                if projection and projection.index in matrices:
                    return projection.inputs[0]


def head_norm(flow, x, matrices, source):
    """Follow one input of the score product back to the projection from the gate's input."""
    steps, projections, _ = flow.backward([x], matrices)
    if len(projections) != 1 or projections[0].inputs[0] != source:
        return None, None
    norms = [(s.index, n) for s in steps if len(flow.tensors[s.outputs[0]].shape) == 4
             and (n := constant_norm(flow, s)) is not None]
    return norms[0] if len(norms) == 1 else (None, None)


def glimmer_norms(flow):
    """Only these embedding and head norms have fixed gains. Other decoders also cap their logits."""
    embedding = flow.maker.get(first_state(flow))
    if constant_norm(flow, embedding) != 1:
        return {}
    fixed = {embedding.index: 1.}
    matrices = products(flow)
    products_of_heads = {s.index for s in flow.steps if s.kind == "BATCH_MATMUL"}
    softmaxes = [s for s in flow.steps if s.kind == "SOFTMAX"]
    if not softmaxes or len(softmaxes) != sum(name.startswith("kv_cache_k_") for name in flow.inputs):
        return {}
    for soft in softmaxes:
        source = channel_gate(flow, soft, matrices)
        scores = flow.backward(soft.inputs, products_of_heads)[1]
        if source is None or len(scores) != 1 or len(scores[0].inputs) != 2:
            return {}
        q, k = scores[0].inputs
        query, scale = head_norm(flow, q, matrices, source)
        key, unit = head_norm(flow, k, matrices, source)
        if scale is None or not 0 < scale < np.inf or unit != 1 or query == key:
            return {}
        fixed[query], fixed[key] = scale, unit
    return fixed


def holds(parts, sizes):
    """Whether the parts of a joined matrix have these numbers of rows, and no row belongs to two of them."""
    rows = [np.arange(first, first + n) for runs in parts.values() for first, n in runs]
    apart = len(np.unique(np.concatenate(rows))) == sum(map(len, rows)) if rows else False
    return apart and {kind: sum(n for _, n in runs) for kind, runs in parts.items()} == sizes


def inside_heads(roles, partners, head_dim, still, mask):
    """V stays fixed. Some graphs swap both halves everywhere but zero the sine term on V."""
    own = np.arange(len(partners))
    if not np.array_equal(partners // head_dim, own // head_dim):
        return False
    if all(np.array_equal(partners[a:a + n], own[a:a + n]) for a, n in still):
        return True
    swapped = np.roll(own.reshape(-1, head_dim), head_dim // 2, axis=1)
    if np.array_equal(partners, swapped.ravel()) and mask is not None and all(not mask[a:a + n].any() for a, n in still):
        roles.masked_values = True
        return True
    return False


class Roles:
    """`tensors`: {name: value number} · `rows`: {name: ((first row, rows), ...)} for a part of a joined matrix, else None · `steps`: {name: step}"""

    def __init__(self, flow, decoded):
        self.gates = {part.moe: part.shared_gate for part in decoded if part.shared_gate}
        try:
            self._find(flow, equal=False)
        except Refused as first:  # a model that was never trained, or whose norms were frozen, has gains of equal numbers
            if not hasattr(self, "gains") or gains(flow, self.tokens, equal=True) == self.gains:
                raise
            try:
                self._find(flow, equal=True)
            except Refused:
                raise first from None

    def _find(self, flow, equal):
        self.ordered_rows = True
        self.flow, self.tensors, self.rows, self.steps, self.masked_values = flow, {}, {}, {}, False
        self.mixtures = [s for s in flow.steps if s.kind == MOE]
        self.experts, self.shared = {}, {}
        if any(s.kind == "TOPK_V2" for s in flow.steps) and not self.mixtures:
            raise Refused("The router needs a moe operator for its chosen experts.")
        self.tokens, self.positions = hidden_values(flow)
        cap = flow.logit_cap()
        self.fixed_norms = glimmer_norms(flow) if cap else {}
        self.cap = cap if self.fixed_norms else None
        self.gains = gains(flow, self.tokens, equal or bool(self.cap))
        for index in self.fixed_norms:
            self.gains.pop(index, None)
        self.matrices = [s for s in flow.steps if is_matrix(flow, s)]
        self.sizes()
        transforms = basis.find(self) if self.linear else {}
        self.biases = {s.index: s.inputs[2] for s in self.matrices if len(s.inputs) > 2 and s.inputs[2] is not None}
        self.taken, self.gate_factor = {}, None
        self.stop = {s.index for s in self.matrices} | set(self.gains)
        self.stop.update(s.index for s in self.mixtures)
        self.reach = {s.index: self._reach(s) for s in self.matrices}
        self.head_functions = set()
        self.attention()
        self.feed_forward()
        self.norms()
        self.table()
        self.complete()
        for name, (step, value) in transforms.items():
            self.name(name, step, value)

    def _reach(self, step):
        """What a row meets first: the ports it is written to, the matrices that read it, the operators between."""
        steps, met, values = self.flow.forward(step.outputs, {s.index for s in self.matrices})
        ports = {self.flow.outputs[x] for x in values if x in self.flow.outputs}
        return ports, met, {s.kind for s in steps}

    def name(self, name, step, value=None, rows=None):
        if name in self.tensors:
            raise Refused(f"The graph has two weights that could be {name}.")
        self.tensors[name] = step.inputs[1] if value is None else value
        self.steps[name] = step
        self.rows[name] = rows

    def cut(self, step, kind_of, row=None, start=0):
        """Which rows of a joined matrix belong to what: {kind: ((first row, rows), ...)}. The numbers of the rows are sent through the
        operators that cut the result of the matrix, or `row`, and where a piece ends, kind_of(value, step that reads it) says what it is."""
        flow, row = self.flow, step.outputs[0] if row is None else row
        whole = (self.turned_row(row) or [row])[0]
        known, line, found = {whole: np.arange(start, self.shape(step)[0]).reshape(flow.tensors[whole].shape)}, [whole], {}
        while line:
            x = line.pop()
            for s in flow.readers[x]:
                if s.kind in MOVES and all(y == x or y in flow.fixed for y in s.inputs if y is not None):
                    out = COMPUTE[s.kind](s.operator, *(known[x] if y == x else flow.values(y) for y in s.inputs))
                    pieces = dict(zip(s.outputs, out if isinstance(out, list) else [out]))
                    known |= pieces
                    line += pieces
                elif kind := kind_of(x, s):
                    found.setdefault(kind, []).append(known[x].reshape(-1))
        out = {}
        for kind, pieces in found.items():
            if any(np.any(np.diff(piece) <= 0) for piece in pieces):
                self.ordered_rows = False
            rows = np.unique(np.concatenate(pieces))
            starts = np.flatnonzero(np.diff(rows, prepend=-2) != 1)
            out[kind] = tuple((int(rows[a]), int(n)) for a, n in zip(starts, np.diff(starts, append=len(rows))))
        return out

    def turned_row(self, row):
        """(the turned row, its partners, an optional sine mask) where a joined row is turned before it is cut: row * cosine + partners * sine,
        with both factors from a table, from COS and SIN, or given by operators in front of the layers. None for every other row."""
        flow, readers = self.flow, self.flow.readers[row]
        gather = next((s for s in readers if s.kind == "GATHER" and s.inputs[0] == row and s.inputs[1] in flow.fixed), None)
        if gather is None or len(readers) != 2 or flow.size(gather.inputs[1]) != flow.size(row):
            return None
        products = [s for x in (row, gather.outputs[0]) for s in flow.readers[x] if s.kind == "MUL"]
        sums = [s for s in flow.steps if s.kind == "ADD" and set(s.inputs) == {x for p in products for x in p.outputs}]
        factors = self.positions.intersection(x for s in products for x in s.inputs)
        if [len(x) for x in (products, sums, factors)] != [2, 1, 2] or not (given(flow, factors) or angles(flow, factors) or looked_up(flow, factors)):
            return None
        sine = flow.maker.get(next(x for x in products[1].inputs if x in factors))
        size = flow.size(row)
        mask = None
        if sine and sine.kind == "MUL":
            mask = next((flow.values(x).reshape(-1) for x in sine.inputs if x in flow.fixed and flow.size(x) == size), None)
        return sums[0].outputs[0], flow.values(gather.inputs[1]).astype(np.int64), mask

    def _kind_in_attention(self, value, step):
        if (self.linear or self.mixtures) and step.kind == "LOGISTIC":
            return "channel_gate"
        ports = {self.flow.outputs[x] for x in self.flow.forward(step.outputs, {s.index for s in self.matrices})[2] | set(step.outputs) if x in self.flow.outputs}
        return "k" if any(p.startswith("kv_cache_k") for p in ports) else "v" if any(p.startswith("kv_cache_v") for p in ports) else "q"

    def _with_factors(self, step):
        """(the joined row of gate and up, a factor for each of its numbers or None): some models scale the gate in front of its SiLU."""
        row = step.outputs[0]
        readers = self.flow.readers[row]
        if self.mamba and len(readers) == 1 and readers[0].kind == "MUL":
            for x in readers[0].inputs:
                if x in self.flow.fixed and self.flow.size(x) == self.shape(step)[0]:
                    self.gains.pop(readers[0].index, None)  # no gain of a norm
                    self.stop.discard(readers[0].index)
                    return readers[0].outputs[0], self.flow.values(x).reshape(-1)
        return row, None

    def _factor_of_gate(self, parts, factors):
        gate, up = (np.concatenate([factors[a : a + n] for a, n in parts[kind]]) for kind in ("gate", "up"))
        if len(set(gate.tolist())) != 1 or (up != 1).any():
            raise Refused("Behind a joined matrix of gate and up, only the gate can have a factor, and the same one for all of its numbers.")
        return float(gate[0])

    def _kind_in_feed_forward(self, value, step):
        return "gate" if any(s.kind in GATES for s in self.flow.readers[value]) else "up"

    def bias(self, name, step, rows=None):
        if (value := self.biases.pop(step.index, None) or self.taken.get(step.index)) is not None:
            self.taken[step.index] = value
            self.name(name + "_bias", step, value, rows)

    def shape(self, step):
        return self.flow.tensors[step.inputs[1]].shape

    def sizes(self):
        """The sizes of the cache, which its ports give."""
        ports = {}
        for name, x in self.flow.inputs.items():
            if m := PORT.match(name):
                ports[m[1], int(m[2])] = self.flow.tensors[x].shape
        self.conv = tuple(sorted(int(m[1]) for name in self.flow.inputs if (m := STATE.match(name))))
        self.linear = {int(m[2]): m[1] for name in self.flow.inputs if (m := RUNNING.match(name))}
        if self.linear and (set(self.linear) != set(self.conv) or len(set(self.linear.values())) != 1):
            raise Refused("Each layer of linear attention needs a convolution and a running matrix.")
        self.mamba = tuple(sorted(int(m[1]) for n in self.flow.inputs if (m := re.fullmatch(r"kv_cache_mc_(\d+)", n))))
        running = {int(m[1]) for n in self.flow.inputs if (m := re.fullmatch(r"kv_cache_mr_(\d+)", n))}
        if running != set(self.mamba) or self.mamba and self.conv:
            raise Refused("Give each Mamba layer one history and one matrix, with no other convolution states.")
        if self.mamba:
            from . import mamba

            self.conv = self.mamba
            mamba.dimensions(self)
        self.layers = len({i for _, i in ports} | set(self.conv))
        self.attentions = [i for i in range(self.layers) if i not in self.conv or self.mamba and ("k", i) in ports]
        if not ports or set(ports) != {(w, i) for w in "kv" for i in self.attentions}:
            if self.mamba:
                raise Refused("This model has separate Mamba, attention and feed-forward blocks. Keep the original file or use model on a supported Nemotron-H checkpoint.")
            raise Refused("The decoder has no cache of keys and values for each layer.")
        self.first = f"{self.attentions[0]}."
        shape = ports["k", self.attentions[0]]
        if len(shape) != 4 or shape[0] != 1:
            raise Refused("The cache of the keys has an order of sizes that this tool does not know.")
        _, self.kv_heads, self.cache, self.head_dim = shape
        for (which, i), s in ports.items():
            if s != (shape if which == "k" else (1, self.kv_heads, self.head_dim, self.cache)):
                raise Refused(f"The cache of layer {i} differs in size or order from that of the keys of layer {self.attentions[0]}.")

    def attention(self):
        d, j = self.head_dim, self.kv_heads
        self.output, self.sources, self.shared_rows = {}, {}, {}
        if self.mamba:
            from . import mamba

            mamba.projections(self)
        elif self.linear:
            from . import recurrent

            recurrent.projections(self)
        for s in self.matrices:
            ports, matrices, _ = self.reach[s.index]
            layers = {(m[1], int(m[2])) for p in ports if (m := PORT.match(p))}
            states = [int(m[1]) for p in ports if (m := STATE.match(p))]
            if states and not self.linear:
                if layers or len(states) != 1 or len(matrices) != 1 or states[0] not in self.conv:
                    raise Refused("A convolution does not lead to one state and one output matrix.")
                p = f"{states[0]}."
                self.name(p + "abc", s)
                self.name(p + "o", matrices[0])
            if not layers:
                continue
            if len({i for _, i in layers}) != 1 or len(matrices) != 1:
                raise Refused("A cache projection reaches several layers or products. Use a decoder with one output projection per attention layer.")
            layer = min(layers)[1]
            o = self.output.setdefault(layer, matrices[0])
            if o is not matrices[0]:
                raise Refused(f"Keys and values of layer {layer} go to two different matrices.")
            self.sources.setdefault(layer, []).append((s, {w for w, _ in layers}))
        for layer in self.attentions:
            p, sources = f"{layer}.", self.sources.get(layer, [])
            o = self.output.get(layer)
            if o is None and (made := [s for s in self.flow.steps if s.kind == "FULLY_CONNECTED" and s.inputs[1] not in self.flow.fixed]):
                raise Refused(f"The graph computes {len(made)} of its matrices before it multiplies with them, "
                              "as files with weight-only quantization do; this tool does not write such a graph.")
            if o is None:
                raise Refused(f"The matrices for the keys and values of layer {layer} were not found.")
            wide = self.shape(o)[1]  # query heads times numbers a head
            for s, kinds in sources:
                if kinds == {"k", "v"} and j == 1 and self.shape(s)[0] == d:
                    self.name(p + "kv", s)
                elif kinds == {"k", "v"}:
                    row, start = self.shared_rows.get(s.index, (s.outputs[0], 0))
                    parts = self.cut(s, self._kind_in_attention, row, start)
                    sizes = {"q": wide, "k": j * d, "v": j * d}
                    if "channel_gate" in parts:
                        sizes["channel_gate"] = wide
                        self.name(p + "channel_gate", s, rows=parts["channel_gate"])
                    if self.shape(s)[0] != start + sum(sizes.values()) or not holds(parts, sizes):
                        raise Refused(f"Layer {layer} has a joined matrix that does not hold the rows of q, k and v.")
                    if (found := self.turned_row(row)) and (start or not inside_heads(self, found[1], d, parts["v"], found[2])):
                        raise Refused(f"Layer {layer} turns q, k and v as one row, but not each head of q and k by itself.")
                    for n in "qkv":
                        self.name(p + n, s, rows=parts[n])
                        self.bias(p + n, s, rows=parts[n])
                else:
                    self.name(p + min(kinds), s)
                    self.bias(p + min(kinds), s)
            for s in self.matrices:
                ports, met, between = self.reach[s.index]
                if met != [o] or ports:
                    continue
                if (self.linear or self.mixtures) and "SOFTMAX" in between and "LOGISTIC" in between:
                    parts = self.cut(s, self._kind_in_attention)
                    if self.shape(s)[0] != 2 * wide or not holds(parts, {"q": wide, "channel_gate": wide}):
                        raise Refused(f"The rows of q and of the gate of layer {layer} do not fit its heads.")
                    for n in parts:
                        self.name(p + n, s, rows=parts[n])
                elif {"RELU", "ABS"} <= between and "SOFTMAX" not in between:
                    from .head_gate import expression
                    expression(self.flow, s)
                    if self.shape(s)[0] * d != wide or any(s.inputs[0] != part.inputs[0] for part, _ in sources):
                        raise Refused("Project one gate per query head from the attention input.")
                    self.head_functions.add("softplus")
                    self.name(p + "head_gate", s)
                elif "LOGISTIC" in between and "SOFTMAX" not in between:  # it multiplies what the attention has found
                    if (self.linear or self.mixtures or self.cap) and self.shape(s)[0] == wide:
                        self.name(p + "channel_gate", s)
                        continue
                    if self.shape(s)[0] == wide:
                        raise Refused(f"The attention of layer {layer} has a gate for every number of its result; this tool writes only gates for whole heads.")
                    self.head_functions.add("sigmoid")
                    self.name(p + "head_gate", s)
                else:
                    self.name(p + "q", s)
                    self.bias(p + "q", s)
            if p + "kv" in self.steps:
                for s in self.matrices:
                    if self.reach[s.index][1] == [self.steps[p + "q"]]:
                        self.name(p + "qa", s)
            self.name(p + "o", o)

    def feed_forward(self):
        used = {s.index for s in self.steps.values()}
        routers, packed = {}, {}
        self.packed_gates = {}
        for moe in self.mixtures:
            _, met, _ = self.flow.backward(moe.inputs[1:3], self.stop)
            if len(met) == 2:
                # The extra share in a packed branch has its own projection.
                for s in met:
                    if s.operator is self.gates.get(moe.operator):
                        packed[moe.index] = s
                        used.add(s.index)
                met = [s for s in met if s.operator is not self.gates.get(moe.operator)]
            if len(met) != 1 or met[0] not in self.matrices or self.flow.maker[met[0].inputs[0]].index not in self.gains:
                raise Refused("The router and moe must read the same normalized hidden state.")
            routers[moe.index] = met[0]
            used.add(met[0].index)
            self.biases.pop(met[0].index, None)  # copied with the router
        heads = [s for s in self.matrices if s.index not in used and self.reach[s.index][:2] == ({"logits"}, [])]
        for s in heads:
            self.name("head", s)
        sums = {frozenset(s.inputs) for s in self.flow.steps if s.kind == "ADD"}
        # A correction adds its product to its own input. Between passes it reads a gain
        # directly, while the final correction can read just the last row of that gain.
        normalized = {self.flow.steps[i].outputs[0] for i in self.gains}
        self.corrections = set()
        for s in self.matrices:
            if s.index in used or frozenset((s.inputs[0], s.outputs[0])) not in sums:
                continue
            if s.inputs[0] in normalized or heads and self.reach[s.index][1] == heads:
                if not self.corrections:
                    self.name("back", s)
                elif s.inputs[1] != self.tensors["back"]:
                    raise Refused("The corrections of the last norm do not share a matrix.")
                self.corrections.add(s.index)
                used.add(s.index)
        groups, self.split = {}, {}
        for s in self.matrices:
            ports, matrices, kinds = self.reach[s.index]
            if s.index not in used and not ports and (pieces := row_parts(self.flow, matrices)):
                matrices = [pieces[0]]
                self.split[pieces[0].inputs[1]] = pieces
            if s.index not in used and len(matrices) == 1 and not ports and matrices[0] not in heads:  # the last `down` leads to the head
                groups.setdefault(matrices[0].index, []).append((s, kinds))
        order = []  # the groups in the order of the layers: each reads what the output matrix of its layer has added to
        downs = {s.index: s for s in self.matrices if s.index in groups}
        # A dense branch with a scalar gate can read the same norm as a router.
        shared = {}
        for moe in self.mixtures:
            peers = [s for s in self.matrices if s.inputs[0] == routers[moe.index].inputs[0] and s.index not in used]
            gates = [s for s in self.matrices if s.index not in used and s.operator is self.gates.get(moe.operator)]
            dense = [i for i, group in groups.items() if all(s in peers for s, _ in group)]
            if dense or gates:
                if moe.inputs[2] in self.flow.maker and self.flow.maker[moe.inputs[2]].kind == "CONCATENATION":
                    raise Refused("Run the dense part only once when it is in the expert tables.")
                if len(dense) != 1 or len(gates) > 1:
                    raise Refused("A shared expert needs one dense branch and at most one gate.")
                shared[moe.index] = downs.pop(dense[0]), gates[0] if gates else None
        for s in sorted([*downs.values(), *self.mixtures], key=lambda s: s.index):
            if s.kind == MOE:
                layer = len(order)
                self.experts[layer] = s, routers[s.index]
                if s.index in packed:
                    self.packed_gates[layer] = packed[s.index]
                    self.name(f"{layer}.shared_gate", packed[s.index], rows=((0, 1),))
                if s.index not in shared:
                    order.append((None, None))
                    continue
                s, gate = shared[s.index]
                self.shared[layer] = gate
                if gate:
                    self.name(f"{layer}.shared_gate", gate, rows=((0, 1),))
            order.append((s, groups[s.index]))
        if len(order) != self.layers:
            raise Refused(f"The graph has {self.layers} layers of attention and {len(order)} feed-forward parts that this tool knows.")
        self.ungated = False
        approximate = {s.inputs[0] for s in self.flow.steps if s.kind == "GELU" and s.operator.option(0, "?", False)}
        activations = {}
        for layer, (down, group) in enumerate(order):
            if down is None:
                continue
            p, wide = f"{layer}.", self.shape(down)[1]
            used = {k for _, kinds in group for k in kinds & ACTIVATIONS}
            if used == {"GELU"} and len(group) == 1 and self.shape(group[0][0])[0] == wide:
                self.ungated = True
                up = group[0][0]
                activations["gelu_tanh" if up.outputs[0] in approximate else "gelu",] = layer
                self.name(p + "up", up)
                self.name(p + "down", down)
                continue
            if approximate:
                raise Refused("Use GELU with tanh only without a gate.")
            if used == {"RELU"} and layer in self.shared and len(group) == 1 and "SQUARE" in group[0][1]:
                activations["relu2",] = layer
                self.name(p + "up", group[0][0])
                self.name(p + "down", down)
                continue
            if unknown := used - set(GATES):
                raise Refused(f"The feed-forward part of layer {layer} uses {min(unknown)}; this tool writes only those with SiLU or GELU.")
            activations.setdefault(tuple(sorted(GATES[k] for k in used)), layer)
            if len(group) == 1 and self.shape(group[0][0])[0] == 2 * wide:
                row, factors = self._with_factors(group[0][0])
                parts = self.cut(group[0][0], self._kind_in_feed_forward, row)
                if not holds(parts, {"gate": wide, "up": wide}):
                    raise Refused(f"The feed-forward part of layer {layer} does not cut its joined matrix into gate and up.")
                if factors is not None:
                    self.gate_factor = self._factor_of_gate(parts, factors)
                for n in ("gate", "up"):
                    self.name(p + n, group[0][0], rows=parts[n])
            elif len(group) == 2 and sum(not kinds.isdisjoint(GATES) for _, kinds in group) == 1:
                for s, kinds in group:
                    self.name(p + ("up" if kinds.isdisjoint(GATES) else "gate"), s)
            else:
                raise Refused(f"The feed-forward part of layer {layer} is not made of the matrices gate, up and down.")
            self.name(p + "down", down)
        if not activations and self.experts:
            self.activation = "silu"
            return
        if len(activations) != 1 or len(names := min(activations)) != 1:
            raise Refused("The feed-forward parts of the layers do not all have the same activation.")
        self.activation = names[0]

    def norms(self):
        """A gain belongs to the matrices that read it, or, where a norm stands behind a part, to the one matrix it follows."""
        back = {s.index: name for name, s in self.steps.items() if not name.endswith("_bias")}
        for pieces in self.split.values():
            if pieces[0].index in back:
                back.update({s.index: back[pieces[0].index] for s in pieces})
        back.update(dict.fromkeys(self.corrections, "back"))
        for layer, pair in self.experts.items():
            for step in pair:
                back[step.index] = f"{layer}.gate"
        for layer, step in (self.shared | self.packed_gates).items():
            if step:
                back[step.index] = f"{layer}.gate"
        self.side_by_side = False  # whether the matrices of the attention and those of the feed-forward part read one norm
        corrected, final = set(), False
        between = {}  # the gains that stand behind a layer and in front of the next one
        for index, value in self.gains.items():
            step = self.flow.steps[index]
            _, met, values = self.flow.forward(step.outputs, self.stop)
            ahead = {back.get(s.index, "?") for s in met if s.index not in self.gains}
            ports = {self.flow.outputs[x] for x in values if x in self.flow.outputs}
            _, behind, before = self.flow.backward([x for x in step.inputs if x != value], self.stop)
            stream = any(self.flow.inputs.get(n) in before for n in ("tokens", "embeddings"))  # it sees the sum of all layers
            behind = {back.get(s.index, "?") for s in behind} - {"back"}
            kinds = {n.split(".")[-1] for n in ahead}
            if len(behind) == 1 and not stream and min(behind).endswith((".o", ".down")):
                layer, part = min(behind).split(".")
                name = f"{layer}.{'attn' if part == 'o' else 'ffn'}_post_norm"
            elif self.ungated and stream and not ahead and not behind:
                name = "table_norm"
            elif "head" in ahead <= {"head", "back"}:
                name = "norm"
                final = "back" in ahead
            elif len(ahead) == 1 and kinds == {"o"}:
                layer = min(ahead).split(".")[0]
                name = f"{layer}.{'kn' if ports else 'qn'}"
                if any(p.startswith("kv_cache_v") for p in ports) and len(ports) == 1:
                    raise Refused(f"Layer {layer} has a norm on its values, which this tool does not write.")
            elif kinds == {"q"} and any(n.endswith(".qa") for n in behind):
                name = min(ahead).removesuffix(".q") + ".qn"
            elif kinds <= {"q", "qa", "kv", "k", "v", "head_gate", "channel_gate", "abc", "mamba", "channels", "z", "b", "a", "gate", "up"} and len({n.split(".")[0] for n in ahead}) == 1:
                name = f"{min(ahead).split('.')[0]}.{'post_norm' if kinds <= {'gate', 'up'} else 'in_norm'}"
                self.side_by_side |= name.endswith("in_norm") and not kinds.isdisjoint({"gate", "up"})
            elif ahead <= {"back"} and behind - {"?"}:
                layer = max(int(n.split(".")[0]) for n in behind - {"?"})
                between[layer] = value
                if ahead:
                    corrected.add(layer)
                continue
            else:
                raise Refused(f"The graph multiplies its hidden state by a row of numbers, {self.flow.tensors[value].name.strip(';').split('/')[-1]}, whose part is not known.")
            self.name(name, step, value)
            if self.ungated and name.endswith("norm"):
                for add in self.flow.readers[step.outputs[0]]:
                    for x in add.inputs if add.kind == "ADD" else ():
                        if x in self.flow.fixed and self.flow.size(x) == self.flow.size(value):
                            self.name(name + "_bias", add, x)
        for layer, value in between.items():
            if "norm" not in self.tensors or self.flow.tensors[value].place != self.flow.tensors[self.tensors["norm"]].place:
                raise Refused(f"The graph has a norm of its own between layer {layer} and layer {layer + 1}, which this tool does not write.")
        if (corrected and corrected != set(between)) or len(self.corrections) != len(corrected) + final:
            raise Refused("The graph does not apply the same correction at every norm between passes.")
        self.back = back_mode(corrected, final)
        self.norms_between = tuple(sorted(between))

    def table(self):
        for s in self.flow.steps:
            if s.kind in ("EMBEDDING_LOOKUP", "GATHER"):
                if self.ungated and s.kind == "EMBEDDING_LOOKUP" and s.inputs[0] == self.flow.inputs["input_pos"]:
                    self.name("position", s)
                    continue
                for x in s.inputs:
                    if x in self.flow.fixed and len(self.flow.tensors[x].shape) == 2 and s.outputs[0] in self.tokens:
                        self.name("embed", s, x)

    def complete(self):
        named = {s.index for s in self.steps.values()} | self.corrections
        named.update(router.index for _, router in self.experts.values())
        named.update(s.index for value, pieces in self.split.items() if value in self.tensors.values() for s in pieces)
        if left := [s for s in self.matrices if s.index not in named]:
            shape = " x ".join(map(str, self.shape(left[0])))
            raise Refused(f"The graph has {len(left)} matrices whose part in the model is not known, the first of size {shape}.")
        for name, step in list(self.steps.items()):
            if name in ("head",) or name.endswith((".o", ".gate", ".up", ".down")):
                self.bias(name, step, self.rows[name])
        for index, value in self.biases.items():
            if value not in self.flow.fixed or np.any(self.flow.values(value)):
                if index in self.corrections:
                    raise Refused("The back correction cannot have a bias.")
                name = next(n for n, s in self.steps.items() if s.index == index)
                raise Refused(f"The matrix {name} cannot have a bias.")
        post = "0.attn_post_norm" in self.tensors
        self.extra_norms = bool((self.conv or self.cap) and post and "0.in_norm" in self.tensors)
        if self.cap and (self.conv or self.experts or not self.extra_norms or "0.channel_gate" not in self.tensors or "0.qn" in self.tensors):
            raise Refused("Use a capped output only with Muse Glimmer layers.")
        behind = post and not self.extra_norms
        norms = [] if behind else ["in_norm"] if self.side_by_side else ["in_norm", "post_norm"]
        if post:
            norms += ["attn_post_norm", "ffn_post_norm"]
        want = {f"{i}.{n}" for i in range(self.layers) for n in ("o", "gate", "up", "down", *norms)} | {"norm", "head"}
        want |= {"back", "position", "head_bias"} & set(self.tensors)
        if self.ungated:
            want -= {f"{i}.gate" for i in range(self.layers)}
        if "table_norm" in self.tensors:
            want.update(("table_norm", "table_norm_bias"))
        if "norm_bias" in self.tensors:
            want.add("norm_bias")
            want.update(f"{i}.{n}_bias" for i in range(self.layers) for n in norms)
        if "0.o_bias" in self.tensors:
            want.update(f"{i}.o_bias" for i in range(self.layers))
        if "0.up_bias" in self.tensors:
            want.update(f"{i}.{n}_bias" for i in range(self.layers) for n in (("up", "down") if self.ungated else ("gate", "up", "down")))
        want -= {f"{i}.{n}" for i in self.experts if i not in self.shared for n in ("gate", "up", "down")}
        if self.activation == "relu2":
            want -= {f"{i}.gate" for i in self.shared}
        want.update(f"{i}.shared_gate" for i in self.shared if self.shared[i])
        want.update(f"{i}.shared_gate" for i in self.packed_gates)
        own = {"q", "kv", "kn"} if self.first + "kv" in self.tensors else {"q", "k", "v"}
        if self.first + "qa" in self.tensors:
            own.add("qa")
        if self.first + "qn" in self.tensors:
            own |= {"qn", "kn"}
        if self.first + "q_bias" in self.tensors:
            own |= {"q_bias", "k_bias", "v_bias"}
        if self.first + "head_gate" in self.tensors:
            own.add("head_gate")
        if self.first + "channel_gate" in self.tensors:
            own.add("channel_gate")
        want |= {f"{i}.{n}" for i in self.attentions for n in own}
        rate = "a_log" if self.conv and f"{self.conv[0]}.a_log" in self.tensors else "rate"
        mixed = ("channels", "z", "b", "a", "a_bias", rate, "out_norm", "filter") if self.linear else ("abc",)
        if self.linear and f"{self.conv[0]}.z_gain" in self.tensors:
            mixed += ("z_gain",)
        if self.mamba:
            mixed = ("mamba", "filter", "conv_bias", "dt_bias", "rate", "skip")
            if f"{self.conv[0]}.out_norm" in self.tensors:
                mixed += ("out_norm",)
            want.update(f"{i}.mo" for i in self.conv if i in self.attentions)
        want |= {f"{i}.{n}" for i in self.conv for n in mixed}
        if "tokens" in self.flow.inputs:
            want.add("embed")
        if missing := want - set(self.tensors):
            raise Refused(f"The weight {min(missing)} was not found in the graph.")
        if extra := set(self.tensors) - want:
            raise Refused(f"The graph has the weight {min(extra)}, but not in every layer.")
        self.norms_behind = behind


def own_axes(data):
    """The section that tells the runtime along which axis each cache grows, made true for the new graph. The runtime takes the smallest size
    on these axes for the longest context (runtime/executor/litert/state.cc in LiteRT-LM): a wrong one would leave the width of a head."""
    try:
        meta = ExecutorMetadata.FromString(bytes(data))
    except DecodeError:
        raise Unusable("the file is damaged: its notes about the caches can not be read") from None
    ports = [(b, PORT.match(b.decode_input_name or b.prefill_input_name)) for b in meta.llm_executor_metadata.state_buffers if b.HasField("sequence_axis")]
    wrong = [(b, AXES[m[1]]) for b, m in ports if m and b.sequence_axis != AXES[m[1]]]
    for b, axis in wrong:
        b.sequence_axis = axis
    return meta.SerializeToString(deterministic=True) if wrong else data
