"""Count GPU nodes of one signature. Groups contain the original operator objects."""
from collections import Counter, defaultdict
from functools import cached_property

from . import awake
from .old_graph import Operator, Tensor
from .skim import EFFECTS, NAMES

UNARY = set("""ABS CEIL COS ELU EXP FLOOR GELU HARD_SWISH LOG LOGICAL_NOT NEG ROUND RSQRT
LOGISTIC SIGN SIN SQRT SQUARE TANH RELU RELU6 RELU_N1_TO_1 LEAKY_RELU CAST""".split())
BINARY = set("""ADD ATAN2 DIV EQUAL FLOOR_DIV FLOOR_MOD GREATER GREATER_EQUAL LESS LESS_EQUAL
LOGICAL_AND LOGICAL_OR MAXIMUM MINIMUM MUL NOT_EQUAL POW SQUARED_DIFFERENCE SUB""".split())


class Graph:
    """Read the actual lists. Do not insert port transposes or remove conversions."""

    def __init__(self, model, index):
        self.model, self.index = model, index
        self.table = table = model._subgraphs[index]
        self.tensors = ts = [Tensor(model, t, i) for i, t in enumerate(table.tables(0))]
        self.inputs = [ts[i] for i in table.numbers(1).tolist()]
        self.outputs = [ts[i] for i in table.numbers(2).tolist()]
        self.operators = [Operator(model, ts, t, i) for i, t in enumerate(table.tables(3))]
        for op in self.operators:
            op.builtin = model.codes[op.opcodeIndex]
            op.fixed = False
        self.states = set()
        self.updates = set()
        self.names = []
        for s in model.table.tables(7):
            if s.number(4, 'I') == index:
                self.names.append(s.text(2))
                a, b = [{p.text(0): ts[p.number(1, 'I')] for p in s.tables(j)} for j in (0, 1)]
                for name in a.keys() & b.keys():
                    self.states.add(a[name])
                    self.updates.add(b[name])

        self.problem = unsafe(model, index, set())
        if not self.problem and "custom operator moe" in model.codes:
            for name in self.names:
                layers = awake.layers(self, name)
                if layers is self.operators:
                    continue
                # Keep the reads beside their mixture and the final add beside the next one.
                kept = {o.at for o in layers}
                for i, op in enumerate(self.operators):
                    if i not in kept:
                        op.fixed = True
                        if op.builtin == "ADD":
                            self.operators[i + 1].fixed = True
                        else:
                            self.operators[i - 1].fixed = True

    @cached_property
    def made(self):
        """Use the same identity set as old_graph.constant and simulate.run."""
        return {id(t) for t in computed(self)}


def unsafe(model, index, seen):
    """Look through composite bodies too. Only known, pure operators may move."""
    if index in seen:
        return
    seen.add(index)
    sub = model._subgraphs[index]
    if any(t.number(5, "?") for t in sub.tables(0)):
        return "it has a variable tensor"
    written = set()
    for i, op in enumerate(sub.tables(3)):
        code = model.codes[op.number(0, "I")]
        outputs = op.numbers(2).tolist()
        if not outputs:
            return f"operator {i} has no result"
        if written.intersection(outputs):
            return f"operator {i} writes a state or result twice"
        written.update(outputs)
        if op.numbers(7, "u1").any():
            return f"operator {i} changes an input"
        if code not in {"custom operator moe", "custom operator gated_delta_update"} and (code not in NAMES or code in EFFECTS):
            return f"the effects of operator {i} ({code}) are unknown"
        if code == "STABLEHLO_COMPOSITE":
            if why := unsafe(model, op.table(12).number(1), seen):
                return why


def graphs(model):
    for index in dict.fromkeys(s.number(4, 'I') for s in model.table.tables(7)):
        yield Graph(model, index)


def computed(graph):
    return set(graph.inputs).union(t for op in graph.operators for t in op.outputs)


def layout(t):
    dims = tuple(t.shape)
    if len(dims) == 1:
        return dims + (1, 1, 1)
    if len(dims) in (2, 3):
        return dims[:1] + (1,) * (4 - len(dims)) + dims[1:]
    return dims or (1, 1, 1, 1)


def aligned(t):
    return 0 < len(t.shape) <= 4 and t.shape[-1] % 4 == 0


class Node:
    def __init__(self, op, made):
        self.ops = [op]
        self.inputs = [x for x in op.inputs if x in made]
        self.outputs = list(op.outputs)
        self.tag = getattr(op, 'optional_tag', None)
        self.subgraph = getattr(op, 'subgraph_id', None)
        self.reorder = (op.builtin == 'RESHAPE' and len(self.inputs) == len(self.outputs) == 1
                        and aligned(self.inputs[0]) and aligned(self.outputs[0]))
        self.accept = op.kind == 'odml.rope'
        self.elem = 0
        if not self.inputs or len(self.outputs) != 1 or layout(self.inputs[0]) != layout(self.outputs[0]):
            return
        if op.builtin in UNARY or op.builtin in BINARY:
            self.elem = 1
            if len(self.inputs) == 2 and layout(self.inputs[1]) == layout(self.outputs[0]):
                self.elem = 2


def readers(nodes):
    uses = defaultdict(list)
    for n in nodes:
        for i, x in enumerate(n.inputs):
            uses[x].append((n, i))
    return uses


def reorders(nodes, outputs):
    uses = readers(nodes)
    for n in nodes:
        if n.reorder and (y := n.outputs[0]) not in outputs and len(uses[y]) == 1:
            child, i = uses[y][0]
            if n.tag == child.tag and (child.reorder or child.accept):
                child.inputs[i] = n.inputs[0]
                child.ops[:0] = n.ops
                continue
        yield n


def branches(nodes, outputs):
    """MergeElementwiseNodes. A fused fork has one external input even with two arms."""
    made = {n.outputs[0]: n for n in nodes if n.outputs}
    count = Counter(x for n in nodes for x in n.inputs)
    pos = {n: i for i, n in enumerate(nodes)}
    i = 1
    while i < len(nodes):
        root = nodes[i]
        i += 1
        if not root or not root.elem or len(root.inputs) != root.elem:
            continue
        parents = [made.get(x) for x in root.inputs]
        if None in parents or len(set(parents)) != len(parents):
            continue
        arms = [p for p in parents if p.elem]
        if not arms or any(len(p.outputs) != 1 for p in parents):
            continue
        if any(len(p.inputs) != 1 or p.tag != root.tag or p.outputs[0] in outputs or
               count[p.outputs[0]] != 1 for p in arms):
            continue
        x = arms[0].inputs[0]
        if len(parents) == 2:
            if x not in made or any((p.inputs[0] if p.elem else p.outputs[0]) != x for p in parents):
                continue
            count[x] -= 1
        first = min(pos[p] for p in arms)
        for p in arms:
            nodes[pos[p]] = None
            del made[p.outputs[0]]
        nodes[i - 1] = None
        nodes[first] = root
        pos[root] = first
        root.ops = [op for p in arms for op in p.ops] + root.ops
        root.inputs, root.elem = [x], 1
        i = first + (len(arms) != 2)
    return [n for n in nodes if n]


def frontier(graph):
    made = computed(graph)
    nodes, alias = [], {}
    for op in graph.operators:
        n = Node(op, made)
        n.inputs = [alias.get(t, t) for t in n.inputs]
        if op.builtin == 'RESHAPE' and n.inputs and n.outputs and layout(n.inputs[0]) == layout(n.outputs[0]):
            alias[n.outputs[0]] = n.inputs[0]
        else:
            nodes.append(n)
    outputs = {alias.get(t, t) for t in graph.outputs}
    return branches(list(reorders(nodes, outputs)), outputs), outputs


def links(nodes, outputs):
    """LinkNodes retries the same producer after each successful link."""
    uses = readers(nodes)
    pending = {t for n in nodes for t in n.outputs}
    removed = set()
    for n in nodes:
        if n in removed:
            continue
        pending.difference_update(n.outputs)
        while n.outputs and not n.subgraph:
            y = n.outputs[0]
            if y in outputs or len(uses[y]) != 1:
                break
            child, i = uses[y][0]
            if i or not child.elem or n.tag != child.tag or pending.intersection(child.inputs):
                break
            n.ops.extend(child.ops)
            n.inputs.extend(child.inputs[1:])
            n.outputs[0] = child.outputs[0]
            pending.discard(n.outputs[0])
            removed.add(child)
        yield n


def steps(graph):
    groups = [n.ops for n in links(*frontier(graph))]
    return len(groups), groups
