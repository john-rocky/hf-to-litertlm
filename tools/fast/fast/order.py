"""Choose the first operand and schedule independent work for GPU linking."""
from collections import Counter
from copy import copy
from math import prod

from .old_graph import BITS
from .steps import UNARY, BINARY, computed, frontier, layout, readers, steps

# Min and max can select different signed zeroes on ties. Leave them alone.
SYMMETRIC = {'ADD', 'MUL', 'EQUAL', 'NOT_EQUAL', 'LOGICAL_AND', 'LOGICAL_OR', 'SQUARED_DIFFERENCE'}


def changed(graph, ops):
    out = copy(graph)
    out.operators = ops
    out.__dict__.pop('made', None)
    return out


def flipped(graph, turns):
    ops = []
    for op in graph.operators:
        if op in turns:
            op = copy(op)
            op.inputs = op.inputs[::-1]
        ops.append(op)
    return changed(graph, ops)


def exchangeable(node):
    op = node.ops[-1]
    return (len(node.inputs) == 2 and len(op.inputs) == 2 and not op.fixed and op.builtin in SYMMETRIC
            and layout(op.inputs[1]) == layout(op.outputs[0]))


def eligible(parent, x, node, uses, outputs):
    return (parent and x == parent.outputs[0] and x not in outputs and len(uses[x]) == 1
            and parent.tag == node.tag and not parent.subgraph)


def sides(graph):
    """Track when results become ready, including early results of chains."""
    nodes, outputs = frontier(graph)
    uses = readers(nodes)
    made, ready, turns = {}, {}, set()
    for i, n in enumerate(nodes):
        at = i
        for j in range(len(n.inputs)) if n.elem or exchangeable(n) else ():
            if (j == 0 and not n.elem) or (j and not exchangeable(n)):
                continue
            x = n.inputs[j]
            if not eligible(made.get(x), x, n, uses, outputs):
                continue
            if all(ready.get(t, -1) <= ready[x] for t in n.inputs):
                at = ready[x]
                if j:
                    turns.add(n.ops[-1])
                break
        for t in n.outputs:
            made[t], ready[t] = n, at
    if turns:
        trial = flipped(graph, turns)
        if steps(trial)[0] < steps(graph)[0]:
            return trial
    return graph


def peak(graph):
    """Bytes of computed tensors, counting the last read and new writes together."""
    last = {t: i for i, op in enumerate(graph.operators) for t in op.inputs}
    last.update(dict.fromkeys(graph.outputs, len(graph.operators)))
    release = [0] * (len(graph.operators) + 1)
    live = high = 0
    for i, op in enumerate(graph.operators):
        for t in op.outputs:
            size = (prod(t.shape) * BITS.get(t.type, 64) + 7) // 8
            live += size
            release[last.get(t, i)] += size
        high = max(high, live)
        live -= release[i]
    return high


def state_ops(graph):
    """Protect reads, writes and intermediates of the named state ports."""
    states, updates = set(graph.states), graph.updates
    for op in graph.operators:
        writes = updates.intersection(op.outputs)
        if writes or states.intersection(op.inputs):
            yield op
            # A recurrent kernel returns both activations and new state. Only
            # the designated state result carries the state on to more readers.
            # Attention reads the cache and returns fresh activations.
            if op.builtin != "BATCH_MATMUL" and op.kind not in {
                "odml.runtime_bmm", "odml.sdpa_transposed", "odml.sparse_sdpa_transposed", "odml.sdpa"
            }:
                states.update(writes or op.outputs)


class Dependencies:
    """Maintain transitive predecessors as bit sets when a link adds an edge."""

    def __init__(self, graph):
        self.parents = []
        self.after = [[] for _ in graph.operators]
        self.before = []
        states = set(state_ops(graph))
        made, prev, barrier, start = {}, None, None, 0
        for i, op in enumerate(graph.operators):
            deps = {made[t] for t in op.inputs if t in made}
            if barrier is not None:
                deps.add(barrier)
            if op.fixed:
                deps.update(range(start, i))
                barrier, start = i, i + 1
            if op in states:
                if prev is not None:
                    deps.add(prev)
                prev = i
            self.parents.append(sorted(deps))
            bits = 1 << i
            for j in self.parents[-1]:
                self.after[j].append(i)
                bits |= self.before[j]
            self.before.append(bits)
            made.update(dict.fromkeys(op.outputs, i))

    def precede(self, other, start):
        if self.before[other] & (1 << start):
            return False
        if not self.before[start] & (1 << other):
            self.parents[start].append(other)
            self.after[other].append(start)
            extra = self.before[other]
            todo = [start]
            while todo:
                j = todo.pop()
                if extra & ~self.before[j]:
                    self.before[j] |= extra
                    todo.extend(self.after[j])
        return True

    def order(self):
        # Visit in file order. Pull just the missing prerequisites forward.
        done = set()
        for i in range(len(self.parents)):
            stack = [i]
            while stack:
                j = stack.pop()
                if j in done:
                    continue
                missing = [k for k in self.parents[j] if k not in done]
                if missing:
                    stack.append(j)
                    stack.extend(reversed(missing))
                else:
                    done.add(j)
                    yield j


def schedule(graph, reverse=False, window=None):
    nodes, outputs = frontier(graph)
    uses = readers(nodes)
    pos = {o: i for i, o in enumerate(graph.operators)}
    made, anchor, turns = {}, {}, set()
    deps = Dependencies(graph)
    for n in nodes:
        # A unary tree lives at its earliest arm. A fused reshape lives at its consumer.
        here = min(pos[o] for o in n.ops) if n.elem else pos[n.ops[-1]]
        anchor[n] = here
        choices = []
        for j, x in enumerate(n.inputs) if n.elem or exchangeable(n) else ():
            if not (exchangeable(n) if j else n.elem):
                continue
            p = made.get(x)
            if eligible(p, x, n, uses, outputs):
                choices.append((j, anchor[p]))
        if reverse:
            choices.reverse()
        for j, start in choices:
            q = made.get(n.inputs[1-j]) if len(n.inputs) == 2 else None
            if q is not None and anchor[q] != start:
                if window and start // window != anchor[q] // window:
                    continue
                if not deps.precede(anchor[q], start):
                    continue
            anchor[n] = start
            if j:
                turns.add(n.ops[-1])
            break
        made.update(dict.fromkeys(n.outputs, n))
    return flipped(changed(graph, [graph.operators[i] for i in deps.order()]), turns)


def ordered(graph, limit=None):
    if limit is None:
        limit = peak(graph) * 102 // 100
    best = sides(graph)
    count = steps(best)[0]
    for reverse in (False, True):
        for window in (None, 64, 16, 4):
            candidate = schedule(graph, reverse, window)
            if peak(candidate) <= limit:
                candidate = sides(candidate)
                score = steps(candidate)[0]
                if score < count:
                    best, count = candidate, score
                break
    return best


CHEAP = (UNARY - {'LOG', 'EXP', 'SIN', 'COS'}) | {'MUL', 'ADD', 'SLICE', 'RESHAPE'}


def candidates(graph):
    made = computed(graph)
    uses = readers(graph.operators)
    protected = set(state_ops(graph))
    counts = Counter(op.at for op in graph.operators)
    split = {t for op in graph.operators if counts[op.at] > 1 for t in op.outputs}
    kinds = UNARY | BINARY
    for op in graph.operators:
        if op.builtin not in CHEAP or op.fixed or op in protected or len(op.outputs) != 1:
            continue
        t = op.outputs[0]
        if (len(uses[t]) != 2 or t in graph.outputs or not 0 < prod(t.shape) <= 65536
                or sum(x in made for x in op.inputs) != 1):
            continue
        (a, i), (b, j) = uses[t]
        allowed = kinds | {'RESHAPE', 'odml.rope'} if op.kind == 'RESHAPE' else kinds
        # Keep one reader of each copy, even on later passes.
        if t in split or split.intersection(op.inputs) or a.at == b.at:
            continue
        if b.fixed or a.kind not in allowed or b.kind not in allowed:
            continue
        if op.kind == 'RESHAPE' and layout(op.inputs[0]) == layout(t):
            continue
        yield op, b, j


def duplicate(graph, choices):
    """Make the second value immediately before its use, then reconsider the links."""
    replacements = {}
    tensors, ops = list(graph.tensors), []
    for src, dst, j in choices:
        replacements.setdefault(dst, []).append((src, j))
    for op in graph.operators:
        if op in replacements:
            new = copy(op)
            new.inputs = list(op.inputs)
            for src, j in replacements[op]:
                second, t = copy(src), copy(src.outputs[0])
                t.index = len(tensors)
                tensors.append(t)
                second.outputs = [t]
                ops.append(second)
                new.inputs[j] = t
            op = new
        ops.append(op)
    out = changed(graph, ops)
    out.tensors = tensors
    return out


def copies(graph, limit):
    families = {}
    for src, dst, j in candidates(graph):
        key = src.kind, dst.kind, j, src.outputs[0].shape
        families.setdefault(key, []).append((src.outputs[0], j))
    for family in families.values():
        members = set(family)
        chosen, split = [], set()
        for s, d, j in candidates(graph):
            if (s.outputs[0], j) in members and not split.intersection(s.inputs):
                chosen.append((s, d, j))
                split.add(s.outputs[0])
        if not chosen:
            continue
        trial = sides(duplicate(graph, chosen))
        if peak(trial) <= limit and steps(trial)[0] <= steps(graph)[0] - len(chosen):
            graph = trial
    return graph


def arrange(graph, *, swap_only=False, allow_copies=True):
    """Repeat strict improvements within the first memory budget.

    A small single-result builtin with two readers can be computed again
    just before its second use if this saves a step.
    """
    if graph.problem:
        return graph
    limit = peak(graph) * 102 // 100
    count = steps(graph)[0]
    while True:
        result = sides(graph) if swap_only else ordered(graph, limit)
        if allow_copies and not swap_only:
            result = copies(result, limit)
        score = steps(result)[0]
        if score >= count:
            return graph
        graph, count = result, score
