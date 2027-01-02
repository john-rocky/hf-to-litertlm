"""The proof of an edit in place: the new graph is the old one but for the parts that the edit names.

    compare_graphs(old, new, claims)    every table, link and number of two graphs, read anew from their bytes
    compare_files(old, new, claims)     the same for two finished files, with all their other sections

An edit says what it has done as {signature: Claim}. Whatever a claim does not name has to be equal: kind, version, options and body
of every operator, name, size, type and scales of every tensor, every number. No code of the edit itself is used here, and nothing
has to be known about a layer: an operator that this tool has never seen is compared like all others, field by field.
"""
import hashlib
from collections import Counter
from typing import NamedTuple

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from .errors import Refused, Unusable
from .fields import Place, chosen, content, known, numbers, open_graph, readers, schema
from .folded import TURN, Parts, tensor_name
from .forms import version
from .pack import MADE, notes_about_model
from .skim import EFFECTS, MOE, NAMES

PROMPT = "prefill"  # the runtime takes every graph for one that reads a prompt whose name begins so (llm_litert_compiled_model_executor.cc)
SCORES = "logits"  # and this is the only name under which it knows the scores (litert_compiled_model_executor_utils.cc)
ABOUT = "LlmMetadataProto"  # the section with what a runtime has to know about the model


class Claim(NamedTuple):
    """What an edit says about one signature. All other operators and ports are said to be as they were."""

    gone: frozenset = frozenset()  # numbers of operators of the old graph that the new one does not have
    added: frozenset = frozenset()  # numbers of operators of the new graph that the old one does not have
    closed: tuple = ()  # names of outputs that the new graph does not have
    proofs: tuple = ()  # Join, Row, Fold and Turned of folded.py: how every added operator stands for old ones
    turned: tuple = ()  # names of states, [1, a, b] in the old graph and [1, b, a] in the new one


# Two graphs


class Difference(Refused):
    """The first place where two graphs differ."""


class Comparison:
    def __init__(self, old, new, claims=None, tidy=True):
        self.old, self.new, self.claims, self.tidy = old, new, claims or {}, tidy
        self.bodies, self.constants = {}, {}
        self.graphs_read = ({}, {})
        self.model()

    def differ(self, what):
        raise Difference(f"The new graph is not the old one: {what}.")

    def model(self):
        old, new = self.old.model, self.new.model
        for what, field in (("its version", "Version"), ("its description", "Description")):
            if getattr(old, field)() != getattr(new, field)():
                self.differ(what)
        for what, field in (("the list of its operators", "OperatorCodes"), ("the groups of its outside weights", "ExternalBufferGroups")):
            a, b = ([content(getattr(m, field)(i)) for i in range(getattr(m, field + "Length")())] for m in (old, new))
            if a != (b[: len(a)] if field == "OperatorCodes" else b):  # an operator that was added may be of a new kind, see nothing_left
                self.differ(what)
        for m in (old, new):
            known(m)
        a, b = ([(m.Metadata(i).Name(), m.Metadata(i).Buffer()) for i in range(m.MetadataLength())] for m in (old, new))
        if [n for n, _ in a] != [n for n, _ in b] or old.MetadataBufferLength() != new.MetadataBufferLength():
            self.differ("its notes")
        for (name, i), (_, j) in zip(a, b):
            self.constant(i, j, f"the note {name.decode()}")
        for i, j in zip(numbers(old, "MetadataBuffer"), numbers(new, "MetadataBuffer")):
            self.constant(i, j, "a note")
        self.signatures()
        if self.tidy:
            self.nothing_left()

    def signatures(self):
        old, new = self.old.signatures, self.new.signatures
        if list(old) != list(new) or set(self.claims) - set(old):
            self.differ("the graphs that can be called")
        used = Counter(s.SubgraphIndex() for s in old.values())
        turned = {name for claim in self.claims.values() for name in claim.turned}  # a state goes through all graphs, so it lies the same way in all
        for name, s in old.items():
            claim = self.claims.get(name, Claim())
            if claim != Claim() and used[s.SubgraphIndex()] > 1:
                raise Refused(f"The graph {name} is called by another name too, so it can not be edited alone.")
            known(s), known(new[name])
            ports = [[(p.Name().decode(), p.TensorIndex()) for p in (get(i) for i in range(count))] for get, count in (
                (s.Inputs, s.InputsLength()), (new[name].Inputs, new[name].InputsLength()),
                (s.Outputs, s.OutputsLength()), (new[name].Outputs, new[name].OutputsLength()),
            )]  # fmt: skip
            closed = [t for n, t in ports[2] if n in claim.closed]
            if len(closed) != len(claim.closed):
                self.differ(f"{name} did not have each of the outputs {', '.join(claim.closed)} once")
            ports[2] = [(n, t) for n, t in ports[2] if n not in claim.closed]
            if any({n for n, _ in p if n in turned} != set(claim.turned) for p in (ports[0], ports[2])):
                self.differ(f"a state of {name} does not lie as in the other graphs")
            states = {t for n, t in (*ports[0], *ports[2]) if n in turned}
            pairs = self.graph(s.SubgraphIndex(), new[name].SubgraphIndex(), claim, closed, name, states)
            for a, b, word in ((*ports[:2], "inputs"), (*ports[2:], "outputs")):
                if [n for n, _ in a] != [n for n, _ in b] or any(pairs.get(i) != j for (_, i), (_, j) in zip(a, b)):
                    self.differ(f"the {word} of {name}")

    def read(self, side, index):
        """(SubGraph, tensors, operators) of one side; read once."""
        found, model = self.graphs_read[side], (self.old, self.new)[side].model
        if index not in found:
            if not 0 <= index < model.SubgraphsLength():
                raise Unusable("the graph is damaged: it names a part that it does not have")
            g = model.Subgraphs(index)
            known(g)
            found[index] = g, [g.Tensors(i) for i in range(g.TensorsLength())], [g.Operators(i) for i in range(g.OperatorsLength())]
            if any(op.LargeCustomOptionsOffset() > 1 for op in found[index][2]):
                raise Refused("An operator of this graph has its options behind the tables, where a copy would lose them.")
        return found[index]

    def graph(self, i, j, claim, closed, where, states=frozenset()):
        """Compares two graphs, operator by operator. Returns {tensor of the old one: tensor of the new one}. `states` are the tensors of the
        old one that lie the other way in the new one."""
        (old, old_tensors, before), (new, new_tensors, after) = self.read(0, i), self.read(1, j)
        if old.Name() != new.Name() or old.DebugMetadataIndex() != new.DebugMetadataIndex():
            self.differ(f"the name of {where}")
        pairs, back = {-1: -1}, {-1: -1}

        def pair(a, b):
            if a not in pairs and b not in back:
                pairs[a], back[b] = b, a  # first, because the scales of a tensor may be a tensor themselves
                x, y = self.tensor(old_tensors[a], a in states), self.tensor(new_tensors[b])
                label = tensor_name(old_tensors, a)
                if x[0] != y[0]:
                    self.differ(f"{label} in {where}")
                if len(x[1]) != len(y[1]) or not all(pair(m, n) for m, n in zip(x[1], y[1])):
                    self.differ(f"the scales of {label} in {where}")
                self.constant(old_tensors[a].Buffer(), new_tensors[b].Buffer(), label)
                self.weight(old_tensors[a].ExternalBuffer(), new_tensors[b].ExternalBuffer(), label)
            return pairs.get(a) == b and back.get(b) == a

        def all_pair(a, b, what):
            if len(a) != len(b) or not all(pair(m, n) for m, n in zip(a, b)):
                self.differ(what)

        all_pair(numbers(old, "Inputs"), numbers(new, "Inputs"), f"the inputs of {where}")
        kept, others = [k for k in range(len(before)) if k not in claim.gone], [k for k in range(len(after)) if k not in claim.added]
        if len(kept) != len(others):
            self.differ(f"{where} has {len(others)} of its old operators, and {len(kept)} should be there")
        for a, b in zip(kept, others):
            what = f"operator {a} of {where} ({self.old.codes[before[a].OpcodeIndex()]})"
            if self.operator(self.old, before[a]) != self.operator(self.new, after[b]):
                self.differ(what)
            for x, y in zip(self.bodies_of(before[a]), self.bodies_of(after[b]), strict=True):
                self.body(x, y, what)
            for get in ("Inputs", "Outputs", "Intermediates"):
                all_pair(numbers(before[a], get), numbers(after[b], get), what)
        outputs = numbers(old, "Outputs")
        for t in closed:
            outputs.remove(t)
        all_pair(outputs, numbers(new, "Outputs"), f"the outputs of {where}")
        values = Parts(self, (old, old_tensors, before), (new, new_tensors, after), pair, back, where, states).prove(claim.proofs)
        cut, remade = ({t for k in some for t in numbers(ops[k], "Outputs")} for some, ops in ((claim.gone, before), (claim.added, after)))
        for a, b in pairs.items():
            if (a in cut or b in remade) and values.get(b) != a:  # what stays reads something that nobody makes any more, or another thing
                self.differ(f"{tensor_name(old_tensors, a)} in {where} is made by another operator, or by none")
        if claim.added:
            self.in_order(new, new_tensors, after, where)
        if self.tidy:
            self.no_loose_tensors(old_tensors, before, new_tensors, after, claim, pairs, back, pair, where)
        return pairs

    def in_order(self, graph, tensors, operators, where):
        """Every operator stands behind those that make its inputs, and every tensor is made once."""
        makes = Counter(t for op in operators for t in numbers(op, "Outputs") if t >= 0)
        made = set(numbers(graph, "Inputs"))
        for k, op in enumerate(operators):
            if any(t in makes and t not in made for t in numbers(op, "Inputs")) or any(makes[t] > 1 for t in numbers(op, "Outputs")):
                self.differ(f"operator {k} of {where} stands in front of one that makes its input, or makes what another one makes")
            made |= set(numbers(op, "Outputs"))

    def body(self, i, j, what):
        """Bodies of composites, branches and loops. Many operators share one."""
        if (i, j) not in self.bodies:
            self.bodies[i, j] = True
            self.graph(i, j, Claim(), (), f"the body of {what}")

    def operator(self, graph, op):
        """What an operator is, without its links to tensors and bodies."""
        cut = lambda kind, field, value: None if field in ("inputs", "outputs", "intermediates") and kind == "Operator" or is_body(field) else value
        return content(op, cut)

    def bodies_of(self, op):
        out = []
        for field, get in (("builtinOptions", "BuiltinOptions"), ("builtinOptions2", "BuiltinOptions2")):
            if options := chosen(op, field, get):
                for name, read, is_list, _ in schema(type(options).__name__)[1]:
                    if is_body(name):
                        out += numbers(options, read) if is_list else [getattr(options, read)()]
        return [i for i in out if i >= 0]

    def tensor(self, tensor, turned=False):
        """(what a tensor is without its links, [tensors that hold its scales]). `turned`: what it is with its last two axes exchanged."""
        links = []

        def link(kind, field, value):
            if kind == "Tensor" and field in ("buffer", "externalBuffer"):
                return bool(value)
            if kind in ("BlockwiseQuantization", "MultiAxisQuantization") and field in ("scales", "zeroPoints"):
                links.append(value)
                return None
            if turned and kind == "Tensor" and field in ("shape", "shapeSignature") and value:
                return value[0], np.frombuffer(value[1], value[0])[TURN].tobytes()
            return value

        return content(tensor, link), links

    def scales_of(self, tensor):
        """The tensors that hold the scales of this one. Most have their scales themselves, which is quick to see."""
        q = tensor.Quantization()
        return self.tensor(tensor)[1] if q is not None and q.DetailsType() else []

    def constant(self, i, j, name):
        """Two buffers: the same numbers, stored in the same way."""
        if (i, j) in self.constants:
            return
        self.constants[i, j] = True
        (a, x), (b, y) = ((g.model.Buffers(n), g.inside[n]) for g, n in ((self.old, i), (self.new, j)))
        known(a), known(b)
        if (a.DataIsNone(), a.Offset() > 1) != (b.DataIsNone(), b.Offset() > 1) or not same_bytes(x, y):
            self.differ(f"the numbers of {name}")

    def weight(self, i, j, name):
        """Two weights in a section of their own. Their numbers in the lists of the graphs may differ, and so may their places."""
        if (i, j, "outside") in self.constants:
            return
        self.constants[i, j, "outside"] = True
        same = bool(i) == bool(j)
        if same and i:
            a, b = (content(g.stored[n], lambda kind, field, value: None if field in ("id", "offset") else value) for g, n in ((self.old, i), (self.new, j)))
            same = a == b and same_bytes(self.old.outside[i], self.new.outside[j])
        if not same:
            self.differ(f"the numbers of {name}")

    def no_loose_tensors(self, old, before, new, after, claim, pairs, back, pair, where):
        """A tensor of the new graph that no operator and no port names was as lonely in the old one."""
        added = {t for k in claim.added for t in tensors_of(after[k])}
        cut = {t for k in claim.gone for t in tensors_of(before[k])}
        cut |= {x for t in cut if t >= 0 for x in self.scales_of(old[t])}
        loose = [t for t in range(len(new)) if t not in back and t not in added]
        lonely = [t for t in range(len(old)) if t not in pairs and t not in cut]
        if len(loose) != len(lonely) or not all(pair(a, b) for a, b in zip(lonely, loose)):
            self.differ(f"{where} has {len(loose)} tensors that nothing uses, and the old one had {len(lonely)}")

    def of_claims(self, side):
        """(graphs, constants, outside weights) that are named by the operators which were cut (side 0) or added (side 1)."""
        graphs, constants, outside, waiting = set(), set(), set(), []

        def follow(tensors, op):
            waiting.extend(self.bodies_of(op))
            for t in tensors_of(op):
                for x in [t, *self.scales_of(tensors[t])] if t >= 0 else ():
                    if x >= 0:
                        constants.add(tensors[x].Buffer())
                        outside.add(tensors[x].ExternalBuffer())

        for name, claim in self.claims.items():
            _, tensors, operators = self.read(side, (self.old, self.new)[side].signatures[name].SubgraphIndex())
            for k in (claim.gone, claim.added)[side]:
                follow(tensors, operators[k])
        while waiting:
            if (i := waiting.pop()) not in graphs:
                graphs.add(i)
                _, tensors, operators = self.read(side, i)
                for op in operators:
                    follow(tensors, op)
        return graphs, constants, outside

    def nothing_left(self):
        """The new graph has no body and no constant that is there for nothing, unless the old one had it too."""
        kinds = {op.OpcodeIndex() for i in self.graphs_read[1] for op in self.read(1, i)[2]}
        if set(range(self.old.model.OperatorCodesLength(), self.new.model.OperatorCodesLength())) - kinds:
            self.differ("the list of its operators")
        left = []
        for side, graph in enumerate((self.old, self.new)):
            seen = [set(self.graphs_read[side]), *({k[side] for k in self.constants if len(k) == n} | {0} for n in (2, 3))]
            seen = [a | b for a, b in zip(seen, self.of_claims(side))]
            m = graph.model
            left.append((m.SubgraphsLength() - len(seen[0]), m.BuffersLength() - len(seen[1]), m.ExternalBuffersLength() - len(seen[2] - {0})))
        for word, had, has in zip(("graphs", "constants", "outside weights"), *left):
            if has != had:
                self.differ(f"it has {has} {word} that nothing uses, and the old one had {had}")


def is_body(field):
    return "ubgraph" in field


def tensors_of(op):
    return [t for get in ("Inputs", "Outputs", "Intermediates") for t in numbers(op, get)]


def same_bytes(a, b):
    if a is None or b is None or a == b:
        return a == b
    return a.count == b.count and all(np.array_equal(np.frombuffer(x, "u1"), np.frombuffer(y, "u1")) for x, y in zip(a.pieces(), b.pieces()))


# What a claim has to fulfil


def has_effect(graph, op, seen=None):
    """Whether an operator may do more than compute its outputs: it is of such a kind, holds one in its body, or changes a variable."""
    seen = set() if seen is None else seen
    kind = graph.codes[op.OpcodeIndex()]
    if kind in EFFECTS or kind not in NAMES | {MOE} or not op.OutputsLength() or any(numbers(op, "MutatingVariableInputs")):
        return True
    if op.BuiltinOptions2Type() == tfl.BuiltinOptions2.StableHLOCompositeOptions:
        body = chosen(op, "builtinOptions2", "BuiltinOptions2").DecompositionSubgraphIndex()
        if body not in seen:
            seen.add(body)
            g = graph.model.Subgraphs(body)
            return any(has_effect(graph, g.Operators(i), seen) for i in range(g.OperatorsLength()))
    return False


def check_claims(old, claims):
    """What was cut worked for the closed outputs only, and had no effect of its own. What was put into another form is there once, and its
    effects come in the old order."""
    for name, claim in claims.items():
        s = old.signatures[name]
        g = old.model.Subgraphs(s.SubgraphIndex())
        operators = [g.Operators(i) for i in range(g.OperatorsLength())]
        proven = [i for p in claim.proofs for i in p.old]  # these did not go; they stand in an operator that was added
        if sorted(p.new for p in claim.proofs) != sorted(claim.added) or len(set(proven)) != len(proven) or not claim.gone.issuperset(proven):
            raise Refused(f"An operator was added to {name}, and nothing shows that it computes what others did before.")
        cut = claim.gone.difference(proven)
        made = {t for i in cut for t in numbers(operators[i], "Outputs")}
        variables = {i for i in range(g.TensorsLength()) if g.Tensors(i).IsVariable()}
        for i, op in enumerate(operators):
            if i not in claim.gone and made & set(numbers(op, "Inputs")):  # for what was put into another form, folded.py looks at that
                raise Refused(f"Operator {i} of {name}, which stays, reads what an operator makes that was cut.")
            if i in cut and (has_effect(old, op) or variables & set(numbers(op, "Inputs"))):
                raise Refused(f"Operator {i} of {name} was cut, and it may do more than compute its outputs.")
            if i in proven and variables & set(numbers(op, "Inputs")):
                raise Refused(f"Operator {i} of {name} reads a variable, and the edit would move it.")
        if proven:
            olds, stay = {p.new: p.old for p in claim.proofs}, (i for i in range(len(operators)) if i not in claim.gone)
            order = [i for n in range(len(operators) - len(claim.gone) + len(claim.added)) for i in (olds[n] if n in olds else [next(stay)])]
            effects = [i for i in order if has_effect(old, operators[i])]
            if effects != sorted(effects):
                raise Refused(f"The edit changes the order of operators of {name} that may do more than compute their outputs.")
        for p in (s.Outputs(i) for i in range(s.OutputsLength())):
            if p.TensorIndex() in made and p.Name().decode() not in claim.closed:
                raise Refused(f"The output {p.Name().decode()} of {name} is made by an operator that was cut.")


def only_prompt_ends(old, claims):
    """The edit of the prompt's end may close nothing but the scores of a prompt graph, and may add nothing."""
    for name, claim in claims.items():
        if not name.startswith(PROMPT) or claim.closed != (SCORES,) or claim.added:
            raise Refused(f"The end of {name} can not be cut in this way: only the scores of a prompt are never read.")


def compare_graphs(old, new, claims, tidy=True):
    """Raises Refused at the first thing that is not as the claims say. Returns what was compared, in numbers.

    `tidy` asks as well that nothing in the new graph is there for nothing, unless the old one had it too."""
    check_claims(old, claims)
    c = Comparison(old, new, claims, tidy)
    return {
        "what": "every operator, tensor and number of the new graph is the one of the old graph, but for what the edits cut or joined, and that has a proof of its own",
        "signatures": len(old.signatures),
        "bodies": len(c.bodies),
        "constants": sum(len(k) == 2 for k in c.constants),
        "outside_weights": sum(len(k) == 3 and k[0] != 0 for k in c.constants),
        "passed": True,
    }


def compare_files(old, new, graph_of, claims, changed_notes={}, runtime="", *, checked_embedder=False, restore_lifts=True, schedule=None):
    """`old` and `new` are open Containers, graph_of(container) the section with the edited graph, changed_notes what the header says about
    that section in place of the old notes. `runtime` is the release that the new file asks for, where an edit
    needs a later one. Everything else has to be equal."""
    from .line_ends import KIND, LineEnds, only_line_ends
    from .origin import NAME, named_model
    from .stop_list import StopList
    from .thought_marks import matches

    of_the_file = "uuid", "creation_timestamp", *MADE  # these do not speak of the model
    notes = [{k: v for k, v in c.system.items() if k not in of_the_file} for c in (old, new)]
    if NAME in notes[1] and (named := named_model(old.system)):
        notes[0][NAME] = "@".join(filter(None, named))
    sections = old.sections, new.sections
    if checked_embedder:
        from .check_embedder import is_embedder

        sections = tuple([s for s in parts if not is_embedder(s)] for parts in sections)
    if notes[0] != notes[1] or len(sections[0]) != len(sections[1]):
        raise Refused("The new file does not have the sections and notes of the old one.")
    new.check_hashes()
    changed = graph_of(old), graph_of(new)
    marks = matches(old, new, runtime)
    for a, b in zip(*sections):
        notes = [{k: v for k, v in s.items.items() if k != "sha256"} for s in (a, b)]
        if a is changed[0]:
            notes[0] |= changed_notes
        if a.number != b.number or notes[0] != notes[1]:
            raise Refused(f"The section {a.kind} of the new file is not described as in the old one.")
        # Weights that only the edited graph reads may lie in other places. They are compared one by one, with the graph.
        if a is changed[0] or a.kind == "TFLiteWeights" and readers(old, a) == [changed[0]]:
            continue
        if a.kind == ABOUT:
            plan = StopList(old, only=None, lines=LineEnds(old))
            before, after = plan.packed or old.data(a), new.data(b)
            if (not plan.token or marks) and (before == after or runtime and only_later(before, after, a.number, runtime)):
                continue
            raise Refused("The section LlmMetadataProto differs from the planned reply settings.")
        if marks and a.kind == KIND:
            continue
        if a.kind == KIND and old.data(a) != new.data(b) and only_line_ends(old.data(a), new.data(b)):
            continue
        if digest(old, a) == digest(new, b):
            continue
        raise Refused(f"The section {a.kind} of the new file is not that of the old one.")
    graph = open_graph(new, changed[1])
    if schedule:
        schedule.original_order(graph)
    if changed_notes and restore_lifts:
        from .check_lift import Restored

        graph = Restored(graph).tables()
    return compare_graphs(open_graph(old, changed[0]), graph, claims) | {"sections": len(old.sections)}


def only_later(old, new, kind, runtime):
    """Whether two notes about a model differ only in the release that they ask for, and the new one names `runtime` or a later one."""
    old, new = notes_about_model(kind, old), notes_about_model(kind, new)
    asked = [version(notes.min_runtime_version or "0") for notes in (old, new)]
    old.min_runtime_version = new.min_runtime_version
    return asked[1] >= max(asked[0], version(runtime)) and old.SerializeToString(deterministic=True) == new.SerializeToString(deterministic=True)


def digest(container, section):
    out = hashlib.sha256()
    for piece in Place(container.source, section.begin, section.end - section.begin).pieces():
        out.update(piece)
    return out.digest()
