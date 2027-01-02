"""Edits a finished graph in place: what an edit does not name is copied as it is, whether this tool knows it or not.

    plan = plan_edits(container)     raises Refused, with one sentence, where there is nothing to edit; behind the container the names
                                     of edits that are made only for those who ask, such as precision.FORM
    plan.edits, plan.operators, plan.report, plan.facts      what would change; only small parts of the file are read for it
    plan.sections                    the new file in order; the new graph is proved here, against the old one
    plan.check(path)                 reads the finished file again and proves it once more
    plan.run(path, threads, gpu)     runs both files on a CPU: the same caches, scores and answers? With `gpu` on a GPU as well
    plan_of_pair(old, new)           the plan again, from the two files

An edit finds its place in a graph and says what it will do, as {signature: Claim}; then it changes the tables. check_inplace.py
compares both graphs afterwards, operator by operator and number by number, and refuses everything that no claim names.
"""
import os
import re
from functools import cached_property
from typing import Callable, NamedTuple

import numpy as np

from . import contract, conv_state, empty_places, forms as ledger, gate, half_places, lift, linear, linear_counts, linear_rows, norms, precision
from .check_inplace import ABOUT, PROMPT, SCORES, Claim, compare_files, compare_graphs, only_prompt_ends
from .container import Container
from .errors import Refused, Unusable
from .fields import Rows, open_graph, readers
from .forms import version
from .given import opened
from .kinds import check_notes, compiled, no_decoder
from .line_ends import LineEnds
from .old_graph import OUTSIDE, Model
from .pack import PAGE, with_oldest_runtime
from .regraph import Stretch, Uses, read_tables, sweep, take_out, written
from .report import other_senses
from .skim import Skim
from .stop_list import StopList


# Notes inside a graph that say nothing about single operators. Others may: "model_control_dependencies" is a list of their numbers.
NOTES = {
    "min_runtime_version", "keep_stablehlo_constant", "buffer_location", "reduced_precision_support", "CONVERSION_METADATA",
    "odml.litert_lm.runtime_state_schema",  # the caches, by the names that the graphs have for them
}  # fmt: skip

# The inputs that the runtime fills for every call (runtime/executor/litert_compiled_model_executor_utils.cc). Any other one may be a state.
FILLED = {
    "tokens", "token_ids", "embeddings", "per_layer_embeddings", "input_pos", "positions", "mrope_pos", "param_tensor",
    "mask", "attn_mask", "local_mask", "attn_mask_local", "local_attn_mask",
}  # fmt: skip


class NothingToEdit(Refused):
    """The file could be edited, but it is as an edit would leave it already."""


# The edits


def prompt_ends(skim):
    """The scores of the prompt graphs, and every operator that works only for them.

    The runtime takes the next token always from `decode`, which gets the last token of the prompt, so nobody reads these scores.
    """
    if SCORES not in dict(skim.signatures["decode"].outputs):
        raise Refused(f"The runtime knows the scores of the next token by the name `{SCORES}`, and `decode` in this file gives none.")
    claims, called = {}, [c.graph.index for c in skim.signatures.values()]
    for name, call in skim.signatures.items():
        scores = [t for port, t in call.outputs if port == SCORES]
        if not name.startswith(PROMPT):
            continue
        if not scores:
            if others := no_states(call):
                raise Refused(f"The in-place edit cannot remove the extra result {others[0]} of {name}.")
            continue
        outputs = [t for _, t in call.outputs]
        if called.count(call.graph.index) > 1 or len(scores) > 1 or outputs.count(scores[0]) > 1:
            raise Refused(f"The graph {name} or its scores have more than one name, so its end can not be cut.")
        if sorted(outputs) != sorted(call.graph.outputs):
            raise Refused(f"The outputs of the graph {name} are not those that it can be asked for.")
        gone = without_reader(call.graph, {t for port, t in call.outputs if port != SCORES})
        if not gone:
            raise Refused(f"No operator of the graph {name} works for the scores alone.")
        if state := written_in_place(call, gone):
            raise Refused(
                f"The graph {name} does not give back its input {state}, and an operator that works only for the scores reads it. If that is a "
                "state, the operator may write it where it lies, so the end of the prompt can not be cut."
            )
        claims[name] = Claim(gone=frozenset(gone), closed=(SCORES,))
    return claims


def no_states(call):
    """Outputs that are neither the scores nor a cache or state. States have names that begin with kv_, or come in under the same name."""
    inputs = dict(call.inputs)
    return sorted(port for port, _ in call.outputs if port != SCORES and port not in inputs and not port.startswith("kv_"))


def without_reader(graph, wanted):
    """The operators whose outputs lead to nothing that is wanted. One that may do more than compute its outputs stays."""
    wanted, gone = set(wanted), set()
    for i in reversed(range(graph.count)):  # the format asks that an operator stands behind those that make its inputs
        op = graph.operators[i]
        if wanted.isdisjoint(op.outputs) and not op.has_effect and not any(map(graph.is_variable, op.inputs)):
            gone.add(i)
        else:
            wanted.update(op.inputs)
    return gone


def written_in_place(call, gone):
    """An input that the runtime does not fill by itself and that the graph does not give back, if one of the operators in `gone` reads it: a
    state, perhaps, that nothing but a write into its very memory keeps, and no output shows that. What is made of it and is as large may
    lie in the same memory."""
    given = {port for port, _ in call.outputs}
    held = {t: port for port, t in call.inputs if port not in FILLED and port not in given}
    size = lambda t: int(np.prod(call.graph.shape(t), dtype=np.int64))
    for i, op in enumerate(call.graph.operators if held else ()):
        for t in (t for t in op.inputs if t in held):
            if i in gone:
                return held[t]
            held.update({made: held[t] for made in op.outputs if size(made) == size(t)})
    return None


def unread_scores(skim):
    """What the prompt graphs compute for nothing, in a sentence with its share of their multiplications; None if they end at the caches."""
    if not (claims := prompt_ends(skim)):
        return None
    call, share, unknown = share_of(skim, claims)
    shapes = [c.graph.shape(dict(c.outputs)[SCORES]) for c in (call, skim.signatures["decode"])]
    count = int(np.prod(shapes[0][:-1]))
    whose = f"of all {count:,} tokens" if count > 1 else "of their last token"
    part = f"{100 * share:.0f} %" if share >= 0.01 else "less than 1 %"
    notes = [f"with a cache of {slots:,} tokens"] if (slots := slots_of(skim)) else []
    notes += [f"not counted: {', '.join(unknown)}"] if unknown else []
    return (
        f"The prompt graphs compute the next-word scores {whose} ({SCORES} {shapes[0]}, in decode {shapes[1]}), and the runtime reads none "
        f"of them. With all that works for them alone, that is {part} of the multiplications{' (' * bool(notes)}{'; '.join(notes)}{')' * bool(notes)}."
    )


def stored_slots(skim):
    """The length of the caches as it stands in the graph, by the mask of `decode`; None if it has no mask. A prime only holds the place of the real one."""
    call = skim.signatures["decode"]
    return max((max(call.graph.shape(t)) for name, t in call.inputs if "mask" in name), default=None)


def slots_of(skim):
    """How many tokens the caches hold once the file is open."""
    slots = stored_slots(skim)
    return opened(slots) if slots else slots


def share_of(skim, claims):
    """(the longest prompt graph with a claim, the part of its multiplications that goes away, names of operators that are not counted)"""
    call = max((skim.signatures[name] for name in claims), key=lambda c: (c.tokens, c.graph.count))
    every, unknown = skim.multiplications(call.graph)
    cut, _ = skim.multiplications(call.graph, claims[call.name].gone)
    return call, cut / every if every else 0.0, sorted(re.sub("^custom operator ", "", name) for name in unknown)


class Edit(NamedTuple):
    name: str
    what: str
    find: Callable  # find(skim) -> claims; reads only what it needs
    change: Callable  # change(model, claims): edits the tables, a ModelT, as if it were the only edit; returns None, or see Plan._change
    allowed: Callable  # allowed(old, claims) raises Refused where a claim says more than this edit may do
    runtime: str = ""  # the first release whose GPU path knows what the edit makes, if a file needs that one from now on
    form: str = ""  # its name in forms.json, if it has one
    operator: str = ""  # the operator that it makes of several, for which a GPU has a kernel; a CPU runs the old ones inside it
    asked: bool = False  # whether it is made only for those who ask for it by that name


EDITS = [
    Edit(
        "prompt_end",
        "The prompt graphs end at the caches: the scores of the prompt, which the runtime never reads, are no longer computed.",
        prompt_ends,
        take_out,
        only_prompt_ends,
    ),
    Edit(
        "linear_block",
        "Each layer with linear attention is one operator, for which a GPU has a kernel; two or three of its small matrices lie behind each other in a new one.",
        lambda skim: linear.find(skim, prompt_ends(skim)),
        linear.change,
        linear.only_layers,
        "0.20.0",
        "linear_attention.block",
        linear.NAME,
    ),
    Edit(
        "linear_rows",
        "Each layer with linear attention is one operator, for which a GPU has a kernel, and the convolution in front of it computes its SiLU too; two of its small matrices lie behind each other in a new one.",
        lambda skim: linear_rows.find(skim, prompt_ends(skim)),
        linear_rows.change,
        linear.only_layers,
        "0.20.0",
        "linear_attention.block",
        linear.NAME,
    ),
    Edit(
        "linear_counts",
        "Each layer with linear attention is one operator, for which a GPU has a kernel; two of its small matrices lie behind each other in a new one.",
        lambda skim: linear_counts.find(skim, prompt_ends(skim)),
        linear_counts.change,
        linear.only_layers,
        "0.20.0",
        "linear_attention.block",
        linear.NAME,
    ),
    Edit(
        "rms_norm",
        "Replace supported RMS-normalization sequences with a single odml.rms_norm operator.",
        norms.find,
        norms.change,
        norms.only_norms,
        ledger.OLDEST_RUNTIME,
        ledger.NORM,
        norms.NAME,
    ),
    Edit(
        "conv_state",
        "The state of each short convolution lies the way that a GPU takes it since LiteRT-LM 0.20.0. The old file does not open on a GPU there.",
        conv_state.find,
        conv_state.change,
        conv_state.only_states,
        "0.20.0",
        operator=conv_state.NAME,
    ),
    Edit(
        "half_products",
        "The large matrix products run in 16 bits on a GPU, and all other numbers stay in 32 bits.",
        half_places.find,
        half_places.change,
        half_places.only_products,
        form=half_places.FORM,
        asked=True,
    ),
]


def forms_in_place():
    """The names of the forms that need no graph written anew."""
    return precision.NOTES.keys() | {edit.form for edit in EDITS if edit.form}


# The plan


def find_decoder(container):
    """The section with the graph that the runtime drives."""
    models = [s for s in container.sections if s.kind == "TFLiteModel" and
              (s.model_type.endswith("prefill_decode") or not s.model_type and "decode" in Model(container.source, s.begin).signature_names)]
    if len(models) != 1:
        raise no_decoder(container.sections) if not models else Refused(f"The file has {len(models)} decoders; this tool takes files with one.")
    check_notes(container.sections)
    if refusal := compiled(Model(container.source, models[0].begin)):
        raise refusal
    return models[0]


def plan_edits(container, forms=(), head=False, path=None, *, for_check=False, threads=None, runtime=None):
    """`forms`: names of edits that somebody asks for. `threads`: for half_places.py, which runs the decoder."""
    return Plan(container, forms, without=ledger.in_place_without(path), head=head, for_check=for_check, threads=threads, path=path, runtime=runtime)


def edit_claims(edit, skim, found, chosen=None):
    """An RMS norm inside a previously claimed block belongs to that block, and so does a product. `chosen`: the matrices for half_places.py."""
    if edit.form not in (ledger.NORM, half_places.FORM):
        return edit.find(skim)
    covered = {}
    for _, claims in found:
        for name, claim in claims.items():
            covered[name] = covered.get(name, frozenset()) | claim.gone
    return edit.find(skim, covered, chosen) if edit.form == half_places.FORM else edit.find(skim, covered)


def plan_of_pair(old, new, head=False):
    """The plan that should have made `new` from `old`. Whether it did, plan.check(new) says. The two files tell which forms were asked for."""
    a, b = Container(old), Container(new)
    activation = precision.changed_form(*(find_decoder(c).items.get(precision.NOTE) for c in (a, b)))
    asked = [activation] if activation else []
    before, after = (Skim(Model(c.source, find_decoder(c).begin)) for c in (a, b))
    names = {edit.form for edit in EDITS if edit.form}
    found, half, gone = [], frozenset(), {}
    for edit in EDITS:
        if edit.form == half_places.FORM:
            if half := half_places.chosen_in(before, after, gone):
                asked.append(edit.form)
            continue
        claims = edit_claims(edit, before, found)
        if edit.form and (not claims or edit.find(after)):
            continue
        for name, claim in claims.items():
            gone[name] = gone.get(name, frozenset()) | claim.gone
        if edit.form:
            found.append((edit, claims))
            asked.append(edit.form)
    return Plan(a, asked, without=names, head=head, chosen=half)


class Plan:
    def __init__(self, container, forms=(), without=(), head=False, *, for_check=False, chosen=None, threads=None, path=None, runtime=None):
        """`without`: names of edits that are not made by themselves, but only where `forms` has them. `chosen`: the matrices whose products
        run in 16 bits, where that is known."""
        self.for_check = for_check
        activation = precision.requested(forms)
        self.container, self.section = container, find_decoder(container)
        self.only_on_a_gpu = precision.gpu_only(self.section.items.get("backend_constraint"))
        self.skim = Skim(gate.validate(container, self.section))
        self.already_lifted = False
        if precision.plain_half(self.section):
            # The plain layer reader can mistake the extra factors for a change to the model.
            self.already_lifted = lift.already_lifted(self.skim.model)
            if activation != precision.ACCUM and (activation or self.already_lifted):
                raise lift.Unsafe("The decoder already asks for 16-bit floats. This tool leaves its scales and operators as they are.")
        if "decode" not in self.skim.signatures:
            raise no_decoder(container.sections)
        if activation == precision.ACCUM and any(port.startswith("kv_cache_mr_") for port, _ in self.skim.signatures["decode"].inputs):
            from .mamba import requires_full

            raise requires_full(activation)
        for note in self.skim.model.table.tables(6):
            if note.text(0) not in NOTES:
                raise Refused(f"The graph has the note `{note.text(0)}`, which may name operators by their numbers, and an edit changes those.")
        every, found = [], []
        self.header, self.choice = {}, None
        already = self.section.items.get("products") == precision.HALF
        if half_places.FORM in forms:
            if path == "cpu":
                raise Unusable(f"{half_places.FORM} needs a GPU, so omit --path cpu.")
            if already:
                raise Refused("The large products of this file run in 16 bits already.")
            if activation or not precision.fact(self.section) or precision.takes_half(self.skim):
                raise Refused(f"{half_places.FORM} is for a decoder that asks a GPU for 32-bit numbers in every product, and it keeps that note. Give no other form for the numbers.")
            if chosen is None:
                self.choice = half_places.choose(container, self.section, self.skim, threads or min(8, os.cpu_count() or 1))
                chosen = self.choice.chosen
            self.header = half_places.HEADER
        for edit in EDITS:
            if edit.form == ledger.NORM and edit.form in without and edit.form not in forms:
                continue
            if edit.form == half_places.FORM and edit.form not in forms and (already or not precision.fact(self.section) or precision.takes_half(self.skim)):
                continue
            if claims := edit_claims(edit, self.skim, found, chosen):
                every.append((edit, claims))
                if edit.form in forms or not edit.asked and edit.form not in without:
                    found.append((edit, claims))
        if unknown := sorted(set(forms) - forms_in_place()):
            raise Refused(f"{', '.join(unknown)} needs a graph that is written anew, and this tool does not know all layers of this model.")
        self.notes = precision.notes_for(self.section, self.skim, activation) if activation else {}
        if idle := sorted(set(forms) - precision.NOTES.keys() - {edit.form for edit, _ in found}):
            raise Refused(f"{', '.join(idle)} was asked for, and this file has nothing that it could change.")
        self.facts = [x for x in (conv_state.fact(self.skim), empty_places.fact(self.container, self.skim), unread_scores(self.skim), precision.fact(self.section)) if x]
        self.facts += [f"Only for those who ask, with --form {edit.form}: {edit.what}" for edit, _ in every if edit.asked and edit.form not in forms]
        if not found and not self.notes and not head:
            nothing = NothingToEdit(" ".join(["The prompt graphs of this file end at the caches already; there is nothing that can be edited in place.", *self.facts]))
            nothing.way_out = precision.way_out(self.section, self.skim, forms, path, container=container, runtime=runtime)
            raise nothing
        self.facts += [x for x in [other_senses(container)] if x]
        self.lines = LineEnds(container)
        self.stops = StopList(container, only=None, lines=self.lines)
        self.found, self.claims, self.order = found, {}, {}
        for name in dict.fromkeys(name for _, claims in found for name in claims):
            count = self.skim.signatures[name].graph.count
            self.claims[name], self.order[name] = together(count, [claims[name] for _, claims in found if name in claims])
        self.edits = [{"name": edit.name, "what": self.choice.what if self.choice and edit.form == half_places.FORM else edit.what} for edit, _ in found]
        if self.header:
            self.edits[-1]["warning"] = precision.HALF_WARNING if self.choice else f"{precision.HALF_WARNING} This check did not read the largest values again. The command file reads them before it writes."
            self.facts += self.choice.facts() if self.choice else ()
        self.runtime = max((edit.runtime for edit, _ in found if edit.runtime), key=version, default="")
        self.activation_runtime = precision.oldest_runtime(activation)
        self.runtime = max(self.runtime, self.activation_runtime, contract.expert_runtime(self.skim.model), key=version)
        if self.notes:
            self.edits.append({"name": activation, "what": precision.what(self.section, activation), "warning": precision.WARNING})
        self.lifts = lift.inspect(container, self.section) if self.notes else None
        self.report = {}
        # A cut can drop a reader and a join can change the power. Check the final rows while planning.
        self.prepared = self._new_graph() if self.lifts and self.found else None
        if self.notes:
            self.facts.append(lift.fact(self.lifts.rows if self.lifts else 0))
        self.report.update(self._report())

    @cached_property
    def operators(self):
        """{signature: operators before and after}"""
        out = {}
        for name, call in self.skim.signatures.items():
            claim = self.claims.get(name, Claim())
            out[name] = {"before": call.graph.count, "after": call.graph.count - len(claim.gone) + len(claim.added)}
            if self.lifts:
                out[name]["after"] += self.lifts.count(name).total()
        return out

    def _report(self):
        report = {"edits": self.edits, "operators": self.operators, "facts": self.facts}
        ends = next((claims for edit, claims in self.found if edit.find is prompt_ends), None)
        if not ends:
            return report
        call, share, unknown = share_of(self.skim, ends)
        gone, operators = ends[call.name].gone, call.graph.operators
        every, _ = self.skim.multiplications(call.graph)
        return report | {
            "longest_prompt_graph": call.name,
            "cache": slots_of(self.skim),
            "cut": [operators[i].name for i in sorted(gone)],
            "multiplications": {"before": every, "after": round(every * (1 - share))},
            "share_of_multiplications_cut": round(share, 4) if every else None,
            "not_counted": unknown,
            "outputs_without_reader": self._unread(call.graph, gone),
            "outputs_that_are_no_caches": no_states(call),
        }

    @staticmethod
    def _unread(graph, gone):
        """Operators that stay and have an output that nobody reads any more: a runtime has to take that."""
        stay = [op for i, op in enumerate(graph.operators) if i not in gone]
        read = {t for op in stay for t in op.inputs} | set(graph.outputs)
        lost = {t for i in gone for t in graph.operators[i].inputs} - read
        return [{"operator": op.name, "output": k, "outputs": len(op.outputs)} for op in stay for k, t in enumerate(op.outputs) if t in lost]

    @cached_property
    def sections(self):
        """[(kind number, {note: value} without the sha256, bytes or a list of pieces)]. Raises Refused where the proof fails."""
        graph, weights = self.prepared or (self._new_graph() if self.found else (None, None))
        out = []
        for s in self.container.sections:
            notes = {k: v for k, v in s.items.items() if k != "sha256"}
            own = s.kind == "TFLiteWeights" and s.model_type == self.section.model_type
            new = graph if s is self.section else weights if own else None
            if s is self.section and self.lifts:
                new = self.lifts.write()
                if "bytes_saved" in self.report:
                    self.report["bytes_saved"] += self.lifts.graph.size - sum(map(len, new))
            data = self.lines.data(s) if new is None else new
            if s is self.stops.token:
                data = self.stops.tokenizer
            if s is self.stops.section:
                data = self.stops.packed
            if self.runtime and s.kind == ABOUT:
                first = contract.oldest_runtime(self.skim.model)
                data = with_oldest_runtime(s.number, data, max(first, self.activation_runtime, key=version))
            out.append((s.number, notes | self.notes | self.header if s is self.section else notes, data))
        return out

    def _new_graph(self):
        """(the section of the graph, the section of its weights or None if that stays)."""
        old = self.old = open_graph(self.container, self.section)
        model = read_tables(old)
        before = Uses(model)
        made = self._change(model)
        buffers = sweep(model, before)
        weights = self._weights(model, made)
        graph = written(model, [old.inside[i] if i < len(old.inside) else None for i in buffers])
        if not self.for_check or self.lifts:
            self._prove(model, graph, weights)
        return graph, weights

    def _change(self, model):
        """Every edit changes the tables as if it were alone; here the operators of all of them come together. Returns the weights that an
        edit has put together: {number of a new outside weight: (numbers of the old ones in it)}."""
        graphs = {s.signatureKey.decode(): model.subgraphs[s.subgraphIndex] for s in model.signatureDefs}
        first, changed, made = {name: list(g.operators) for name, g in graphs.items()}, [], {}
        for edit, claims in self.found:
            for name, g in graphs.items():
                g.operators = list(first[name])
            edit.allowed(self.old, claims)
            made |= edit.change(model, claims) or {}
            for name, g in graphs.items():
                claim = claims.get(name, Claim())
                stay = [op for n, op in enumerate(g.operators) if n not in claim.added]
                if [id(op) for op in stay] != [id(op) for i, op in enumerate(first[name]) if i not in claim.gone]:
                    raise Refused(f"The new graph is not the old one: the edit {edit.name} took out, added or moved other operators of {name} than it says.")
            changed.append({name: g.operators for name, g in graphs.items()})
        for name, g in graphs.items():
            of = [c.get(name) for _, c in self.found]
            edits = [e for e, claim in enumerate(of) if claim]
            g.operators = [first[name][i] if e is None else changed[edits[e]][name][i] for e, i in self.order.get(name, [(None, i) for i in range(len(first[name]))])]
        return made

    def _weights(self, model, made):
        """The section of outside weights without the matrices that nobody reads any more and with those that were put together, as pieces;
        None if it stays as it is."""
        outside, kept = self.old.outside, model.externalBuffers or []
        places = {b.id: outside[b.id] if b.id in outside else Rows(tuple(outside[i] for i in made[b.id])) for b in kept}
        own = [s for s in self.container.sections if s.kind == "TFLiteWeights" and s.model_type == self.section.model_type]
        fixed = len(own) != 1 or any(s is not self.section for s in readers(self.container, own[0]))
        if made and fixed:
            raise Refused("The matrices of this graph lie in a section that other graphs read too, so none can be put together there.")
        if fixed or not made and set(places.values()) >= set(outside.values()):
            return None
        groups = [g.name.decode() for g in model.externalBufferGroups]
        mine = sorted((b for b in kept if groups[b.group] == OUTSIDE), key=lambda b: places[b.id].at)
        align = min((lowest_bit(b.offset) for b in mine if b.id in outside), default=PAGE)
        pieces, at, starts = [], 0, {}
        for b in mine:
            place = places[b.id]
            if place not in starts:
                gap = bytes(-at % align)
                pieces += [gap, *place.pieces()]
                starts[place] = at + len(gap)
                at += len(gap) + place.count
            b.offset = starts[place]
        return pieces

    def _prove(self, model, graph, weights):
        """Reads the new graph from its bytes, with the weights where the new file will have them, and compares it with the old one."""
        groups, saved = {}, 0
        for group in {g.name.decode() for g in model.externalBufferGroups or []}:
            name, _, other = group.partition(":")
            if name == OUTSIDE:
                s = self.container.weights_of(other.lower() or self.section.model_type)
                data = weights if weights and s.model_type == self.section.model_type else [Stretch(self.container.source, s.begin, s.end)]
                groups[group] = data
                saved += s.end - s.begin - sum(map(len, data))
        size = sum(map(len, graph))
        graph = lift.assembled(graph, groups)
        if self.lifts:
            self.lifts = lift.Lifts(graph)
            if not self.lifts.rows:
                self.lifts = None
        if not self.for_check:
            self.report["proof"] = compare_graphs(self.old, graph, self.claims)
        self.report["bytes_saved"] = saved + self.section.end - self.section.begin - size

    def check(self, path, *, checked_embedder=False, schedule=None):
        """Reads the finished file and compares it with the old one: every section, every table, every number."""
        result = compare_files(self.container, Container(path), find_decoder, self.claims, self.notes | self.header, self.runtime,
                               checked_embedder=checked_embedder, restore_lifts=bool(self.notes) and not self.already_lifted, schedule=schedule)
        if self.lifts:
            result.update(lifted=True, what="Every code is unchanged and the graph undoes each change of scale exactly.")
        return result

    @property
    def needs_gpu(self):
        """Whether a CPU can not show what this plan changes: the new file is not checked before a GPU has answered with it."""
        return self.only_on_a_gpu or bool(self.notes or self.header)

    def run(self, path, threads=4, gpu=False):
        """Runs the old and the new file on a CPU, and with `gpu` on the GPU of this machine, and compares caches, scores and answers.
        Needs ai-edge-litert and litert-lm. {line: {"what", "passed"}}, "passed" (nothing failed) and "checked" (nothing is missing)."""
        from .run_inplace import run_both

        turned = sorted({state for claim in self.claims.values() for state in claim.turned})
        result = run_both(self.container.source.name, path, threads, turned, self.only_on_a_gpu)
        if not self.only_on_a_gpu and (operators := " and ".join(edit.operator for edit, _ in self.found if edit.operator and edit.operator != norms.NAME)):
            result["answers"]["what"] += f"; a CPU ran the plain operators inside {operators}: what a GPU has in their place was compared with them by its formula, and a run on a GPU (--gpu) shows it"
        if any(edit.form == ledger.NORM for edit, _ in self.found):
            result["answers"]["what"] += ". The graph proof compared the RMS norm bodies with the kernel formula"
        if gpu:
            result["gpu"] = self.run_on_gpu(path, threads)
        return result | {"checked": not self.needs_gpu or bool(gpu and result["gpu"]["gpu"])}

    def run_on_gpu(self, path, threads=4):
        from .run_inplace import run_on_gpu

        return run_on_gpu(self.container.source.name, path, slots_of(self.skim) or 1024, threads, any(claim.turned for claim in self.claims.values()), self.only_on_a_gpu)


def together(count, claims):
    """One claim for several edits of a graph with `count` operators, each of which numbers its new operators as if it were alone.

    Returns (Claim, order of the new graph): (None, i) is the old operator i, and (e, n) the operator n in the graph of edit e."""
    in_front, gone = {}, frozenset().union(*(c.gone for c in claims))
    if len(gone) != sum(len(c.gone) for c in claims):
        raise Refused("Two edits want to take out the same operator.")
    for e, claim in enumerate(claims):
        stay, new = (i for i in range(count) if i not in claim.gone), []
        for n in range(count - len(claim.gone) + len(claim.added)):
            if n in claim.added:
                new.append((e, n))
            else:
                in_front.setdefault(next(stay), []).extend(new)
                new = []
        in_front.setdefault(count, []).extend(new)
    order = [x for i in range(count + 1) for x in (*in_front.get(i, ()), *([(None, i)] if i < count and i not in gone else ()))]
    place = {x: k for k, x in enumerate(order)}
    proofs = tuple(p._replace(new=place[e, p.new]) for e, c in enumerate(claims) for p in c.proofs)
    added = frozenset(place[x] for x in order if x[0] is not None)
    return Claim(gone, added, tuple(name for c in claims for name in c.closed), proofs, tuple(name for c in claims for name in c.turned)), order


def lowest_bit(number):
    """The largest power of two that a place is a multiple of, up to a page."""
    return min(number & -number, PAGE) if number else PAGE
