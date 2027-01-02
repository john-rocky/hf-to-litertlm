"""What can be done with a finished file. The plans for a graph are tried in this order:

whole     every layer is understood: the graph is written anew (rewrite.py)
in place  the layers are not known, but parts of the graphs can be edited while everything else is copied (inplace.py)
none      neither, and one sentence says why

The tokenizer or the stop list can also be mended by itself, without running the graph.
A graph test gives None when it did not get to its end. `needs_gpu` says that a CPU can not show what the plan changes.
"""
from . import contract, lift, precision, progress, gate, stop_list
from .arguments import MESSAGES, OUTSIDE, STOPS, TEXT, THOUGHTS, picture_forms
from .check_stopped import NotFinished
from .container import Container, Table
from .errors import Refused, Unusable
from .forms import version
from .line_ends import FORM, HOW, WHAT, LineEnds
from .kinds import OtherModel, can_edit, for_edit
from .lists import each_once
from .old_graph import Model
from .origin import NAME, chose_lengths, copied, graph_words, new_graph
from .pack import GRAPH, PAGE, oldest_runtime, write_sections
from .prompt_lengths import DORY_DRAFT, BadLengths
from .recurrent import ByName, ProofError, SizeError
from .report import describe, in_words, model_type, target, tool, versions
from .rewrite import BLOCK, HAS_BLOCK, PRODUCTS, Rewrite, kinds
from .weight_map import by_content, opened, whole_map

COMPUTED = "rotation.computed"  # the angles as the old graph computes them
ASKED = "the edits in place were asked for with --in-place"


def draft_advice(container):
    if any(s.model_type.endswith("mtp_drafter") or "model_drafts" in s.items for s in container.sections):
        if any("model_passes" in s.items for s in container.sections):
            return "This dory2 file has a draft model already. " + DORY_DRAFT
        return "This file has a draft model already. Run file --prompt-lengths N on the base without drafts, then run draft on the new file."


def plan_for(where, switches=(), path=None, runtime=None, head=False, preview=False, in_place=False, *, original=None, template=None, lengths=None, past=None, open_context=False, threads=None):
    from .inplace import NothingToEdit

    if picture := picture_forms(switches):
        from .pictures import PIXTRAL_OR_QWEN

        options = " ".join(f"--form {s}" for s in picture)
        encoder = "a Pixtral or Qwen picture encoder" if PIXTRAL_OR_QWEN.intersection(picture) else "the picture encoder"
        why = Refused(f"Rebuild {encoder} from the checkpoint with uv run fast.py model MODEL NEW.litertlm --bits 8 --pictures {options}.")
        why.front = ""
        raise why
    if lengths and STOPS in switches:
        raise BadLengths(f"--prompt-lengths needs a decoder rewrite, so omit --form {STOPS}.")
    if lengths and (in_place or TEXT in switches or FORM in switches or THOUGHTS in switches or MESSAGES in switches):
        raise BadLengths("--prompt-lengths needs a decoder rewrite, so omit --in-place and tokenizer-only forms.")
    if TEXT in switches:
        if len(switches) != 1 or head or in_place or path or runtime:
            raise Unusable(f"Give --form {TEXT} alone with --original MODEL to keep the graph as it is.")
        if not original:
            raise Unusable(f"Give --original MODEL with --form {TEXT} to name the source of the chat settings and tokenizer.")
        from .text_original import TextOriginal

        return TextOriginal(for_edit(where), original, template, past or "prompt")
    if past:
        if past != "author" or switches or head or in_place or path or runtime or original or template or lengths:
            raise Unusable(f"Give --past author alone to update only the chat metadata, or use --past with --form {TEXT} and --original MODEL.")
        from .past_file import Past

        return Past(for_edit(where))
    if OUTSIDE in switches:
        if len(switches) != 1 or head or in_place or path or runtime or lengths or open_context:
            raise Unusable(f"Give --form {OUTSIDE} alone, because it only moves the matrices of picture and sound graphs.")
        from .outside_weights import Moved

        return Moved(for_edit(where))
    for form in (FORM, STOPS, THOUGHTS, MESSAGES):
        if form in switches:
            if form in (THOUGHTS, MESSAGES) and (runtime or in_place or path or open_context or original or template):
                raise Unusable(f"Give --form {form} alone, without --runtime, --path or --in-place.")
            if len(switches) != 1 or head:
                raise Unusable(f"Give --form {form} alone to keep the graph as it is.")
            container = for_edit(where)
            if form != FORM:
                reason = {STOPS: "Only the stop list was requested.", THOUGHTS: "Only the thought marks were requested.", MESSAGES: "Only the chat template was requested."}[form]
                return Mended(container, [form], stops=stop_list.StopList(container, only=form), reason=reason)
            return Mended(container, [form], lines=LineEnds(container, explicit=True), stops=stop_list.StopList(container, only=()), reason="Only the tokenizer was requested.")
    if any(name.rpartition(":")[2] == "gates.joined" for name in switches):
        raise Refused("Use gates.joined with model because rounding b and a needs the original weights.")
    try:
        plan = graph_plan(where, switches, path, runtime, head, preview, in_place, lengths, open_context=open_context, threads=threads)
    except OtherModel:
        raise
    except Refused as why:
        from .pictures import drafted

        container = Container(where)
        if not can_edit(container):
            raise
        if any(s.items.get("model_drafts", "").startswith("eagle3 ") for s in container.sections):
            raise Refused("This file already has EAGLE 3. To change the decoder, run file on its base and add the draft again.") from None
        lines = LineEnds(container)
        notice = f" {lines.reason}" if lines.notice() else ""
        if lengths and not drafted(container) and (advice := draft_advice(container)):
            raise BadLengths(advice) from None
        if message := contract.draft_layout(container):
            refusal = Refused(message + notice)
            refusal.front = ""
            raise refusal from None
        if drafted(container):
            from . import draft_file

            if not (switches or head or lengths or in_place or notice or lines.section or open_context):
                decoder = draft_file.section(container)
                if decoder and decoder.items["model_drafts"].startswith("look_ahead "):
                    return WithDrafts(container, decoder)
            refusal = Refused("Use the picture file from before draft to inspect or change the decoder.")
            refusal.front = ""
            raise refusal from None
        stops = stop_list.StopList(container, only=None, lines=lines)
        template = stops.report().get("message_text")
        template = f" {template['what']} {template['command']}" if template else ""
        if (notice or template) and not stops.section:
            refusal = Refused(f"{why}{notice}{template}")
            refusal.way_out = getattr(why, "way_out", None)
            raise refusal from None
        if not lines.section and not stops.section:
            if not (switches or head or lengths or in_place or open_context):
                from . import draft_file

                if decoder := draft_file.section(container):
                    return WithDrafts(container, decoder)
            raise

        if isinstance(why, NothingToEdit) and not switches and not head:
            return Mended(container, lines=lines, stops=stops, reason=str(why))
        advice = f" {WHAT} {HOW}" if lines.section else notice
        if marks := stops.report().get("thought_marks"):
            advice += " " + marks
        if "stop_list" in stops.report():
            advice += f" {stops.report()['stop_list']['what']} {stop_list.HOW}"
        raise Refused(f"{why}{advice}{template}") from None
    if isinstance(plan, Whole) and plan.stays and not head and (plan.lines.section or plan.stops.section):
        return Mended(plan.old.container, switches, lines=plan.lines, stops=plan.stops, reason="The reconstructed graph is already in this form.", route="whole", whole=plan)
    return plan


class WithDrafts:
    """A plain decoder rewrite would lose verify. Show the existing form when there is no edit to make."""

    def __init__(self, container, decoder):
        from .draft_file import read

        self.container = container
        self.gpu_only = precision.gpu_only(decoder.items.get("backend_constraint"))
        _, self.info = read(container, decoder)

    def report(self):
        d = self.info
        reason = f"The file already has a {d['kind']} draft model. It checks {d['for_each_pass']} drafts per pass with {d['check']}."
        return {"tool": tool(), "versions": versions(), "taken": False, "changed": False, "rewrite": "none", "why_not": reason, "drafts": d}

    def words(self, report, why=False):
        yield report["why_not"]


def graph_plan(where, switches, path, runtime, head, preview, in_place, lengths=None, *, for_check=False, open_context=False, threads=None):
    from .expert_bias import FORM as bias_form
    if set(switches) == {bias_form} and not head and not lengths and not open_context:
        from .bias_file import BiasPlan

        return BiasPlan(for_edit(where))
    if in_place:
        if lengths:
            raise BadLengths("--prompt-lengths needs a decoder rewrite, so omit --in-place.")
        return InPlace(where, ASKED, [name.rpartition(":")[2] for name in switches], head, path=path, runtime=runtime, for_check=for_check, threads=threads)
    try:
        plan = Whole(where, switches, path, runtime, preview=preview, lengths=lengths, for_check=for_check, open_context=open_context)
    except (SizeError, gate.Fault, lift.Unsafe, OtherModel):
        raise
    except Refused as why:
        if lengths or open_context:
            raise  # an edit in place would silently keep the old lengths
        if not can_edit(Container(where)):
            raise  # keep a failed proof of either embedding visible
        in_place = [name.rpartition(":")[2] for name in switches]
        from .inplace import NothingToEdit, forms_in_place  # here and not above: a model that is understood does not need it

        if set(in_place) - forms_in_place():  # a form of the layers was asked for, and that needs the whole model
            raise
        try:
            return InPlace(where, why, in_place, head, path=path, runtime=runtime, for_check=for_check, threads=threads)
        except (gate.Fault, lift.Unsafe):
            raise
        except Refused as also:
            if isinstance(why, ProofError):
                raise why from None
            if str(why) == HAS_BLOCK and not switches and (own := finished(where, path, runtime, for_check=for_check)):
                return own
            if not isinstance(why, ByName) and set(in_place) - precision.NOTES.keys() - {BLOCK}:  # say why the requested edit failed
                raise
            kind = NothingToEdit if isinstance(also, NothingToEdit) else ByName if isinstance(why, ByName) else Refused
            both = kind(str(why) if str(why) == str(also) else f"{why} {also}")
            both.way_out = getattr(also, "way_out", None)
            raise both from None
    return plan if switches or plan.automatic_block or plan.old.config.mamba_heads else as_written(plan, where, path, runtime, lengths=lengths, for_check=for_check, open_context=open_context)


def as_written(plan, where, path, runtime, **more):
    """This tool may have written the file with a form that only goes in by name. Then the plan with that form, else the same plan."""
    asked_for = plan.signs_of_a_switch
    if asked_for and not plan.has_the_form and plan.looks_like(asked_for):
        other = Whole(where, asked_for, path, runtime, **more)
        return other if other.has_the_form else plan
    return plan


def finished(where, path, runtime, *, for_check=False):
    """The plan for a file that is in the form of this tool already, or None."""
    try:
        plan = as_written(Whole(where, (), path, runtime, anyway=True, for_check=for_check),
                          where, path, runtime, anyway=True, for_check=for_check)
    except Refused:
        return None
    return plan if plan.stays else None


class Whole(Rewrite):
    attention_choice = None

    def _form(self, switches, path, runtime):
        from . import attention_scores

        proposed = super()._form(switches, path, runtime)
        old, lengths = self.old, self.requested_lengths or self.old.lengths
        if old.container.source.address or not attention_scores.candidate(old.config, proposed[0], switches, lengths):
            return proposed
        sections = ((s.kind, old.container.data(s)) for s in old.container.sections if s.kind == "HF_Tokenizer_Zlib")
        self.attention_choice = attention_scores.warning(old.config, old.matrices, sections)
        if self.attention_choice:
            form, reasons, table = super()._form([*switches, attention_scores.PRODUCTS], path, runtime)
            return form, attention_scores.automatic(reasons), table
        return proposed

    def _graph_with(self, switches, **other):
        """A question about another form leaves what is said about this one alone."""
        kept = self.attention_choice
        try:
            return super()._graph_with(switches, **other)
        finally:
            self.attention_choice = kept

    def facts(self):
        return super().facts() + ([self.attention_choice] if self.attention_choice else [])

    @property
    def signs_of_a_switch(self):
        """The forms that `file` only takes by name and that the old graphs may have."""
        products = any(kinds(self.old.model, f"prefill_{n}")["odml.runtime_bmm"] for n in self.old.lengths)
        computed = self.computes_waves and self.before["odml.qkv_norm_rope"] > 0
        awake = ["experts.awake"] if self.old.experts and self.old.experts.awake else []
        return [f"prompt:{PRODUCTS}"] * products + [COMPUTED] * computed + awake

    def report(self):
        report = describe(self) | self.lines.report() | self.stops.report()
        if not self.can_edit:
            for key in ("tokenizer", "stop_list", "message_text"):
                if (mend := report.get(key)) and mend.get("mended", True):
                    del mend["command"], mend["form"]
        return report

    def words(self, report, why=False):
        return in_words(report, why)

    def test(self, old, new, name, gpu, threads, report, *, no_gpu=False):
        """The checks with the released runtime. The file still has a name for the time being; in what is said it has the one that it will get."""
        return test_written(old, new, name, gpu, threads, report, no_gpu=no_gpu)


def test_written(old, new, name, gpu, threads, report, change=None, *, no_gpu=False, answers_only=False):
    from .check import UNSUPPORTED, test_report

    result = test_report(old, new, gpu, threads, change=change, tell=lambda line: print(line, flush=True), output_name=name, no_gpu=no_gpu, answers_only=answers_only)
    report["test"] = result if result.get("exit") == UNSUPPORTED else result | {"new": str(name)}
    return result["passed"] if result["finished"] else None


class CopySections:
    """Replace selected sections and check the rest against the old file."""

    gpu_only = False  # what changes needs no GPU for its checks
    keep_notes = False
    keep_system = False
    own_notes = (NAME,)

    def __init__(self, container, replacements):
        self.container, self.replacements = container, replacements

    def output_bytes(self):
        return PAGE + sum(PAGE + max(s.end - s.begin, len(self.replacements.get(s, b""))) for s in self.container.sections)

    def write(self, path, origin=None):
        old = self.container
        self.hashes_checked = old.check_hashes()
        def pieces(s):
            data = self.replacements[s] if s in self.replacements else old.data(s)
            return getattr(data, "parts", [data])

        parts = [(s.number, s.items, lambda s=s: pieces(s)) for s in old.sections]
        keep = [i for i, s in enumerate(old.sections) if self.keep_notes and s not in self.replacements]
        system = old.system.copy() if self.keep_system else copied(old.system, origin)
        return write_sections(path, parts, system, old.version, keep_notes=keep)

    def compare(self, path):
        from .check_inplace import digest
        from .pack import MADE

        old = self.container
        try:
            new = Container(path)
            new.check_hashes()
        except Unusable as why:
            raise Refused(str(why)) from None
        system = lambda c: {k: v for k, v in c.system.items() if k not in (*MADE, *self.own_notes, "uuid", "creation_timestamp")}
        if old.version != new.version or system(old) != system(new) or len(old.sections) != len(new.sections):
            raise Refused("The version, notes or number of sections changed.")
        notes = lambda s: {k: v for k, v in s.items.items() if k != "sha256"}
        for a, b in zip(old.sections, new.sections):
            keep = self.keep_notes and a not in self.replacements
            if a.number != b.number or notes(a) != notes(b) or (keep and a.items != b.items):
                raise Refused(f"The notes of the section {a.kind} changed.")
            if a in self.replacements:
                if self.replacements[a] != new.data(b):
                    raise Refused(f"The new section {a.kind} differs from the planned bytes.")
            elif digest(old, a).hex() != (b.items.get("sha256") or digest(new, b).hex()).lower():
                raise Refused(f"The section {a.kind} changed.")
        return {"same": True, "sections": len(old.sections)}


class Mended(CopySections):
    """Copy every other section without asking the tool to understand the graph."""

    def __init__(self, container, asked=(), *, lines=None, stops=None, reason, route="none", whole=None):
        self.route, self.reason, self.whole = route, reason, whole
        self.lines, self.stops, self.asked = lines, stops, list(asked)
        self.mends = [m for m in (lines, stops) if m]
        super().__init__(container, {m.section: m.packed for m in self.mends if m.section})
        self.token = stops and stops.token
        if self.token:
            self.replacements[self.token] = stops.tokenizer

    def report(self):
        changed = bool(self.replacements)
        rewrite = "tokenizer" if self.token or self.lines and self.lines.section else "metadata"
        return (self.whole.report() if self.whole else {}) | {
            "tool": tool(), "versions": versions(), "taken": bool(self.whole), "asked_for": self.asked,
            "changed": changed, "rewrite": rewrite if changed else "none",
            "graph_plan": self.route, "graph_reason": self.reason,
            "why_not": None if changed else self.mends[0].reason,
            "needs": {"output_bytes": self.output_bytes() if changed else 0, "with_test": {"temporary_disk_bytes": 0}},
            **{key: value for mend in self.mends for key, value in mend.report().items()},
        }

    def words(self, report, why=False):
        if self.whole:
            yield from self.whole.words(self.whole.report(), why)
        if report["why_not"]:
            yield "what      " + report["why_not"]
        elif self.token or self.stops and self.stops.section:
            yield "what      The graph and weights stay as they are."
        else:
            yield "what      Only the tokenizer changes. The graph and weights stay as they are."


class InPlace:
    schedule = None

    def __init__(self, where, why, forms=(), head=False, path=None, runtime=None, *, for_check=False, threads=None):
        from .inplace import plan_edits

        progress.step("planning the edits in place")
        precision.requested(forms, runtime)
        self.runtime = runtime
        self.why, self.container, self.asked_for = str(why), for_edit(where), list(forms)
        self.by_name = isinstance(why, ByName)
        self.plan = plan_edits(self.container, forms, head=head, path=path, for_check=for_check, threads=threads, runtime=runtime)
        if chose_lengths(self.container.system):
            self.requested_lengths = [call.tokens for name, call in self.plan.skim.signatures.items() if name.startswith("prefill_")]
        self.lines, self.stops = self.plan.lines, self.plan.stops
        self.needs_gpu = self.plan.needs_gpu
        self.gpu_only = self.plan.only_on_a_gpu or bool(self.plan.header)
        first = contract.oldest_runtime(Model(self.container.source, self.plan.section.begin), runtime=runtime)
        self.oldest_runtime = oldest_runtime(self.container, max(first, self.plan.activation_runtime, key=version))
        self.hashes_checked = 0

    def report(self):
        from . import draft_file
        from .int2 import in_container, room

        plan, decode = self.plan, self.plan.operators.get("decode", {"before": 0, "after": 0})
        needs = {"output_bytes": self.output_bytes()}
        drafts = {}
        if decoder := draft_file.section(self.container):
            _, drafts["drafts"] = draft_file.read(self.container, decoder)
        if in_container(self.container):
            needs["with_test"] = {"temporary_disk_bytes": room(self.container.source.size, self.output_bytes())}
        return target({
            "tool": tool(),
            "versions": versions(),
            "graph_plan": "in_place",
            "model_type": model_type(self.container),
            "taken": False,
            "changed": True,
            "rewrite": "in_place",
            **drafts,
            **self.lines.report(), **self.stops.report(),
            "why_not": None,
            "why_not_whole": self.why,
            "edits": plan.edits,
            "asked_for": self.asked_for,
            "warnings": [edit["warning"] for edit in plan.edits if "warning" in edit],
            "facts": plan.facts,
            "operators": decode,
            "operators_of_all_graphs": plan.operators,
            "in_place": plan.report,
            "meant_for": {"path": "gpu" if plan.header or plan.only_on_a_gpu else "any", "runtime": "any", "oldest_runtime": self.oldest_runtime},
            "needs": needs,
            "not_known": "the speed: time both files on your GPU",
        }, self.runtime)

    def words(self, report, why=False):
        if d := report.get("drafts"):
            yield f"verify    keeping {d['kind']} with {d['for_each_pass']} drafts per pass in {d['check']}"
        if self.why == ASKED:
            yield "what      --in-place applies supported edits to the existing graphs without rebuilding the decoder"
        else:
            yield f"what      {self.why}" if self.by_name else f"what      a model that this tool can not write anew: {self.why}"
        for edit in report["edits"]:
            yield f"in place  {edit['what']}"
        for name, count in report["operators_of_all_graphs"].items():
            if count["before"] != count["after"]:
                yield f"operators {count['before']} in {name}; in the new file {count['after']}"
        if space := report["needs"].get("with_test"):
            yield f"disk      allow {space['temporary_disk_bytes']:,} bytes for the test including two temporary INT4 copies"
        if not self.lines.section and not self.stops.section:
            yield "the rest  is copied as it is, byte for byte"
        yield f"runtime   LiteRT-LM {report['meant_for']['oldest_runtime']} or later opens the new file"
        yield from (f"warning   {text}" for text in report["warnings"])
        yield from (f"fact      {text}" for text in report["facts"])

    def output_bytes(self):
        """Allow for a longer tokenizer and a fresh page for each section."""
        if self.plan.lifts or self.lines.section or self.stops.token or self.stops.taken:
            size = lambda s: self.plan.lifts.size if self.plan.lifts and s is self.plan.section else s.end - s.begin
            return PAGE + self.lines.growth + sum(PAGE + size(s) for s in self.container.sections)
        return self.container.source.size + PAGE + 1024 * sum(max(0, c["after"] - c["before"]) for c in self.plan.operators.values())

    def write(self, path, origin={}):
        if self.plan.for_check:
            raise Refused("The graph has not been proved.")
        progress.step("checking the old file hashes")
        self.hashes_checked = self.container.check_hashes()
        progress.step("writing the new file")
        parts = [(kind, notes, lambda data=data: data if isinstance(data, list) else [data]) for kind, notes, data in self.plan.sections]
        system = new_graph(self.container.system, origin)
        if self.plan.notes and not self.plan.found and (words := graph_words(self.container.system)):
            system[GRAPH] = words
        if self.schedule:
            parts = self.schedule.sections(parts)
        return write_sections(path, parts, system, self.container.version)

    def compare(self, path, *, checked_embedder=False):
        """The proof on the finished file: the structure, every section and every number."""
        from .inplace import find_decoder

        container = Container(path)
        count = each_once(Table.root(container.source, find_decoder(container).begin))
        return {"same": True, "lists_in_a_place_of_their_own": count} | (self.plan.check(path, checked_embedder=checked_embedder, schedule=self.schedule) or {})

    def where(self, path):
        """The map of the weights in both files, for a program that wants to check them by itself."""
        from .inplace import find_decoder

        new, own = Container(path), self.plan.section
        entries = by_content(opened(self.container, own), opened(new, find_decoder(new)))
        return whole_map(self.container, new, entries, own)

    def test(self, old, new, name, gpu, threads, report, *, no_gpu=False):
        """Check the GPU open and compare the states and answers of both files."""
        if self.gpu_only:
            return test_written(old, new, name, gpu, threads, report, no_gpu=no_gpu)
        from .check_opens import OPENED, check_opens, now

        test = report["test"] = {"old": str(old), "new": str(name), "gpu": gpu, "checks": [], "passed": False}
        opened = check_opens(old, new, gpu, no_gpu)
        self._tell("opens", {"passed": opened.passed, "what": opened.sentence} | opened.details, test)
        if opened.passed is False:
            test |= {"exit": 1, "finished": True, "verdict": f'Refused by the line "opens". {now(opened)}'}
            return False
        try:
            result = self.plan.run(new, threads)
            for line in ("states", "answers"):
                self._tell(line, result[line], test)
            if gpu:
                self._tell("gpu", self.plan.run_on_gpu(new, threads), test)
        except NotFinished as why:
            name = why.check or ("gpu" if test["checks"][-1]["name"] == "answers" else "answers")
            print(f"{name:9} STOPPED {why}")
            test |= {"finished": False, "verdict": str(why), "exit": 1}
            test["checks"].append({"name": name, "passed": False, "sentence": str(why), "finished": False, "again": why.again})
            return None

        if result["answers"].get("int2_copies") and not answered_on_gpu(report):
            test["verdict"] = "Passed with temporary INT4 copies for CPU checks. " + (f"{OPENED}." if opened.passed else "Native INT2 execution was not tested.")

        elif answered_on_gpu(report):
            test["verdict"] = f"Passed on a CPU and on the GPU of this machine: {name} can take the place of {old}."
        else:
            place = "" if self.needs_gpu else f": {name} can take the place of {old} there"
            where = f"{OPENED}." if opened.passed else "No GPU has run this file."
            test["verdict"] = f"Passed on a CPU{place}. {where}"
        test["passed"] = True
        return True

    @staticmethod
    def _tell(name, line, test):
        print(f"{name:9} {'not run' if line['passed'] is None else 'ok     ' if line['passed'] else 'FAILED '} {line['what']}", flush=True)
        test["checks"].append({"name": name, "sentence": line["what"]} | line)


def answered_on_gpu(report):
    """Whether a real GPU has run the new file in the test. A software driver that takes its place does not count."""
    return any(line.get("gpu") is True for line in report.get("test", {}).get("checks", []))


def low_scores(checks):
    """Where a GPU would take true scores of this model for hidden ones, as the test has found: its line "limits", else None."""
    return next((line for line in checks if line["name"] == "limits" and not line["passed"]), None)


def other_attention(line):
    """The names of the forms to take instead."""
    return sorted({f"{fault['part']}:{PRODUCTS}" for fault in line.get("faults") or ()})
