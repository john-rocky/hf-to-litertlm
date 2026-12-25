"""The command `model`: an original model goes in, a finished file comes out.

The weights pass through memory a run of rows at a time, so the memory that is needed hardly grows with the model. Everything that can
be refused is refused before the first byte of the new file is written.
"""
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from . import __version__, forms, hf_config, interrupted, metadata, pack, read_hf
from .arguments import add_forms, add_threads
from .check import NO_GPU
from .check_opens import check_opens, reason_not_to_ask
from .check_original import checks
from .check_stopped import NotFinished, not_finished
from .check_template import check_template
from .decoder import write_graph
from .errors import Refused, Unusable
from .find_model import find_model
from .lists import each_once
from .new_file import check_names, named_by_result, need_runtime, open_new, waiting_name
from .plans import low_scores, other_attention
from .prove import Weights
from .quantize import rounded
from .read_lm import read
from .next_steps import try_it
from .prompt_lengths import LENGTHS
from .report import ROLES, form_in_words, peak_memory, scheme, weights_hash
from .rewrite import prove_graph

# What begins behind a line of the test and can take minutes. Nothing is printed while it runs, so it is said before.
NEXT = {
    "numbers": "weights: every number of the file is compared with the original's",
    "kernels": "logits: the new graph is compared with a plain decoder, layer by layer",
    "control": "limits: the scores of every attention are looked at",
    "prompts": "agreement: the original itself reads a short text, in numbers of 32 bits",
    "agreement": "answers: the released runtime does seven small tasks on this CPU",
}


def add_model_command(parsers):
    p = parsers.add_parser("model", help="write a file from the original model", description=__doc__.splitlines()[0])
    p.add_argument("model", help="a folder with config.json and safetensors files, or a name on Hugging Face such as owner/model")
    p.add_argument("new", type=Path, help="the file to write; its name ends with .litertlm")
    p.add_argument("--bits", type=int, choices=(4, 8), required=True, help="4: smaller and faster; 8: closer to the original")
    p.add_argument("--context", type=int, help=f"room for this many tokens of prompt and answer, a multiple of 4 (default {hf_config.CONTEXT}; a little less where that is also a size of the model, and less if the model was made for less)")
    p.add_argument("--template", type=Path, help="a chat template to use in place of the author's")
    p.add_argument("--json", type=Path, metavar="REPORT", help="write a report for programs into this new file")
    p.add_argument("--no-test", action="store_true", help="do not run the released runtime on the new file")
    p.add_argument("--no-gpu", action="store_true", help=NO_GPU)
    add_forms(p)
    add_threads(p)
    p.set_defaults(run=run)


def run(a):
    """The report for programs is written whatever the end is."""
    check_names(a.new, a.json)
    if not a.no_test:
        need_runtime()
    out = open_new(a.json) if a.json else None
    report, clock = {"command": sys.argv}, Clock()
    try:
        report["exit"] = convert(a, report, clock)
    except BaseException as e:
        why, code = (str(e), 3 if isinstance(e, Refused) else 2) if isinstance(e, (Refused, Unusable)) else ("The tool has a fault of its own.", 4)
        report |= interrupted.fields(a) if interrupted.asked(e) else {"changed": False, "why_not": why, "exit": code}
        raise
    finally:
        if out:
            report |= {"seconds": clock.total(), "seconds_by_part": clock.parts, "peak_memory_bytes": peak_memory(), "peak_memory_by_part": clock.memory}
            with out:
                json.dump(report, out, indent=1)
    return report["exit"]


def convert(a, report, clock):
    """The work of the command; what it learns goes into the report at once. Returns the exit code."""
    source = find_model(a.model)
    print(f"model     {source.in_words()}", flush=True)
    report["input"] = source.as_dict()
    clock.stop("settings")
    plan = Plan(a, source.folder)
    print("\n".join(plan.words(a)), flush=True)
    clock.stop("graph")
    sentence, tools = check_template(source.folder, plan.config, read_template(a.template), plan.chat)
    print(f"template  {sentence}", flush=True)
    if not tools:
        plan.sections, plan.notes = metadata.without_tools(plan.sections, plan.notes)
        print(f"look at   {metadata.NO_TOOLS}", flush=True)
    clock.stop("template")
    source.get_weights(lambda text: print(f"download  {text}", flush=True))
    report["input"] = source.as_dict()
    clock.stop("download")
    passed = write_and_test(a, plan, source.folder, report, clock)
    line = low_scores(report.get("test", {}).get("checks", []))
    if not passed and line and line.get("faults"):  # without them the check itself did not get to its end
        passed = second_round(a, line, source.folder, report, clock, plan)
    print("written   {path}, {bytes} bytes, sha256 {sha256}".format(**report["output"]))
    if passed:
        print("\n".join(try_it(a.new)))
    return 0 if passed else 1


def write_and_test(a, plan, folder, report, clock):
    print("proof     the new graph runs with random numbers in place of the weights, against a plain decoder; with a large model this takes minutes", flush=True)
    plan.open_weights(folder)
    clock.stop("proof")
    report |= plan.describe(a)
    say_next("the weights are rounded and written")
    with ThreadPoolExecutor(a.threads) as pool:
        matrices = dict(rounded(plan.original.weights, a.bits, pool)) | plan.original.vectors
        size = codes_in_bytes(matrices.values())
        pack.need_room(waiting_name(a.new), size, 0 if a.no_test else size)
        for m in matrices.values():
            m.scales(0, 0)  # finds the scales of the whole matrix; the graph holds them, and it comes first in the file
        clock.stop("scales")
        output = report["output"] = pack.write_file(waiting_name(a.new), plan.graph, matrices, plan.sections)
        report |= {"changed": True, "why_not": None, "weights": {name: scheme(matrices[name]) for name in ROLES if name in matrices}}
        clock.stop("codes and file")
        with named_by_result(a.new, output):
            passed = output["passed"] = test(a, waiting_name(a.new), matrices, plan.chat, plan.original, report, clock)
    return passed


def second_round(a, line, folder, report, clock, checked):
    """The same model with another attention, because its scores are too low for the kernels of a GPU. The first file goes away."""
    names = other_attention(line)
    print(f"again     that form is not for this model, so the file is written once more with {' and '.join(names)}", flush=True)
    try:
        plan = Plan(a, folder, names)
    except (Refused, Unusable) as e:
        print(f"FAILED    {e}")
        return False
    # Only attention changes. Keep the runtime's decision about tool prompts.
    plan.sections, plan.notes, plan.chat = checked.sections, checked.notes, checked.chat
    report["first_round"] = {"form": report["form"], "output": report["output"], "limits": line}
    os.remove(report["output"]["path"])
    return write_and_test(a, plan, folder, report, clock)


def codes_in_bytes(matrices):
    """The codes are nearly the whole file. A matrix that has two names is there once."""
    return sum(m.shape[0] * m.shape[1] * m.bits // 8 for m in {id(m): m for m in matrices}.values())


class Plan:
    """All that is decided before the weights are there: the graph, and what the file says about its model."""

    def __init__(self, a, folder, names=()):
        """`names`: forms that the model needs, beside those that were asked for."""
        settings, whole, config = read_hf.read_settings(folder, a.context)
        self.kind = settings["model_type"]
        self.config = replace(config, prefill_input="tokens", decode_input="tokens")
        self.sections, notes, self.chat = metadata.describe(folder, self.config, read_template(a.template))
        self.notes = hf_config.notes(settings, whole) + notes
        self.lengths = [t for t in LENGTHS if t < self.config.cache]
        try:
            self.form, self.reasons = forms.choose(self.config, self.kind, a.bits, a.path, a.runtime, [*a.form, *names])
            if any(parts.get("rotation") == "computed" for parts in self.form.values()):
                raise Unusable("rotation.computed keeps the angles as an old file computes them, and here there is no old file")
            self.graph = write_graph(self.config, self.form, self.lengths)
        except forms.LedgerError as e:
            raise Unusable(str(e)) from None
        except ValueError as e:
            raise Refused(f"This tool has no form for the model: {e}") from None

    def open_weights(self, folder):
        """Finds every weight in its file, and shows with random numbers in their places that the graph computes this decoder."""
        self.original = read_hf.read_model(folder, self.config.cache)
        self.proved = prove_graph(self.graph, self.config, self.stand_ins())

    def words(self, a):
        """What the new file will be, as lines for a person."""
        c = self.config
        yield f"what      {self.kind}: {c.layers} layers, {c.hidden} wide, {c.vocab} tokens; {a.bits} bits, room for {c.cache} tokens of prompt and answer"
        yield from form_in_words(self.form, self.reasons, a.why)
        yield from (f"look at   {text}" for text in self.notes)

    def stand_ins(self):
        """Random numbers in the shape of every weight: enough to show that the graph computes the decoder that config.json describes."""
        found = {**self.original.weights, **self.original.vectors}
        return Weights({name: w.shape for name, w in found.items()}, {"head": "embed"} if found["head"] is found["embed"] else None)

    def describe(self, a):
        return {
            "tool": {"name": "fast.py", "version": __version__},
            "taken": True,
            "bits": a.bits,
            "config": self.config.as_dict(),
            "prompt_lengths": self.lengths,
            "form": self.form,
            "reasons": self.reasons,
            "look_at": self.notes,
            "meant_for": {"path": a.path or "any", "runtime": a.runtime or "any", "oldest_runtime": forms.OLDEST_RUNTIME},
            "graph_checks": {"largest_difference": {"new_graph": self.proved}},
            "not_known": "the speed: time the file on your GPU",
        }


class Clock:
    """Seconds by part of the work, and the most memory held up to the end of the part. A file that is read again counts as memory there."""

    def __init__(self):
        self.begin = self.last = time.monotonic()
        self.parts, self.memory = {}, {}

    def stop(self, part):
        now = time.monotonic()
        self.parts[part], self.memory[part], self.last = round(self.parts.get(part, 0) + now - self.last, 1), peak_memory(), now

    def total(self):
        return round(time.monotonic() - self.begin, 1)


def read_template(path):
    try:
        return path and path.read_text(encoding="utf-8")
    except OSError as e:
        raise Unusable(f"{path} can not be read: {e.strerror}") from None
    except UnicodeDecodeError:
        raise Unusable(f"{path} is no text, so it can not be a template") from None


def test(a, path, matrices, chat, original, report, clock):
    """True when every check passes; the first one that fails is the last one."""
    same = report["same_weights"] = compare(path, matrices)
    clock.stop("read again")
    result = "every byte as computed" if same["same"] else same["after"].get("why", "NOT as computed")
    print(f"numbers   {same['before']['matrices']} matrices and rows, read again from the new file: {result}", flush=True)
    if a.no_test:
        print("answers   not tested")
    if a.no_test or not same["same"]:
        return same["same"]
    report["test"] = {"passed": False, "checks": []}
    say_next(NEXT["numbers"])
    lines = itertools.chain(checks(path, chat, original, a.threads), [("opens", opens_alone(path, reason_not_to_ask(a)))])
    for name, line in ends_told(lines):
        stopped = not line.details.get("finished", True)
        word = ("ok" if line.details.get("shown", True) else "--") if line.passed else "STOPPED" if stopped else "FAILED"
        print(f"{name:9} {word:7} {line.sentence}", flush=True)
        clock.stop(name)
        report["test"]["checks"].append({"name": name, "passed": line.passed, "sentence": line.sentence, "seconds": clock.parts[name]} | line.details)
        if not line.passed:
            return None if stopped else False  # a run that was stopped says nothing about the file
        if name == "agreement":
            say_what_is_usual(line.details)
        if name in NEXT:
            say_next(NEXT[name])
    report["test"]["passed"] = True
    return True


def opens_alone(path, no_gpu):
    """Without an old file nobody can say whether the graph or this machine is the reason for a refusal: the line tells it and passes."""
    line = check_opens(None, path, no_gpu=no_gpu)
    return line if line.passed else line._replace(passed=True, details=line.details | {"shown": False})


def ends_told(lines):
    """The lines of the test. Where a process ended without one, a line that says why."""
    try:
        yield from lines
    except NotFinished as why:
        yield "test", not_finished(str(why))


def say_what_is_usual(found):
    """Measured on right files of five models with 0.1 to 1.1 billion numbers, two of them with 8 bits as well."""
    if found.get("places"):
        print(f"{'':18}that is {found['same'] / found['places']:.0%}. Small models had 69 to 75 % with --bits 4 and 87 to 93 % with --bits 8, which makes a larger file; below {found['floor']:.0%} the file fails")


def say_next(what):
    print(f"next      {what}; with a large model this takes minutes", flush=True)


def compare(path, matrices):
    before = weights_hash(matrices)
    try:
        new = read(path)
        each_once(new.model.table)
        after = weights_hash(new.matrices)
    except (Refused, Unusable) as e:
        after = {"why": f"FAILED, this tool does not understand it: {e}"}
    return {"before": before, "after": after, "same": before == after}
