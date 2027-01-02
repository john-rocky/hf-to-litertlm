"""The command `model` when nobody names a form: try the faster ones first, and deliver the first that keeps the answers of the careful file.

`choose` does the work, in a folder NEW.work that goes away at the end. The names, the report and the exit codes are those of `model`. On a computer
whose GPU cannot run the careful file there is nothing to compare, so that file is delivered as it is."""
import hashlib
import json
import os
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

from . import choosing, device_choice, progress
from .check_advice import retry_options
from .choose_steps import NoComparison, read_json, too_large_to_check, working
from .errors import Unusable
from .find_model import find_model
from .names import failed_name, waiting_name
from .new_file import check_names
from .next_steps import beside_eight, quoted, try_it

# What the file is for, or how the command runs. Every other option of `model` is a decision about the form.
PURPOSE = "--context", "--template", "--type", "--past", "--passes"
MANNER = "--bits", "--threads", "--json", "--no-command", "--no-draft-file", "--why"
TYPE_OF = {"qwen3": "qwen3", "qwen2": "qwen2p5"}  # {model_type in config.json: type of the runtime}
ABOUT_THE_CHILD = "command", "original_files", "exit"


def weak_sums(report):
    checks = report.get("test", {}).get("checks", [])
    if any(c.get("name") == "sums" and c.get("status") == "inconclusive" for c in checks):
        report["warning"] = "Right answers could not be checked because the original got too few sums right."


def given(a):
    """{option: its value} for what the user typed."""
    words, found = retry_options(a), {}
    if "--template" in words:
        at = words.index("--template") + 1
        if words[at].startswith("-"):
            words[at] = "./" + words[at]
    for word, value in zip(words, [*words[1:], "--"]):
        if word.startswith("--"):
            found[word] = None if value.startswith("--") else value
    return found


def purpose(a):
    """The options that say what the file is for, as the user typed them."""
    return [w for option, value in given(a).items() if option in PURPOSE for w in (option, value)]


def wanted(a):
    return (not getattr(a, "quick", True) and a.bits == 4 and not a.no_test and not getattr(a, "rounding_named", False)
            and not given(a).keys() - {*PURPOSE, *MANNER})


def type_of(folder, a):
    """The name that the runtime has for this family, if it then still reads the tool calls of the chat template. With it some GPUs read a prompt
    faster, in 8 bits: the comparison with the careful file runs on the same GPU and sees what that costs."""
    from . import chat_template, metadata
    from .errors import Refused, Unusable
    from .check_template import check_template
    from .read_hf import read_settings
    from .template_render import read_template

    settings, _, config = read_settings(folder, a.context, getattr(a, "passes", None))
    template = read_template(a.template)
    name = TYPE_OF.get(settings["model_type"])
    if settings["model_type"] == "llama" and "<function name=" in (template or chat_template.read(folder)):
        name = "minicpm5"  # its config.json says llama
    if name:
        try:
            _, _, chat = metadata.describe(folder, config, template, name, past=a.past)
            check_template(folder, config, template, chat, name)
            return name
        except (Refused, Unusable):
            progress.say(f"The template did not pass the runtime check for {name}, so the file will use the generic type.")
    return None


def forms(folder, a):
    """The faster forms for this checkpoint, or None for a model that `choose` does not take."""
    if not (Path(folder) / "config.json").is_file():
        return ["row", "down"]
    from .read_hf import read_json as settings_of, read_settings

    if choosing.no_questions_for(settings_of(folder, "config.json")):
        return None
    if read_settings(folder, a.context, getattr(a, "passes", None))[2].mixture:
        return ["fit"]
    return ["row", "down"] if choosing.turns(folder, a) else ["row", "down", "fit"]


class NoGpu(NoComparison):
    """The GPU of this computer did not run the careful file."""


class Best(choosing.Choice):
    slowest = choosing.Timing.slowest

    def gpu_refused(self, why):
        raise NoGpu(why)

    def choose(self):
        try:
            return super().choose()
        except NoComparison as why:
            reason = str(why)
            if isinstance(why, NoGpu):
                reason = "The GPU could not finish timing the careful file." if len(self.rows) > 1 else "The GPU could not run the careful file for comparison."
            if len(self.rows) > 1:
                self.rows[-1].setdefault("reason", reason)
            self.reference.update(bytes=self.base.stat().st_size, sha256=self.work.digest(self.base), reason=reason)
            return self.result(self.base, self.reference)

    def question_loss(self, result, row):
        """Count replies for runtime errors, but only one sign per calculation."""
        from .beside import by_signs
        from .right import ARITHMETIC, CHANCE

        scores = [s for s in result["sets"].values() if "questions" in s]
        n = sum(s["questions"] for s in scores)
        both = result.get("both", {})
        others = [s for name, s in result["sets"].items() if not both or name not in ARITHMETIC]
        lost = both.get("calculations_down", 0) + sum(s.get("only_reference_right", 0) for s in others)
        won = both.get("calculations_up", 0) + sum(s.get("only_new_right", 0) for s in others)
        p = by_signs([1] * won + [-1] * lost)
        errors = {side: sum(s.get("errors", {}).get(side, 0) for s in scores) for side in ("NEW", "REFERENCE")}
        row["totals"] = dict(questions=n, lost=lost, won=won, p=p, errors=errors)
        for side, form in (("NEW", row["form"]), ("REFERENCE", "careful")):
            if count := errors[side]:
                print(f"The runtime failed on {count} of {n} replies for {form}.", flush=True)
        if 100 * errors["NEW"] > n:
            return f"The runtime failed on {errors['NEW']} of {n} replies for {row['form']}."
        for name, score in result["sets"].items():
            count = score.get("errors", {}).get("NEW", 0)
            if "questions" in score and 100 * count > score["questions"]:
                return f"The runtime failed on {count} of {score['questions']} replies for {row['form']} in {name}."
        if lost > won and p < CHANCE:
            return f"Across all questions {row['form']} lost {lost} and won {won}, counting each calculation once (two-sided sign test p = {p:.6g})."

    def collect(self, row, code):
        key = choosing.AGAIN if row["form"] == "careful" and "rounding" in row else row["form"]
        step = self.work.latest[key]
        self.report.update({k: v for k, v in read_json(Path(step["report"])).items() if k not in ABOUT_THE_CHILD})
        self.report["choice"] = {"selected": row["form"] if not code else None, "reason": row["reason"], "forms": self.rows,
                                 "day": self.work.day, "hours": round(self.work.elapsed() / 3600, 2)}
        self.report["choice"]["seconds_by_part"] = self.work.seconds_by_part()
        weak_sums(self.report)
        self.report["exit"] = code
        return step

    def result(self, file, row):
        # Record both identities and the verdict before the first installation.
        self.collect(row, 0)
        self.report["output"]["path"] = str(self.parent.new)
        self.report["changed"] = True
        self.work.data["delivery"] = self.report.copy()
        out = self.parent.json
        with self.work.staged(out.absolute(), report=self.report) if out else nullcontext() as install:
            code = super().result(file, row)
            if install:
                install()
        return code


def moved(value, old, new):
    """Commands in the report name the file, which lies somewhere else now."""
    if isinstance(value, str):
        return value.replace(quoted(old), quoted(new))
    if isinstance(value, dict):
        return {k: moved(v, old, new) for k, v in value.items()}
    return [moved(v, old, new) for v in value] if isinstance(value, list) else value


def publish_failed(work, new, out, report, source):
    """The report can be beside the model even through a directory link."""
    reserved = out.resolve() if out else None
    first = target = Path((waiting_name if too_large_to_check(report) else failed_name)(new))
    number, place = 1, source
    while True:
        if not os.path.lexists(target) and target.resolve() != reserved:
            report.update(moved(report, place, target))
            place = target
            report["output"]["path"] = str(target)
            work.data.update(delivery=report.copy(), failed_source=str(source))
            try:
                work.publish(target.absolute(), source=source, expected=report["output"]["sha256"])
                return
            except (Unusable, FileExistsError):
                if not os.path.lexists(target) or not source.is_file():
                    raise
                work.data["published"].pop(str(target.absolute()), None)
        number += 1
        target = first.with_name(f"{first.stem}-{number}{first.suffix}")


def delivered(work, delivery):
    target = Path(delivery["output"]["path"]).absolute()
    try:
        work.check_target(target)
    except Unusable:
        # A neighbour can win the name after the journal is saved but before the move.
        source = work.data.get("failed_source")
        if not delivery["exit"] or not source or not Path(source).is_file() or not os.path.lexists(target):
            raise
        work.check(Path(source), work.data["published"][str(target)])
        del work.data["published"][str(target)]
        del work.data["delivery"]
        return False
    return target.exists()


def convert(a, report, stack, clock, resume):
    """Keep the request independent of the family and forms inferred from files that may change."""
    from . import model

    out = a.json.absolute() if a.json else None
    options = given(a)
    key = hashlib.sha256(json.dumps([options, getattr(a, "type_named", False)], sort_keys=True).encode()).hexdigest()
    request = dict(model=a.model, new=str(a.new.absolute()), report=str(out) if out else None, cwd=os.getcwd(),
                   options_sha256=key, automatic=True, threads=a.threads, no_command=a.no_command)

    def begin():
        work = stack.enter_context(working(Path(str(a.new) + ".work"), request))
        work.check_target(a.new.absolute())
        if out:
            work.check_target(out)
        return work

    work = begin() if resume else None
    if work and (delivery := work.data.get("delivery")) and delivered(work, delivery):
        a.selection = work
        report.update(delivery)
        if out:
            work.publish(out, report=report)
        work.cleanup()
        return ending(a, report)

    name = a.model
    if work and (revision := work.data.get("revision")):
        name = name.partition("@")[0] + "@" + revision
    elif work and "revision" in work.data and not Path(name).is_dir():  # never ask a server for the name of a folder
        raise Unusable(f"{name} was a folder when this run began, and it is not here now.")
    source = find_model(name)
    tried = forms(source.folder, a)
    if tried is None:
        del a.selection
        check_names(a.new, a.json)
        return model.convert(a, report, clock, source)
    words = purpose(a)
    if a.why:
        words.append("--why")
    if a.no_command:
        words.append("--no-command")
    if not getattr(a, "type_named", False) and (source.folder / "config.json").is_file() and (kind := type_of(source.folder, a)):
        words += ["--type", kind]
        print(f"type      {kind}, as the runtime calls this family. --type generic_model leaves the name out", flush=True)
    b = Namespace(model=a.model, new=a.new, old=None, work=None, forms=tried, kinds=None, cpu=False, threads=a.threads, first=None, think=False, hours=None,
                  keep_all=False, kv_cache=None, json=None, more=words, context=a.context,
                  files=[str(v.absolute()) for k, v in vars(a).items() if isinstance(v, Path) and k not in ("new", "json")])
    choosing.arguments(b)
    if device_choice.silent_gpu():
        print(f"device    {device_choice.WITHOUT_TORCH}", flush=True)
    print(f"form      none was named, so {' and '.join(tried)} are tried beside a careful file, if a GPU can run it. --quick writes the careful file without trying them", flush=True)
    print("first     if a 4-bit .litertlm file of this model is published already, rather give that one to `file`. It keeps the weights, and this command rounds new ones", flush=True)
    a.selection = work = work or begin()
    if out and out.exists():
        work.check_target(out)
        out.unlink()
    best = Best(b, work, source)
    best.parent, best.report = a, report
    code = best.choose()
    if code:
        step = best.collect(best.reference, code)
        if "model" in step and not step.get("removed"):
            publish_failed(work, a.new, out, report, Path(step["model"]))
        if out:
            work.publish(out, report=report)
    work.cleanup()
    return ending(a, report)


def ending(a, report):
    code = report["exit"]
    print("written   {path}, {bytes} bytes, sha256 {sha256}".format(**report["output"]) if "output" in report else f"written   nothing: {report.get('why_not')}")
    if code and too_large_to_check(report):
        print(f"unchecked {report['why_not']}")
    if not code and not a.no_command:
        print("\n".join([*try_it(a.new), *beside_eight(a.model, a.new, purpose(a))]))
    choice = report["choice"]
    summary = []
    for row in choice["forms"][1:]:
        if row["form"] == choice["selected"]:
            continue
        reason = row["reason"].rstrip(".")
        if row.get("unchecked"):
            reason = "its checks need more memory than this computer has free"
        elif row.get("model_exit") == 1:
            reason = "it failed the model checks"
        elif "model_exit" in row:
            reason = f"it could not be written ({reason})"
        elif reason.startswith(("questions ", "text ")):
            test, verdict, *_ = reason.split()
            reason = f"the comparison on {test} returned {verdict}"
        elif reason.startswith("smaller, but slower"):
            reason = "it saved space but ran too slowly"
        elif reason.startswith("The "):
            reason = "the " + reason[4:]
        elif reason.startswith("GPU "):
            reason = "the " + reason
        elif reason.startswith("Across all questions "):
            reason = "across" + reason.removeprefix("Across")
        summary.append(f"The {row['form']} form was dropped because {reason}.")
    if choice["selected"]:
        summary.append(f"The {choice['selected']} form was selected.")
        if len(choice["forms"]) == 1:
            summary.append(choice["reason"])
    if "warning" in report:
        summary.append(report["warning"])
    if summary:
        a.last_word = "\n".join(summary)
        print(a.last_word)
    return code
