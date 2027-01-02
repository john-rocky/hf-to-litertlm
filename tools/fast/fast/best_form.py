"""The command `model` when nobody names a form. Measure speed and reading against the careful file, answers against 8 bits.

`choose` does the work, in a folder NEW.work that goes away at the end. The names, the report and the exit codes are those of `model`. On a computer
whose GPU cannot run the careful file there is nothing to compare, so that file is delivered as it is."""
import errno
import hashlib
import json
import os
import shutil
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryFile

from . import choosing, device_choice, progress
from .check_advice import retry_options
from .choose_steps import NoComparison, too_large_to_check, working
from .errors import Unusable
from .find_model import find_model
from .names import failed_name, waiting_name
from .new_file import check_names
from .next_steps import beside_eight, quoted, try_it
from .own_folder import is_ours
from .publish import private_folder

# What the file is for, or how the command runs. Every other option of `model` is a decision about the form.
PURPOSE = "--context", "--template", "--type", "--past", "--passes", "--example", "--one-question"
MANNER = "--kinds", "--bits", "--threads", "--json", "--no-command", "--no-draft-file", "--why"
TYPE_OF = {"qwen3": "qwen3", "qwen2": "qwen2p5"}  # {model_type in config.json: type of the runtime}
ABOUT_THE_CHILD = "command", "original_files", "exit"


def weak_sums(report):
    checks = report.get("test", {}).get("checks", [])
    if any(c.get("name") == "sums" and c.get("status") == "inconclusive" for c in checks):
        report["warning"] = "Right answers could not be checked because the original got too few sums right."


def given(a):
    """{option: its value} for what the user typed."""
    words, found = retry_options(a), {}
    for option in ("--template", "--example"):
        if option in words:
            at = words.index(option) + 1
            if words[at].startswith("-"):
                words[at] = "./" + words[at]
    for word, value in zip(words, [*words[1:], "--"]):
        if word.startswith("--"):
            found[word] = None if value.startswith("--") else value
    return found


def purpose(a):
    """The options that say what the file is for, as the user typed them."""
    return [w for option, value in given(a).items() if option in PURPOSE for w in (option, value) if w is not None]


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
    from .template_render import read_example, read_template

    settings, _, config = read_settings(folder, a.context, getattr(a, "passes", None))
    template = read_template(a.template, folder)
    name = TYPE_OF.get(settings["model_type"])
    if settings["model_type"] == "llama" and "<function name=" in (template or chat_template.read(folder)):
        name = "minicpm5"  # its config.json says llama
    if name:
        try:
            _, _, chat = metadata.describe(folder, config, template, name, past=a.past,
                                           one_question=a.one_question, example=read_example(a.example))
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


def loss_in(row):
    if "stopped" in row:
        why = row["stopped"]["why"].split(". ")[0].rstrip(".").replace("the reference", "reference").replace("reference", "the 8-bit file").replace("NEW", "the careful file")
        if why.startswith("the careful file repeated"):
            return "Among long questions with visible replies from both files, " + why
        return why[0].upper() + why[1:]
    if row["reason"].startswith("NEW repeated"):
        score = row["sets"]["long"]
        return (f"Among long questions with visible replies from both files, only the careful file repeated itself on "
                f"{score['only_new_repeated']} and only the 8-bit file on {score['only_reference_repeated']}")
    return row["reason"].rstrip(".")


def same_gpu(work, adapter, opened=True):
    """Keep the first GPU for the whole run."""
    first = work.data.get("adapter")
    if not opened or not adapter or first and first != adapter:
        before = first["name"] if first else "an unnamed GPU"
        now = adapter["name"] if adapter else "unavailable"
        if adapter and not opened:
            now += " (unavailable)"
        raise Unusable(f"This work began on {before} and the GPU now is {now}, so repeat on the first GPU or give another output name.")
    work.data.setdefault("adapter", adapter)


def check_step(work, step):
    if "round" in step:
        from .learn_again import round_report

        if path := round_report(step):
            check_report(work, "model", path)
        return
    kind = step["words"][0]
    if kind not in ("ask", "read", "benchmark", "model"):
        return
    if step.get("gpu"):
        same_gpu(work, step["gpu"])
    path = Path(step["report"])
    if kind == "ask" and not path.is_file():
        path = Path(str(path) + ".part")
    if not path.is_file() or path.is_symlink():
        return
    if str(path) not in step["outputs"]:
        # The child may have finished writing before the parent saw its exit.
        folder = Path(step["folder"])
        if step["done"] or path.parent != folder or folder.parent != work.folder or not is_ours(folder, step["folder_id"]):
            return
    check_report(work, kind, path)


def check_report(work, kind, path):
    try:
        report = choosing.reply_header(path) if kind == "ask" else choosing.read_json(path)
    except ValueError:
        return
    if not isinstance(report, dict):
        return
    if kind == "model":
        for check in (report.get("test") or {}).get("checks", []):
            if check.get("adapter"):
                same_gpu(work, check["adapter"])
    elif report.get("gpu"):
        same_gpu(work, report["gpu"])


def check_saved(work):
    if (delivery := work.data.get("delivery")) and Path(delivery["output"]["path"]).is_file():
        return  # only publication and cleanup remain
    for step in work.steps:
        check_step(work, step)
    if work.data.get("adapter") or any(s["done"] and s["words"][0] in ("benchmark", "read", "ask") for s in work.steps):
        base = work.latest.get(choosing.AGAIN) or work.latest["careful"]
        path = Path(base["folder"]) / "file.litertlm"
        if not path.exists():
            work.probe_after_rebuild = True
            return
        if str(path) in base["outputs"]:
            work.check(path, base["outputs"][str(path)])
        probe_gpu(work, path)


def probe_gpu(work, path):
    from .check_opens import check_opens

    try:
        probe = check_opens(None, path, asked=True).details
    except (OSError, Unusable):
        probe = {}
    same_gpu(work, probe.get("adapter"), probe.get("opened") is True)


class Best(choosing.Choice):
    slowest = choosing.Timing.slowest
    loss = None

    def gpu_refused(self, why):
        raise NoGpu(why)

    def yardstick(self):
        path = super().yardstick()
        if path and getattr(self.work, "probe_after_rebuild", False):
            probe_gpu(self.work, path)
        return path

    def choose(self):
        try:
            return super().choose()
        except NoComparison as why:
            reason = str(why)
            if isinstance(why, NoGpu):
                reason = "The GPU could not finish timing the careful file." if len(self.rows) > 1 else "The GPU could not run the careful file for comparison."
            if len(self.rows) > 1:
                self.rows[-1].setdefault("reason", reason)
            self.reference.update(bytes=self.base.stat().st_size, sha256=self.work.digest(self.base))
            self.reference["reason"] = reason
            return self.result(self.base, self.reference)

    def measure(self):
        if self.work.data.get("without_eight") == self.reference["sha256"]:
            raise NoComparison
        if "eight" not in self.work.latest and shutil.disk_usage(self.work.folder).free < self.cost.eight_space() + self.cost.file:
            raise NoComparison
        self.answer_row = dict(form="eight", reason="answers in 8 bits")
        self.answer_file = self.write("eight", self.answer_row)
        if not self.answer_file:
            raise NoComparison
        self.opened(choosing.numbers(self.work.latest["eight"]))
        self.check_careful()

    def stale(self, headers):
        if any(h.get("dated") for h in headers.values()) and len({h.get("day") for h in headers.values()}) > 1:
            return [key for key, h in headers.items() if h.get("day") != self.work.day]
        return []

    def batch(self, name, path, text, number, sets):
        jobs = super().batch(name, path, text, number, sets)
        if self.answer_file and not text:
            try:
                # Leave room to save the journal before discarding the 8-bit file.
                with TemporaryFile(dir=self.work.folder) as reserve:
                    reserve.write(bytes(2 * self.work.path.stat().st_size + 65536))
                    reserve.flush()
                    os.fsync(reserve.fileno())
                    reference = next(jobs)
            except (MemoryError, OSError) as why:
                if isinstance(why, OSError) and why.errno not in (errno.ENOSPC, errno.ENOMEM):
                    raise
                raise choosing.NoAnswers("Not enough room for the 8-bit replies.") from why
            yield reference
        yield from jobs

    def verdict(self, name, file, row, **options):
        try:
            clear = self.compare(name, file, row, False, **options)
        except choosing.NoAnswers:
            raise
        except NoComparison as why:
            if name == "learned":
                row["reason"] = str(why)
                return False
            raise choosing.NoAnswers(str(why)) from why
        if not clear and name != "learned" and row.get("questions") != "BELOW":
            raise choosing.NoAnswers(row["reason"])
        return clear

    def check_careful(self):
        if self.verdict("careful", self.base, self.reference):
            self.reference["reason"] = "answers CLEAR against 8 bits"
        else:
            self.loss = loss_in(self.reference)

    def select(self, opened):
        careful = self.reference.copy()
        try:
            self.measure()
        except (NoComparison, MemoryError):
            pass
        except OSError as why:
            if why.errno not in (errno.ENOSPC, errno.ENOMEM):
                raise
        else:
            try:
                return super().select(opened)
            except choosing.NoAnswers:
                pass
            except NoComparison as why:
                if not self.loss:
                    raise
                self.rows[-1].setdefault("reason", str(why))
                try:
                    return self.result(self.base, self.reference)
                except choosing.NoAnswers:
                    pass
        self.work.data["without_eight"] = careful["sha256"]
        self.work.save()
        if step := self.work.latest.get("eight"):
            self.discard(step)
        self.reference, self.rows = careful, [careful]
        self.answer_file = self.answer_row = self.loss = None
        self.cost.eight = False
        self.cost.left = choosing.recipes(self.a).copy()
        return super().select(opened)

    def check_original(self):
        if not self.loss:
            super().check_original()

    def holds_round(self, step):
        """Whether the folder of a stopped tuning is still there, with the round that the record names."""
        from .tune_round import round_id

        folder = Path(step["folder"])
        return (folder.parent == self.work.folder and is_ours(folder, step["folder_id"])
                and ("round" not in step or round_id(folder / "file.litertlm.learn") == step["round"]))

    def tuning(self):
        work = self.work
        job = work.plan("learned", ["tune", self.base, "OUTPUT", "--original", self.model, "--device", "cuda"],
                        [self.base, *self.inputs("careful")], "file.litertlm")
        if job.last and not job.done and not job.last["outputs"]:
            out = Path(job.last["report"])
            if os.path.lexists(out) and not os.path.lexists(str(out) + ".learn"):
                print(f"Left {out} in place.", flush=True)
                job.last = None
        if job.last and not job.done and not self.holds_round(job.last):
            folder = job.last["folder"]
            words = "is not the folder of the stopped tuning any more" if os.path.lexists(folder) else "is gone"
            print(f"look at   {folder} {words}. Tuning starts again in a new folder.", flush=True)
            job.last = None
        if not job.last:
            work.prepare(job, None, False)
        step = job.last
        if not job.done:
            folder = Path(step["folder"])
            out = folder / "file.litertlm"
            if folder.parent != work.folder or not is_ours(folder, step["folder_id"]):
                raise Unusable(f"The folder at {folder} changed during tuning.")
            from .learn_again import learned

            result = learned(self.base, self.model, out, self.parent)
            check_step(work, step)
            if step.pop("keep_state", False):
                raise Unusable(result.reason)
            step.update(reason=result.reason, steps=result.steps)
            if work.private:
                for child in step["steps"]:
                    child.pop("words", None)
            if result.path:
                if result.path != out or out.is_symlink() or not out.is_file():
                    raise Unusable(f"Tuning did not leave its file at {out}.")
                step["model"] = str(out)
                step["outputs"][str(out)] = dict(sha256=work.digest(out))
            step.update(done=True, exit=int("model" not in step), seconds=sum(s.get("seconds", 0) for s in step["steps"]))
            work.save()
            if "round" in step:
                from .learn_again import finish_round

                finish_round(step)
        return step

    def check_long(self):
        """Check the reference before falling back, even if a short loss ended the comparison early."""
        if "long" not in self.answer_row.get("sets", {}):
            print("long      Before falling back to 8 bits, model always asks for long replies, even if --kinds leaves them out.", flush=True)
            self.verdict("careful", self.base, {"form": "careful"}, long_only=True)

    def learn(self):
        self.check_long()
        step = self.tuning()
        row = dict(form="learned", reason=step["reason"], steps=step["steps"])
        self.rows.append(row)
        if "model" in step:
            file = Path(step["model"])
            row.update(bytes=file.stat().st_size, sha256=self.work.digest(file))
            if self.verdict("learned", file, row):
                row["reason"] = "answers CLEAR against 8 bits"
                return file, row
        self.answer_row["reason"] = f"Selected 8 bits because no 4-bit file passed. {self.loss}."
        return self.answer_file, self.answer_row

    def question_loss(self, result, row, files=()):
        """Count replies for runtime errors, but only one sign per calculation."""
        from .beside import by_signs
        from .reply_fields import failed
        from .right import ARITHMETIC, CHANCE

        scores = [s for s in result["sets"].values() if "questions" in s]
        n = sum(s["questions"] for s in scores)
        both = result.get("both", {})
        others = [s for name, s in result["sets"].items() if not both or name not in ARITHMETIC]
        lost = both.get("calculations_down", 0) + sum(s.get("only_reference_right", 0) for s in others)
        won = both.get("calculations_up", 0) + sum(s.get("only_new_right", 0) for s in others)
        p = by_signs([1] * won + [-1] * lost)
        long = result["sets"].get("long", {})
        missing = long.get("errors", {}).copy()
        errors = {side: sum(s.get("errors", {}).get(side, 0) for s in scores if s is not long) for side in ("NEW", "REFERENCE")}
        # The long score counts every missing visible reply, including failed decodes.
        for side, path in zip(("REFERENCE", "NEW"), files[-2:]):
            if missing.get(side):
                with path.open(encoding="utf-8") as replies:
                    count = sum(failed(r) for r in map(json.loads, replies) if r.get("set") == "long")
                errors[side] += count
                missing[side] -= count
        row["totals"] = dict(questions=n, lost=lost, won=won, p=p, errors=errors)
        if missing:
            row["totals"]["missing_long"] = missing
        against_eight = getattr(self, "answer_file", None)
        for side, form in (("NEW", row["form"]), ("REFERENCE", "8-bit" if against_eight else "careful")):
            if count := errors[side]:
                print(f"The runtime failed on {count} of {n} replies for {form}.", flush=True)
            if count := missing.get(side):
                print(f"The {form} file gave no visible reply to {count} of {long['questions']} long questions.", flush=True)
        for name, score in result["sets"].items():
            count = score.get("errors", {}).get("NEW", 0)
            if "questions" in score and 100 * count > score["questions"]:
                if name == "long" and missing.get("NEW"):
                    failures = count - missing["NEW"]
                    extra = f" The runtime failed on {failures} more." if failures else ""
                    return f"The {row['form']} file gave no visible reply to {missing['NEW']} of {score['questions']} long questions.{extra}"
                return f"The runtime failed on {count} of {score['questions']} replies for {row['form']} in {name}."
            gone = score.get("missing", {}).get("NEW", 0)
            if "questions" in score and 100 * gone > score["questions"]:
                return f"The {row['form']} file gave no reply to {gone} of {score['questions']} questions in {name}."
        for name, score in result["sets"].items():
            if against_eight and "NEW" in score.get("silent", ()):
                return f"The {row['form']} file gave no complete reply in {name}."
            if score.get("word") == "BELOW" and score.get("rules"):
                rule = score["rules"][0].split()[0]
                if rule == "right":
                    return f"The {row['form']} file got {score['reference_right'] - score['new_right']} fewer right in {name}."
                return f"The {row['form']} file had more {rule} replies in {name}."
        if lost > won and p < CHANCE:
            return f"Across all questions {row['form']} lost {lost} and won {won}, counting each calculation once (two-sided sign test p = {p:.6g})."

    def collect(self, row, code):
        key = choosing.AGAIN if row["form"] == "careful" and "rounding" in row else row["form"]
        step = self.work.latest[key]
        if key == "learned":
            self.report.update(rewrite="tune", learned_from=self.reference["sha256"], output=dict(bytes=row["bytes"], sha256=row["sha256"]))
        else:
            self.report.update({k: v for k, v in choosing.numbers(step).items() if k not in ABOUT_THE_CHILD})
        self.report["bits"] = 8 if row["form"] == "eight" else 4
        self.report["choice"] = {"selected": row["form"] if not code else None, "reason": row["reason"], "forms": self.rows,
                                 "day": self.work.day, "hours": round(self.work.elapsed() / 3600, 2)}
        self.report["choice"]["seconds_by_part"] = self.work.seconds_by_part()
        if self.answer_row:
            self.report["choice"]["eight"] = self.answer_row
        weak_sums(self.report)
        self.report["exit"] = code
        return step

    def result(self, file, row):
        if row is self.reference and self.loss:
            file, row = self.learn()
        if self.answer_file:
            self.work.outputs(self.work.latest["eight"])
        # Record both identities and the verdict before the first installation.
        self.collect(row, 0)
        self.report["output"]["path"] = str(self.parent.new)
        self.report["changed"] = True
        self.work.data["delivery"] = self.report.copy()
        out = self.parent.json
        deliver = super().result
        if row is self.answer_row:
            publish_failed(self.work, self.parent.new, out, self.report, self.base, lambda: deliver(file, row))
        else:
            with self.work.staged(out.absolute(), report=self.report) if out else nullcontext() as install:
                deliver(file, row)
                if install:
                    install()
        self.finished()
        return 0


def moved(value, old, new):
    """Commands in the report name the file, which lies somewhere else now."""
    if isinstance(value, str):
        return value.replace(quoted(old), quoted(new))
    if isinstance(value, dict):
        return {k: moved(v, old, new) for k, v in value.items()}
    return [moved(v, old, new) for v in value] if isinstance(value, list) else value


def aliases(out, target):
    """Try both spellings on the destination filesystem."""
    if out and out.parent.samefile(target.parent):
        with private_folder(target.parent) as folder:
            (Path(folder) / out.name).touch(exist_ok=False)
            return os.path.lexists(Path(folder) / target.name)
    return False


def publish_failed(work, new, out, report, source, deliver=None):
    stage = out if deliver else None
    first = target = Path((waiting_name if report["exit"] and too_large_to_check(report) else failed_name)(new))
    number, place = 1, source
    kept = report["choice"].get("failed")
    if kept:
        target = Path(kept)
        try:
            work.check_target(target.absolute())
        except Unusable:
            if not source.is_file() or not os.path.lexists(target):
                raise
        else:
            if target.is_file():
                return
    while True:
        if not os.path.lexists(target) and not aliases(out, target):
            if report["exit"]:
                report.update(moved(report, place, target))
                place = target
                report["output"]["path"] = str(target)
                expected = report["output"]["sha256"]
            else:
                report["choice"]["failed"] = str(target)
                expected = report["choice"]["forms"][0]["sha256"]
            work.data.update(delivery=report.copy(), failed_source=str(source))
            with work.staged(stage.absolute(), report=report) if stage else nullcontext() as install:
                if deliver:
                    deliver()
                    deliver = None
                try:
                    work.publish(target.absolute(), source=source, expected=expected)
                except (Unusable, FileExistsError):
                    if not os.path.lexists(target) or not source.is_file():
                        raise
                    work.data["published"].pop(str(target.absolute()), None)
                else:
                    if install:
                        install()
                    return
        number += 1
        target = first.with_name(f"{first.stem}-{number}{first.suffix}")


def finish_delivery(work, a, report):
    if report["choice"]["selected"] == "eight":
        publish_failed(work, a.new, a.json, report, Path(work.data["failed_source"]))
    if a.json:
        work.publish(a.json.absolute(), report=report)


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
    from .choose_steps import PLAIN_FILE
    from .template_render import is_plain, plain_template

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
        finish_delivery(work, a, report)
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
    kinds = choosing.pieces.names(a.kinds) if hasattr(a, "kinds") else None
    b = Namespace(model=a.model, new=a.new, old=None, work=None, forms=tried, kinds=kinds, cpu=False, threads=a.threads, first=None, think=False, hours=None,
                  keep_all=False, kv_cache=None, json=None, more=words, context=a.context,
                  files=[str(v.absolute()) for k, v in vars(a).items() if isinstance(v, Path) and k not in ("new", "json")
                         and not (k == "template" and is_plain(v))])
    choosing.arguments(b)
    if device_choice.silent_gpu():
        print(f"device    {device_choice.WITHOUT_TORCH}", flush=True)
    print(f"form      none was named, so the GPU tries {' and '.join(tried)} beside a careful file and checks answers against 8 bits. --quick skips selection for the main file", flush=True)
    print("first     if a 4-bit .litertlm file of this model is published already, rather give that one to `file`. It keeps the weights, and this command rounds new ones", flush=True)
    a.selection = work = work or begin()
    if out and out.exists():
        work.check_target(out)
        out.unlink()
    best = Best(b, work, source)
    best.parent, best.report = a, report
    plain = is_plain(a.template)
    if a.template is None and "long" in b.sets and (source.folder / "config.json").is_file():
        config = model.read_hf.read_settings(source.folder, a.context, a.passes)[2]
        plain = model.default_plain(source.folder, config)
    if plain and "long" in b.sets and device_choice.usable():
        # The extra check against the original takes a template file.
        template = work.folder / PLAIN_FILE  # the same name when the command is repeated
        template.write_text(plain_template(source.folder), encoding="utf-8")
        best.parent = Namespace(**(vars(a) | {"template": template}))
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
    choice = report["choice"]
    if not code and not a.no_command:
        print("\n".join(try_it(a.new)))
    summary = []
    if not code and "eight" not in choice:
        summary.append("The answers were not compared with 8 bits.")
    for row in choice["forms"][1:]:
        if row["form"] == choice["selected"]:
            continue
        if row["form"] == "learned" and "sha256" not in row:
            summary.append(row["reason"])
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
    if choice["selected"] == "eight":
        summary.append(f"{choice['reason']} Kept the careful file at {choice['failed']}.")
    elif choice["selected"]:
        summary.append(f"The {choice['selected']} form was selected.")
        if len(choice["forms"]) == 1:
            summary.append(choice["reason"])
    if "warning" in report:
        summary.append(report["warning"])
    if not code and "eight" not in choice and not a.no_command:
        summary.extend(beside_eight(a.model, a.new, purpose(a)))
    if summary:
        a.last_word = "\n".join(summary)
        print(a.last_word)
    return code
