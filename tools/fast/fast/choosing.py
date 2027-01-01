"""Choose the first useful form that clears both comparisons."""
import json
import math
import os
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path
from statistics import median

from . import pieces, progress, questions
from .choose_steps import read_json, reply_header, working
from .container import Container
from .errors import Unusable
from .find_model import TEXT_FILES, find_model
from .read_hf import INDEX
from .text_inputs import SAMPLE

LAUNCHES = 3
SCALES = {"row": "row", "down": "row,down:32", "fit": "fit"}
AGAIN = "careful-text"  # the yardstick, rounded by text where plain rounding lost answers
THINK = 3000
PROMPT, REPLY = 256, 64


def benchmark(file, out, backend, threads):
    """One cold launch. Both rates come from the runtime itself."""
    import litert_lm as lm

    from .new_file import whole_or_none
    from .passes import needs_ynnpack

    cpu = backend == "cpu"
    where = lm.Backend.CPU(thread_count=int(threads)) if cpu else lm.Backend.GPU()
    more = {"enable_ynnpack": needs_ynnpack(file)} if cpu else {}
    with tempfile.TemporaryDirectory() as folder:
        with lm.Benchmark(file, where, prefill_tokens=PROMPT, decode_tokens=REPLY, cache_dir=folder if cpu else ":nocache", **more) as job:
            info = job.run()
        with whole_or_none(out) as stream:
            json.dump({"prompt": info.last_prefill_tokens_per_second, "reply": info.last_decode_tokens_per_second,
                       "prompt_tokens": info.last_prefill_token_count, "reply_tokens": info.last_decode_token_count}, stream, allow_nan=False)


def recipes(a):
    return a.forms or (["fit", "row", "down"] if a.cpu else ["row", "down", "fit"])


def settings(a, name):
    words = ["--bits", "4", "--threads", a.threads]
    if a.kv_cache:
        words += ["--kv-cache", a.kv_cache]
    if a.cpu:
        words += ["--path", "cpu", "--no-gpu"]
    if name == AGAIN:
        words += ["--rounding", "text", "--scales", "32"]
    elif name != "careful":
        words += ["--rounding", "text", "--scales", SCALES[name]]
        if name != "fit":
            words += ["--spread"]
            if not a.cpu:
                words += ["--form", "attention.rows"]
    return words


def arguments(a):
    if a.new.suffix != ".litertlm" or a.old and (a.old.suffix != ".litertlm" or not a.old.is_file()):
        raise Unusable("Give a new .litertlm name and, with --from, an existing .litertlm file.")
    if a.hours is not None and (not math.isfinite(a.hours) or a.hours < 0):
        raise Unusable("Give a finite number of hours, at least zero.")
    if a.kinds == []:
        raise Unusable("Give at least one kind of text.")
    if a.kinds:
        pieces.files_of(a.kinds, pieces.sources())
    a.new = a.new.absolute()
    a.work = (a.work or Path(str(a.new) + ".work")).absolute()
    if a.old:
        a.old = a.old.absolute()
        from .pictures import text_only
        text_only(Container(a.old), "choose")
    if a.json:
        a.json = a.json.absolute()
        if a.json.resolve() == a.new.resolve():
            raise Unusable("Give the report and the model different names.")
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "run"} | {"cwd": os.getcwd()}


def room(needs):
    """Charge the download and copies to the drives that hold them."""
    totals = {}
    for folder, size in needs:
        device = folder.stat().st_dev
        totals[device] = folder, totals.get(device, (None, 0))[1] + size
    for folder, size in totals.values():
        free = shutil.disk_usage(folder).free
        if size > free:
            raise Unusable(f"Allow {size:,} bytes on the drive of {folder}, which has {free:,} bytes free.")


class Cost:
    """Replace the initial planning allowances with times on this machine."""
    def __init__(self, a, work, source):
        self.a, self.work = a, work
        weights = [(f, source.folder / f) for f in source.read]
        if any(not p.exists() and not (source.sizes or {}).get(f) for f, p in weights):
            raise Unusable("The size of the download is unknown, so give a local checkpoint.")
        self.download = sum(source.sizes[f] for f, p in weights if not p.exists())
        self.size = self.download + sum(p.stat().st_size for _, p in weights if p.exists())
        self.file = a.old.stat().st_size if a.old else math.ceil(self.size * .4)
        self.memory = 2 * self.size + 3_000_000_000
        self.count = sum(min(a.first or questions.SIZES[k], questions.SIZES[k]) for k in questions.DEFAULTS)
        self.questions = self.count + (0 if partial(a) else sum(questions.SIZES[k] for k in questions.EXTRA))
        self.texts = len(a.kinds or pieces.names(pieces.DEFAULT_KINDS)) * pieces.PIECES
        self.left = recipes(a).copy()
        self.careful = None if a.old else "careful"  # the yardstick that is still to be written
        self.copies = len(recipes(a)) + (not a.old) if a.keep_all else 1
        self.show()
        if not work.steps:
            builds = self.copies if self.fits() or not a.old else 0
            download = self.download if builds or not a.old else 0
            room([(source.folder, download), (work.folder, self.file * (builds + (not a.old))), (a.new.parent, self.file)])
        work.after = self.show

    def estimate(self):
        done = [s for s in self.work.latest.values() if s["done"] and not s["exit"]]
        timed = {s["key"]: s["seconds"] for s in done}
        base = timed.get("careful", max(1, self.size / 1e9 * 100))
        light = [s["seconds"] for s in done if s["words"][0] == "model" and s["key"] != "careful"]
        write = median(light) if light else base * 4
        speeds = [read_json(Path(s["report"])) for s in done if s["words"][0] == "benchmark"]
        reply = median(x["reply"] for x in speeds) if speeds else (20 if self.a.cpu else 100) / max(1, self.size / 5e9)
        prompt = median(x["prompt"] for x in speeds) if speeds else reply * 5
        launch = [s["seconds"] for s in done if s["words"][0] == "benchmark"]
        timing = median(launch) if launch else 2 + PROMPT / prompt + REPLY / reply
        read = timed.get("read-careful-1", self.texts * 250 / prompt)
        each = timed.get("ask-careful-1", self.count * (100 / prompt + (THINK if self.a.think else 80) / reply)) / self.count
        form = write + 2 * (LAUNCHES * timing + pieces.SETS * read + self.questions * each)
        pending = {self.careful: base if self.careful == "careful" else write} if self.careful else {}
        for name in self.left:
            if name not in self.work.data["dropped"]:
                pending.update(self.plan(name, write, timing, read, each))
        return sum(seconds for key, seconds in pending.items() if key not in timed), form

    def plan(self, name, write, timing, read, each):
        """Price each remaining child once, even when forms share the same reference work."""
        yield name, write
        for number in range(1, LAUNCHES + 1):
            for role in ("careful", name):
                yield f"time-{name}-{number}-{role}", timing
        for number in range(1, pieces.SETS + 1):
            for role in ("careful", name):
                yield f"read-{role}-{number}", read
            step = self.work.latest.get(f"text-{name}-{number}")
            if step and step["done"] and not (report := numbers(step)).get("next_set"):
                if report["word"] != "CLEAR":
                    return
                break
        for number, count in enumerate((self.count, self.questions - self.count), 1):
            for role in ("careful", name):
                yield f"ask-{role}-{number}", count * each
            step = self.work.latest.get(f"questions-{name}-{number}")
            if step and step["done"] and not numbers(step).get("next_sets"):
                break

    def show(self):
        remaining, form = self.estimate()
        disk = self.download + self.file * (2 + self.copies)
        progress.say(f"estimate  download {self.download / 1e9:.2f} GB, disk {disk / 1e9:.2f} GB, memory {self.memory / 1e9:.2f} GB, "
                     f"about {max(0, remaining) / 3600:.2f} h left if all forms run ({form / 3600:.2f} h per form, "
                     f"up to {self.texts * pieces.SETS} pieces and {self.questions} questions per file)")

    def fits(self):
        return self.a.hours is None or self.work.elapsed() + self.estimate()[1] <= self.a.hours * 3600


def partial(a):
    return a.first is not None and a.first < max(questions.SIZES.values())


def numbers(step):
    return read_json(Path(step["report"]))


def quality(row, comparison, side):
    sets = {name: {k: s[f"{side}_{k}"] for k in ("right", "cut", "broken")} | {"questions": s["questions"]}
            for name, s in comparison["sets"].items() if "questions" in s}
    if sets:
        row["sets"] = sets


class Choice:
    def __init__(self, a, work):
        self.a, self.work = a, work
        self.backend = "cpu" if a.cpu else "gpu"
        self.runtime = ["--threads", a.threads] + (["--cpu"] if a.cpu else [])
        self.reference = {"form": "careful", "reason": "trusted file" if a.old else "yardstick"}
        self.rows = [self.reference]
        self.failed = set()
        progress.step("finding the checkpoint and checking the sums")
        self.source = find_model(a.model)
        if (self.source.folder / "config.json").is_file():
            from .read_hf import read_json
            from .wholes import WHOLES, kind_of

            settings = read_json(self.source.folder, "config.json")
            if settings.get("vision_config") is not None or kind_of(settings) in WHOLES:
                raise Unusable("choose needs a text-only checkpoint. Use model --pictures for a picture file.")
        revision = self.source.revision
        if "revision" in work.data and revision != work.data["revision"]:
            raise Unusable("The model revision changed, so use the earlier revision or another work folder.")
        work.data["revision"] = revision
        self.model = a.model.split("@")[0] + "@" + revision if revision else str(self.source.folder.absolute())
        self.cost = Cost(a, work, self.source)

    def inputs(self, name):
        folder = self.source.folder.absolute()
        paths = [folder / f for f in self.source.read]
        paths += sorted(p for p in folder.iterdir() if p.name in (*TEXT_FILES, INDEX, "README.md", "vocab.json") or p.suffix == ".jinja")
        if name != "careful" or self.a.kv_cache:
            paths.append(SAMPLE.absolute())
        return paths

    def write(self, name, row):
        paths = self.inputs(name)
        missing = [p for p in paths if not p.exists()]
        words = ["model", self.model, "MODEL", *settings(self.a, name), "--json", "OUTPUT"]
        step = self.work.step(name, words, paths)
        report = numbers(step)
        for key in ("output_bits", "output_choice", "table", "table_shared", "kv_cache", "coverage", "cpu_memory"):
            if key in report:
                row[key] = report[key]
        planned = report.get("cpu_memory", {}).get("peak_bytes", 0)
        self.cost.memory = max(self.cost.memory, planned, report.get("peak_memory_bytes") or 0)
        self.cost.download = sum(self.source.sizes[p.name] for p in missing if not p.exists())
        if "model" in step and not step.get("removed"):
            path = Path(step["model"])
            row.update(bytes=path.stat().st_size, sha256=self.work.digest(path))
            saved = report.get("output", {})
            if saved.get("sha256") != row["sha256"] or Path(saved.get("path", "")) != path:
                raise Unusable(f"The file made by {name} differs from its report, so it stays in place.")
        if step["exit"]:
            checks = {x["name"]: x["sentence"] for x in report.get("test", {}).get("checks", []) if x["passed"] is False}
            self.failed = set() if report.get("why_not") else set(checks)
            row["reason"] = report.get("why_not") or next(iter(checks.values()), "model checks failed")
            row["model_exit"] = step["exit"]
            return None
        return path

    def yardstick(self):
        """Plain rounding is quick. Where it lost answers and nothing else is wrong, round again by text."""
        if (path := self.write("careful", self.reference)) or not self.failed or self.failed - {"agreement", "sums"}:
            return path
        plain = self.reference["reason"]
        progress.say(f"careful   {plain}")
        progress.say("careful   Plain rounding lost answers, so choose rounds this file again by reading text. This takes longer.")
        self.discard(self.work.latest["careful"])
        self.reference.clear()
        self.reference.update(form="careful", reason="yardstick", rounding="text", plain=plain)
        self.cost.careful = AGAIN
        self.cost.show()
        return self.write(AGAIN, self.reference)

    def gpu_refused(self, why):
        self.work.data["gpu_refused"] = True
        self.work.save()
        raise Unusable(f"The GPU could not run the careful file at {self.base}. {why} "
                       f"Repeat the command with --cpu or use --from {self.base} on another machine.")

    def timing(self, key, file):
        step = self.work.step(key, ["benchmark", file, "OUTPUT", self.backend, self.a.threads], [file])
        if step["done"]:
            return numbers(step)
        if file == self.base:
            why = f"The careful file failed its {self.backend.upper()} benchmark twice. See {step['folder']}."
            if not self.a.cpu:
                self.gpu_refused(why)
            raise Unusable(why)

    def time_pair(self, name, path, row):
        runs = [[], []]
        for index in range(LAUNCHES):
            for group, file, role in zip(runs, (self.base, path), ("careful", name)):
                key = f"time-{name}-{index + 1}-{role}"
                result = self.timing(key, file)
                if not result:
                    row["reason"] = f"{self.backend.upper()} benchmark failed twice"
                    return False
                group.append(result)
        counts = {(x.get("prompt_tokens"), x.get("reply_tokens")) for group in runs for x in group}
        if len(counts) != 1:
            raise Unusable(f"The benchmarks for {name} and the careful file used different token counts.")
        for group, item in zip(runs, (self.reference, row)):
            item.update({k: median(x[k] for x in group) for k in ("reply", "prompt")})
        row["launches"] = dict(zip(("careful", "new"), runs))
        faster = min(x["reply"] for x in runs[1]) > max(x["reply"] for x in runs[0])
        smaller = row["bytes"] * 100 <= self.reference["bytes"] * 95
        if faster or smaller:
            row["gain"] = "faster replies" if faster else "at least 5% smaller"
            return True
        row["reason"] = "reply speeds overlap or are lower and saving is under 5%"
        return False

    def reading(self, number, role, file):
        words = ["pieces", "OUTPUT", "--set", number]
        if self.a.kinds:
            words += ["--kinds", ",".join(self.a.kinds)]
        given = Path(self.work.step(f"pieces-{number}", words, [pieces.SOURCES])["report"])
        return self.work.step(f"read-{role}-{number}", ["read", file, given, "OUTPUT", *self.runtime], [file, given])

    def asking(self, number, role, file, sets):
        words = ["ask", file, "OUTPUT", *self.runtime]
        if self.a.think:
            words += ["--think", "--tokens", THINK]
        if self.a.first:
            words += ["--first", self.a.first]
        if sets:
            words += ["--sets", ",".join(sets)]
        return self.work.step(f"ask-{role}-{number}", words, [file], "answers.replies")

    def compare(self, name, path, row, text):
        label, number, sets, inputs = "text" if text else "questions", 1, None, []
        headers = {}
        while True:
            for role, file in (("careful", self.base), (name, path)):
                step = self.reading(number, role, file) if text else self.asking(number, role, file, sets)
                inputs.append(Path(step["report"]))
                if not text:
                    headers[step["key"]] = reply_header(inputs[-1])
            if any(h.get("dated") for h in headers.values()) and len({h.get("day") for h in headers.values()}) > 1:
                today = date.today().isoformat()
                for key, header in headers.items():
                    if header.get("day") != today:
                        self.work.latest.pop(key)
                number, sets, inputs, headers = 1, None, [], {}
                row.pop("questions_history", None)
                continue
            result = numbers(self.work.step(f"{label}-{name}-{number}", ["compare", *inputs, "--json", "OUTPUT"], inputs))
            if "coverage" in result:
                row[label + "_coverage"] = result["coverage"]
            word = row[label] = result["word"]
            row.setdefault(label + "_history", []).append(word)
            if not text:
                quality(self.reference, result, "reference")
                quality(row, result, "new")
                row["reference_sets"] = self.reference.get("sets", {})
            if word == "CLEAR":
                if not text and partial(self.a):
                    row["reason"] = "short question run only"
                    return False
                return True
            if word == "OPEN":
                if text and result.get("next_set") == number + 1:
                    number += 1
                    continue
                if not text and number == 1 and result.get("next_sets"):
                    sets, number = result["next_sets"], 2
                    continue
            reason = result.get("why") or result.get("next") or ""
            row["reason"] = f"{label} {word} {reason}".strip()
            return False

    def attempt(self, name, row):
        if not (path := self.write(name, row)):
            return None
        if self.time_pair(name, path, row) and self.compare(name, path, row, True) and self.compare(name, path, row, False):
            row["reason"] = row["gain"] + ", both comparisons CLEAR"
            return path

    def choose(self):
        self.base = self.a.old or self.yardstick()
        if not self.base:
            progress.say(f"The careful file did not pass: {self.reference['reason']}")
            return self.reference["model_exit"]
        opened = self.a.cpu
        if not self.a.cpu and not self.a.old:
            step = self.work.latest[AGAIN if "rounding" in self.reference else "careful"]
            checks = numbers(step).get("test", {}).get("checks", [])
            opens = next((c for c in checks if c.get("name") == "opens"), {})
            opened = opens.get("opened")
            if opened is False:
                self.gpu_refused(opens["sentence"])
        self.reference.update(bytes=self.base.stat().st_size, sha256=self.work.digest(self.base))
        self.work.sums([self.base])
        self.cost.file, self.cost.careful = self.reference["bytes"], None
        for name in recipes(self.a):
            self.cost.show()
            row = {"form": name}
            self.rows.append(row)
            if best := self.try_form(name, row):
                return self.result(best, row)
            progress.say(f"dropped   {name} {row['reason']}")
            self.cost.left.remove(name)
        self.reference["reason"] = "no light form qualified"
        if not opened:  # a file from elsewhere, or a check that was left out
            timed = any(s["done"] and s["words"][0] == "benchmark" and s["inputs"].get(str(self.base)) == self.reference["sha256"]
                        for s in self.work.latest.values())
            if not timed:
                self.timing("time-careful", self.base)
        if self.a.old and not any("text" in row for row in self.rows):
            self.reference["reason"] = "no comparison ran"
        return self.result(self.base, self.reference)

    def try_form(self, name, row):
        """Retain a rejection even when its model has been removed."""
        written = self.work.latest.get(name)
        dropped = self.work.data["dropped"]
        before = dropped.get(name)
        same = written and written["inputs"] == self.work.checkpoint(self.inputs(name))
        if same and before and before["base"] == self.reference["sha256"] and before.get("sources") == self.work.digest(pieces.SOURCES):
            row.update(before["row"])
            self.reference.update(before["reference"])
            self.discard(written)
            return
        if (not same or before) and not self.cost.fits():
            row["reason"] = "not enough hours"
            return
        dropped.pop(name, None)
        if written and written.get("removed"):
            self.work.latest.pop(name)
        if best := self.attempt(name, row):
            return best
        dropped[name] = {"row": row, "reference": dict(self.reference), "base": self.reference["sha256"], "sources": self.work.digest(pieces.SOURCES)}
        self.work.save()
        self.discard(self.work.latest[name])

    def discard(self, step):
        self.work.outputs(step)
        if not self.a.keep_all and "model" in step and not step.get("removed"):
            self.work.remove(step, Path(step["model"]))

    def result(self, file, row):
        report = {"exit": 0, "first": self.a.first, "think": self.a.think, "selected": row["form"], "reason": row["reason"],
                  "file": str(self.a.new), "sha256": row["sha256"],
                  "backend": self.backend, "files": self.rows, "steps": str(self.work.path), **self.work.versions}
        self.work.sums([self.a.old] if self.a.old else self.inputs(AGAIN if "rounding" in self.reference else "careful"))
        if self.work.digest(file) != row["sha256"] or self.work.digest(self.base) != self.reference["sha256"]:
            raise Unusable("One of the models changed during the comparisons, so no result was delivered.")
        progress.step("copying the selected file")
        self.work.publish(self.a.new, source=file, expected=row["sha256"])
        if self.a.json:
            self.work.publish(self.a.json, report=report)
        self.work.save()
        progress.say(f"finished  {self.work.elapsed() / 3600:.2f} h of work")
        table(self.rows)
        chosen = "the file you gave" if row is self.reference and self.a.old else row["form"]
        print(f"Chose {chosen} for {self.a.new} ({row['reason']}).")
        return 0


def table(rows):
    sets = list(dict.fromkeys(name for row in rows for name in row.get("sets", {})))
    lines = [["form", "bytes", "reply/s", "prompt/s", "text", "questions", *sets, "cut", "broken", "reason"]]
    for row in rows:
        groups = row.get("sets", {})
        scores = [f"{groups[k]['right']}/{groups[k]['questions']}" if k in groups else "-" for k in sets]
        totals = [str(sum(s[k] for s in groups.values())) if groups else "-" for k in ("cut", "broken")]
        rates = [f"{row[k]:.1f}" if k in row else "-" for k in ("reply", "prompt")]
        words = [row.get(k, "-") for k in ("text", "questions")]
        lines.append([row["form"], str(row.get("bytes", "-")), *rates, *words, *scores, *totals, row["reason"]])
    widths = [max(map(len, col)) for col in zip(*lines)]
    for line in lines:
        print("  ".join(word.rjust(width) for word, width in zip(line[:-1], widths)), line[-1])


def run(a):
    from .new_file import check_names, report_path

    words = arguments(a)
    with working(a.work, words) as work:
        work.check_target(a.new)
        if a.json:
            work.check_target(a.json)
            if not a.json.exists():
                report_path(a.json, a.new)
        if not a.new.exists():
            check_names(a.new, a.json)
        return Choice(a, work).choose()


if __name__ == "__main__":
    if sys.argv[1] == "benchmark":
        benchmark(*sys.argv[2:])
