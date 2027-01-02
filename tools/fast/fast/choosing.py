"""Choose the first useful form that clears both comparisons."""
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from . import pieces, progress, questions
from .choose_steps import NoComparison, read_json, reply_header, too_large_to_check, working
from .container import Container
from .errors import Refused, Unusable
from .find_model import SENTENCE_PIECE, TEXT_FILES, find_model
from .read_hf import INDEX
from .text_inputs import SAMPLE

LAUNCHES = 3
WORDS = {"reply": "replies", "prompt": "prompts"}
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
    words = ["--bits", "4", "--threads", a.threads, "--quick", "--no-draft-file", *getattr(a, "more", ())]
    if a.kv_cache:
        words += ["--kv-cache", a.kv_cache]
    if a.cpu:
        words += ["--path", "cpu", "--no-gpu"]
    if name == AGAIN:
        words += ["--rounding", "text", "--scales", "32"]
    elif name != "careful":
        words += ["--rounding", "text", "--scales", SCALES[name]]
        if name != "fit":
            changes = []
            if getattr(a, "turns", True):
                words.append("--spread")
            else:
                changes.append("without --spread")
            if not a.cpu:
                if getattr(a, "rows", True):
                    words += ["--form", "attention.rows"]
                else:
                    changes.append("with one operator instead of rows")
            if changes:
                progress.say(f"Writing {name} {' and '.join(changes)} for this model.")
    return words


def arguments(a):
    folder = getattr(a, "for_another_gpu", False)
    if not folder and a.new.suffix != ".litertlm" or a.old and (a.old.suffix != ".litertlm" or not a.old.is_file()):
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


def free_gpu():
    """Bytes free on the card. The runtime can pick a different card from CUDA."""
    try:
        if sys.platform == "darwin":
            if platform.machine() != "arm64":
                return None
            stats = subprocess.check_output(["vm_stat"], text=True, timeout=5, stderr=subprocess.DEVNULL)
            size = re.search(r"page size of (\d+) bytes", stats)
            pages = re.search(r"Pages free:\s+(\d+)\.", stats)
            return int(size[1]) * int(pages[1]) if size and pages else None
        if not shutil.which("nvidia-smi"):
            from .optional_torch import torch

            if torch is None or not torch.cuda.is_available():
                return None
            return min(torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count()))
        command = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        cards = subprocess.check_output(command, text=True, timeout=5, stderr=subprocess.DEVNULL)
        return min(map(int, cards.splitlines())) * (1 << 20)
    except (AttributeError, OSError, TypeError, RuntimeError, ValueError, subprocess.SubprocessError):
        return None


def both_fit(files):
    from . import parallel
    from .report import FOR_TEST

    if os.name != "posix":
        return False
    free = free_gpu()
    need = 2 * (sum(file.stat().st_size for file in files) + FOR_TEST)
    if free is None or free < need:
        return False
    host = parallel.available() if sys.platform == "linux" else None
    return host is None or host >= need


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
        self.saving = getattr(a, "for_another_gpu", False)
        self.copies = len(recipes(a)) + (not a.old) if a.keep_all or self.saving else 1
        self.deliver = len(recipes(a)) + 1 if self.saving else 1
        self.show()
        self.tight = False
        if not work.steps:
            builds = self.copies if self.fits() or not a.old else 0
            download = self.download if builds or not a.old else 0
            try:
                room([(source.folder, download), (work.folder, self.file * (builds + (not a.old))), (a.new if self.saving else a.new.parent, self.file * self.deliver)])
            except Unusable:
                if not work.automatic:
                    raise
                self.tight = True
        work.after = self.show

    def estimate(self):
        complete = {k: s for k, s in self.work.latest.items() if s["done"] and not s["exit"]}
        done = [s for s in complete.values() if s["seconds"] is not None]
        timed = {s["key"]: s["seconds"] for s in done}
        base = timed.get("careful", max(1, self.size / 1e9 * 100))
        gpu = getattr(self.a, "device", "cpu") != "cpu"  # rounds in about the time of the careful file
        light = [s["seconds"] for s in done if s["words"][0] == "model" and s["key"] != "careful"]
        write = median(light) if light else base * (1.5 if gpu else 4)
        speeds = [read_json(Path(s["report"])) for s in done if s["words"][0] == "benchmark"]
        reply = median(x["reply"] for x in speeds) if speeds else (20 if self.a.cpu else 100) / max(.25, self.size / 5e9)
        prompt = median(x["prompt"] for x in speeds) if speeds else reply * 10
        launch = [s["seconds"] for s in done if s["words"][0] == "benchmark"]
        timing = median(launch) if launch else 2 + PROMPT / prompt + REPLY / reply
        if self.saving:
            timing = 0
        read = timed.get("read-careful-1", self.texts * 250 / prompt)
        each = timed.get("ask-careful-1", self.count * (100 / prompt + (THINK if self.a.think else 80) / reply)) / self.count
        form = write + 2 * (LAUNCHES * timing + pieces.SETS * read + self.questions * each)
        first = {self.careful: base if self.careful == "careful" else write} if self.careful else {}
        pending, soon = dict(first), None
        for name in self.left:
            if name not in self.work.data["dropped"]:
                pending.update(self.plan(name, write, timing, read, each))
                soon = soon or first | dict(self.plan(name, write, timing, read, each, short=True))
        self.soon = sum(seconds for key, seconds in (soon or first).items() if key not in complete)
        return sum(seconds for key, seconds in pending.items() if key not in complete), form

    def plan(self, name, write, timing, read, each, short=False):
        """Price each remaining child once, even when forms share the same reference work. Short: every first set decides."""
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
            if short and not (step and step["done"]):
                break
        for number, count in enumerate((self.count, self.questions - self.count), 1):
            for role in ("careful", name):
                yield f"ask-{role}-{number}", count * each
            step = self.work.latest.get(f"questions-{name}-{number}")
            if not numbers(step).get("next_sets") if step and step["done"] else short:
                break

    def show(self):
        remaining, form = self.estimate()
        disk = self.download + self.file * (1 + self.copies + self.deliver)
        soon = "" if self.saving else f"about {max(0, self.soon) / 3600:.2f} h left if the first form passes, "
        progress.say(f"estimate  download {self.download / 1e9:.2f} GB, disk {disk / 1e9:.2f} GB, memory {self.memory / 1e9:.2f} GB, "
                     f"without overlap, {soon}{max(0, remaining) / 3600:.2f} h if all forms run ({form / 3600:.2f} h per form, "
                     f"up to {self.texts * pieces.SETS} pieces and {self.questions} questions per file)")

    def fits(self):
        return self.a.hours is None or self.work.elapsed() + self.estimate()[1] <= self.a.hours * 3600


def no_questions_for(settings):
    """The questions of `ask` say little about the text part of a reader of documents. The weights of Inkling have a form of their own."""
    from .ocr import KINDS
    from .wholes import kind_of

    return kind_of(settings) in ("granite_docling", "paddleocr_vl", "lighton_ocr", "minicpm_ocr", "inkling2_loop", *KINDS)


def stopped(path):
    """The last line of the replies when `ask --against` ended early, else None."""
    with path.open("rb") as stream:
        for line in stream:
            pass
    last = json.loads(line)
    return last if "stopped" in last else None


def check_stops(reference, new):
    """Only a matching pair may reuse a joint stop. Otherwise replay its replies through ask's checks."""
    old_stop = reference.done and stopped(Path(reference.last["report"]))
    new_stop = new.done and stopped(Path(new.last["report"]))
    if new_stop and reference.done and new.last.get("reference") == reference.last["report"]:
        digest = reference.last["outputs"][reference.last["report"]]["sha256"]
        if new.last.get("reference_sha256", digest) == digest and (not old_stop or old_stop == new_stop):
            return
    if old_stop:
        reference.resume()
    if new_stop:
        new.resume()


def partial(a):
    return a.first is not None and a.first < max(questions.SIZES.values())


def numbers(step):
    return read_json(Path(step["report"]))


def quality(row, comparison, side):
    sets = {name: {k: s[f"{side}_{k}"] for k in ("right", "cut", "broken")} | {"questions": s["questions"]}
            for name, s in comparison["sets"].items() if "questions" in s}
    if sets:
        row["sets"] = sets


class Timing:
    slowest = 0.97  # three launches each can differ by a few percent without a cause

    def __init__(self, a, work):
        self.a, self.work = a, work
        self.backend = "cpu" if a.cpu else "gpu"

    def gpu_refused(self, why):
        raise Unusable(why)

    def timing(self, key, file):
        step = self.work.step(key, ["benchmark", file, "OUTPUT", self.backend, self.a.threads], [file])
        if step["done"]:
            return numbers(step)
        if file == self.base:
            if getattr(self.a, "from_folder", False):
                detail = "timed out" if step.get("timeout") else f"exit {step['exit']}, no usable rates"
                raise Unusable(f"The careful file failed its GPU benchmark twice ({detail}).")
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
        row["reference"] = {k: self.reference[k] for k in ("reply", "prompt")}
        faster = min(x["reply"] for x in runs[1]) > max(x["reply"] for x in runs[0])
        smaller = row["bytes"] < self.reference["bytes"] if self.slowest else row["bytes"] * 100 <= self.reference["bytes"] * 95
        if smaller and not faster and self.slowest:
            slower = {k: row[k] / self.reference[k] for k in ("reply", "prompt") if row[k] < self.slowest * self.reference[k]}
            if slower:
                row["reason"] = "smaller, but slower: " + " and ".join(f"{WORDS[k]} at {v:.2f} of the careful file's speed" for k, v in slower.items())
                return False
        if self.slowest:
            def seconds(item):
                return PROMPT / item["prompt"] + REPLY / item["reply"]

            if seconds(row) > 1.03 * seconds(self.reference):
                row["reason"] = "the full turn took over 3% longer than the careful file"
                return False
        if faster or smaller:
            row["gain"] = "faster replies" if faster else "smaller and about as fast" if self.slowest else "at least 5% smaller"
            return True
        row["reason"] = "reply speeds overlap or are lower and " + ("it is not smaller" if self.slowest else "saving is under 5%")
        return False

    def timed(self, file, digest):
        return any(s["done"] and s["words"][0] == "benchmark" and s["inputs"].get(str(file)) == digest
                   for s in self.work.latest.values())


def turns(folder, a):
    """Whether the forms can have --spread. What `model` refuses for another reason, it says itself."""
    from .read_hf import read_settings
    from .spread import fits

    try:
        config = read_settings(folder, getattr(a, "context", None), getattr(a, "passes", None))[2]
        if hasattr(config, "repeats"):
            a.rows = config.kv_heads > 1 and not config.latent and all(2 <= n <= 1024 for n in config.repeats)
        return not fits(config)
    except Refused:
        return True


class Choice(Timing):
    saving = False
    slowest = None  # the share of the careful file's speeds that a smaller form has to reach, if any

    def __init__(self, a, work, source=None):
        super().__init__(a, work)
        self.runtime = ["--threads", a.threads] + (["--cpu"] if a.cpu else [])
        self.reference = {"form": "careful", "reason": "trusted file" if a.old else "yardstick"}
        self.rows = [self.reference]
        self.failed = set()
        progress.step("finding the checkpoint and checking the sums")
        self.source = source or find_model(a.model)
        if (self.source.folder / "config.json").is_file():
            from .read_hf import read_json

            if no_questions_for(read_json(self.source.folder, "config.json")):
                raise Unusable("choose does not take this kind of checkpoint. Use model, with --pictures for a file that reads pictures.")
            a.turns = turns(self.source.folder, a)
        revision = self.source.revision
        if "revision" in work.data and revision != work.data["revision"]:
            raise Unusable("The model revision changed, so use the earlier revision or another work folder.")
        work.data["revision"] = revision
        self.model = a.model.split("@")[0] + "@" + revision if revision else str(self.source.folder.absolute())
        self.saving = getattr(a, "for_another_gpu", False)
        self.cost = Cost(a, work, self.source)

    def inputs(self, name):
        folder = self.source.folder.absolute()
        paths = [folder / f for f in self.source.read]
        paths += sorted(p for p in folder.iterdir() if p.name in (*TEXT_FILES, INDEX, "README.md", "vocab.json") or p.suffix == ".jinja")
        if not (folder / "tokenizer.json").is_file():
            paths.extend(folder / name for name in SENTENCE_PIECE if (folder / name).is_file())
        named = [Path(p) for p in getattr(self.a, "files", ())]
        self.work.sums(named)
        paths.extend(named)
        if name != "careful" or self.a.kv_cache:
            paths.append(SAMPLE.absolute())
        return paths

    def write(self, name, row):
        paths = self.inputs(name)
        missing = [p for p in paths if not p.exists()]
        words = ["model", self.model, "MODEL", *settings(self.a, name), "--original-side", "ORIGINAL", "--json", "OUTPUT"]
        if name != AGAIN:  # after its loss another form comes, so nobody needs the other checks
            words.insert(-2, "--sums-first")
        step = self.work.step(name, words, paths)
        report = numbers(step)
        if self.saving and any(c.get("software") for c in report.get("test", {}).get("checks", [])):
            raise Unusable(f"The runtime used a software driver. Use a hardware GPU, and start again with an empty --work folder: {self.work.folder} keeps this run.")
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
            if too_large_to_check(report):
                row["unchecked"] = True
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
        if self.saving:
            raise Unusable(f"The GPU could not run the careful file at {self.base}. {why}")
        self.work.data["gpu_refused"] = True
        self.work.save()
        raise Unusable(f"The GPU could not run the careful file at {self.base}. {why} "
                       f"Repeat the command with --cpu or use --from {self.base} on another machine.")

    def texts(self, number):
        if self.work.automatic and not getattr(self, "announced", False) and not pieces.offline():
            print("Each test set downloads about 30 MB of text and code from GitHub and WMT24++ from Hugging Face, plus about 1 MB per GSM8K download from GitHub.", flush=True)
            self.announced = True
        words = ["pieces", "OUTPUT", "--set", number]
        if self.a.kinds:
            words += ["--kinds", ",".join(self.a.kinds)]
        return Path(self.work.step(f"pieces-{number}", words, [pieces.SOURCES])["report"])

    def reading(self, number, role, file, given):
        return self.work.plan(f"read-{role}-{number}", ["read", file, given, "OUTPUT", *self.runtime], [file, given])

    def asking(self, number, role, file, sets):
        words = ["ask", file, "OUTPUT", *self.runtime]
        if self.a.think:
            words += ["--think", "--tokens", THINK]
        if self.a.first:
            words += ["--first", self.a.first]
        if sets:
            words += ["--sets", ",".join(sets)]
        return self.work.plan(f"ask-{role}-{number}", words, [file], "answers.replies")

    def batch(self, name, path, text, number, sets):
        files = (("careful", self.base), (name, path))
        live = not text and number == 1
        if text:
            given = self.texts(number)
            jobs = [self.reading(number, role, file, given) for role, file in files]
        else:
            jobs = [self.asking(number, role, file, sets) for role, file in files]
        reference, new = jobs
        if self.saving and new.done:
            # A later form may have run careful again on another GPU.
            label = "text" if text else "questions"
            pair = self.work.latest.get(f"{label}-{name}-{number}")
            if pair and pair["done"] and new.last["report"] in pair["inputs"]:
                for step in reversed(self.work.steps):
                    if step["report"] in pair["inputs"] and reference.spec.items() <= step.items() and self.work.outputs(step, starting=True):
                        reference.last = step
                        break
        if live:
            check_stops(reference, new)
        if not self.a.cpu and all(not job.last or job.last.get("interrupted") for job in jobs) and both_fit((self.base, path)):
            self.work.pair(jobs, live)
            if live:
                check_stops(reference, new)
        old = self.work.run(reference)
        yield old
        if live and not new.done:
            new.words = [*new.words, "--against", old["report"]]
        yield self.work.run(new)

    def stale(self, headers):
        latest = next(s["key"] for s in reversed(self.work.steps) if s["key"] in headers)
        gpu = headers[latest].get("gpu")
        dates = any(h.get("dated") for h in headers.values()) and len({h.get("day") for h in headers.values()}) > 1
        return [key for key, h in headers.items() if h.get("gpu") != gpu or dates and h.get("day") != self.work.day]

    def compare(self, name, path, row, text):
        label, number, sets, inputs = "text" if text else "questions", 1, None, []
        headers, retried = {}, False
        while True:
            for role, step in zip(("careful", name), self.batch(name, path, text, number, sets)):
                inputs.append(Path(step["report"]))
                header = {"gpu": numbers(step).get("gpu")} if text else reply_header(inputs[-1])
                headers[step["key"]] = header
                if (self.saving or text and self.work.automatic) and isinstance(gpu := header.get("gpu"), dict):
                    if gpu.get("software"):  # the check that looks for one is left out for a large file
                        raise NoComparison("The GPU of this computer is a software driver, which says nothing about speed.")
                    (self.reference if role == "careful" else row)["ran_on_gpu"] = True
            if stale := self.stale(headers):
                if retried:
                    if text:
                        raise NoComparison("The files were read on different GPUs, so the readings could not be compared.")
                    raise NoComparison("The questions used different dates or GPUs, so the answers could not be compared.")
                retried = True
                for key in stale:
                    self.work.latest.pop(key)
                number, sets, inputs, headers = 1, None, [], {}
                row.pop(label + "_history", None)
                continue
            if self.saving and headers:
                row.pop("sets", None)
                row.pop("reference_sets", None)
                row["gpu"] = next(iter(headers.values())).get("gpu")
                row["day"] = next((h["day"] for h in headers.values() if h.get("dated")), None)
            if not text and (stop := stopped(inputs[-1])):
                row.update(questions="BELOW", stopped=stop, reason=f"questions BELOW after {stop['stopped']} of {stop['of']}. {stop['why']}")
                row.setdefault("questions_history", []).append("BELOW")
                return False
            result = numbers(self.work.step(f"{label}-{name}-{number}", ["compare", *inputs, "--json", "OUTPUT"], inputs))
            if "coverage" in result:
                row[label + "_coverage"] = result["coverage"]
            word = row[label] = result["word"]
            row.setdefault(label + "_history", []).append(word)
            if not text:
                reference = {} if self.saving else self.reference
                quality(reference, result, "reference")
                quality(row, result, "new")
                row["reference_sets"] = reference.get("sets", {})
                if self.work.automatic and (loss := self.question_loss(result, row)):
                    row.update(questions="BELOW", reason=loss)
                    row["questions_history"][-1] = "BELOW"
                    return False
            if word == "CLEAR":
                if not text and partial(self.a):
                    if self.saving:
                        row["questions"] = row["questions_history"][-1] = "OPEN"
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
        if not self.saving and not self.time_pair(name, path, row):
            return None
        if self.compare(name, path, row, True) and self.compare(name, path, row, False):
            row["reason"] = "both comparisons CLEAR" if self.saving else row["gain"] + ", both comparisons CLEAR"
            return path

    def choose(self):
        self.base = self.a.old or self.yardstick()
        if not self.base:
            progress.say("The checks of the careful file need more memory than this computer has free, so no faster form is tried."
                         if self.reference.get("unchecked") else f"The careful file did not pass: {self.reference['reason']}")
            return self.reference["model_exit"]
        opened, opens = self.a.cpu, {}
        if not self.a.cpu and not self.a.old:
            step = self.work.latest[AGAIN if "rounding" in self.reference else "careful"]
            report = numbers(step)
            if self.work.automatic:
                context = report.get("config", {}).get("cache") or self.a.context
                context = getattr(context, "most", context)
                if context and context < 400:
                    raise NoComparison("The context is too short for the copy questions.")
                if self.cost.tight or shutil.disk_usage(self.work.folder).free < self.base.stat().st_size:
                    raise NoComparison("The disk has too little space for the comparison.")
            checks = report.get("test", {}).get("checks", [])
            opens = next((c for c in checks if c.get("name") == "opens"), {})
            opened = opens.get("opened")
            unfinished = self.work.automatic and opened is None and bool(opens.get("seconds"))  # a skipped probe takes zero seconds
            if opened is False or opens.get("software") or unfinished:  # a software driver says nothing about speed
                self.gpu_refused(opens.get("sentence", "The GPU open check did not finish."))
        self.reference.update(bytes=self.base.stat().st_size, sha256=self.work.digest(self.base))
        self.work.sums([self.base])
        self.cost.file, self.cost.careful = self.reference["bytes"], None
        kept = {"careful": self.base}
        for name in recipes(self.a):
            self.cost.show()
            row = {"form": name}
            self.rows.append(row)
            if best := self.try_form(name, row):
                if not self.saving:
                    return self.result(best, row)
                kept[name] = best
            else:
                progress.say(f"dropped   {name} {row['reason']}")
            self.cost.left.remove(name)
        if self.saving:
            from .form_folder import save

            self.check_inputs()
            return save(self, kept)
        self.reference["reason"] = "no light form qualified"
        if not opened:  # a file from elsewhere, or a check that was left out
            if not self.timed(self.base, self.reference["sha256"]):
                self.timing("time-careful", self.base)
        if self.a.old and not any("text" in row for row in self.rows):
            self.reference["reason"] = "no comparison ran"
        return self.result(self.base, self.reference)

    def try_form(self, name, row):
        """Retain a rejection even when its model has been removed."""
        written = self.work.latest.get(name)
        if self.work.automatic:
            try:
                self.work.digest(pieces.SOURCES)
            except OSError:
                raise NoComparison("The list of test texts could not be read.") from None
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

    def check_inputs(self):
        self.work.sums([self.a.old] if self.a.old else self.inputs(AGAIN if "rounding" in self.reference else "careful"))

    def result(self, file, row):
        report = {"exit": 0, "first": self.a.first, "think": self.a.think, "selected": row["form"], "reason": row["reason"],
                  "file": str(self.a.new), "sha256": row["sha256"],
                  "backend": self.backend, "files": self.rows, "steps": str(self.work.path), **self.work.versions}
        if any("together" in step for step in self.work.steps):
            report["seconds_by_part"] = self.work.seconds_by_part()
        self.check_inputs()
        if self.work.digest(file) != row["sha256"] or self.work.digest(self.base) != self.reference["sha256"]:
            raise Unusable("One of the models changed during the comparisons, so no result was delivered.")
        progress.step("copying the selected file")
        self.work.publish(self.a.new, source=file, expected=row["sha256"])
        if self.a.json:
            self.work.publish(self.a.json, report=report)
        if not self.work.automatic:
            self.work.save()
        progress.say(f"finished  {self.work.elapsed() / 3600:.2f} h of work")
        table(paired(self.rows))
        if not self.work.automatic:
            chosen = "the file you gave" if file == self.a.old else row["form"]
            print(f"Chose {chosen} for {self.a.new} ({row['reason']}).")
        return 0


def paired(rows):
    if sum("reference" in r for r in rows) < 2:
        return rows
    result = []
    for row in rows[1:]:
        if "reference" in row:
            result.append(rows[0] | row["reference"] | {"sets": row.get("reference_sets", {}), "reason": "paired with " + row["form"]})
        result.append(row)
    return result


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

    saving = getattr(a, "for_another_gpu", False)
    timing = getattr(a, "from_folder", False)
    if (saving or timing) and a.cpu:
        raise Unusable("Both folder commands need a GPU, so leave out --cpu.")
    if timing:
        from .form_folder import from_folder

        return from_folder(a)
    if getattr(a, "same_weights", False):
        from .attention_way import run

        return run(a)
    words = arguments(a)
    if saving:
        from .form_folder import check_paths, prepare

        check_paths(a)
    with working(a.work, words) as work:
        if saving:
            prepare(a, work)
        else:
            work.check_target(a.new)
        if a.json:
            work.check_target(a.json)
            if not a.json.exists():
                report_path(a.json, a.new / "careful.litertlm" if saving else a.new)
        if not a.new.exists():
            check_names(a.new, a.json)
        return Choice(a, work).choose()


if __name__ == "__main__":
    if sys.argv[1] == "benchmark":
        benchmark(*sys.argv[2:])
