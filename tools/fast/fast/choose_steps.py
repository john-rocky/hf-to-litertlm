"""Run the children and save the evidence needed to pick up after a stop."""
import errno
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__, interrupted, original_side, progress
from .asking import DIFFERENT
from .check import _own_process
from .errors import Unusable
from .names import failed_name, waiting_name
from .own_folder import MARKER, identity, is_mark, is_ours, leave, mark, marker, sync_folder
from .publish import CannotReserve, give_name, is_still, remove_folder, staging_directory
from .report import tool

FAST = Path(__file__).resolve().parents[1] / "fast.py"
NO_SPACE = re.compile(rf"no space left|\bENOSPC\b|\[Errno {errno.ENOSPC}\]|disk is full|not enough room in", re.I)
# A run that one of these versions began goes on with this one: both write the same files.
GOES_ON = {"fe7800103dcfcd6f9dceba113ffe1a08c8aa8b2980680d9c916a458422fe4c3d",  # sha256 of report.tool(), January 2, 2027
           "bccb1f1259893e7dbf150d1f59044e8cf280f60014cee8dbc820b5225ab670e1"}  # January 3
LITTLE = 1 << 26  # with fewer bytes free, a child that failed most likely found no room to write
OUTSIDE = {end for number in (1, 2, 15) for end in (-number, 128 + number)}  # hang-up, Ctrl-C and terminate; a crash has other signals


@dataclass
class Job:
    spec: dict
    words: list
    output: str
    last: dict | None

    @property
    def done(self):
        return bool(self.last and self.last["done"])

    def resume(self):
        self.last = self.last | {"done": False, "interrupted": True}


PLAIN_FILE = "plain.jinja"  # in the folder of `model`, for the questions to the original


class CancelPeer(Exception):
    """The reference failed. Keep the candidate's prefix without charging a retry."""


class NoComparison(Unusable):
    """The careful file passed but a comparison could not finish."""


def limit_for(words, automatic, cpu_retry):
    kind = words[0]
    if kind == "original":
        return 3600
    if kind == "benchmark" and words[3] == "gpu":
        from .check_opens import _timeout

        return 2 * _timeout(Path(words[1]).stat().st_size)
    if kind in ("ask", "read") and "--cpu" not in words:
        return 7 * 86400 if kind == "ask" else 86400
    if automatic and kind == "model" and not cpu_retry:
        return 7 * 86400


def connections(stack):
    def pipe():
        reader, writer = os.pipe()
        return stack.enter_context(os.fdopen(reader, "rb")), stack.enter_context(os.fdopen(writer, "wb"))

    forward, send = pipe()
    back, answer = pipe()
    return (back, send), (forward, answer)


def program(kind):
    if kind in ("benchmark", "original"):
        return [sys.executable, "-B", "-m", "fast.choosing"]
    return [sys.executable, "-B", FAST]


@contextmanager
def benchmark_log(kind, out, step):
    if kind != "benchmark":
        yield None
        return
    path = out.with_suffix(".log")
    with path.open("x+b") as log:
        try:
            yield log
        finally:
            log.seek(0)
            from .check_answers import _adapter

            adapter = _adapter(log.read().decode("utf-8", "replace"))
            if adapter:
                step["gpu"] = adapter
            if step.get("exit") == 0 and adapter and adapter["software"]:
                driver = adapter["name"]
                step["exit"] = 1
                log.seek(0, os.SEEK_END)
                log.write(f"\n{driver} computes on the CPU and says nothing about the speed of a GPU.\n".encode())
            if step.get("exit") != 0:
                log.seek(0)
                sys.stderr.write(b"".join(deque(log, 20)).decode("utf-8", "replace"))
            if "outputs" in step:
                log.seek(0)
                step["outputs"][str(path)] = {"sha256": hashlib.file_digest(log, "sha256").hexdigest()}


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def reply_header(path):
    with path.open(encoding="utf-8") as stream:
        try:
            header = json.loads(stream.readline())
            return header if isinstance(header, dict) else {}
        except ValueError:
            return {}


def complete(report, words, inputs, runtime, day):
    """Check a published reading or full set of replies without opening the runtime."""
    from . import beside, pieces, questions, right

    def option(name, default=None):
        return words[words.index(name) + 1] if name in words else default

    model = Path(words[1])
    expected = dict(file=model.name, bytes=model.stat().st_size, sha256=inputs[words[1]],
                    backend="cpu" if "--cpu" in words else "gpu", runtime=f"LiteRT-LM {runtime}")
    if words[0] == "read":
        data = beside._load(report)
        given, number = pieces.load(words[2])
        expected.update(set=number, pieces_sha256=pieces.digest(given), in_front="")
        rows = data["pieces"]
        if [(r["id"], r["kind"]) for r in rows] != [(p["id"], p["kind"]) for p in given]:
            return False
        if not all(data.get(k) for k in beside.SAID):
            return False
        if any(len(r["scores"]) != r["rest"][0] or not all(-1e39 < x <= 0 for x in r["scores"]) for r in rows):
            return False
    else:
        data, rows = right.load(report)
        expected.update(machine=platform.machine(), system=platform.system(), threads=int(option("--threads", 8)),
                        sets=option("--sets", ",".join(questions.DEFAULTS)).split(","), first=int(option("--first", 0)) or None,
                        tokens=int(option("--tokens", 0)) or None, template=None)
        fields = ("id", "set", "answer", "prompt_sha256", "prompt_tokens", "limit")
        rows.sort(key=lambda r: (data["sets"].index(r["set"]), int(r["id"].rsplit("-", 1)[1])))
        expected["prompts_sha256"] = questions.digest([{k: r[k] for k in fields if k in r} for r in rows])
        if data.get("drafts"):
            return False
        if data["dated"]:
            expected["day"] = day
        if data["think"] is not None:
            expected["think"] = "--think" in words
    return all(data[k] == v for k, v in expected.items())


def is_empty_file(path):
    return path.is_file() and not path.is_symlink() and not path.stat().st_size


def flush(stream):
    stream.flush()
    os.fsync(stream.fileno())


def clear_claim(path, claim):
    if claim and path.is_symlink():
        saved = path.lstat()
        if os.readlink(path) == claim and is_still(saved, path):
            path.unlink()


@contextmanager
def working(folder, arguments):
    """A new empty folder or the same run on the same machine."""
    from .asking import _lock

    folder = folder.absolute()
    try:
        folder.mkdir(exist_ok=True)
        if folder.is_symlink():
            raise Unusable(f"Give a work folder of its own in place of {folder}.")
        folder = folder.resolve()  # mkdtemp returns names without "..", and remove() compares them with this one
        lock = folder / ".choose.lock"
        fresh = not lock.exists()
        if lock.is_symlink() or fresh and any(folder.iterdir()) or not fresh and not lock.is_file():
            raise Unusable(f"Give an empty folder for --work because {folder} holds other files.")
        with lock.open("x+b" if fresh else "r+b") as stream:
            try:
                _lock(stream, lock)
            except Unusable:
                raise Unusable(f"Another run is using {folder}.") from None
            if fresh and os.name == "posix":
                stream.write(marker().encode())
                flush(stream)
                stream.seek(0)
            claim = stream.read(41).decode("ascii") if os.name == "posix" else ""
            if (claim and not MARKER.fullmatch(claim)) or (os.name == "nt" and lock.stat().st_size):
                raise Unusable(f"Give an empty folder for --work because {folder} holds other files.")
            mine = os.fstat(stream.fileno())
            if not is_still(mine, lock):
                raise Unusable(f"Another run is using {folder}.")
            work = Work(folder, arguments, mine, fresh, claim)
            yield work
    except PackageNotFoundError:
        raise Unusable("Install the released runtime to time and test both files.") from None
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as why:
        raise Unusable(f"Check the record and child reports in {folder} before continuing ({why}).") from None
    except OSError as why:
        if why.errno == errno.ENOSPC:
            raise Unusable(f"The disk is full ({why}). Make room and repeat the command.") from None
        raise Unusable(f"Could not finish choose in {folder} ({why}).") from None


class Work:
    adapter = None

    def __init__(self, folder, arguments, lock, fresh, claim=None):
        self.claim = claim
        self.folder, self.lock = folder, lock
        self.private = arguments.get("no_command", False)
        self.automatic = arguments.get("automatic", False)
        self.path = folder / "steps.json"
        self.journal = f".journal-{claim or lock.st_ino}-"
        self.hashes = {}
        self.observed = {}
        self.versions = {"tool": __version__, "runtime": version("litert-lm-api")}
        machine = [platform.node(), platform.system(), platform.machine()]
        header = {"format": 1, "arguments": arguments, "machine": machine, **self.versions}
        clear_claim(self.path, claim)
        if self.path.is_symlink():
            raise Unusable(f"Give a work folder without a link at {self.path}.")
        self.record = self.path.lstat() if self.path.exists() else None
        if self.record:
            self.data = read_json(self.path)
            if self.data.get("gpu_refused") and arguments.get("cpu") and not self.data["published"]:
                if self.data["run"] == header | {"arguments": arguments | {"cpu": False}}:
                    self.data["run"] = header
                    self.data["dropped"].clear()
                    del self.data["gpu_refused"]
            if header != self.data["run"] or not isinstance(self.data["steps"], list):
                raise Unusable(f"Use the same command, machine and versions for {folder}, or give a new work folder.")
        else:
            if any(p.name != ".choose.lock" and not p.name.startswith(".journal-") for p in folder.iterdir()):
                raise Unusable(f"The record is missing in {folder}, so use another work folder.")
            self.data = {"run": header, "steps": [], "dropped": {}, "published": {}}
            if fresh:
                self.data["lock_id"] = claim or [lock.st_dev, lock.st_ino]
            self.save()
        self.day = self.data.setdefault("day", date.today().isoformat())
        source = tool()["sha256"]
        if self.data.setdefault("tool_sha256", source) in GOES_ON:
            self.data["tool_sha256"] = source
        if self.data["tool_sha256"] != source:
            left = f" Its folder {self.data['phone_folder'][0]} is still on the phone, and only that version removes it." if "phone_folder" in self.data else ""
            raise Unusable("The tool changed, so use its previous version or start in another work folder." + left)
        self.steps = self.data["steps"]
        self.latest = {s["key"]: s for s in self.steps}
        self.adopt()
        if self.automatic and "careful" in self.latest:
            from .best_form import check_saved

            check_saved(self)
        self.clear_journals()
        self.after = lambda: None
        self.started = time.monotonic()
        self.spent = self.data.get("seconds", 0)
        progress.step("checking saved work")
        for key, step in list(self.latest.items()):
            if step["done"] and not self.outputs(step, starting=True):
                del self.latest[key]
                self.data["dropped"].pop(key, None)

    def adopt(self):
        """A record of an earlier version names each folder by its numbers, which can change by themselves. Give these folders a mark.
        A folder that has lost its mark gets a new one if it holds files of this run."""
        rows = [(Path(step["folder"]), step, "folder_id") for step in self.steps]
        rows += [(self.folder / name, cache, "id") for name, cache in self.data.get("original", {}).items()]
        changed = False
        for folder, row, field in rows:
            if not row.get(field) or folder.parent != self.folder or folder.is_symlink() or not folder.is_dir():
                continue
            if isinstance(row[field], str):
                if is_ours(folder, row[field]) or not self.holds_our_files(folder, row):
                    continue
                print(f"look at   {folder} has lost its mark. It holds files of this run, so the run goes on.", flush=True)
            elif not is_ours(folder, row[field]):
                if not self.holds_our_files(folder, row):
                    print(f"look at   {folder} is not the folder in the record by its number, and nothing in it shows that this run made it. It stays as it is.", flush=True)
                    continue
                print(f"look at   {folder} has another number than in the record, as happens in a container. It holds files of this run, so the run goes on.", flush=True)
            row[field], changed = mark(folder), True
        if changed:
            self.save()

    def holds_our_files(self, folder, row):
        from .tune_round import round_id

        if row.get("round") and round_id(folder / "file.litertlm.learn") == row["round"]:
            return True
        if row.get("log") and original_side.key_of(folder) == row["log"]:
            return True
        paths = [(folder / Path(name).name, record) for name, record in row.get("outputs", {}).items() if Path(name).parent == folder]
        return any(not path.is_symlink() and path.is_file() and self.digest(path) == record["sha256"] for path, record in paths)

    def clear_journals(self):
        for folder in self.folder.glob(self.journal + "*"):
            if not re.fullmatch("[a-z0-9_]{8}", folder.name.removeprefix(self.journal)) or folder.is_symlink() or not folder.is_dir():
                continue
            record = folder / "record"
            if folder.name.startswith(".journal-.choose-") and (not any(folder.iterdir()) or is_empty_file(record) and list(folder.iterdir()) == [record]):
                remove_folder(folder)  # the name holds the random word of this run, and the stop came before the first byte
                continue
            if list(folder.iterdir()) == [record] and not record.is_symlink() and record.is_file():
                before = record.lstat()
                try:
                    saved = read_json(record)
                except (OSError, ValueError, RecursionError):
                    saved = None
                if (isinstance(saved, dict) and saved.get("run") == self.data["run"]
                        and saved.get("journal_id") in (folder.name, [identity(folder), identity(record)]) and is_still(before, record)):
                    record.unlink()
                    folder.rmdir()
                    continue
            print(f"Check the unrecognized journal in {folder} before removing it.", flush=True)

    def save(self):
        if hasattr(self, "started"):
            self.data["seconds"] = self.elapsed()
        with staging_directory(self.path, prefix=self.journal) as (folder, install):
            temporary = Path(folder) / "record"
            with temporary.open("x", encoding="utf-8") as out:
                self.data["journal_id"] = temporary.parent.name
                out.write(json.dumps(self.data, indent=1))
                flush(out)
            if self.record is None:
                install(temporary, self.claim)
            elif is_still(self.record, self.path):
                os.replace(temporary, self.path)
            else:
                raise Unusable(f"The record in {self.folder} changed during this run. Check it before continuing.")
        self.record = self.path.lstat()
        sync_folder(self.folder)

    def elapsed(self):
        return self.spent + time.monotonic() - self.started

    def seconds_by_part(self):
        """Show the shared interval once and only the time alone under each child's name."""
        parts, unknown = Counter(), {}
        first = None
        for step in self.steps:
            key = step["key"]
            if step["seconds"] is None:
                unknown[key] = None
            else:
                parts[key] += step["seconds"]
            if not first or step.get("together") != first["key"] or first["together"] != key:
                first = step if "together" in step else None
                continue
            if shared := first.get("overlap_seconds") or step.get("overlap_seconds"):
                for child in (first, step):
                    parts[child["key"]] -= min(shared, child["seconds"] or 0)
                parts[first["key"] + " and " + key] += shared
            first = None
        return unknown | dict(+parts)

    def digest(self, path):
        """Read the bytes again at each start and whenever a file changes."""
        s = path.stat()
        stamp = s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
        if stamp not in self.hashes:
            with path.open("rb") as stream:
                self.hashes[stamp] = hashlib.file_digest(stream, "sha256").hexdigest()
        return self.hashes[stamp]

    def sums(self, paths):
        found = {str(p): self.digest(p) for p in paths}
        for name, value in found.items():
            if self.observed.setdefault(name, value) != value:
                raise Unusable(f"{name} changed during this run, so repeat the command to check its inputs.")
        return found

    def checkpoint(self, paths):
        """A pinned repository may still need the model child to fetch its weights."""
        missing = {p for p in paths if not p.exists()}
        return self.sums(p for p in paths if p not in missing) | {str(p): None for p in missing}

    def check(self, path, record):
        if path.is_symlink() or path.is_dir() or self.digest(path) != record["sha256"]:
            raise Unusable(f"{path} has changed since choose wrote it, so it stays in place and this run stops.")

    def outputs(self, step, starting=False):
        complete = True
        for name, record in step["outputs"].items():
            path = Path(name)
            if name == step.get("removed"):
                if os.path.lexists(path):
                    raise Unusable(f"{path} has changed since removal, so it stays in place.")
            elif name == step.get("removing"):
                self.remove(step, path)
            elif step["words"][0] == "ask" and name == step["report"] + ".part" and not os.path.lexists(path):
                continue
            elif starting and not os.path.lexists(path):
                complete = False
            else:
                self.check(path, record)
        return complete

    def remove(self, step, path):
        """Only a model made in this particular attempt may be discarded."""
        if path.parent != Path(step["folder"]) or path.parent.parent != self.folder or path.parent.is_symlink() or path.suffix != ".litertlm":
            raise Unusable(f"Cannot tell who wrote {path}.")
        if os.path.lexists(path) or step.get("removing") != str(path):
            self.check(path, step["outputs"][str(path)])
            step["removing"] = str(path)
            self.save()
            self.check(path, step["outputs"][str(path)])
            path.unlink()
            sync_folder(path.parent)
        step["removed"] = step.pop("removing")
        self.save()

    def cleanup(self):
        """Discard recorded outputs while the lock still belongs to this run."""
        lock, left = self.folder / ".choose.lock", []
        try:
            for step in self.steps:
                folder = Path(step["folder"])
                if folder.parent != self.folder or not is_ours(folder, step.get("folder_id")):
                    continue
                if "round" in step:
                    from .learn_again import finish_round

                    finish_round(step)
                if "log" in step:
                    original_side.discard(folder, step["log"])
                for name, record in step["outputs"].items():
                    path = Path(name)
                    if record.get("recovered") or path.parent != folder or name == step.get("removed") or not path.is_file():
                        continue
                    try:
                        self.check(path, record)
                    except Unusable:
                        continue
                    path.unlink()
                if not leave(folder):
                    left.append(folder / step["folder_id"])
            for name, cache in self.data.get("original", {}).items():
                folder = self.folder / name
                if folder.parent != self.folder or not is_ours(folder, cache["id"]):
                    continue
                original_side.discard(folder, cache.get("log"))
                for file, stamp in cache["files"].items():
                    path = folder / file
                    if path.parent == folder and path.is_file() and not path.is_symlink():
                        if original_side.stamp(path) == stamp[-2:]:
                            path.unlink()
                if not leave(folder):
                    left.append(folder / cache["id"])
            for folder in list(self.folder.iterdir()):  # a stop can come between the mark and the folder, and before the record names it
                if self.names(folder.name) and not folder.is_symlink() and folder.is_dir():
                    leave(folder)
            if self.automatic:
                (self.folder / PLAIN_FILE).unlink(missing_ok=True)
            if self.automatic and any(path not in (lock, self.path) for path in self.folder.iterdir()):
                raise OSError
            if not is_still(self.record, self.path):
                raise OSError
            self.path.unlink()
            for path in left:  # other files stay in these folders, and no later run asks for the mark
                path.unlink()
            made = self.data.get("lock_id")
            if made and (made[-1] == self.lock.st_ino if isinstance(made, list) else made == self.claim) and is_still(self.lock, lock):
                lock.unlink()
            self.folder.rmdir()
        except OSError:
            print(f"Files left in {self.folder} could not be removed safely.", flush=True)

    def names(self, name):
        """Whether a folder has a name that this run gives: the key of a step and eight letters, or the cache of what the original answers."""
        keys = {step["key"] for step in self.steps}
        return bool(re.fullmatch("original-[0-9a-f]{64}", name)) or any(
            word[:-9] in keys and re.fullmatch("-[a-z0-9_]{8}", word[-9:]) for word in (name, name.removeprefix("original-")))

    def check_target(self, target):
        record = self.data["published"].get(str(target), {})
        new = str(target) == self.data["run"]["arguments"].get("new")
        if os.path.lexists(target):
            clear_claim(target, record.get("claim"))
            if not os.path.lexists(target):
                return
            saved = target.lstat()
            if record and stat.S_ISREG(saved.st_mode) and not saved.st_size:
                raise Unusable(f"The empty file at {target} may be left from the stop and the same command can continue once it is moved away.")
            source = record.get("pending")
            if record and (not source or stat.S_ISREG(saved.st_mode) and self.digest(target) == record["sha256"]):
                return self.check(target, record)
            if source or self.steps and new:
                where = f" The finished file is at {source}." if source and Path(source).is_file() else ""
                raise Unusable(f"{target} is there already. Move that file away and repeat the same command.{where}")
            raise Unusable(f"{target} is there already, so choose another name.")
        elif not target.parent.is_dir():
            raise Unusable(f"Give a file in an existing folder in place of {target}.")

    def publish(self, target, source=None, expected=None, report=None):
        with self.staged(target, source, expected, report) as install:
            if install:
                record = self.data["published"][str(target)]
                if source:
                    record["pending"] = str(source)
                self.save()
                try:
                    install()
                except (Unusable, OSError) as why:
                    self.check_target(target)
                    if isinstance(why, CannotReserve) and source and source.is_file():
                        raise Unusable(f"{why} The finished file is at {source}.") from None
                    raise
                record.pop("pending", None)

    @contextmanager
    def staged(self, target, source=None, expected=None, report=None):
        """Give a checked copy its final name without replacing another file."""
        self.check_target(target)
        if target.exists():
            if source and self.digest(target) != expected or report and read_json(target) != report:
                raise Unusable(f"The inputs changed after {target} was delivered, so choose a new result name.")
            yield None
            return

        claim = marker()
        # An overlay can give a plain file another device than its folder.
        if self.automatic and source and source.parent.stat().st_dev == target.parent.stat().st_dev:
            # Work is beside NEW. A checked move also fits when the disk has room for only one file.
            step = next(s for s in self.steps if s.get("model") == str(source))
            record = step["outputs"][str(source)]
            if record["sha256"] != expected:
                raise Unusable(f"The selected file changed at {source}.")
            self.data["published"][str(target)] = record | {"claim": claim}

            def move():
                self.check(source, record)
                give_name(source, target, claim)
                sync_folder(target.parent)

            yield move
            return
        prefix = self.data.get("stage_prefix")
        with staging_directory(target, prefix=prefix or ".choose-") as (folder, install):
            temporary = Path(folder) / (claim if prefix else "copy")
            if prefix:
                self.data["stage"] = [Path(folder).name, claim]
                self.save()
            with temporary.open("xb") as out:
                if source:
                    with source.open("rb") as given:
                        shutil.copyfileobj(given, out, 1024 * 1024)
                else:
                    out.write(json.dumps(report, indent=1).encode())
                flush(out)
            digest = self.digest(temporary)
            if source and (digest != expected or self.digest(source) != expected):
                raise Unusable(f"The copy of {source} changed before it was complete. Check the file and repeat the command.")
            self.data["published"][str(target)] = {"sha256": digest, "claim": claim}

            def finish():
                install(temporary, claim)
                sync_folder(target.parent)

            yield finish

    def step(self, key, words, inputs=(), output="report.json"):
        return self.run(self.plan(key, words, inputs, output))

    def plan(self, key, words, inputs=(), output="report.json"):
        """OUTPUT and MODEL stand for new names inside a fresh private folder, ORIGINAL for the folder that all files of the work share."""
        words = list(map(str, words))
        spec = {"key": key, "words": words, "inputs": self.checkpoint(inputs) if words[0] == "model" else self.sums(inputs)}
        if self.adapter:
            spec["adapter"] = self.adapter
        if self.private:
            spec.update(words=words[:1], options_sha256=hashlib.sha256(json.dumps(words).encode()).hexdigest())
        last = self.latest.get(key)
        if last and spec.items() <= last.items():
            if last["done"]:
                self.outputs(last)
            elif words[0] in ("read", "ask") and (last["exit"] is None or last.get("interrupted")):
                last["interrupted"] = True
                self.recover_report(last, words, output)
            elif last["exit"] is None:
                last["interrupted"] = True
                if words[0] == "model":
                    self.recover_stop(last)
        else:
            last = None
        return Job(spec, words, output, last)

    def recover_report(self, step, words, output):
        folder = Path(step["folder"])
        report = folder / output
        if folder.parent != self.folder or not is_ours(folder, step["folder_id"]):
            return
        if str(report) != step["report"] or report.is_symlink() or not report.is_file():
            return
        if record := step["outputs"].get(str(report)):
            self.check(report, record)
        before = report.lstat()
        try:
            if not complete(report, words, step["inputs"], step["runtime"], self.day):
                return
        except (Unusable, KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError):
            return
        if not is_still(before, report):
            raise Unusable(f"{report} changed during recovery.")
        sync_folder(folder)
        if not record:
            step["outputs"][str(report)] = {"sha256": self.digest(report), "recovered": True}
        step.update(done=True, exit=0, seconds=None)
        step.pop("interrupted", None)
        self.save()

    def run(self, job):
        last, words, key = job.last, job.words, job.spec["key"]
        if last and last.get("cancelled") and not job.done:
            self.recover_report(last, words, job.output)
        if job.done:
            progress.say(f"checked   {key}")
            return last
        while True:
            if last and not last.get("interrupted") and not last.get("different"):
                if last.get("timeout") and words[0] == "original":
                    return last
                if last.get("timeout") and self.automatic and words[0] != "model":
                    raise NoComparison("The GPU did not finish the comparison in time.")
                if last["attempt"] >= 2:
                    if self.automatic and key == "eight":
                        raise NoComparison("The 8-bit file could not be written.")
                    if self.automatic and words[0] in ("pieces", "read", "ask", "compare"):
                        from .pieces import offline

                        if offline() and words[0] in ("pieces", "ask"):
                            raise NoComparison("The comparison could not finish because HF_HUB_OFFLINE blocks test downloads.")
                        raise NoComparison("The comparison could not finish because the test data or replies could not be read.")
                    if words[0] in ("benchmark", "original"):
                        return last
                    raise Unusable(f"{key} stopped twice (exit {last['exit']}). See {last['folder']} and start with a new work folder.")
                progress.say(f"again     {key} did not finish, trying once more")
            with self.running(job):
                pass
            last = job.last
            self.after()
            self.check_stop(last)
            if last["done"]:
                return last

    def check_stop(self, last):
        key = last["key"]
        if last.get("interrupted"):
            if last.get("full"):
                if self.automatic and key not in ("careful", "careful-text"):
                    raise NoComparison("The disk has too little space for the comparison.")
                raise Unusable(f"The disk filled up during {key}. Make room and repeat the command.")
            raise Unusable(f"{key} was stopped from outside. Repeat the command to continue.")
        if last.get("timeout") and self.automatic and last["words"][0] not in ("model", "original"):
            raise NoComparison("The GPU did not finish the comparison in time.")

    def pair(self, jobs, live=False):
        """One parent writes the journal. Ordinary retries run in reference order."""
        kind = jobs[0].words[0]
        if kind not in ("ask", "read") or any(job.words[0] != kind or "--cpu" in job.words for job in jobs):
            raise ValueError("Only GPU readings or questions can run together.")
        keys = [job.spec["key"] for job in jobs]
        title = " and ".join(keys)
        progress.step(title)
        progress.say(f"together  {title}")
        with suppress(CancelPeer), ExitStack() as children:
            links = connections(children) if live else ((), ())
            pending = {}
            for i, job in enumerate(jobs):
                child = children.enter_context(ExitStack())
                link = tuple(stream.fileno() for stream in links[i])
                process, deadline = child.enter_context(self.running(job, keys[1 - i], link, live_new=live and i == 1))
                for stream in links[i]:
                    stream.close()
                pending[i] = child, process, deadline
            self.wait_pair(jobs, pending)

    def wait_pair(self, jobs, pending):
        start = time.monotonic() if all(p.poll() is None for _, p, _ in pending.values()) else None
        try:
            while pending:
                ready = [i for i, (_, process, deadline) in pending.items() if process.poll() is not None or time.monotonic() >= deadline]
                if not ready:
                    time.sleep(.02)
                    continue
                if len(pending) == 2 and start is not None:
                    jobs[ready[0]].last["overlap_seconds"] = time.monotonic() - start
                for i in ready:
                    child, _, _ = pending.pop(i)
                    child.close()
                    self.after()
                for i in ready:
                    self.check_stop(jobs[i].last)
                if pending:
                    if 0 in ready and not jobs[0].done:
                        raise CancelPeer
                    progress.step(jobs[next(iter(pending))].spec["key"])
        finally:
            if len(pending) == 2 and start is not None:
                jobs[0].last["overlap_seconds"] = time.monotonic() - start

    def resume_replies(self, entry, last):
        part = Path(last["report"] + ".part")
        if not part.exists():
            part = Path(last["report"])  # cut after rename, or the reference stopped with a different form
        if not part.is_file() or part.is_symlink() or not part.stat().st_size:
            return
        if str(part) in last["outputs"]:
            self.check(part, last["outputs"][str(part)])
        header = reply_header(part)
        if header and (not header.get("dated") or header.get("day") == self.day):
            entry["resumed_from"] = self.sums([part])
            with part.open("rb") as old, Path(entry["report"] + ".part").open("xb") as new:
                shutil.copyfileobj(old, new)
                flush(new)
            folder = Path(entry["folder"])
            if "log" in entry:
                path = Path(entry["report"] + ".part")
                original_side.remember(folder, path, path)
            sync_folder(folder)

    def recover_stop(self, step):
        """The child can finish its report before the parent sees the exit."""
        report = Path(step["report"])
        folder = Path(step["folder"])
        if folder.parent != self.folder or not is_ours(folder, step["folder_id"]):
            return
        if report != folder / "report.json" or report.is_symlink() or not report.is_file():
            return
        try:
            data = read_json(report)
        except ValueError:
            return
        code = data.get("exit") if isinstance(data, dict) else None
        if type(code) is not int:
            return
        model = folder / "file.litertlm"
        paths = {"OUTPUT": report, "MODEL": model}
        if code >= 128:
            step["exit"] = code
            self.finish(step, paths)
        elif code == 0:
            output = data.get("output")
            if not isinstance(output, dict) or output.get("path") != str(model) or model.is_symlink() or not model.is_file():
                return
            if output.get("bytes") != model.stat().st_size or output.get("sha256") != self.digest(model):
                return
            if step["words"][0] == "file":
                source = data.get("input")
                if not isinstance(source, dict) or source.get("sha256") not in step["inputs"].values():
                    return
            recovered = step | dict(exit=0, seconds=None, outputs={})
            self.finish(recovered, paths)
            if recovered["done"]:
                step.update(recovered)
                step.pop("interrupted", None)
                self.save()

    def originals(self, inputs, attempt):
        from .text_inputs import SAMPLE

        # The sample is used for rounding only. A download without hashes gets a private cache.
        shared = {k: v for k, v in inputs.items() if k != str(SAMPLE.absolute())}
        key = hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()
        name = "original-" + (attempt.name if None in shared.values() else key)
        folder = self.folder / name
        caches = self.data.setdefault("original", {})
        if not os.path.lexists(folder):
            caches[name] = {"id": None, "files": {}}
            self.save()
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError:
                del caches[name]
                self.save()
        cache = caches.get(name)
        if cache is None or folder.is_symlink() or not folder.is_dir():
            raise Unusable(f"Move {folder} aside and repeat the command to create the cache.")
        if cache["id"] is None and all(map(is_mark, folder.iterdir())):
            cache["id"] = mark(folder)
            self.save()
        if not is_ours(folder, cache["id"]):
            raise Unusable(f"{folder} is not the cache that this run made. Move it aside and repeat the command. The finished steps stay.")
        if "log" not in cache:
            log = folder / ".written"
            files = [path for path in folder.iterdir() if path.name != cache["id"]]
            if not files:
                cache["log"] = original_side.start_log(folder)
            elif files == [log] and not log.is_symlink() and log.is_file():
                with log.open("r+b") as stream:
                    saved = os.fstat(stream.fileno())
                    key = original_side.read_key(stream)
                    if saved.st_nlink != 1 or not is_still(saved, log) or saved.st_size and (not key or stream.read()):
                        raise Unusable(f"Move {log} aside and repeat the command to create the cache log.")
                    if not saved.st_size:
                        key = original_side.write_key(stream)
                cache["log"] = key
            else:
                raise Unusable(f"Check the unexpected files in {folder} and use a new work folder.")
            self.save()
        return folder

    def prepare(self, job, partner, live_new):
        spec, output, last, words = job.spec, job.output, job.last, job.words
        folder = Path(tempfile.mkdtemp(dir=self.folder, prefix=spec["key"] + "-"))
        folder_id = mark(folder)
        paths = {"OUTPUT": folder / output, "MODEL": folder / "file.litertlm", "ORIGINAL": self.folder / "original"}
        if words[0] == "model" and "--original-side" in words:
            try:
                paths["ORIGINAL"] = self.originals(spec["inputs"], folder)
            except BaseException:
                leave(folder)  # no record names it yet
                raise
        prefix = program(words[0])
        child = words.copy()
        if words[0] == "model":
            child[-1] = paths["OUTPUT"]
            child[2 if "--json" in words else 1] = paths["MODEL"]
            if "--original-side" in words:
                child[words.index("--original-side") + 1] = paths["ORIGINAL"]
        else:
            child[words.index("OUTPUT")] = paths["OUTPUT"]
        cpu_retry = self.automatic and words[0] == "model" and spec["key"] != "eight" and last and last.get("timeout")
        if cpu_retry:
            child.extend(["--device", "cpu", "--no-gpu"])
        command = list(map(str, [*prefix, *child]))
        cwd = FAST.parent if words[0] in ("benchmark", "original") else Path.cwd()
        line = shlex.join(command)
        if cwd != Path.cwd():
            line = f"cd {shlex.quote(str(cwd))} && {line}"
        entry = spec | self.versions | {
            "tool_sha256": self.data["tool_sha256"], "command": line, "folder": str(folder), "folder_id": folder_id, "report": str(paths["OUTPUT"]),
            "attempt": last["attempt"] + (not last.get("interrupted") and not last.get("different")) if last else 1,
            "done": False, "exit": None, "seconds": 0, "outputs": {},
        }
        if self.automatic and words[0] in ("ask", "read"):
            entry["log"] = original_side.start_log(folder)
        if self.private:
            del entry["command"]
        if words[0] == "ask":
            if last and not last.get("different"):
                self.resume_replies(entry, last)
            if "--against" in words:
                entry["reference"] = words[words.index("--against") + 1]
                entry["reference_sha256"] = self.digest(Path(entry["reference"]))
        if partner:
            entry["together"] = partner
            if live_new:
                entry["reference"] = self.latest[partner]["report"]
        self.steps.append(entry)
        job.last = entry
        self.latest[spec["key"]] = entry
        self.save()
        if not partner:
            progress.step(spec["key"])
        if not self.private:
            progress.say(f"run       {line}")
        return paths, command, cwd, limit_for(words, self.automatic, cpu_retry)

    def options(self, entry, link):
        kind = entry["words"][0]
        options = {}
        if kind == "pieces" and self.automatic:
            options["env"] = os.environ | {"FAST_PIECE_THREADS": str(self.data["run"]["arguments"]["threads"])}
        if kind == "ask":
            options["env"] = os.environ | {"FAST_ASK_DAY": self.day, "FAST_ASK_AUTOMATIC": str(int(self.automatic))}
            options["env"]["FAST_ASK_CANDIDATE"] = str(int(entry.get("candidate", False)))
            # Only --from brings a second template. All forms from this checkpoint share one.
            old = self.data["run"]["arguments"].get("old")
            asked = (s["words"] for s in self.steps if s["done"] and s["words"][0] == "ask")
            if not old or (entry["words"][1] == old) in {words[1] == old for words in asked}:
                options["env"]["FAST_ASK_PROMPTS"] = "0"
        if "log" in entry:
            options.setdefault("env", os.environ.copy())["FAST_CHOICE_OUTPUT"] = entry["report"]
        if "together" in entry:
            env = options.setdefault("env", os.environ.copy())
            env["FAST_CHOICE_STEP"] = entry["key"]
            if link:
                side = "new" if "reference" in entry else "careful"
                env["FAST_ASK_PAIR"] = f"{side} {link[0]} {link[1]}"
                options["pass_fds"] = link
        return options

    @contextmanager
    def running(self, job, partner=None, link=(), live_new=False):
        paths, command, cwd, limit = self.prepare(job, partner, live_new)
        entry = job.last
        options = self.options(entry, link)
        start = time.monotonic()
        try:
            process = None
            try:
                with benchmark_log(job.words[0], paths["OUTPUT"], entry) as log, _own_process(
                        command, stdout=sys.stderr, stderr=log, cwd=cwd, start_new_session=limit is not None, **options) as process:
                    deadline = start + limit if limit is not None else None
                    yield process, deadline
                    entry["exit"] = process.wait(timeout=max(0, deadline - time.monotonic())) if limit is not None else process.wait()
                    if entry["exit"] in OUTSIDE:
                        entry["interrupted"] = True
            except subprocess.TimeoutExpired:
                entry.update(timeout=True, exit=124)
            finally:
                if limit is not None and process and os.name == "posix":
                    # In a session of its own it does not hear the Ctrl-C of the terminal, and neither does what it has started.
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGKILL)
        except BaseException as error:
            if interrupted.asked(error):
                entry.update(interrupted=True, exit=interrupted.exit_code())
            elif partner and isinstance(error, (Unusable, CancelPeer)):
                entry.update(interrupted=True, cancelled=True, exit=process.returncode if process else None)
            elif isinstance(error, OSError):
                entry["error"] = str(error)
                if error.errno == errno.ENOSPC:
                    entry["interrupted"] = True
            else:
                raise
            entry["seconds"] = time.monotonic() - start
            self.finish(entry, paths)
            self.save()
            raise
        entry["seconds"] = time.monotonic() - start
        self.record_exit(entry, paths)

    def record_exit(self, entry, paths):
        if entry["exit"] == DIFFERENT and "resumed_from" in entry:
            entry["different"] = True
        if "reference_sha256" in entry and self.digest(Path(entry["reference"])) != entry["reference_sha256"]:
            raise Unusable(f"The reference changed while {entry['key']} ran.")
        for name, digest in entry["inputs"].items():
            if digest is None and Path(name).is_file():
                entry["inputs"].update(self.sums([Path(name)]))
            elif digest is not None and digest != self.digest(Path(name)):
                raise Unusable(f"{name} changed while {entry['key']} ran, so start that step again.")
        self.finish(entry, paths)
        if entry["exit"] or not entry["done"]:
            if not entry["done"] and shutil.disk_usage(self.folder).free < LITTLE:
                entry["full"] = True
            if entry["report"] in entry["outputs"]:
                with paths["OUTPUT"].open(encoding="utf-8", errors="replace") as stream:
                    if any(NO_SPACE.search(line) for line in stream):
                        entry["full"] = True
            if entry.get("full"):
                entry.update(interrupted=True, done=False)
        self.save()

    def finish(self, entry, paths):
        kind, code = entry["words"][0], entry["exit"]
        report, model = paths["OUTPUT"], paths["MODEL"]
        found = [report]
        if kind == "model":
            found += [model, Path(failed_name(model)), Path(waiting_name(model)), Path(waiting_name(model) + ".part")]
        if kind == "ask":
            found.append(Path(str(report) + ".part"))
        for p in found:
            if p.is_file() and not p.is_symlink():
                with p.open("r+b") as stream:
                    os.fsync(stream.fileno())
                entry["outputs"][str(p)] = {"sha256": self.digest(p)}
                if p.suffix == ".litertlm":
                    if "model" in entry:
                        raise Unusable(f"More than one model is in {p.parent}, so all stay in place.")
                    entry["model"] = str(p)
        sync_folder(report.parent)
        if self.automatic:
            from .best_form import check_step

            check_step(self, entry)
        if code is None or str(report) not in entry["outputs"]:
            return
        try:
            if kind == "ask":
                good = bool(reply_header(report))
            else:
                data = read_json(report)
                good = isinstance(data, dict) and bool(data)
                if good and kind == "model" and "ORIGINAL" in paths:
                    cache = self.data.get("original", {}).get(paths["ORIGINAL"].name)
                    if cache:
                        cache["files"].update(data.get("original_files", {}))
                if good and kind == "benchmark":
                    good = all(math.isfinite(data[k]) and data[k] > 0 for k in ("reply", "prompt"))
                if good and kind in ("model", "compare"):
                    entry["done"] = data.get("exit") == code and finished(kind, code, data, entry, model)
                    return
            entry["done"] = good and code == 0
        except (ValueError, TypeError, KeyError):
            pass


def too_large_to_check(report):
    """The runtime checks need more memory than this computer has free. Another run would end the same way."""
    test = report.get("test")
    checks = test.get("checks") if isinstance(test, dict) else None
    if not isinstance(checks, list) or not all(isinstance(c, dict) for c in checks):
        return False
    lost = any(c.get("passed") is False and c.get("finished", True) for c in checks)
    return any("runtime_bytes" in c for c in checks) and not lost


def finished(kind, code, data, entry, model):
    """Distinguish a verdict or a refused recipe from a broken run."""
    if kind == "compare":
        from .beside import EXIT

        return EXIT.get(data.get("word")) == code
    if code == 2:
        return bool(data.get("why_not")) and data.get("form_refused", True)
    if code == 3 or code == 1 and too_large_to_check(data):
        return True
    test = data.get("test")
    coverage = data.get("coverage", {})
    if not isinstance(test, dict) or not isinstance(test.get("passed"), bool) or not test.get("finished", True):
        return False
    if not isinstance(coverage, dict) or coverage.get("status") == "unfinished":
        return False
    checks = test.get("checks", [])
    if not isinstance(checks, list) or not all(isinstance(c, dict) and c.get("finished", True) for c in checks):
        return False
    if code == 1:
        return True
    return (code == 0 and str(model) in entry["outputs"] and test["passed"]
            and coverage.get("status", "passed") == "passed"
            and all(c.get("passed") is True or c.get("status") in ("not run", "inconclusive") for c in checks))
