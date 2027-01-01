"""Run one child at a time and save the evidence needed to pick up after a stop."""
import errno
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__, interrupted, progress
from .check import _own_process
from .errors import Unusable
from .names import failed_name, waiting_name
from .publish import is_still, staging_directory
from .report import tool

FAST = Path(__file__).resolve().parents[1] / "fast.py"
NO_SPACE = re.compile(rf"no space left|\bENOSPC\b|\[Errno {errno.ENOSPC}\]|disk is full|not enough room in", re.I)
LITTLE = 1 << 26  # with fewer bytes free, a child that failed most likely found no room to write
OUTSIDE = {end for number in (1, 2, 15) for end in (-number, 128 + number)}  # hang-up, Ctrl-C and terminate; a crash has other signals


def program(kind):
    if kind == "benchmark":
        return [sys.executable, "-B", "-m", "fast.choosing"]
    return [sys.executable, "-B", FAST]


def identity(path):
    s = path.lstat()
    return [s.st_dev, s.st_ino]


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


def flush(stream):
    stream.flush()
    os.fsync(stream.fileno())


def sync_folder(folder):
    if os.name == "posix":
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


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
        if lock.is_symlink() or (not lock.exists() and any(folder.iterdir())):
            raise Unusable(f"Give an empty folder for --work because {folder} holds other files.")
        with lock.open("a+b") as stream:
            try:
                _lock(stream, lock)
            except Unusable:
                raise Unusable(f"Another run is using {folder}.") from None
            yield Work(folder, arguments)
    except PackageNotFoundError:
        raise Unusable("Install the released runtime to time and test both files.") from None
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as why:
        raise Unusable(f"Check the record and child reports in {folder} before continuing ({why}).") from None
    except OSError as why:
        if why.errno == errno.ENOSPC:
            raise Unusable(f"The disk is full ({why}). Make room and repeat the command.") from None
        raise Unusable(f"Could not finish choose in {folder} ({why}).") from None


class Work:
    def __init__(self, folder, arguments):
        self.folder = folder
        self.path = folder / "steps.json"
        self.hashes = {}
        self.observed = {}
        self.versions = {"tool": __version__, "runtime": version("litert-lm-api")}
        machine = [platform.node(), platform.system(), platform.machine()]
        header = {"format": 1, "arguments": arguments, "machine": machine, **self.versions}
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
            self.save()
        source = tool()["sha256"]
        if self.data.setdefault("tool_sha256", source) != source:
            raise Unusable(f"The tool changed, so use its previous version or start in another work folder.")
        self.steps = self.data["steps"]
        self.latest = {s["key"]: s for s in self.steps}
        self.after = lambda: None
        self.started = time.monotonic()
        self.spent = self.data.get("seconds", 0)
        progress.step("checking saved work")
        for key, step in list(self.latest.items()):
            if step["done"] and not self.outputs(step, starting=True):
                del self.latest[key]
                self.data["dropped"].pop(key, None)

    def save(self):
        if hasattr(self, "started"):
            self.data["seconds"] = self.elapsed()
        with staging_directory(self.path, prefix=".journal-") as (folder, install):
            temporary = Path(folder) / "record"
            with temporary.open("x", encoding="utf-8") as out:
                json.dump(self.data, out, indent=1)
                flush(out)
            if self.record is None:
                install(temporary)
            elif is_still(self.record, self.path):
                os.replace(temporary, self.path)
            else:
                raise Unusable(f"The record in {self.folder} changed during this run. Check it before continuing.")
        self.record = self.path.lstat()
        sync_folder(self.folder)

    def elapsed(self):
        return self.spent + time.monotonic() - self.started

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
        if path.is_symlink() or identity(path) != record["id"] or self.digest(path) != record["sha256"]:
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

    def check_target(self, target):
        if os.path.lexists(target):
            if not (record := self.data["published"].get(str(target))):
                raise Unusable(f"{target} is there already, so choose will leave it alone.")
            self.check(target, record)
        elif not target.parent.is_dir():
            raise Unusable(f"Give a file in an existing folder in place of {target}.")

    def publish(self, target, source=None, expected=None, report=None):
        """Give a checked copy its final name without replacing another file."""
        self.check_target(target)
        if target.exists():
            if source and self.digest(target) != expected or report and read_json(target) != report:
                raise Unusable(f"The inputs changed after {target} was delivered, so choose a new result name.")
            return
        with staging_directory(target, prefix=".choose-") as (folder, install):
            temporary = Path(folder) / "copy"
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
            self.data["published"][str(target)] = {"id": identity(temporary), "sha256": digest}
            self.save()
            install(temporary)
            sync_folder(target.parent)

    def step(self, key, words, inputs=(), output="report.json"):
        """OUTPUT and MODEL stand for new names inside a fresh private folder."""
        words = list(map(str, words))
        spec = {"key": key, "words": words, "inputs": self.checkpoint(inputs) if words[0] == "model" else self.sums(inputs)}
        last = self.latest.get(key)
        if last and all(last[k] == v for k, v in spec.items()):
            if last["done"]:
                self.outputs(last)
                progress.say(f"checked   {key}")
                return last
            if last["exit"] is None:
                last["interrupted"] = True
                if words[0] == "model":
                    self.recover_stop(last)
        else:
            last = None
        while True:
            if last and not last.get("interrupted"):
                if last["attempt"] >= 2:
                    if words[0] == "benchmark":
                        return last
                    raise Unusable(f"{key} stopped twice (exit {last['exit']}). See {last['folder']} and start with a new work folder.")
                progress.say(f"again     {key} did not finish, trying once more")
            last = self.launch(spec, output, last)
            self.after()
            if last["done"]:
                return last
            if last.get("interrupted"):
                if last.get("full"):
                    raise Unusable(f"The disk filled up during {key}. Make room and repeat the command.")
                raise Unusable(f"{key} was stopped from outside. Repeat the command to continue.")

    def recover_stop(self, step):
        """A child can leave its own signal number when the parent never saw the exit."""
        report = Path(step["report"])
        if not report.is_file() or report.is_symlink():
            return
        try:
            code = read_json(report).get("exit")
        except ValueError:
            return
        if isinstance(code, int) and code >= 128:
            step["exit"] = code
            self.finish(step, {"OUTPUT": report, "MODEL": report.parent / "file.litertlm"})

    def launch(self, spec, output, last):
        folder = Path(tempfile.mkdtemp(dir=self.folder, prefix=spec["key"] + "-"))
        paths = {"OUTPUT": folder / output, "MODEL": folder / "file.litertlm"}
        words = spec["words"]
        prefix = program(words[0])
        command = list(map(str, [*prefix, *(paths.get(x, x) for x in words)]))
        cwd = FAST.parent if words[0] == "benchmark" else Path.cwd()
        line = shlex.join(command)
        if cwd != Path.cwd():
            line = f"cd {shlex.quote(str(cwd))} && {line}"
        entry = spec | self.versions | {
            "tool_sha256": self.data["tool_sha256"], "command": line, "folder": str(folder), "report": str(paths["OUTPUT"]),
            "attempt": last["attempt"] + (not last.get("interrupted")) if last else 1,
            "done": False, "exit": None, "seconds": 0, "outputs": {},
        }
        self.steps.append(entry)
        self.latest[spec["key"]] = entry
        self.save()
        progress.step(spec["key"])
        progress.say(f"run       {entry['command']}")
        start = time.monotonic()
        try:
            if last and words[0] == "ask":
                part = Path(last["report"] + ".part")
                if part.is_file() and not part.is_symlink() and part.stat().st_size:
                    if str(part) in last["outputs"]:
                        self.check(part, last["outputs"][str(part)])
                    header = reply_header(part)
                    if header and (not header.get("dated") or header.get("day") == date.today().isoformat()):
                        entry["resumed_from"] = self.sums([part])
                        self.save()
                        with part.open("rb") as old, Path(entry["report"] + ".part").open("xb") as new:
                            shutil.copyfileobj(old, new)
            with _own_process(command, stdout=sys.stderr, cwd=cwd) as process:
                entry["exit"] = process.wait()
                if entry["exit"] in OUTSIDE:
                    entry["interrupted"] = True
        except BaseException as error:
            if interrupted.asked(error):
                entry.update(interrupted=True, exit=interrupted.exit_code())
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
        for name, digest in entry["inputs"].items():
            if digest is None and Path(name).is_file():
                entry["inputs"].update(self.sums([Path(name)]))
            elif digest is not None and digest != self.digest(Path(name)):
                raise Unusable(f"{name} changed while {entry['key']} ran, so start that step again.")
        self.finish(entry, paths)
        if entry["exit"] or not entry["done"]:
            if shutil.disk_usage(self.folder).free < LITTLE:
                entry["full"] = True
            if entry["report"] in entry["outputs"]:
                with paths["OUTPUT"].open(encoding="utf-8", errors="replace") as stream:
                    if any(NO_SPACE.search(line) for line in stream):
                        entry["full"] = True
            if entry.get("full"):
                entry.update(interrupted=True, done=False)
        self.save()
        return entry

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
                entry["outputs"][str(p)] = {"sha256": self.digest(p), "id": identity(p)}
                if p.suffix == ".litertlm":
                    if "model" in entry:
                        raise Unusable(f"More than one model is in {p.parent}, so all stay in place.")
                    entry["model"] = str(p)
        sync_folder(report.parent)
        if code is None or str(report) not in entry["outputs"]:
            return
        try:
            if kind == "ask":
                good = bool(reply_header(report))
            else:
                data = read_json(report)
                good = isinstance(data, dict) and bool(data)
                if good and kind == "benchmark":
                    good = all(math.isfinite(data[k]) and data[k] > 0 for k in ("reply", "prompt"))
                if good and kind in ("model", "compare"):
                    entry["done"] = data.get("exit") == code and finished(kind, code, data, entry, model)
                    return
            entry["done"] = good and code == 0
        except (ValueError, TypeError, KeyError):
            pass


def finished(kind, code, data, entry, model):
    """Distinguish a verdict or a refused recipe from a broken run."""
    if kind == "compare":
        from .beside import EXIT

        return EXIT.get(data.get("word")) == code
    if code == 2:
        return bool(data.get("why_not")) and data.get("form_refused", True)
    if code == 3:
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
