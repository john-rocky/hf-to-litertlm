"""One optional round of `tune` behind a file that lost.

The parent and child share a lock on the marker in NEW.learn. It names the inputs and records what the round owns."""
import hashlib
import importlib.util
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from . import choose_steps, progress
from .asking import _lock
from .check import _own_process
from .check_stopped import resource_issue
from .errors import Refused, Unusable
from .own_folder import marker as new_key
from .pack import digest_of
from .publish import give_name
from .tune_round import MARKER, Unknown, inventory, not_ours, record

ENDED = "The tune command ended"
NO_CUDA = "Tuning needs PyTorch with CUDA on an NVIDIA GPU."
TUNED, REPORT, LOG = "tuned.litertlm", "tune.json", "tune.log"
STATE = TUNED + ".tune", TUNED + ".tune.json"
SAID = b"working ", b"step ", b"saved ", b"resuming ", b"estimate ", b"held back ", b"download "
CHATTER = re.compile(r"(INFO:|WARNING:|ERROR:|\[?[IWE]\d{3,4} |(\S+:\d+: )?\w*Warning:|\s)")  # lines of the libraries


@dataclass(frozen=True)
class Learned:
    path: Path | None
    reason: str | None
    steps: list


def possible():
    """Return a reason to skip tuning, or None, without loading PyTorch here."""
    if importlib.util.find_spec("torch") is None:
        return NO_CUDA
    probe = "import torch; print(torch.cuda.is_available() and bool(torch.version.cuda))"
    try:
        with stopping() as running, _own_process([sys.executable, "-B", "-c", probe], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
            running(child)
            output, _ = child.communicate(timeout=180)  # the first start of PyTorch reads some GB
        if child.returncode or output.split()[-1:] != [b"True"]:
            return NO_CUDA
    except (OSError, subprocess.TimeoutExpired):
        return "PyTorch could not say whether there is an NVIDIA GPU."


def options(a, *names):
    return [word for name in names if (value := getattr(a, name, None)) is not None for word in ("--" + name, str(value))]


@contextmanager
def stopping():
    """Pass a stop on to the child, let it save its state, and stop here when it has ended."""
    previous, child, requested = {}, None, None

    def stop(number, frame):
        nonlocal requested
        requested = number
        if child:
            child.send_signal(number)

    def running(process):
        nonlocal child
        child = process
        if requested:
            child.send_signal(requested)

    try:
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGINT", "SIGTERM", "SIGHUP"):
                number = getattr(signal, name, None)
                if number and signal.getsignal(number) != signal.SIG_IGN:
                    previous[number] = signal.signal(number, stop)
        yield running
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        if requested:
            if callable(previous[requested]):
                signal.raise_signal(requested)
            raise SystemExit(128 + requested)


def plain(path):
    """Whether a plain file lies there. Anything else under a name of this step is not ours."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise Unusable(f"{path} is not a plain file. Move it away.")
    return True


def lock(marker, folder):
    try:
        _lock(marker, folder)
    except Unusable:
        progress.say(f"Another run still works in {folder}. Repeat the command when it ends.")
        raise KeyboardInterrupt from None


def round_report(step):
    """Return the report of this round once its child has let go of the lock."""
    folder = Path(step["report"] + ".learn")
    path = folder / MARKER
    if not folder.is_symlink() and path.is_file() and not path.is_symlink():
        with path.open("r+") as marker:
            lock(marker, folder)
            if (header_of(marker, step["round"]) or {}).get("id") == step["round"] and folder / REPORT in inventory(folder):
                return folder / REPORT


def header_of(marker, expected=None):
    """The first line of learn.json, or None where this is no such file. Its id is a random word, and the record of `model` holds it too.
    An earlier version wrote the numbers of the folder and of this file. The one of the file stays, or the record holds the same numbers."""
    marker.seek(0)
    try:
        header = json.loads(marker.readline())
        key = header["id"]
        return header if key and (isinstance(key, str) or key == expected or key[1][1] == os.fstat(marker.fileno()).st_ino) else None
    except (ValueError, KeyError, TypeError, IndexError):
        return None


def same_round(saved, facts):
    return saved == facts or isinstance(saved, dict) and saved.get("tool") in choose_steps.GOES_ON and saved | {"tool": facts["tool"]} == facts


@contextmanager
def private(folder, facts=None, work=None, expected=None):
    """Lock the marker and check that the folder is the one of this round."""
    other = f"{folder} is not a folder of this step. Move it away."
    path = folder / MARKER
    created = False
    if not expected:
        try:
            folder.mkdir(0o700)
            created = True
        except FileExistsError:
            pass
    if folder.is_symlink() or not folder.is_dir() or (expected or any(folder.iterdir())) and not plain(path):
        raise Unknown(other)
    fresh = not os.path.lexists(path)
    with path.open("x+" if fresh else "r+", encoding="utf-8") as marker:
        lock(marker, folder)
        if not os.path.samestat(os.fstat(marker.fileno()), path.lstat()):
            raise Unknown(other)
        if fresh:
            marker.write(json.dumps(dict(id=new_key(), file=os.fstat(marker.fileno()).st_ino, facts=facts, created=created)))
            choose_steps.flush(marker)
        header = header_of(marker, expected)
        if not header or expected and header["id"] != expected:
            raise Unknown(other)
        if facts and not same_round(header.get("facts"), facts):
            raise Unknown(f"{folder} keeps a round of another file, other options or another version of this tool. Remove it to start again.")
        if work and not expected:
            work.latest["learned"]["round"] = header["id"]
            work.save()
        yield marker
        if os.name != "nt":
            take_down(path, header)
    if os.name == "nt":
        take_down(path, header)


def take_down(path, header):
    with suppress(OSError):
        with path.open(encoding="utf-8") as marker:
            ours = header_of(marker, header["id"]) == header
        if ours and list(path.parent.iterdir()) == [path]:
            path.unlink()
            if header["created"]:
                path.parent.rmdir()
            else:
                print(f"Left {path.parent} in place.", flush=True)


def is_made(path, report):
    """Whether tune has finished this very file, checks included."""
    if not plain(path) or not plain(report):
        return False
    try:
        said = json.loads(report.read_text(encoding="utf-8"))
        output = said["output"] if said["exit"] == 0 else {}
        return output.get("bytes") == path.stat().st_size and output.get("sha256") == digest_of(path)
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def drop(folder):
    clear(folder, retry=False)


def clear(folder, *, retry):
    """On a retry keep the saved state, and stop over an unrecorded file before anything is deleted. Leave unrecorded names in place."""
    owned = inventory(folder)
    names = LOG, TUNED, REPORT, *STATE
    for path in folder.iterdir():
        if retry and path.name in names and path not in owned:
            raise not_ours(path)
    state, texts = (folder / name for name in STATE)
    keep = set()
    if retry and texts in owned and texts.stat().st_size:
        keep.add(texts)
        if state in owned and state.stat().st_size:
            keep.add(state)
    paths = [p for p in owned if isinstance(p, Path)]
    for path in sorted(paths, key=lambda p: (p.name == REPORT, -len(p.parts))):
        if path in keep:
            continue
        if path.is_dir():
            for child in path.iterdir():
                print(f"Left {child} in place.", flush=True)
            if not any(path.iterdir()):
                path.rmdir()
        else:
            path.unlink()
    for path in folder.iterdir():
        if path.name != MARKER and path not in keep:
            if retry and path.name in names:
                raise not_ours(path)
            if not retry:
                print(f"Left {path} in place.", flush=True)


def finish_round(step):
    """Clean up a recorded round, including one no longer needed on restart."""
    out = Path(step["folder"]) / "file.litertlm"
    folder = out.with_name(out.name + ".learn")
    if not os.path.lexists(folder) or step.get("keep_state"):
        return
    try:
        with private(folder, expected=step["round"]):
            if not step["done"] and os.path.lexists(out):
                owned = inventory(folder)
                if folder / REPORT in owned and owned.get("output") and is_made(out, folder / REPORT):
                    out.unlink()
                else:
                    print(f"Left {out} in place.", flush=True)
            if step.get("exit") and step.get("steps"):
                log = Path(step["steps"][0]["log"])
                if log.parent == folder.parent and folder / LOG in inventory(folder):
                    give_name(folder / LOG, log)
            drop(folder)
        del step["round"]
    except (Unusable, OSError) as why:
        print(f"Left {folder} in place. {why}", flush=True)


def sentence(text):
    first = re.split(r"(?<=[.!?])\s+", " ".join(text.split()), maxsplit=1)[0]
    return first if first.endswith((".", "!", "?")) else first + "."


def unfinished(report):
    """Whether a check of tune could not come to its end, for lack of memory for example."""
    try:
        return json.loads(report.read_text(encoding="utf-8"))["test"]["passed"] is None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def why_not(code, report, log):
    """The reason in one sentence: of the report, else of the last line that the command said itself."""
    try:
        said = json.loads(report.read_text(encoding="utf-8"))
        checks = (said.get("test") or {}).get("checks") or []
        if why := said.get("why_not") or next((c["sentence"] for c in checks if c.get("passed") is False), None):
            return sentence(why)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    lines = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip() and not CHATTER.match(x)]
    if failed := next((x for x in reversed(lines) if x.startswith("FAILED ")), None):
        return sentence(failed.removeprefix("FAILED"))
    if code in (2, 3) and lines:
        return NO_CUDA if lines[-1].startswith("uv run --with torch ") else sentence(lines[-1])
    if not code:
        return "The new file of the tune command does not agree with its report."
    return f"{ENDED} with {f'signal {-code}' if code < 0 else f'exit {code}'}."


def train(words, folder, marker):
    """Run tune to its end. The child holds the lock too: it may outlive this process."""
    start, log = time.monotonic(), folder / LOG
    share = {} if os.name == "nt" else {"pass_fds": (marker.fileno(),)}
    share["env"] = os.environ | {"FAST_TUNE_ROUND": str(folder)}
    with stopping() as running, open(log, "xb") as kept, progress.during("tune"):
        record(marker, names=[LOG], id=log.lstat().st_ino)
        with _own_process([*choose_steps.program("tune"), *words], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, **share) as child:
            running(child)
            for line in child.stdout:
                kept.write(line)
                kept.flush()
                if line.startswith(SAID):
                    progress.say(line.decode(errors="replace").rstrip())
            code = child.wait()
    return dict(words=words, exit=code, seconds=time.monotonic() - start, log=str(log))


def keep_log(folder, out, work):
    """The log of a failed round gets a name beside the new file."""
    for number in range(1, 1000):
        name = out.with_name(f"{out.name}.learn-{number}.log")
        if not os.path.lexists(name):
            if not work:
                give_name(folder / LOG, name)
            return str(name)
    return str(folder / LOG)


def tune_words(file, original, folder, a):
    return ["tune", str(file), str(folder / TUNED), "--original", str(original), "--device", "cuda", *options(a, "room", "threads", "text"),
            "--json", str(folder / REPORT)]


def round_for(file, original, folder, a):
    words = tune_words(file, original, folder, a)
    command = {"options_sha256": hashlib.sha256(json.dumps(words).encode()).hexdigest()} if getattr(a, "no_command", False) else {"words": words}
    return {"tool": choose_steps.tool()["sha256"], **command, "sha256": digest_of(file), "text": digest_of(a.text) if getattr(a, "text", None) else None}


def learned(file, original, out, a):
    """The tuned file at out, or the reason why there is none. A stop passes through, and the same call goes on from there."""
    steps, work = [], getattr(a, "selection", None)
    try:
        step = work.latest["learned"] if work else {}
        if not step.get("round") and (why := possible()):
            return Learned(None, why, steps)
        file, out = Path(file).resolve(strict=True), Path(out).parent.resolve(strict=True) / Path(out).name
        folder, taken = out.with_name(out.name + ".learn"), f"{out} is there already."
        if os.path.lexists(out) and not os.path.lexists(folder / REPORT):
            return Learned(None, taken, steps)
        facts = round_for(file, original, folder, a)
        with private(folder, facts, work, step.get("round")) as marker:
            tuned, report = folder / TUNED, folder / REPORT
            owned = inventory(folder)
            if failure := owned.get("failure"):
                return Learned(None, **failure)
            moved = os.path.lexists(out)
            if moved:
                if report not in owned or not owned.get("output") or not is_made(out, report):
                    if work:
                        raise not_ours(out)
                    return Learned(None, taken, steps)
            elif tuned not in owned or report not in owned or not is_made(tuned, report):
                clear(folder, retry=True)
                steps.append(train(tune_words(file, original, folder, a), folder, marker))
                if "options_sha256" in facts:
                    steps[0].pop("words", None)
                code = steps[0]["exit"]
                owned = inventory(folder)
                killed = code < 0 or 128 < code < 128 + signal.NSIG
                if killed:
                    position = owned.get(folder / STATE[0]) or [0, 0]
                    if "killed" not in owned or position > owned["killed"]:
                        record(marker, killed=position)
                        raise KeyboardInterrupt
                if killed or tuned not in owned or report not in owned or not is_made(tuned, report):
                    why = "Tuning was ended twice from outside." if killed else why_not(code, report, folder / LOG)
                    more = " {} says more." if why.startswith(ENDED) else ""
                    if not killed and (code not in (0, 1, 3) or unfinished(report)) and any(folder / name in owned for name in STATE):
                        step["keep_state"] = True
                        return Learned(None, f"{why}{more.format(folder / LOG)} Its state stays in {folder}. Run the same command to go on, or remove the folder to start again.", steps)
                    if folder / LOG in owned:
                        steps[0]["log"] = keep_log(folder, out, work)
                    reason = why + more.format(steps[0]["log"])
                    if work:
                        record(marker, failure=dict(reason=reason, steps=steps))
                    else:
                        drop(folder)
                    return Learned(None, reason, steps)
            if digest_of(file) != facts["sha256"]:
                raise Unusable(f"{file} changed while tune worked on it. The tuned file stays in {folder}.")
            if not moved:
                record(marker, output=True)
                give_name(tuned, out)
            if not work:
                drop(folder)
            return Learned(out, None, steps)
    except (Refused, Unusable, OSError) as error:
        if work and isinstance(error, Unknown):
            raise
        if issue := resource_issue(error):
            raise Unusable(f"Tuning stopped because {issue}. Repeat the same command.") from error
        return Learned(None, " ".join(str(error).split()), steps)
