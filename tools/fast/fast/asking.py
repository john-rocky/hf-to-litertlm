"""The command ask runs the questions and saves replies in groups for original weights."""
import errno
import json
import os
import platform
import stat
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager, suppress
from datetime import date
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import progress
from .ask_prompt import CHAT_TOKENS, COPY_TOKENS, allowance, for_replies, template_of
from .errors import Unusable
from .questions import DEFAULTS, SETS, SHORT, SIZES, digest, effective_first, questions
from .recall import CHATS
from .reading import InvalidRun, RuntimeLog, model_digest, model_stamp, unchanged
from .reply_fields import check_draft_fields, reply_line
from .right import ABOUT, BROKEN_WORDS, FORMAT, PREVIOUS, grade, load, long_counts, long_line, long_score, regrade, verdict

BREAKS = 3
DIFFERENT = 5


class DifferentRun(Unusable):
    """The chooser can try again without the copied replies."""


def names_of(text, against=None):
    if text is None:
        return load(against)[0]["sets"] if against else list(DEFAULTS)
    names = [name.strip() for name in text.split(",")]
    if any(name not in SETS for name in names) or len(names) != len(set(names)):
        raise Unusable(f"Choose each set once from {', '.join(SETS)}.")
    return names


def about(path, cpu):
    from .reading import bits_of, floats_of

    try:
        runtime = version("litert-lm-api")
    except PackageNotFoundError:
        raise Unusable("Install litert-lm 0.21.0 to run ask.") from None
    if not path.is_file() or path.suffix != ".litertlm":
        raise Unusable(f"Give ask a readable .litertlm file in place of {path}.")
    progress.step("reading the model file")
    stamp = model_stamp(path)
    return {
        "format": FORMAT, "file": path.name, "bytes": stamp[0], "sha256": model_digest(path, stamp),
        "bits": bits_of(path), "runtime": f"LiteRT-LM {runtime}", "backend": "cpu" if cpu else "gpu",
        "floats": floats_of(path, False),
    }, stamp


def draft_setting(path, cpu, wanted):
    from .check_file import File
    from .hand_out import DRAFTER

    model = File(path)
    if "verify" not in model.decoder.signatures or not any(g.model_type == DRAFTER for g in model.helpers):
        if wanted:
            raise Unusable("Use --drafts with a .litertlm file that holds a draft model.")
        return None
    if wanted and cpu:
        inputs, _ = model.decoder.ports("verify")
        # A verify graph can take the tokens and cache controls on a CPU, but cannot roll back other states there.
        controls = {"tokens", "embeddings", "input_pos", "mask", "param_tensor"}
        if model.only_on_a_gpu or any(name not in controls and not name.startswith(("kv_cache_k_", "kv_cache_v_")) for name in inputs):
            raise Unusable("Use a GPU with --drafts because this model keeps state beyond its key and value caches.")
    if model.drafts.startswith("eagle3 "):
        from .copy_file import description
        info = description(path)["drafts"]
        progress.say(f"EAGLE 3   {info['for_each_pass']} guesses per pass")
    return wanted


def _packaged(path, cpu, drafts):
    settings, stamp = about(path, cpu)
    try:
        settings["drafts"] = draft_setting(path, cpu, drafts)
    finally:
        unchanged(path, stamp)
    return settings, stamp


def _line(process):
    for line in process.stdout:
        if line.startswith("{"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                return None
            if "unusable" in row:
                raise Unusable(row["unusable"])
            return row
    return None


class Engine:
    """One pipe for questions and one for replies."""
    def __init__(self, process, log, start):
        from .check_answers import _adapter
        from .check_original import error_line

        self.process, self.log = process, log
        self._send(start)
        self.ready = _line(process)
        said = log.check()
        if self.ready is None:
            code = process.wait()
            raise Unusable(f"Use a file and backend that LiteRT-LM can open (exit {code}, {error_line(said)[:200]}).")
        self.gpu = None if start["backend"] == "cpu" else _adapter(said)

    def _send(self, value):
        try:
            print(json.dumps(value), file=self.process.stdin, flush=True)
        except BrokenPipeError:
            return False
        return True

    def reply(self, index):
        reply = _line(self.process) if self._send(index) else None
        self.log.check()
        return reply

    def groups(self, start, order=None):
        plan = self.ready["ready"]
        for count, index in enumerate((order or range(len(plan)))[start:], start + 1):
            progress.part(f"question {count} of {len(plan)}, {plan[index]['id']}")
            yield [self.reply(index)]


@contextmanager
def engine(path, settings):
    from .check_answers import _own_process

    log = None
    try:
        with tempfile.TemporaryDirectory(prefix="fast-ask-") as folder:
            log = RuntimeLog(Path(folder, "log.txt"))
            command = [sys.executable, "-B", "-m", "fast.ask_engine", str(path.absolute()), folder]
            try:
                with log.path.open("wb") as errors, _own_process(
                    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8",
                    cwd=Path(__file__).resolve().parents[1],
                ) as process:
                    try:
                        yield Engine(process, log, settings)
                    finally:
                        with suppress(BrokenPipeError):
                            process.stdin.close()
            finally:
                log.check()
    finally:
        # Cleanup can replace the exception that tells ask to take back the rows.
        if log and log.failure:
            raise log.failure


def _occupied(path):
    if os.path.lexists(path):
        raise Unusable(f"Choose another name because {path} is there already.")


@contextmanager
def _plain_file(path):
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if os.path.lexists(path) and not stat.S_ISREG(os.lstat(path).st_mode):
        raise _take_away(path, "it is not a plain file")
    fd = os.open(path, flags, 0o666)
    with os.fdopen(fd, "r+b") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(opened, os.lstat(path)):
            raise _take_away(path, "it is not a plain file")
        yield stream


def _lock(stream, part):
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise Unusable(f"Wait for the other run of ask to finish with {part}.") from None
        raise


@contextmanager
def _part(path, part, header=None):
    from .pack import give_name

    _occupied(path)
    try:
        with ExitStack() as files:
            if os.name == "nt":
                # Windows needs the part closed before it can be renamed.
                name = part.with_suffix(".part.lock")
                if os.environ.get("FAST_CHOICE_OUTPUT") == str(path):
                    from .original_side import remember

                    lock = files.enter_context(name.open("x+b"))
                    remember(part.parent, name, name)
                else:
                    lock = files.enter_context(_plain_file(name))
                _lock(lock, part)
                _occupied(path)
            if header is not None:
                # Never expose an empty or half-written header as a resumable file.
                with tempfile.TemporaryDirectory(dir=part.parent) as folder:
                    fresh = Path(folder, "header")
                    with fresh.open("xb") as stream:
                        _save(stream, header)
                    if os.environ.get("FAST_CHOICE_OUTPUT") == str(path):
                        from .original_side import remember

                        remember(part.parent, part, fresh)
                    give_name(fresh, part)
            with _plain_file(part) as stream:
                if os.name != "nt":
                    _lock(stream, part)
                _occupied(path)
                _check_name(stream, part)
                yield stream
                if os.name != "nt":
                    _check_name(stream, part)
                    give_name(part, path)
            if os.name == "nt":
                give_name(part, path)
    except OSError as error:
        raise Unusable(f"Use a writable place for {part} and {path} ({error.strerror}).") from None


def _take_away(part, why):
    return Unusable(f"Take {part} away or choose another name because {why}.")


def _check_name(stream, part):
    opened = os.fstat(stream.fileno())
    if opened.st_nlink != 1 or not os.path.samestat(opened, os.lstat(part)):
        raise _take_away(part, "the file changed or has another name")


def _read(stream, part):
    """Return saved records, the position to resume at and any pending start count."""
    rows, end, starts = [], 0, 0
    for line in stream:
        if not rows and not line.endswith(b"\n"):
            raise _take_away(part, "the first line needs a complete ask header")
        try:
            row = json.loads(line)
        except ValueError:
            if not line.endswith(b"\n"):
                break
            raise _take_away(part, "it has a line that can not be read") from None
        if not isinstance(row, dict):
            raise _take_away(part, "it has a line that is not a record")
        if not rows and (row.get("format") not in (FORMAT, PREVIOUS) or not all(k in row for k in ABOUT)):
            raise _take_away(part, "the first line needs an ask header")
        if starts:
            raise _take_away(part, "it has records after a pending start")
        if rows and set(row) == {"starting"}:
            starts = row["starting"]
            if type(starts) is not int or starts < 1:
                raise _take_away(part, "its start count is invalid")
            continue
        if rows and set(row) == {"stopped", "of", "why"} and row["stopped"] == len(rows) - 1 and isinstance(row["why"], str):
            # Recheck the stopping rule against the supplied reference.
            if stream.read(1):
                raise _take_away(part, "it has records after the stopping point")
            break
        check_draft_fields(row, part)
        rows.append(row)
        end += len(line)
    return rows, end, starts


def _same(before, after, part):
    if before["day"] != after["day"] and (before.get("dated") or after.get("dated")):
        raise _take_away(part, "the chat template puts the day in the prompt, so ask all questions on one day")
    ignore = {"day", "drafts", "threads"} if after["backend"] == "gpu" else {"day", "drafts"}
    if before["sets"] == after["sets"] and effective_first(before) == effective_first(after):
        ignore.add("first")
    if after.get("sha256") and before.get("sha256") == after["sha256"]:
        ignore.add("source_files")
    fields = [key for key, value in after.items() if key not in ignore and (key not in before or before[key] != value)]
    # Older ask always ran with drafts off, even when the file held a draft model.
    drafts = after.get("drafts")
    if before.get("drafts", False if drafts is not None else None) is not drafts:
        fields.append("drafts")
    if fields:
        raise DifferentRun(f"Take {part} away or choose another name because the run differs in {', '.join(fields)}.")


def _save(stream, row):
    stream.write(json.dumps(row).encode() + b"\n")
    stream.flush()
    os.fsync(stream.fileno())
    if output := os.environ.get("FAST_CHOICE_OUTPUT"):
        from .original_side import remember

        part = Path(output + ".part")
        if part.is_file() and os.path.samestat(os.fstat(stream.fileno()), part.lstat()):
            remember(part.parent, part, part)
            if "asked" in row or "stopped" in row:
                remember(part.parent, Path(output), part)


def _resume(lines, plan, part):
    rows = lines[1:]
    ended = len(rows) == len(plan) + 1 and rows[-1] == {"asked": len(plan)}
    if ended:
        rows.pop()
    ids = [row["id"] for row in rows if isinstance(row.get("id"), str)]
    if len(set(ids)) != len(ids):
        raise _take_away(part, "it holds more than one reply to the same question")
    if len(rows) > len(plan) or any(
        not reply_line(row) or for_replies(row) != for_replies(expected)
        for row, expected in zip(rows, plan)
    ):
        raise _take_away(part, "its replies do not follow the questions of this run")
    for row, expected in zip(rows, plan):
        if row.get("limit") != expected.get("limit"):
            raise _take_away(part, f"the reply limit changed for {row['id']}")
        if any(row[key] != expected[key] for key in ("prompt_sha256", "prompt_tokens")):
            raise _take_away(part, f"the prompt or its token count changed for {row['id']}")
    changed = regrade(rows)
    if lines:
        progress.say(f"regraded  {changed} of {len(rows)} saved replies had different grades")
    return rows, ended, changed


def _rewrite(stream, part, lines, pending, files):
    """Replace only after every saved reply is durable. Keep the replacement locked."""
    with tempfile.TemporaryDirectory(dir=part.parent) as folder:
        path = Path(folder, "regraded")
        with path.open("xb") as updated:
            for row in lines:
                updated.write(json.dumps(row).encode() + b"\n")
            end = updated.tell()
            if pending:
                updated.write(json.dumps({"starting": pending}).encode() + b"\n")
            updated.flush()
            os.fsync(updated.fileno())
        _check_name(stream, part)
        if os.name == "nt":
            stream.close()
            os.replace(path, part)
            stream = files.enter_context(_plain_file(part))
        else:
            with path.open("r+b") as locked:
                _lock(locked, part)
                os.replace(path, part)
                os.dup2(locked.fileno(), stream.fileno(), inheritable=False)
    return stream, end


def _judged(row, reply):
    if reply is None:
        reply = {"cut": False, "tokens": None, "text": "", "thought": ""}
    found = {"passes": 0, "kept": 0} | row | reply
    return found | grade(found)


@contextmanager
def _worker_rows(stream, path, stamp, pending):
    start = stream.tell()
    try:
        try:
            yield
        finally:
            unchanged(path, stamp)
    except InvalidRun:
        stream.seek(start)
        stream.truncate()
        if pending:
            _save(stream, {"starting": pending})
        os.fsync(stream.fileno())
        raise


def peer_of(files, path):
    if path.suffix == ".litertlm" and (connection := os.environ.get("FAST_ASK_PAIR")):
        from .stop_early import Together

        side, reader, writer = connection.split()
        incoming = files.enter_context(os.fdopen(int(reader), "rb"))
        outgoing = files.enter_context(os.fdopen(int(writer), "wb", buffering=0))
        return Together(incoming, outgoing, side == "new")


def _paired(report, result):
    """Report the verdict for all sets and the reasons that decided it."""
    word = report["word"] = result["word"]
    reasons = []
    for name, score in result["sets"].items():
        if score["word"] == word:
            if "why" in score:
                reasons.append(score["why"])
            elif word == "BELOW":
                reasons.extend(f"{name} lost on {rule}." for rule in score["rules"])
    why = result.get("why") or result.get("next") or " ".join(reasons)
    if why:
        report["why"] = why


def ask(path, out, sets=None, first=None, cpu=False, threads=8, think=None, tokens=None, template=None, drafts=False, report=None, against=None,
        *, prepared=None, fixed_template=None):
    """Ask the selected questions and give the file its name when all replies are in it."""
    if os.path.basename(out) == "":
        raise Unusable("Give ask a file name for the replies. Leave off the final slash.")
    model, path, out = str(path), Path(path), Path(out)
    sets = names_of(None, against) if sets is None else list(sets)
    template_text, template_hash = fixed_template or template_of(template)
    part = Path(str(out) + ".part")
    cached = prepared is not None and out.exists()
    if not cached:
        _occupied(out)
    if against is not None:
        from .stop_early import Against

        if path.suffix != ".litertlm" or path.is_dir():
            raise Unusable("Use --against with a packaged .litertlm file.")
        reference = Against(against, sets, first).reference
    with ExitStack() as files:
        peer = peer_of(files, path)
        candidate = against is not None or peer and peer.candidate or os.environ.get("FAST_ASK_CANDIDATE") == "1"
        lines, end, starts = [], 0, 0
        if cached:
            head, replies = load(out)
            lines = [head, *replies]
        elif os.path.lexists(part):
            stream = files.enter_context(_part(out, part))
            lines, end, starts = _read(stream, part)
            if not lines:
                raise _take_away(part, "the first line needs an ask header")
        if path.suffix == ".litertlm" and not path.is_dir():
            settings, stamp = prepared or _packaged(path, cpu, drafts)
            if settings["drafts"] is not None:
                progress.say("drafts    on" if drafts else "drafts    off (use --drafts to enable the draft model)")
            open_worker = partial(engine, path)
            progress.step("the released runtime answers questions")
        else:
            if drafts:
                raise Unusable("Use --drafts with a packaged .litertlm file because original weights do not use drafts.")
            from .plain_replies import Plain

            stamp = None
            original = Plain(model, template_text, think)
            settings, open_worker = original.about, original.worker
            progress.step("the author's weights answer questions on the processor")
        if settings.get("drafts") is None:
            settings.pop("drafts", None)
        day = os.environ.get("FAST_ASK_DAY")
        settings |= {"day": day or date.today().isoformat(), "template": template_hash, "machine": platform.machine(), "system": platform.system(),
                     "sets": sets, "first": first, "think": bool(think), "tokens": tokens, "threads": threads}
        extend = not cached and lines and lines[0]["sets"] == list(SHORT) and sets == list(DEFAULTS)
        if extend and "set_sha256" not in lines[0] and not against:
            sets = settings["sets"] = list(SHORT)
            extend = False
            if report is not None:
                report["pending"] = ["long"]
        if lines:
            if lines[0]["format"] == PREVIOUS:
                settings["format"] = PREVIOUS
            if not isinstance(lines[0].get("day"), str):
                raise _take_away(part, "it has no day for this run of ask")
            if think is None and lines[0].get("think") is None:
                settings["think"] = None
            _same(lines[0], settings | {"sets": list(SHORT)} if extend else settings, out if cached else part)
            if cached:
                settings["think"] = bool(think)  # Let this worker decide whether the template has a switch.
        fixed = {name: questions([name], first) for name in sets if name != "copies"}
        crashes, errors = [], []
        while True:
            unchanged(path, stamp)
            options = dict(fixed=fixed, fixed_day=day, chat_template=template_text, think=think,
                           template_prompts=not lines and os.environ.get("FAST_ASK_PROMPTS") != "0")
            with ExitStack() as attempt, open_worker(settings | options) as worker:
                unchanged(path, stamp)
                if worker.ready.get("named_channels") and not worker.ready.get("thinking_switch"):
                    from .reply_channels import DEFAULT
                    progress.say(DEFAULT)
                    settings["think"] = None
                ready = plan = worker.ready["ready"]
                places = None
                # The careful file can become the reference after an early stop against 8 bits.
                if candidate or os.environ.get("FAST_ASK_AUTOMATIC") == "1":
                    from .stop_early import order

                    places = order(ready)
                    plan = [ready[i] for i in places]
                header = settings | {key: worker.ready[key] for key in ("dated", "questions_sha256")} | {"gpu": worker.gpu}
                for key in ("set_sha256", "embedded_template", "template_prompts"):
                    if key in worker.ready:
                        header[key] = worker.ready[key]
                if cached:
                    if not cpu and not worker.gpu:
                        raise Unusable(f"The runtime did not name the GPU, so the replies in {out} cannot be checked.")
                    _same(head, header | {"prompts_sha256": digest(ready)}, out)
                    return _resume(lines, plan, out)[0]
                if against is not None:
                    watch = Against(against, sets, first, reference)
                    watch.check(header, plan)
                add_digests = bool(lines) and "set_sha256" in header and "set_sha256" not in lines[0]
                update_mode = bool(lines) and ("drafts" in header) != ("drafts" in lines[0])
                if extend:
                    # Only append to the old defaults when the whole earlier plan still agrees.
                    short = [r for r in ready if r["set"] != "long"]
                    hashes = {k: v for k, v in header.get("set_sha256", {}).items() if k != "long"}
                    if not hashes or lines[0].get("set_sha256") != hashes or lines[0].get("prompts_sha256") != digest(short):
                        raise _take_away(part, "the planned prompts or reply limits changed")
                    if len(lines) == len(short) + 2 and lines[-1] == {"asked": len(short)}:
                        lines.pop()
                    lines[0].update(sets=sets, set_sha256=header["set_sha256"], questions_sha256=header["questions_sha256"],
                                    prompts_sha256=digest(ready))
                    add_digests = True
                    extend = False
                if lines:
                    if add_digests:
                        lines[0]["set_sha256"] = header["set_sha256"]
                    _same(lines[0], header, part)
                    if "embedded_template" in lines[0] and "embedded_template" not in header:
                        raise _take_away(part, "the run differs in embedded_template")
                rows, ended, changed = _resume(lines, plan, part)
                header["prompts_sha256"] = digest(ready)
                if lines:
                    if "prompts_sha256" not in lines[0]:
                        lines[0]["prompts_sha256"] = header["prompts_sha256"]
                        add_digests = True
                    elif lines[0]["prompts_sha256"] != header["prompts_sha256"]:
                        raise _take_away(part, "the planned prompts or reply limits changed")
                if update_mode:
                    if "drafts" in header:
                        lines[0]["drafts"] = header["drafts"]
                    else:
                        lines[0].pop("drafts")
                        for row in rows:
                            row.pop("passes", None)
                            row.pop("kept", None)
                if changed or add_digests or update_mode:
                    stream, end = _rewrite(stream, part, lines, starts, files)
                saved = max((row.get("starts", 1) for row in rows), default=int(bool(lines)))
                if not lines:
                    stream = files.enter_context(_part(out, part, header))
                    stream.seek(0, os.SEEK_END)
                    lines = [header]
                else:
                    stream.truncate(end)
                    stream.seek(end - 1)
                    if stream.read(1) != b"\n":
                        stream.write(b"\n")
                        end += 1
                # The guard must outlive the worker to catch diagnostics from shutdown.
                attempt.enter_context(_worker_rows(stream, path, stamp, starts if starts > saved else 0))
                starts = max(starts, saved) + 1
                pending = starts > 1 and len(rows) < len(plan)
                if pending:
                    # Keep the count until a reply is ready.
                    _save(stream, {"starting": starts})
                why = next(filter(None, map(watch.sees, rows)), None) if against is not None else None
                if peer:
                    why = peer.check(header, plan, rows)
                if rows and not crashes and not ended:
                    progress.say(f"resuming  {part} after {len(rows)} of {len(plan)} questions")
                for group in () if why else worker.groups(len(rows), places) if places else worker.groups(len(rows)):
                    for reply in group:
                        question = plan[len(rows)]
                        if reply is None and question["set"] in CHATS:
                            break
                        row = _judged(question, reply)
                        if "drafts" not in header:
                            for turn in [row, *row.get("history", [])]:
                                turn.pop("passes", None)
                                turn.pop("kept", None)
                        row["starts"] = starts
                        if len(rows) + 1 == len(plan):
                            row["end_day"] = date.today().isoformat()
                        if pending:
                            pending = False
                            stream.seek(end)
                            stream.truncate()
                        _save(stream, row)
                        lines.append(row)
                        rows.append(row)
                        if "error" in row:
                            errors.append(question["id"])
                            progress.say(f"broken    the runtime could not answer {question['id']}")
                        else:
                            errors.clear()
                        why = against is not None and watch.sees(row)
                    if len(errors) == BREAKS and not day:
                        raise Unusable(f"Run ask again to go on after errors on {', '.join(errors)}.")
                    broken = sum("error" in row for row in rows) if day else 0
                    if broken > max(BREAKS, len(plan) // 100):
                        if not candidate:
                            raise Unusable(f"The runtime failed on {broken} of {len(rows)} replies.")
                        if os.environ.get("FAST_ASK_AUTOMATIC") == "1":
                            why = why or f"The runtime failed on {broken} of {len(rows)} replies"
                    if peer and not why:
                        why = peer.check(header, plan, rows)
                    if group[-1] is None:
                        crashes.append(question["id"])
                        progress.say(f"broken    the runtime stopped while answering {question['id']}")
                        break
                    if why:
                        break
                if not pending:
                    end = stream.tell()
            if report is not None and against is not None and len(rows) == len(plan):
                result = verdict(watch.reference, (header, rows))
                _paired(report, result)
                if "long" in sets:
                    report["long"] = result["sets"].get("long") or {"word": "VOID", "why": result["why"]}
            elif report is not None and "long" in sets:
                replies = [r for r in rows if r["set"] == "long"]
                if against is not None and replies:
                    report["long"] = long_score([(watch.before[r["id"]], r) for r in replies])
                else:
                    report["long"] = long_counts(replies)
            if why and len(rows) < len(plan):
                if pending:  # the saved replies already said so
                    stream.seek(end)
                    stream.truncate()
                last = {"stopped": len(rows), "of": len(plan), "why": why}
                _save(stream, last)
                if report is not None:
                    report.update(last)
                return rows
            if len(crashes) == BREAKS:
                raise Unusable(f"Run ask again to go on after the runtime stopped on {', '.join(crashes)}.")
            if len(rows) == len(plan):
                if not ended:
                    _save(stream, {"asked": len(rows)})
                if report is not None:
                    from .coverage import asked
                    report["coverage"] = asked(header, rows)
                return rows


def add_ask_command(parsers):
    from copy import copy

    from .arguments import above_zero, add_threads

    p = parsers.add_parser("ask", help="ask a model questions and count right answers", description=(
        "Restart with unchanged inputs and arguments. REPLIES.part saves whole chats and skips saved errors. "
        "Original weights answer in groups. Dated prompts may need a fresh run. Each reply stays in the chat. "
        "Only the last visible reply is graded. A cut reply reached its limit or ended in reasoning. "
        "Calculations and word problems need digits. A cut copy can pass with one complete 48-digit ASCII serial. "
        "Review disagreements. " + BROKEN_WORDS))
    p.add_argument("file", metavar="MODEL", help="a .litertlm file, a model folder, or a name on Hugging Face")
    p.add_argument("replies", nargs="?", metavar="REPLIES", help="a new output name (MODEL.replies with --against), or a second .litertlm file to compare. The command prints where it saves both runs")
    p.add_argument("--json", metavar="REPORT", help="save a separate summary of the replies")
    p.add_argument("--sets", "--kinds", help=(
        f"Default sets are {','.join(DEFAULTS)}. Sums and only repeat 1,000 calculations (250 per kind). "
        "Use --sets sums2,only2 for the next 1,000. Copies uses 57 prompts at 19 lengths. Problems downloads GSM8K for 300 questions. "
        "Long asks for 40 long replies and counts repetition even at the limit of 1024 tokens. "
        "Use --sets facts,names for short chats that ask for something told before: 240 in 11 languages, and 40 in each of 12 English sentence frames. "
        "Names2 has 12 more frames."))
    p.add_argument("--first", type=above_zero, metavar="N", help="ask only the first N questions of each set")
    p.add_argument("--cpu", action="store_true", help="use CPU for packaged files (default GPU). Original weights always use CPU")
    p.add_argument("--drafts", action="store_true",
                   help="enable copying or the draft model in a packaged file. A model with state beyond its key and value caches needs a GPU")
    p.add_argument("--against", metavar="REFERENCE", help="use the reference's sets unless --sets is given. Ask the calculations with three digits first, and stop as soon as "
                   "compare would say BELOW whatever the other replies are")
    p.add_argument("--template", metavar="FILE", help="use this Jinja template. For chats it must accept alternating user and assistant messages")
    add_threads(p, "asking on a CPU")
    p.add_argument("--think", nargs="?", const="on", choices=("on", "off"),
                   help="request enable_thinking (default off). Omit for named channels without a switch to use the template default for reasoning_effort")
    p.add_argument("--tokens", type=above_zero, metavar="N", help=(
        f"cap per reply (1024, copies {COPY_TOKENS}, conversations {CHAT_TOKENS}). Context can reduce it. Need 64 free slots or N if smaller"))
    p.set_defaults(run=_run)
    # Try the usual order first so that names after -- stay literal.
    parser = copy(p)

    def parse(args=None, namespace=None):
        given, rest = parser.parse_known_args(args, namespace)
        if rest and given.replies is None:
            return parser.parse_known_intermixed_args(args, namespace)
        return given, rest

    p.parse_known_args = parse


def _another_day(folder, day):
    """Only a template that puts the date in the prompt needs a new run."""
    for name in ("reference", "reference.part", "new", "new.part"):
        path = folder / name
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                try:
                    header = json.loads(stream.readline())
                except ValueError:
                    continue  # Let the reply reader explain a bad header.
            if isinstance(header, dict) and header.get("dated") and header.get("day") != day:
                return True
    return False


def _reply_folder(parent, key, day):
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    folders = [root / f"fast-ask-{key[:16]}" for root in (parent, Path.cwd(), cache)]
    # Resume in place even if the preferred directory is now writable.
    for folder in sorted(folders, key=os.path.isdir, reverse=True):
        try:
            if not folder.is_symlink() and _another_day(folder, day):
                folder = folder.with_name(f"{folder.name}-{day}")
            if folder.is_symlink():
                raise Unusable(f"Use a plain folder for {folder}.")
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder):
                pass
            return folder
        except OSError as error:
            last = error
    raise Unusable(f"Cannot save replies beside the second file, here or in {cache} ({last}).")


def _run(a):
    from .next_steps import quoted

    from .new_file import save_report

    against = getattr(a, "against", None)
    if a.replies is None:
        if not against:
            raise Unusable("Give ask a new name for the replies or two .litertlm files.")
        a.replies = str(a.file) + ".replies"
    out = getattr(a, "json", None)
    if out:
        names = [a.replies, a.replies + ".part", a.replies + ".part.lock"]
        if os.path.lexists(out) or os.path.realpath(out) in set(map(os.path.realpath, names)):
            raise Unusable("Choose a new report name separate from the replies.")
        try:
            with tempfile.TemporaryDirectory(dir=os.path.dirname(out) or "."):
                pass
        except OSError as error:
            raise Unusable(f"{out} cannot be written ({error}).") from None
    sets = names_of(a.sets, against)
    if against and "long" not in sets and a.sets is None:
        print("look at   long was not compared.")
    sizes = {name: min(SIZES[name], a.first or SIZES[name]) for name in sets}
    counts = ", ".join(f"{name} {count}" for name, count in sizes.items())
    low, *rest = sorted({allowance({"set": name}, a.tokens) for name in sets})
    labels = {CHAT_TOKENS: "chats", COPY_TOKENS: "copies"}
    if a.tokens and a.tokens > 1024:
        labels[1024] = "long"
    caps = [f"{cap} for {labels[cap]}" for cap in [low, *rest] if cap in labels]
    if rest and rest[-1] not in labels:
        caps.append(f"{rest[-1]} otherwise")
    limits = ", ".join(caps[:-1]) + " and " + caps[-1] if rest else str(low)
    print(f"questions {sum(sizes.values())} ({counts}), requested token cap {limits}", flush=True)
    think = {"on": True, "off": False}.get(a.think, a.think)
    options = sets, a.first, a.cpu, a.threads, think, a.tokens, a.template, a.drafts
    if Path(a.replies).suffix == ".litertlm":
        from .right import compare

        models = Path(a.file), Path(a.replies)
        if against or any(m.suffix != ".litertlm" or not m.is_file() for m in models):
            raise Unusable("Give ask two readable .litertlm files to compare, without --against.")
        template = template_of(a.template)
        prepared = [_packaged(model, a.cpu, a.drafts) for model in models]
        key = digest([dict(models=[str(m.resolve()) for m in models], sha256=[s["sha256"] for s, _ in prepared],
                           runtime=[s["runtime"] for s, _ in prepared], options=options[:6],
                           template=template[1], drafts=[s["drafts"] for s, _ in prepared])])
        day = os.environ.get("FAST_ASK_DAY") or date.today().isoformat()
        folder = a.reply_folder = _reply_folder(models[1].parent, key, day)
        print(f"passes    two, one on each file. Replies in {folder}", flush=True)
        paths = [folder / side for side in ("reference", "new")]
        for model, path, info in sorted(zip(models, paths, prepared), key=lambda item: not item[1].exists()):
            unchanged(model, info[1])
            ask(model, path, *options, prepared=info, fixed_template=template)
        for model, (_, stamp) in zip(models, prepared):
            unchanged(model, stamp)
        return compare(paths, out)
    report = {}
    try:
        rows = ask(a.file, a.replies, *options, report, against)
    except DifferentRun:
        if not os.environ.get("FAST_ASK_DAY"):
            raise
        print("The saved settings differ. Keeping the old replies and starting a fresh run.", file=sys.stderr)
        return DIFFERENT
    if report.get("pending"):
        print("look at   Resumed the earlier sets. long is pending. Ask it with --sets long.")
        sets = SHORT
    show(sets, rows, report)
    if out:
        save_report(out, report, a.replies)
    if "stopped" in report:
        print(f"stopped   after {report['stopped']} of {report['of']} questions. {report['why']}\nwritten   {a.replies}")
        return 0
    if report:
        print(*report["coverage"]["lines"], sep="\n")
    print(f"written   {a.replies}")
    print(f"compare   uv run fast.py compare REFERENCE {quoted(a.replies)}")
    return 0


def show(sets, rows, report):
    if set(sets) != {"long"}:
        print(BROKEN_WORDS)
    for name in sets:
        found = [row for row in rows if row["set"] == name]
        passes, kept = (sum(row.get(key, 0) for row in found) for key in ("passes", "kept"))
        rate = ""
        if passes:
            saved = sum(row.get("tokens") or 0 for row in found)
            unit = "pass" if passes == 1 else "passes"
            replies = "The saved reply contains" if len(found) == 1 else "Saved replies contain"
            rate = (f". The runtime counted {kept} tokens across {passes} speculative {unit}, {kept / passes:.2f} tokens per pass. "
                    f"{replies} {saved} tokens.")
        if name == "long":
            score = report.get("long") or long_counts(found)
            if score.get("word") == "VOID":
                print(f"long      VOID. {score['why']}")
                continue
            line = long_line(score) if "p" in score else "long      repeated {repeated}, ended {ended}, hit the limit {limit}".format(**score)
            print(line + rate)
            continue
        print(f"{name:<9} {sum(row['right'] for row in found)} of {len(found)} right, "
              f"{sum(row['cut'] for row in found)} cut, {sum(row['broken'] for row in found)} broken{rate}")
    if "word" in report:
        print(f"overall   {report['word']}" + (f". {report['why']}" if "why" in report else ""))
