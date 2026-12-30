"""A command that is stopped from outside: with Ctrl-C, by a window that is closed, or by another program.

It says in one sentence what is left. A file that was being tested keeps the name NEW.unchecked, because nothing is known about it: only a
check that has failed makes it NEW.failed.
"""
import os
import signal
import sys
from contextlib import contextmanager

from .arguments import TEXT
from .names import test_command, waiting_name

_reserving = False
_signal = None  # the number of the signal that has asked for the end


def listen():
    """Lets these signals end the command with an exception, so that it still cleans up and writes its report. One that is ignored, as under
    nohup, stays ignored."""
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):  # a Windows machine has no SIGHUP
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) is not signal.SIG_IGN:
            signal.signal(number, _stop)


def _stop(number, _):
    global _signal
    _signal = number
    if not _reserving:
        sys.exit(exit_code())


@contextmanager
def reserving():
    """An exclusive open can create the name before Python can record that it belongs to us."""
    global _reserving
    _reserving = True
    try:
        yield
    finally:
        _reserving = False
        if _signal is not None:
            sys.exit(exit_code())


def asked(error):
    """Whether the command ends because it was stopped. A library that is being loaded can turn the stop into an error of its own, and a
    context that is left before its first line only hears that it is closed. So what counts is that a signal came, or that `error` is none
    of the errors of a program."""
    return _signal is not None or not isinstance(error, Exception)


def exit_code():
    """128 and the number of the signal, as a shell counts it."""
    return 128 + (_signal or signal.SIGINT)


def fields(a):
    """What the report for programs says. The folder is asked, for the stop may come before the report knows of the new file."""
    written = os.path.exists(waiting_name(a.new)) or os.path.exists(a.new)
    left = {"changed": written, "why_not": "The tool was stopped from outside.", "exit": exit_code()}
    return left if written else left | {"rewrite": "none"}


def sentence(a):
    """What the user reads. `a`: the arguments of the command."""
    if a.command == "ask" and os.path.exists(a.replies + ".part"):
        return f"Stopped. Run the same command with the original name {a.replies}. It resumes from {a.replies}.part and skips saved errors."
    if a.command not in ("file", "model", "draft") or os.path.exists(a.new):
        return "Stopped."
    waiting = waiting_name(a.new)
    if not os.path.exists(waiting):
        if a.command == "model" and os.path.isfile(f"{a.new}.layers/state"):
            extra = " Give --json a new name." if getattr(a, "json", None) else ""
            return f"Stopped. Repeat the command to resume from {a.new}.layers.{extra}"
        return "Stopped; nothing was written."
    if a.command == "file":
        if TEXT in getattr(a, "form", ()):
            return f"{waiting} remains unchecked. Repeat the file command with a new output name."
        retry = test_command(a.old, waiting, a.original, gpu=a.gpu or getattr(a, "gpu_only", False))
        return f"{waiting} remains unchecked. Run {retry}"
    return f"Stopped; {waiting} is written, but it is not through its test. Remove it before you start again."
