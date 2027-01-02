"""Says what is running and where it stands, so that nobody looks at an empty screen for longer than a minute.

A step that can take long is announced when it begins. Every step that is still running after half a minute gets a line with its name, how
far it is and how long it has taken, and then one more every minute. All this goes to the second output of the command: what a program reads
stays as it is.
"""
import os
import sys
import threading
import time
from contextlib import contextmanager

FIRST, EVERY = 30, 60  # seconds
BY_SIZE = "from seconds for a small model to half an hour for one of 3 billion weights and an hour for one of 7, on a busy machine"


class Step:
    def __init__(self, name):
        self.name, self.part, self.place = name, "", ""
        self.begin, self.next = time.monotonic(), FIRST

    def due(self, force=False):
        """The line that has to be said now, or None."""
        seconds = time.monotonic() - self.begin
        if not force and seconds < self.next:
            return None
        self.next = seconds + EVERY
        where = ", ".join(x for x in (self.part, self.place) if x)
        return f"working   {self.name}{': ' + where if where else ''} ({in_words(seconds)} so far)"


def in_words(seconds):
    return f"{seconds:.0f} seconds" if seconds < 100 else f"{seconds / 60:.0f} minutes"


_step, _told = Step(""), False


def say(text):
    """A line for the person in front of the screen. Used as a library, this package says nothing."""
    if _told:
        if key := os.environ.get("FAST_CHOICE_STEP"):
            text = f"{key}  {text}"
        print(text, file=sys.stderr, flush=True)


def step(name, takes=""):
    """A new step begins, and the one before is over. `takes` says how long it can take, and announces it. Without a name nothing is said."""
    global _step
    _step = Step(name)
    if takes:
        say(f"working   {name}; this takes {takes}")


@contextmanager
def during(name):
    """Return to the caller's step when a nested operation finishes."""
    global _step
    before = _step
    step(name)
    try:
        yield
    finally:
        _step = before


def part(name):
    """Which part of the step begins, such as a graph of the file."""
    _step.part, _step.place = name, ""


_stop = _notices = _watcher = None
_next = 0


def worker(stop, notices):
    """Report one position per second. A worker need not wait for its last notice to be read."""
    global _stop, _notices
    _stop, _notices = stop, notices
    notices.cancel_join_thread()


def place(number, of, what="operator"):
    global _next
    _step.place = f"{what} {number} of {of}"
    if _stop is not None:
        if _stop.value:
            raise InterruptedError
        if _told and time.monotonic() >= _next:
            _notices.put((_step.part, _step.place))
            _next = time.monotonic() + 1


def read(notices):
    """The main process prints a single line even when several graphs run together."""
    import queue
    while True:
        try:
            _step.part, _step.place = notices.get_nowait()
        except queue.Empty:
            break
    if _told and _step.name and (line := _step.due()):
        say(line)


def counted(results, of, what):
    """`results` one by one, and with each of them how far the work is."""
    place(1, of, what)
    for number, result in enumerate(results, 2):
        place(min(number, of), of, what)
        yield result


@contextmanager
def paused():
    """While the caller runs the progress check itself, leave no watcher thread behind."""
    if _watcher:
        _watcher(False)
    try:
        yield
    finally:
        if _watcher:
            _watcher(True)


@contextmanager
def told(look_every=1.0, interval=None):
    """While this runs, the lines are said."""
    global _told, _watcher
    over, _told = threading.Event(), True
    thread = closed = None

    def watch():
        nonlocal closed
        try:
            last = time.monotonic()
            while not over.wait(look_every):
                force = interval is not None and time.monotonic() - last >= interval
                if _step.name and (line := _step.due(force)):
                    say(line)
                    last = time.monotonic()
        except BrokenPipeError as error:
            closed = error

    def toggle(start):
        nonlocal thread
        if start:
            over.clear()
            thread = threading.Thread(target=watch, daemon=True)
            thread.start()
        else:
            over.set()
            thread.join()
            if closed:
                raise closed

    _watcher = toggle
    toggle(True)
    try:
        yield
    finally:
        try:
            toggle(False)
        finally:
            _watcher = None
            _told = False
            step("")
