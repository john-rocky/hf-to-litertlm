"""Says what is running and where it stands, so that nobody looks at an empty screen for longer than a minute.

A step that can take long is announced when it begins. Every step that is still running after half a minute gets a line with its name, how
far it is and how long it has taken, and then one more every minute. All this goes to the second output of the command: what a program reads
stays as it is.
"""
import sys
import threading
import time
from contextlib import contextmanager

FIRST, EVERY = 30, 60  # seconds
BY_SIZE = "from seconds for a small model to half an hour for one of 3 billion weights on a busy machine"


class Step:
    def __init__(self, name):
        self.name, self.part, self.place = name, "", ""
        self.begin, self.next = time.monotonic(), FIRST

    def due(self):
        """The line that has to be said now, or None."""
        seconds = time.monotonic() - self.begin
        if seconds < self.next:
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
        print(text, file=sys.stderr, flush=True)


def step(name, takes=""):
    """A new step begins, and the one before is over. `takes` says how long it can take, and announces it. Without a name nothing is said."""
    global _step
    _step = Step(name)
    if takes:
        say(f"working   {name}; this takes {takes}")


def part(name):
    """Which part of the step begins, such as a graph of the file."""
    _step.part, _step.place = name, ""


def place(number, of, what="operator"):
    _step.place = f"{what} {number} of {of}"


def counted(results, of, what):
    """`results` one by one, and with each of them how far the work is."""
    place(1, of, what)
    for number, result in enumerate(results, 2):
        place(min(number, of), of, what)
        yield result


@contextmanager
def told(look_every=1.0):
    """While this runs, the lines are said."""
    global _told
    over, _told = threading.Event(), True

    def watch():
        while not over.wait(look_every):
            if _step.name and (line := _step.due()):
                say(line)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        over.set()
        watcher.join()
        step("")
        _told = False
