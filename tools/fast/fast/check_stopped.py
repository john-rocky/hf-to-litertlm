"""What the end of a process of the test says. A run that the machine stopped, for lack of time or memory or from outside, says nothing
about the file, and neither does a fault in the program of the test itself."""
import re
import signal
import sys
import traceback

from .check_file import Line
from .errors import Unusable

WORDS = "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "MemoryError", "bad_alloc", "Cannot allocate memory", "out of memory"
SIGNALS = [-getattr(signal, name) for name in ("SIGKILL", "SIGTERM", "SIGINT", "SIGHUP", "SIGXCPU") if hasattr(signal, name)]
TOO_SMALL = "Max buffer size for this GPU"  # a matrix is larger than the GPU takes at once: another try ends in the same way
GONE = re.compile(r"ModuleNotFoundError: No module named \S+")  # all packages were there when the command began


OWN_FAULT = 4  # how a process of the test ends when its own program is wrong
OWN = LookupError, TypeError, AttributeError, NameError, AssertionError, ArithmeticError  # the runtime raises none of these


class NotFinished(Unusable):
    """Raised where there is no line to give. `again`: whether another try on this machine can help."""

    def __init__(self, text, again=True):
        super().__init__(text)
        self.again = again


class Stopped(str):
    """Why a run was stopped."""


def was_stopped(code, messages):
    """`code` is how the process ended. A crash of its own, such as a wrong access to memory, is an answer and does not count here."""
    return code in SIGNALS or code != 0 and TOO_SMALL not in messages and (any(word in messages for word in WORDS) or bool(GONE.search(messages)))


def why_stopped(messages, reason):
    """`reason`, or what is behind it when the packages of Python went away under the running command."""
    if gone := GONE.search(messages):
        return f"the Python packages of this command changed or vanished while it ran ({gone[0]}); start it again alone"
    return reason


def not_finished(reason, again=True):
    return Line(False, reason, {"finished": False} | ({} if again else {"again": False}))


def guarded(main, arguments):
    """Runs the main function of such a process."""
    try:
        main(*arguments)
    except OWN:
        traceback.print_exc()
        sys.exit(OWN_FAULT)


def raise_own_fault(code, messages):
    """`fast.py` ends with "this is a fault of the tool" then, and the file is not called wrong."""
    if code == OWN_FAULT:
        raise RuntimeError(f"a process of the test failed: {messages.strip()[-600:]}")
