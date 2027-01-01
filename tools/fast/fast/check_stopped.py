"""What the end of a process of the test says. A run that the machine stopped, for lack of time or memory or from outside, says nothing
about the file, and neither does a fault in the program of the test itself."""
import errno
import os
import re
import signal
import sys
import tempfile
import traceback

from .check_file import Line
from .errors import QUOTA, RESOURCES, Unusable

DEADLINES = "DEADLINE_EXCEEDED", "Timed out waiting for callback thread pool"
# LiteRT-LM 0.21.0 starts the ten minutes anew after each prompt graph.
LATE = ("made no progress for", "did not complete within the timeout of", "timed out waiting for in-flight tasks",
        "WaitUntilDone timed out for task", "WaitUntilAllDone timed out after")
SLOW = "LiteRT-LM gives up after 10 minutes without progress. This machine needed longer"
CONTEXT = re.compile(r"input token ids are too long|not enough space left in the context window|context(?: window)? (?:is )?too small|"
                     r"context window (?:is full|out of bounds)|exceeds available state entries", re.I)
TOO_LONG = "the task was too long for this file. Use a file with a larger context"
VERIFY = "No verify pass fits into the KV cache"
NO_VERIFY_ROOM = "this file has too little room for this question with drafts. Give the file a larger context"
DELEGATE = re.compile(r"Failed to modify graph with delegate|Failed to create .*?Delegate", re.I)
STATUS = re.compile(r"\b(INVALID_ARGUMENT|UNIMPLEMENTED|INTERNAL|UNKNOWN|FAILED_PRECONDITION|OUT_OF_RANGE|NOT_FOUND): .+")  # the others speak of the machine
NO_ADAPTER = re.compile(r"no (?:suitable |compatible |available )?(?:GPU )?adapters?\b|found no drivers|could not get a WebGPU adapter|failed to request device", re.I)
LIMIT = re.compile(r"Max buffer size for this GPU|maxBufferSize|maxStorageBufferBindingSize|buffer size.{0,80}(?:limit|exceed)|(?:limit|exceed).{0,80}buffer size", re.I)
LOST = re.compile(r"device[ _-]?(?:was |is )?lost|lost (?:the )?(?:GPU )?device", re.I)
MEMORY = re.compile(r"out[ _-]?of[ _-]?(?:(?:device|host|GPU)[ _-]?)?memory|MemoryError|bad_alloc|Cannot allocate memory|RESOURCE_EXHAUSTED", re.I)
SIGNALS = [-getattr(signal, name) for name in ("SIGKILL", "SIGTERM", "SIGINT", "SIGHUP", "SIGXCPU") if hasattr(signal, name)]
GONE = re.compile(r"ModuleNotFoundError: No module named \S+")  # all packages were there when the command began


OWN_FAULT = 4  # how a process of the test ends when its own program is wrong
OWN = LookupError, TypeError, AttributeError, NameError, AssertionError, ArithmeticError  # the runtime raises none of these


class NotFinished(Unusable):
    """Raised where there is no line to give. `again`: whether another try on this machine can help."""

    def __init__(self, text, again=True, check=None):
        super().__init__(text)
        self.again, self.check = again, check


class Stopped(str):
    """Why a run was stopped."""


class TooSlow(Stopped):
    """The runtime reached its progress deadline. The machine may have been asleep."""


class Limit(Stopped):
    """Another try on this machine cannot help."""


def resource_issue(error):
    """An exception here or the last messages of a worker."""
    number = error.errno if isinstance(error, OSError) else None
    if isinstance(error, str):
        text = error.lower()
        for code, name, words in RESOURCES:
            if words in text or f"[errno {code}]" in text or re.search(rf"(?<![\w./\\]){name}(?![\w./\\])", text, re.I):
                number = code
                break
    if number == errno.EIO:
        return "the system could not read or write the data. Check the disk and try again"
    if number == errno.ENFILE:
        return "the system has too many open files. Close other programs and try again"
    if number == errno.EMFILE:
        return "too many files are open. Check the open file limit with ulimit -n and raise it before trying again"
    if number in (errno.ENOSPC, QUOTA):
        folder = os.path.dirname(error.filename) if isinstance(error, OSError) and error.filename else ""
        if not folder:
            try:
                folder = tempfile.gettempdir()
            except OSError:
                folder = os.environ.get("TMPDIR", "the temporary folder")
        if number == QUOTA:
            return f"the disk quota was reached. Check the quota for {folder} before trying again"
        return f"the disk is full. Free space in {folder} before trying again"


def context_limit(messages):
    if VERIFY in messages:
        return NO_VERIFY_ROOM
    if CONTEXT.search(messages):
        return TOO_LONG


def delegate_status(messages):
    delegate = DELEGATE.search(messages)
    return delegate and STATUS.search(messages, delegate.end())


def gpu_trouble(messages, driver=None):
    """`driver`: the name of what computes on the CPU in place of a GPU, where the log names one."""
    status = delegate_status(messages)
    if status and status[1] not in ("INVALID_ARGUMENT", "UNIMPLEMENTED") and re.search("device|adapter|driver", status[0], re.I):
        return status[0].strip()
    if NO_ADAPTER.search(messages):
        return "the runtime found no GPU adapter."
    if LIMIT.search(messages):
        if driver:
            return (f"the runtime found no GPU here and tried {driver}, which computes on the CPU. "
                    "A buffer of this file is over its limit. This says nothing about a GPU.")
        return "a buffer of this file is over the buffer limit of this machine's GPU. Another GPU can still open it."
    if LOST.search(messages):
        return "the runtime lost the GPU device."
    if MEMORY.search(messages):
        return "the GPU runtime ran out of memory."


def retry(ask, *arguments):
    """Only two timeouts establish that the machine is too slow."""
    first = None
    for _ in range(2):
        try:
            result = ask(*arguments)
        except OSError as error:
            if not (why := resource_issue(error)):
                raise
            result = None, Stopped(why), None
        error = result[1]
        if not isinstance(error, Stopped) or isinstance(error, Limit):
            return result
        if first is not None:
            if isinstance(error, TooSlow) and not isinstance(first, TooSlow):
                return None, Stopped(error), result[2]
            return result
        first = error


def twice(run, error):
    if isinstance(error, TooSlow):
        return f"{run} was stopped twice. {SLOW}", False
    if isinstance(error, Limit):
        return f"{run} was stopped because {error}", False
    return f"{run} was stopped twice: {error}", True


def was_stopped(code, messages):
    return isinstance(reason(code, messages, "", gpu=True), Stopped)


def reason(code, messages, last, gpu=False):
    """A stopped check or the runtime's explanation of a refusal."""
    if not code:
        return last
    if why := resource_issue(messages):
        return Stopped(why)
    if code in SIGNALS:
        return Stopped(why_stopped(messages, last))
    if why := context_limit(messages):
        return Limit(why)
    if any(word in messages for word in LATE):
        return TooSlow(last)
    if gpu and re.search(r"\bUNAVAILABLE: GPU is busy\b", messages, re.I):
        return Stopped("the GPU is busy")
    if gpu and (why := gpu_trouble(messages, software_adapter(messages))):
        return Limit(why + " Check on another GPU")
    if any(word in messages for word in DEADLINES) or MEMORY.search(messages) or GONE.search(messages):
        return Stopped(why_stopped(messages, last))
    return last


def software_adapter(messages):
    """The adapter's name, if it computes on the CPU."""
    from .check_answers import _adapter

    adapter = _adapter(messages)
    return adapter["name"] if adapter and adapter["software"] else None


def why_stopped(messages, reason):
    """`reason`, or what is behind it when the packages of Python went away under the running command."""
    if gone := GONE.search(messages):
        return f"the Python packages of this command changed or vanished while it ran ({gone[0]}); start it again alone"
    return resource_issue(messages) or reason


def decoded(code, stdout, stderr):
    """Only a successful worker owes us complete UTF-8 records."""
    if isinstance(stdout, bytes):
        stdout = stdout.decode(errors="replace" if code else "strict")
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    return stdout, stderr


def run_checked(run, command, *, repeat=False, gpu=False, **options):
    """Wait for a complete result before reading any JSON. Always retry a progress timeout."""
    first = None
    for _ in range(2):
        try:
            done = run(command, **options)
        except OSError as error:
            if issue := resource_issue(error):
                raise NotFinished(issue) from error
            raise
        done.stdout, done.stderr = decoded(done.returncode, done.stdout, done.stderr)
        if not done.returncode:
            return done
        messages = done.stderr
        if done.returncode < 0 and not done.stderr.strip():
            last = f"the system ended the process (signal {-done.returncode}), often because memory ran out"
        else:
            last = f"{(messages.strip().splitlines() or ['no message'])[-1][:300]} (exit {done.returncode})"
        error = reason(done.returncode, messages, last, gpu)
        if not isinstance(error, Stopped):
            return done
        if isinstance(error, Limit):
            raise NotFinished(error, again=False)
        if first is not None:
            if isinstance(first, TooSlow) and isinstance(error, TooSlow):
                raise NotFinished(SLOW, again=False)
            break
        if not repeat and not isinstance(error, TooSlow):
            break
        first = error
    raise NotFinished(f"the process was stopped: {error}")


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
