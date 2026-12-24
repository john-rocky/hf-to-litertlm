"""The last lines of a command: what the reader does now with a file that has passed."""
import shlex
from importlib import metadata
from pathlib import Path

from . import precision
from .container import Container
from .names import FAILED, WAITING


def runtime():
    """The command of the runtime, in the version that the test has used."""
    try:
        return f"uvx litert-lm@{metadata.version('litert-lm')}"
    except metadata.PackageNotFoundError:
        return "uvx litert-lm"


def quoted(path):
    return shlex.quote(str(path))


def try_it(new, old=None):
    """How to talk to the file, and how to time it, beside the old one if there is one."""
    yield f'talk to it  {runtime()} run {quoted(new)} --prompt "Hello"'
    if old is None:
        yield f"time it     {runtime()} benchmark {quoted(new)} --backend gpu"
    else:
        yield f"time both   {runtime()} benchmark {quoted(old)} --backend gpu, then the same with {quoted(new)}; twice each"


def own_name(path):
    """The name that a file gets when it has passed, or None where it has it already."""
    path = Path(path)
    for mark in (WAITING, FAILED):
        if path.stem.endswith(mark):
            return path.with_name(path.stem.removesuffix(mark) + path.suffix)
    return None


def after_a_test(old, new, on_a_gpu):
    """The lines behind a test that has passed. A file that asks a GPU for other numbers than the old one keeps its name until a GPU has answered."""
    name = own_name(new)
    if name and not on_a_gpu and _asks(old) != _asks(new):
        yield "unchecked   a CPU can not show what this file changes; add --gpu on a machine with the GPU that it is for"
        return
    if name and name.exists():
        yield f"its name    {quoted(name)} is another file already; give this one a name of its own, so that neither is lost"
        name = None
    elif name:
        yield f"rename it   mv -n {quoted(new)} {quoted(name)}"
    yield from try_it(name or new, old)


def _asks(path):
    """The numbers that a file asks a GPU to compute in."""
    return [s.items.get(precision.NOTE) for s in Container(path).sections if s.kind == "TFLiteModel"]
