"""The names of a new file. It is called NEW.unchecked.litertlm until all checks have passed, then NEW.litertlm or NEW.failed.litertlm.
Nothing that is there already is ever replaced."""
import importlib.util
import json
import os
from contextlib import contextmanager

from . import interrupted, progress
from .check_stopped import NotFinished, resource_issue
from .errors import Unusable
from .names import failed_name, waiting_name
from .pack import give_name


UNFINISHED = "and another run is {} it, or an earlier one was stopped"


def check_names(new, report=None):
    """Everything about the names that would otherwise be noticed after the work."""
    new = str(new)
    if not new.endswith(".litertlm"):
        raise Unusable(f"the name {new} has to end with .litertlm: the runtime goes by it")
    if os.path.exists(new):
        raise Unusable(f"{new} is there already; this tool never writes over a file")
    if not os.path.isdir(os.path.dirname(new) or "."):
        raise Unusable(f"there is no folder {os.path.dirname(new)}")
    if report and os.path.realpath(report) in (os.path.realpath(x) for x in (new, failed_name(new), waiting_name(new), f"{waiting_name(new)}.part")):
        raise Unusable("the report and the new file can not have the same name")
    waiting = waiting_name(new)
    for other, why in ((f"{waiting}.part", UNFINISHED.format("writing")), (waiting, UNFINISHED.format("testing")), (failed_name(new), "from an earlier run")):
        if os.path.exists(other):
            raise Unusable(f"{other} is there already, {why}; remove it or choose another name")


def open_new(path, new=None):
    """Opens the report before the work, so that a wrong path costs no time."""
    try:
        out = open(path, "x", encoding="utf-8")
    except FileExistsError:
        raise Unusable(f"{path} is there already; this tool never writes over a file") from None
    except OSError as e:
        raise Unusable(f"{path} can not be written: {e}") from None
    if new is not None:
        # Only the filesystem knows which spellings of a missing name are aliases.
        try:
            check_names(new)
        except BaseException:
            out.close()
            os.remove(path)
            raise
    return out


def write_report(out, report):
    try:
        with out:
            json.dump(report, out, indent=1)
    except BaseException:
        try:
            os.unlink(out.name)
        except OSError:
            pass
        raise


@contextmanager
def whole_or_none(path):
    """Publish a complete file, even when two writers choose the same name."""
    from tempfile import TemporaryDirectory

    if os.path.lexists(path):
        raise Unusable(f"{path} is there already. Choose another name.")
    published = False
    try:
        with TemporaryDirectory(dir=os.path.dirname(path) or ".") as folder:
            temporary = os.path.join(folder, "complete")
            with open_new(temporary) as out:
                try:
                    yield out
                except OSError as error:
                    if error.filename and error.filename != temporary:
                        raise Unusable(f"Could not use {error.filename} ({error.strerror}). The run did not finish. Check the file and try again.") from None
                    raise
                out.flush()
                os.fsync(out.fileno())
            give_name(temporary, path)
            published = True
    except OSError as error:
        if published:
            return
        if isinstance(error, FileExistsError):
            raise Unusable(f"{path} is there already. Choose another name.") from None
        raise Unusable(f"Could not finish writing {path} ({error.strerror}). Choose a writable folder.") from None


@contextmanager
def named_by_result(new, output):
    """For the checks of a file that was written as waiting_name(new). It gets its name behind them, and `output` the path; the checks set
    output["passed"]: True, False, or None where this machine can not tell, and then the file keeps the name that says so. So it does when
    the command is stopped from outside. Checks that end with a fault of this tool have not passed."""
    output |= {"path": waiting_name(new), "passed": False}
    try:
        yield
    except BaseException as error:
        if interrupted.asked(error) or isinstance(error, (BrokenPipeError, NotFinished)) or (isinstance(error, OSError) and resource_issue(error)):
            output["passed"] = None
        raise
    finally:
        passed = output.pop("passed")
        if passed is not None:
            path = str(new) if passed else failed_name(new)
            with progress.paused():
                give_name(waiting_name(new), path)
                output["path"] = path


def need_runtime():
    from .check import NEEDS

    if missing := [package for module, package in NEEDS.items() if importlib.util.find_spec(module) is None]:
        raise Unusable(f"the test of the new file needs the released runtime: pip install {' '.join(missing)} (or write it untested with --no-test)")
