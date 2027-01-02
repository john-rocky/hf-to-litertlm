"""The names of a new file. It is called NEW.unchecked.litertlm until all checks have passed, then NEW.litertlm or NEW.failed.litertlm.
Nothing that is there already is ever replaced."""
import importlib.util
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import interrupted, progress
from .check_stopped import NotFinished, resource_issue
from .errors import Unusable
from .names import failed_name, waiting_name
from .publish import give_name, is_still, staging_directory


UNFINISHED = "and another run is {} it, or an earlier one was stopped"


def check_names(new, report=None, *, allow_failed=False):
    """Everything about the names that would otherwise be noticed after the work."""
    new = str(new)
    if not new.endswith(".litertlm"):
        raise Unusable(f"the name {new} has to end with .litertlm: the runtime goes by it")
    if os.path.exists(new) or os.path.islink(new):
        raise Unusable(f"{new} is there already; this tool never writes over a file")
    if not os.path.isdir(os.path.dirname(new) or "."):
        raise Unusable(f"there is no folder {os.path.dirname(new)}")
    if report and os.path.realpath(report) in (os.path.realpath(x) for x in (new, failed_name(new), waiting_name(new), f"{waiting_name(new)}.part")):
        raise Unusable("the report and the new file can not have the same name")
    waiting = waiting_name(new)
    for other, why in ((f"{waiting}.part", UNFINISHED.format("writing")), (waiting, UNFINISHED.format("testing")), (failed_name(new), "from an earlier run")):
        if allow_failed and other == failed_name(new):
            continue
        if os.path.exists(other) or os.path.islink(other):
            raise Unusable(f"{other} is there already, {why}; remove it or choose another name")
    try:
        # The longest name and the last step, tried where the file will be.
        with TemporaryDirectory(dir=os.path.dirname(new) or ".") as folder:
            first = os.path.join(folder, os.path.basename(f"{waiting}.part"))
            open(first, "x").close()
            give_name(first, os.path.join(folder, os.path.basename(new)))
    except OSError as error:
        raise Unusable(f"{new} cannot be written ({error}).") from None


def report_path(path, new):
    """Check permissions and aliases before work, without touching the final name."""
    if os.path.lexists(path):
        raise Unusable(f"{path} is there already. Choose another name.")
    parent = os.path.dirname(path) or "."
    try:
        with TemporaryDirectory(dir=parent) as folder:
            # Let this filesystem decide whether two spellings name the same file.
            with open(os.path.join(folder, os.path.basename(path)), "x"):
                if os.path.samefile(parent, os.path.dirname(new) or "."):
                    try:
                        check_names(os.path.join(folder, os.path.basename(new)))
                    except Unusable:  # it would name this folder
                        raise Unusable("the report and the new file can not have the same name") from None
    except OSError as error:
        raise Unusable(f"{path} cannot be written ({error}).") from None
    return path


def plain_number(x):
    """A number of an array in a report must not end a run whose file is finished."""
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"A report cannot hold {type(x).__name__}.")


def write_report(path, report):
    with _staged(path) as out:
        json.dump(report, out, indent=1, default=plain_number)


def save_report(path, report, saved=None):
    """The report behind the work. If it cannot be written, the user still hears where the new file is, or why there is none."""
    running = sys.exception()
    try:
        write_report(path, report)
    except (OSError, Unusable) as error:
        saved = saved or (report.get("output") or {}).get("path")
        where = f" The new file is {saved}." if saved and os.path.exists(saved) else ""
        text = f"Could not write the report {path} ({error}).{where}"
        if running is None:
            raise Unusable(text) from None
        print(text, file=sys.stderr)


@contextmanager
def _staged(path):
    with staging_directory(path) as (folder, install):
        temporary = os.path.join(folder, "complete")
        with open(temporary, "x", encoding="utf-8") as out:
            if "FAST_TUNE_ROUND" in os.environ:
                from .tune_round import made

                made(temporary)
            yield out
            out.flush()
            os.fsync(out.fileno())
        if os.environ.get("FAST_CHOICE_OUTPUT") == str(path):
            from .original_side import remember

            remember(Path(path).parent, Path(path), Path(temporary))
        install(temporary)


@contextmanager
def whole_or_none(path):
    """Publish a complete file, even when two writers choose the same name."""
    if os.path.lexists(path):
        raise Unusable(f"{path} is there already. Choose another name.")
    try:
        with _staged(path) as out:
            try:
                yield out
            except OSError as error:
                if error.filename and error.filename != out.name:
                    raise Unusable(f"Could not use {error.filename} ({error.strerror}). The run did not finish. Check the file and try again.") from None
                raise
    except OSError as error:
        raise Unusable(f"Could not finish writing {path} ({error.strerror}). Choose a writable folder.") from None


@contextmanager
def named_by_result(new, output):
    """For the checks of a file that was written as waiting_name(new). It gets its name behind them, and `output` the path; the checks set
    output["passed"]: True, False, or None where this machine can not tell, and then the file keeps the name that says so. So it does when
    the command is stopped from outside. Checks that end with a fault of this tool have not passed."""
    output |= {"path": waiting_name(new), "passed": False}
    waiting = waiting_name(new)
    mine = os.lstat(waiting) if os.path.lexists(waiting) else None
    try:
        yield mine
    except BaseException as error:
        if interrupted.asked(error) or isinstance(error, (BrokenPipeError, NotFinished)) or (isinstance(error, OSError) and resource_issue(error)):
            output["passed"] = None
        raise
    finally:
        passed = output.pop("passed")
        if passed is not None:
            path = str(new) if passed else failed_name(new)
            with progress.paused():
                if mine and not is_still(mine, waiting):
                    raise Unusable(f"{waiting} was removed or replaced while it was tested, so nothing got the name {path}. Run the command again with another output name.")
                try:
                    give_name(waiting, path)
                except Unusable as error:
                    raise Unusable(f"{error} The new file {'passed' if passed else 'did NOT pass'} its checks and remains as {waiting}.") from None
                finally:
                    if mine and is_still(mine, path):
                        output["path"] = path
                output["path"] = path


def need_runtime():
    from .check import NEEDS

    if missing := [package for module, package in NEEDS.items() if importlib.util.find_spec(module) is None]:
        raise Unusable(f"the test of the new file needs the released runtime: pip install {' '.join(missing)} (or write it untested with --no-test)")
