"""Publish a finished file in a single step."""
import errno
import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory

from .errors import Unusable


def exclusive_move(old, new, remember=None):
    """Use the system's move that fails if the destination exists."""
    import ctypes
    import sys

    if os.name == "nt":
        return os.rename(old, new)
    libc = ctypes.CDLL(None, use_errno=True)
    source, target = map(os.fsencode, (old, new))
    if b"\0" in source or b"\0" in target:
        raise ValueError("Invalid file name.")
    if sys.platform == "linux" and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, source, -100, target, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(source, target, 4)  # RENAME_EXCL
    elif sys.platform in ("linux", "darwin"):
        return claimed_move(old, new, remember)
    else:
        raise Unusable("This system cannot give the finished file a new name safely. Use a disk with hard links.")
    if result:
        error = ctypes.get_errno()
        if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
            return claimed_move(old, new, remember)
        raise OSError(error, os.strerror(error), new)


def claimed_move(old, new, remember=None):
    """For a disk with neither hard links nor such a move, exFAT for example. An empty file that only
    this call can have made takes the name first. The finished file then replaces that one."""
    mine = None
    claim = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        try:
            mine = os.fstat(claim)
            if remember:
                remember(mine)
        finally:
            os.close(claim)
        if not is_still(mine, new):
            raise Unusable(f"{new} changed before the move. Choose another name.")
        os.replace(old, new)
    except BaseException:
        if mine and os.path.lexists(old) and is_still(mine, new):
            os.remove(new)
        raise


def is_still(mine, path):
    """Whether `path` is the file of that os.stat, and not one that somebody else has put there since."""
    try:
        now = os.lstat(path)
    except OSError:
        return False
    return os.path.samestat(mine, now) and (mine.st_size, mine.st_mtime_ns) == (now.st_size, now.st_mtime_ns)


def cleanup_warning(new):
    import sys

    print(f"Warning   {new} is complete. Only temporary file cleanup failed.", file=sys.stderr)


def give_name(old, new, remember=None):
    """Publish a complete file without replacing any existing name."""
    source = os.lstat(old)
    try:
        try:
            os.link(old, new)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError, AttributeError):
            exclusive_move(old, new, remember) if remember else exclusive_move(old, new)
            return
    except FileExistsError:
        raise Unusable(f"{new} is there already. Choose another name.") from None
    except BaseException as error:
        # A stop can arrive as the system call returns.
        try:
            installed = os.path.samestat(source, os.lstat(new))
        except OSError:
            installed = False
        if installed:
            cleanup_warning(new)
            if isinstance(error, OSError):
                return
        raise
    try:
        os.remove(old)
    except OSError:
        cleanup_warning(new)
    except BaseException:
        cleanup_warning(new)
        raise


@contextmanager
def staging_directory(target, prefix=None):
    """Report cleanup errors separately once the finished file has its name."""
    folder = TemporaryDirectory(dir=os.path.dirname(target) or ".", prefix=prefix)
    published = False

    def install(source, remember=None):
        nonlocal published
        if remember:
            give_name(source, target, remember)
        else:
            give_name(source, target)
        published = True

    try:
        yield folder.name, install
    finally:
        try:
            folder.cleanup()
        except OSError:
            if not published:
                raise
            cleanup_warning(target)
