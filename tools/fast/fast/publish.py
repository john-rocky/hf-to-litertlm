"""Publish a finished file in a single step."""
import errno
import os
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import mkdtemp

from .errors import Unusable


class CannotReserve(Unusable):
    """Neither kind of reservation worked."""


def exclusive_move(old, new, marker=None):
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
        return claimed_move(old, new, marker)
    else:
        raise Unusable("This system cannot give the finished file a new name safely. Use a disk with hard links.")
    if result:
        error = ctypes.get_errno()
        if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
            return claimed_move(old, new, marker)
        raise OSError(error, os.strerror(error), new)


def claimed_move(old, new, marker=None):
    """Reserve the name exclusively, then replace only our own reservation."""
    if marker:
        # A chooser can record the link text before the name becomes visible.
        try:
            os.symlink(marker, new)
        except (OSError, NotImplementedError, AttributeError):
            pass
        else:
            mine = os.lstat(new)
            if os.readlink(new) != marker or not is_still(mine, new):
                raise Unusable(f"{new} changed before the move. Choose another name.")
            os.replace(old, new)
            return
    mine = None
    try:
        claim = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    except FileExistsError:
        raise
    except OSError as why:
        if marker:
            raise CannotReserve(f"Cannot reserve {new} safely ({why}).") from None
        raise
    try:
        try:
            mine = os.fstat(claim)
        finally:
            os.close(claim)
        if mine.st_size or not is_still(mine, new):
            raise Unusable(f"{new} changed before the move. Choose another name.")
        os.replace(old, new)
    except BaseException:
        if mine and not mine.st_size and os.path.lexists(old) and is_still(mine, new):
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


def give_name(old, new, marker=None):
    """Publish a complete file without replacing any existing name."""
    source = os.lstat(old)
    try:
        try:
            os.link(old, new)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError, AttributeError):
            exclusive_move(old, new, marker) if marker else exclusive_move(old, new)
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


def remove_folder(folder):
    """Remove a folder that this process has made, with everything in it. shutil.rmtree compares the number of the folder before and after it opens it. On an
    overlay file system that number can change in between, and rmtree then takes the folder for a link and stops."""
    folder = Path(folder)
    for path in folder.iterdir() if folder.is_dir() else ():
        if path.is_dir() and not path.is_symlink():
            remove_folder(path)
        else:
            with suppress(FileNotFoundError):
                os.unlink(path)
    with suppress(FileNotFoundError):
        os.rmdir(folder)


@contextmanager
def private_folder(where, prefix=None):
    folder = mkdtemp(dir=where, prefix=prefix)
    try:
        yield folder
    finally:
        remove_folder(folder)


@contextmanager
def staging_directory(target, prefix=None):
    """Report cleanup errors separately once the finished file has its name."""
    if os.environ.get("FAST_TUNE_ROUND") == str(Path(target).parent):
        from .tune_round import made

        stage = Path(mkdtemp(dir=Path(target).parent, prefix=prefix))
        made(stage)

        def finish(source, marker=None):
            made(source, target, finished=True)
            give_name(source, target, marker)

        yield str(stage), finish
        return

    folder = mkdtemp(dir=os.path.dirname(target) or ".", prefix=prefix)
    published = False

    def install(source, marker=None):
        nonlocal published
        if marker:
            give_name(source, target, marker)
        else:
            give_name(source, target)
        published = True

    try:
        yield folder, install
    finally:
        try:
            remove_folder(folder)
        except OSError:
            if not published:
                raise
            cleanup_warning(target)
