"""Tell a folder of this run from another one that somebody has put under its name.

The device and inode numbers of a folder do not serve for that. On an overlay file system whose layers lie on different disks, as in Docker and on
Colab, a folder gets a new number whenever the kernel has forgotten the old one, while the file system stays mounted. The numbers of a plain file can
change too, at the latest when the container starts again (Documentation/filesystems/overlayfs.rst of the kernel, "Inode properties").
So a mark lies in each folder, an empty file with a random name, and the record of the run holds that name."""
import os
import re
import secrets

MARKER = re.compile(r"\.choose-[0-9a-f]{32}")


def marker():
    return ".choose-" + secrets.token_hex(16)


def sync_folder(folder):
    if os.name == "posix":
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def identity(path):
    """These numbers tell two paths apart at one moment. They are not for a record."""
    s = path.lstat()
    return [s.st_dev, s.st_ino]


def is_mark(path):
    return bool(MARKER.fullmatch(path.name)) and not path.is_symlink() and path.is_file() and not path.stat().st_size


def mark(folder):
    """The name of the mark in this folder. One that lies there already stays: a stop can come between the mark and the record."""
    for path in folder.iterdir():
        if is_mark(path):
            return path.name
    name = marker()
    (folder / name).touch(exist_ok=False)
    sync_folder(folder)
    return name


def is_ours(folder, key):
    """`key` is what the record holds: the name of the mark, or the numbers of the folder in a record of an earlier version."""
    if folder.is_symlink() or not folder.is_dir():
        return False
    return is_mark(folder / key) if isinstance(key, str) else key == identity(folder)


def leave(folder):
    """Remove the folder if nothing is in it, or only its mark. Returns whether it is gone."""
    left = list(folder.iterdir())
    if not all(map(is_mark, left)):
        return False
    for path in left:
        path.unlink()
    folder.rmdir()
    return True
