"""The names of a new file that has not passed its test. They end like its own name: the runtime opens only what ends with .litertlm."""
import os
import shlex

WAITING, FAILED = ".unchecked", ".failed"


def test_command(old, new, original=None, *, gpu=False):
    """Build a shell command to test the two files."""
    words = ["python", "fast.py", "test"]
    if original is not None:
        words.extend(("--form", "head.int4", "--original", shlex.quote(str(original))))
    words.extend((shlex.quote(str(old)), shlex.quote(str(new))))
    if gpu:
        words.append("--gpu")
    return " ".join(words)


def waiting_name(new):
    """While nobody knows yet whether the file is right."""
    return _marked(new, WAITING)


def failed_name(new):
    """When a check has failed."""
    return _marked(new, FAILED)


def _marked(new, mark):
    root, end = os.path.splitext(str(new))
    return f"{root}{mark}{end}"
