"""The names of a new file that has not passed its test. They end like its own name: the runtime opens only what ends with .litertlm."""
import os

WAITING, FAILED = ".unchecked", ".failed"


def waiting_name(new):
    """While nobody knows yet whether the file is right."""
    return _marked(new, WAITING)


def failed_name(new):
    """When a check has failed."""
    return _marked(new, FAILED)


def _marked(new, mark):
    root, end = os.path.splitext(str(new))
    return f"{root}{mark}{end}"
