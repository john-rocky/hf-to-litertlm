"""The two ways in which a file can end the work before anything is written. The text is shown to the user as it is."""
import errno

# A machine that has no more to give: the number of the error, its name and the words of the system.
QUOTA = getattr(errno, "EDQUOT", -1)
RESOURCES = (
    (errno.ENOSPC, "ENOSPC", "no space left on device"), (QUOTA, "EDQUOT", "disk quota exceeded"),
    (errno.EMFILE, "EMFILE", "too many open files"), (errno.ENFILE, "ENFILE", "file table overflow"),
    (errno.EIO, "EIO", "input/output error"),
)


class Unusable(Exception):
    """The file, an argument or a download can not be used at all."""


class Refused(Exception):
    """A readable file that this tool does not take. The text is one sentence that says why."""


class TemplateError(Exception):
    """The author's template refuses this conversation or has a syntax error."""


class Refusal(TemplateError):
    """The template itself calls raise_exception."""


class Differs(Refused):
    """A graph that computes other numbers than the plain decoder; `difference` says how far they are apart."""

    def __init__(self, text, difference):
        super().__init__(text)
        self.difference = difference

    def __reduce__(self):
        # A worker has to send both the sentence and the distance back to the caller.
        return type(self), (str(self), self.difference)
