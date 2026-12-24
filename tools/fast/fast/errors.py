"""The two ways in which a file can end the work before anything is written. The text is shown to the user as it is."""


class Unusable(Exception):
    """The file, an argument or a download can not be used at all."""


class Refused(Exception):
    """A readable file that this tool does not take. The text is one sentence that says why."""


class Differs(Refused):
    """A graph that computes other numbers than the plain decoder; `difference` says how far they are apart."""

    def __init__(self, text, difference):
        super().__init__(text)
        self.difference = difference

    def __reduce__(self):
        # A worker has to send both the sentence and the distance back to the caller.
        return type(self), (str(self), self.difference)
