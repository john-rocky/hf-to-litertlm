"""The command `litertlm-fast`: fast.py as a package (see pyproject.toml). In a clone of the repository nothing uses this file."""
import runpy
import sys
from pathlib import Path

ADDRESS = "git+https://github.com/john-rocky/hf-to-litertlm#subdirectory=tools/fast"
# As fast.py calls itself in what it prints, and what that is here. PyTorch is not in the package.
NAMES = {"uv run --with torch fast.py ": f'uvx --with torch --from "{ADDRESS}" litertlm-fast ',
         "uv run fast.py ": "litertlm-fast ", "python fast.py ": "litertlm-fast ", "fast.py ": "litertlm-fast "}


class Renamed:
    """A stream that calls the tool by the name under which it was installed, so that a printed command can be pasted."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        written = len(text)
        for name, here in NAMES.items():
            text = text.replace(name, here)
        self._stream.write(text)
        return written

    def __getattr__(self, name):
        return getattr(self._stream, name)


def main():
    folder = Path(__file__).resolve().parent
    sys.argv[0] = str(folder / "fast.py")
    sys.path.insert(0, str(folder))
    sys.stdout, sys.stderr = Renamed(sys.stdout), Renamed(sys.stderr)
    runpy.run_path(sys.argv[0], run_name="__main__")
