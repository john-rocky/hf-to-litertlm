"""Three notes in the header of a new file that say how it was made. `litert-lm-peek` prints them.

made_by    this tool: its version, and the first digits of a SHA-256 over all of its files
made_from  the old file with its SHA-256, or the model on Hugging Face with its revision
made_with  the words of the command that decide what the new file holds

A folder has no name that others could look up, so a file that was made from one says no more than that. Paths of this machine are left out.
"""
import os
import platform

from .loops import running
from .pack import MADE, digest_of
from .report import tool


def notes(made_from, *words):
    mine = tool()
    return dict(zip(MADE, (f"hf-to-litertlm/tools/fast {mine['version']}, sha256 {mine['sha256'][:12]}", made_from, " ".join(map(str, words)))))


def of_a_file(a, sha256):
    """For the command `file`."""
    words = ["file", *(["--in-place"] if a.in_place else []), *choices(a)]
    if a.original:
        words += ["--original", "FOLDER" if os.path.isdir(a.original) else a.original]
    if a.keep_table:
        words.append("--keep-table")
    return notes(f"{os.path.basename(a.old)}, sha256 {sha256}", *words)


def of_a_model(a, source):
    """For the command `model`, before its plan settles the scales matrix by matrix."""
    words = ["model", "--bits", a.bits]
    if a.bits == 4:
        scales = ["--spread"] if a.scales == "spread" else [*(["--spread"] if a.spread else []), "--scales", a.scales]
        words += ["--rounding", a.rounding, *scales, *(["--output-scales", a.output_scales] if a.output_scales else []), "--output-bits", a.output_bits, "--table", a.table]
        if a.rounding == "text":  # which loops added the sums has a say in what the file holds
            words += ["--loops", running()] if running() else [f"(on {platform.machine()})"]
    if a.context:
        words += ["--context", a.context]
    if a.type != "generic_model":
        words += ["--type", a.type]
    for name in ("text", "template"):
        if path := getattr(a, name):
            words += [f"--{name}", f"FILE (sha256 {digest_of(path)})"]
    return notes(f"{source.name}@{source.revision}" if source.revision else "a folder", *words, *choices(a))


def choices(a):
    """The words that both commands know."""
    return [word for name in a.form for word in ("--form", name)] + [word for name in ("path", "runtime") if getattr(a, name) for word in (f"--{name}", getattr(a, name))]
