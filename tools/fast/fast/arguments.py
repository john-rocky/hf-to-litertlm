"""The arguments that several commands have in common."""
import argparse
import difflib
import os


def above_zero(text):
    if not text.isdigit() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text} is not a number above 0")
    return int(text)


def form_name(text):
    """The name of a form, as the ledger spells it. A slip of the finger ends here, and does not look like a model that this tool can not take."""
    from .forms import load

    place, _, name = text.rpartition(":")
    entries = load()["forms"]
    names = sorted({entry["id"] for entry in entries if entry["status"] != "model"})
    if name not in names and any(entry["id"] == name for entry in entries):
        raise argparse.ArgumentTypeError(f"{name} is a model part and cannot be selected with --form.")
    if name not in names or place not in ("", "prompt", "decode"):
        near = difflib.get_close_matches(name.strip().lower(), names, 1, 0.5)
        raise argparse.ArgumentTypeError(f"there is no form {text!r}; " + (f"did you mean {near[0]}?" if near else f"the forms are {', '.join(names)}"))
    if place:
        from .inplace import forms_in_place

        if name == "head.int4" or name in forms_in_place():
            raise argparse.ArgumentTypeError(f"{name} goes into all graphs of a file at once; ask for it without {place}: in front of it")
    return text


def add_forms(parser):
    """The arguments that choose how the graph is written."""
    parser.add_argument("--form", type=form_name, action="append", default=[], metavar="NAME", help="a form other than the default, by its name in fast/forms.json, for example attention.one_operator; with prompt: or decode: in front of it only there; may be given more than once")
    parser.add_argument("--path", choices=("webgpu", "metal", "opencl", "cpu"), help="make the file for one way of computing. The released runtime uses webgpu on a Mac, on Windows and on Linux, and opencl on Android; for cpu the attention is written as two products in every graph")
    parser.add_argument("--runtime", metavar="VERSION", help="make the file for this version of LiteRT-LM, for example 0.21.0")
    parser.add_argument("--why", action="store_true", help="give the reason for each chosen form, with its timing, and what has not been timed")


def add_in_place(parser):
    parser.add_argument("--in-place", action="store_true", help="apply supported edits to the existing graphs without rebuilding the decoder")


def add_threads(parser, used="the rounding and the test"):
    parser.add_argument("--threads", type=above_zero, default=min(8, os.cpu_count() or 1), metavar="N", help=f"threads of the processor for {used}; default here: %(default)s")


def add_original(parser, writes=True):
    parser.set_defaults(change=None)
    parser.add_argument("--original", metavar="PATH", help="original checkpoint folder or repository for --form head.int4")
    if writes:
        parser.add_argument("--keep-table", action="store_true", help="with --form head.int4: a token table that shares its numbers with the output matrix keeps them, and the file holds both")
