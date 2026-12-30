"""The arguments that several commands have in common."""
import argparse
import difflib
import os
from pathlib import Path

from .line_ends import FORM

TEXT = "text.original"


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


def file_form(text):
    if text.endswith(":" + TEXT):
        raise argparse.ArgumentTypeError(f"Give --form {TEXT} without a graph name because it updates the whole file.")
    return text if text in (FORM, TEXT) else form_name(text)


def add_forms(parser, parse=form_name, finished=False):
    """The arguments that choose how the graph is written."""
    help_text = ("a graph form from fast/forms.json, for example attention.one_operator. "
                 "Use prompt: or decode: in front of it to change only that graph. May be given more than once.")
    if finished:
        help_text += f" Use {FORM} alone to fix line ends without changing the graph."
        help_text += f" Use {TEXT} alone with --original MODEL to update the chat settings and tokenizer."
    parser.add_argument("--form", type=file_form if finished else parse, action="append", default=[], metavar="NAME", help=help_text)
    parser.add_argument("--path", choices=("webgpu", "metal", "opencl", "cpu"), help="make the file for one way of computing. The released runtime uses webgpu on a Mac, on Windows and on Linux, and opencl on Android. "
                        "For cpu the language model can use two products for attention. A draft model can still use one attention operator. "
                        "That can make LiteRT-LM choose a different CPU library for the whole decoder.")
    parser.add_argument("--runtime", metavar="VERSION", help="make the file for this version of LiteRT-LM, for example 0.21.0")
    parser.add_argument("--why", action="store_true", help="give the reason for each chosen form, with its timing, and what has not been timed")


def add_in_place(parser):
    parser.add_argument("--in-place", action="store_true", help="apply supported edits to the existing graphs without rebuilding the decoder")


def add_threads(parser, used="the rounding and the test"):
    parser.add_argument("--threads", type=above_zero, default=min(8, os.cpu_count() or 1), metavar="N", help=f"CPU threads for {used} (default %(default)s)")


def add_original(parser, writes=True):
    parser.set_defaults(change=None)
    help_text = "original checkpoint folder or repository for --form head.int4"
    if writes:
        help_text += f", or a folder or owner/model[@REVISION] for --form {TEXT} (only settings, template and tokenizer)"
    parser.add_argument("--original", metavar="PATH", help=help_text)
    if writes:
        parser.add_argument("--keep-table", action="store_true", help="with --form head.int4: a token table that shares its numbers with the output matrix keeps them, and the file holds both")
        parser.add_argument("--template", type=Path, metavar="FILE", help=f"with --form {TEXT}: a chat template to use in place of the author's")
