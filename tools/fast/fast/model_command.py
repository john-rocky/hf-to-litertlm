"""Options for building a model from a checkpoint."""
import argparse
from pathlib import Path

from . import pictures, precision, prompt_lengths, second_file
from .errors import Unusable
from .arguments import add_forms, add_model_options, add_threads
from .check import NO_GPU, NO_SUMS
from .loops import add_loops


class ModelHelp(argparse.HelpFormatter):
    def _split_lines(self, text, width):
        wrap = super()._split_lines
        return [part for line in text.splitlines() for part in wrap(line, width)]


def add_model_command(parsers):
    from .model import __doc__ as description, run

    p = parsers.add_parser("model", help="write a file from the original model", description=description.splitlines()[0],
                           formatter_class=ModelHelp)
    add_model_options(p)
    p.add_argument("--one-question", action="store_true", help="take one question per conversation, for a guard or a translator")
    p.add_argument("--example", type=Path, metavar="FILE", help="test the chat template with one user message from this UTF-8 text file")
    p.add_argument("--kinds", default=argparse.SUPPRESS, help="with automatic 4-bit selection, kinds of text or question sets as for choose")
    p.add_argument("--quick", action="store_true", help="with --bits 4 and no form named, skip selection for the main file and write the careful form. "
                   "Drafts are still tried unless you give --no-draft-file. Selection compares answers if the 8-bit file can run on this GPU. "
                   "You get that file only if the comparison shows a loss and no 4-bit form passes")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                   help="read and round by text on this device. auto (default) takes a GPU that PyTorch can use, else the processor. "
                   "For a GPU add --with torch to uv run. After a stop the same command goes on from NEW.litertlm.layers")
    p.add_argument("--room", type=float, metavar="GB", help="limit device memory for text rounding in decimal GB. Read fewer pieces at once to fit")
    p.add_argument("--torch-cpu", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--kv-cache", choices=("int8",), help="store the conversation's keys and values in 8 bits for long chats or little memory. "
                   "Reads sample text even with plain rounding. Answers can change. Needs LiteRT-LM 0.21.0 or later. "
                   "Use full attention without experts, split caches, learned scores, pictures, drafts or --layers-from")
    p.add_argument("--layers-from", type=Path, metavar="OLD.litertlm",
                   help="reuse layers from a file built by model with the same checkpoint, rounding and calibration tokens. For a folder the checkpoint digest must match")
    pictures.options(p)
    p.add_argument("--media", type=Path, metavar="PARTS",
                   help="a JSON file that names finished graphs for pictures and sound, which go into the new file, and says how the chat speaks of them (fast/media.py)")
    p.add_argument("--json", type=Path, metavar="REPORT", help="write a report for programs into this new file")
    p.add_argument("--no-command", action="store_true", help="omit the command line from JSON. Other fields can still contain names and paths")
    p.add_argument("--no-test", action="store_true", help="do not run the released runtime on the new file")
    p.add_argument("--no-gpu", action="store_true", help=NO_GPU)
    second_file.add_option(p)
    p.add_argument("--no-sums", action="store_true", help=NO_SUMS)
    p.add_argument("--sums-first", action="store_true", help=argparse.SUPPRESS)  # these two are for choose
    p.add_argument("--original-side", type=Path, help=argparse.SUPPRESS)
    add_forms(p)
    prompt_lengths.add_to(p)
    add_threads(p)
    add_loops(p)
    p.set_defaults(run=run)


def check_precision(switches):
    for switch in switches:
        if form := precision.requested([switch]):
            if form == precision.FORM:
                advice = "Leave the form out. A GPU then uses 16-bit activations, except where a model needs 32 bits. "
                advice += f"With room for more than {precision.LONG:,} tokens, it adds up in 32 bits."
            else:
                advice = f"For 32-bit sums, run model without the form first. Then run file NEW NEW2 --form {form} --gpu. "
                advice += f"With room for more than {precision.LONG:,} tokens, model asks for them itself."
            raise Unusable(f"model cannot change activation precision. {advice}")
