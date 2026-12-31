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
    parser.add_argument("--path", choices=("webgpu", "metal", "opencl", "cpu"),
                        help="make the file for one way of computing. The released runtime uses webgpu on a Mac, on Windows and on Linux, and opencl on Android. "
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


def add_model_options(p):
    from pathlib import Path

    from . import hf_config, metadata
    from .text_inputs import LONG, MANY, MOST, TEXT

    p.add_argument("model",
                   help="a folder with config.json and safetensors files, or a name on Hugging Face: owner/model for the newest revision, owner/model@REVISION for another")
    p.add_argument("new", type=Path, help="the file to write; its name ends with .litertlm")
    p.add_argument("--bits", type=int, choices=(4, 8), required=True, help="4: smaller and faster; 8: closer to the original")
    p.add_argument("--rounding", choices=("plain", "text"), default="plain",
                   help=f"with --bits 4: plain, the default, rounds from weight values alone; text uses {TEXT} (up to {MOST} with --text, {MANY:,} for a model with "
                        "experts) to reduce error in projection "
                        "products. Text is on trial: it can lose right answers on tasks unlike its text, so compare both files on your own questions.")
    p.add_argument("--text", type=Path, metavar="FILE",
                   help="with --rounding text, your own talks in place of the ones that come with the tool: a JSON list of [question, answer], the kinds mixed, up to "
                        f"{MOST * LONG:,} tokens, or {MANY * LONG:,} for a model with experts, where each expert learns from the tokens that choose it alone. Take the "
                        "languages and the kinds of text that the file will be used for: what the text does not hold can lose the most. "
                        "sample_text_ko_ar.json, beside this tool's code in fast/, is the tool's own text with 42 talks in Korean and Arabic between them")
    p.add_argument("--spread", action="store_true",
                   help="with --rounding text: spread the few large numbers of the hidden state over all of them first. Before the rounding the scores stay the same. Most "
                        "matrices of a layer then get one scale a row: q, k, v, gate and up. The two others, o and down, get what --scales fit would give them; with "
                        "--scales, all get what it says. A model that shares its token table with the output or normalizes between passes gets a small 8-bit matrix more. "
                        "Not for models with a norm behind the attention or the feed-forward part (Olmo 2 and 3, LFM 3)")
    p.add_argument("--scales", metavar="WORD[,ROLE:N...]",
                   help="with --bits 4, weights per scale (default 32). With --rounding text the default is 128, or fit for models with experts, and fewer where needed. "
                        "fit chooses 128, 64 or 32 for each dense matrix for a large Mac GPU. row takes one 32-bit scale a row, mixed takes 32 for dense gate and up. "
                        "Both need --rounding text. With plain rounding, fit uses a block that divides both expert widths. With text, fit, row and mixed "
                        "take one 16-bit scale a row for experts. Add exceptions such as row,down:32. Use 128, 64, 32 or row for a role. A number must divide every "
                        "affected width. An exception applies to every role in its matrix. A role with row needs --rounding text. Use --output-scales for head and embed.")
    p.add_argument("--output-scales", choices=("128", "64", "32", "row"),
                   help="with --bits 4, how many weights share one scale in the output matrix and in a 4-bit token table (default 32, whatever --scales says). More make the "
                        "file about one percent smaller and round these matrices more coarsely. row: one 32-bit scale a row, which needs --rounding text")
    p.add_argument("--output-bits", type=int, choices=(4, 8),
                   help="with --bits 4, bits of the output matrix (default 4, and 8 for Qwen 3.5, as in the files that are published for that family). 8 make a larger file, "
                        "and each token of a reply takes longer")
    p.add_argument("--long-outputs", type=int, choices=(4, 8),
                   help="with --bits 4, bits of the few matrices that write a vector at least 4 times as long as the hidden state that a later layer reads at the same token "
                        "(default 8 for models with Mamba-2 layers, else 4). The original reads the beginnings of 16 conversations to find them. In a model with Mamba-2 "
                        "layers, 4 bits in one such matrix can cost the texts more than in all others together")
    p.add_argument("--table", type=int, choices=(8, 4),
                   help="bits of the token table (default 8, and 4 with --rounding text where the output matrix has 4 bits, unless it is a matrix of its own that "
                        "--output-scales row would give one scale a row without --spread); 4 shares the output matrix if the original ties them")
    p.add_argument("--passes", type=int, help="visits to the recurrent layers of dory2 (default 2)")
    p.add_argument("--context", type=int,
                   help=f"room for this many tokens of prompt and answer, a multiple of 4 (default {hf_config.CONTEXT}; a little less where that is also a size of the model, "
                        "and less if the model was made for less)")
    p.add_argument("--template", type=Path, help="a chat template to use in place of the author's")
    p.add_argument("--type", choices=metadata.TYPES, default=metadata.TYPES[0],
                   help="the model's type as the runtime calls it. With a name other than generic_model, the runtime may let a GPU round the inputs of the matrices with one "
                        "scale a row to 8 bits while it reads a prompt, to save time at the risk of worse answers: time both files on your GPU, and ask both the same "
                        "questions. It then also reads the calls of tools as it does for that family. For Qwen3, Qwen2.5 and MiniCPM5 and models made from them")


def choose_forms(text):
    names = [s.strip() for s in text.split(",")]
    if len(names) > 3 or len(set(names)) != len(names) or set(names) - {"row", "down", "fit"}:
        raise argparse.ArgumentTypeError("name up to three different forms from row,down,fit")
    return names


def add_choose_command(parsers):
    from .choosing import run
    from .pieces import names

    p = parsers.add_parser("choose", help="choose a checked 4-bit file", description=(
        "Write a careful 4-bit file, then take the first lighter form worth keeping that clears both comparisons. "
        "Where plain rounding loses answers, the careful file is rounded again by reading text, which takes longer. "
        "If none clears, deliver the careful file. Run the same command to continue after a stop. Allow space for the download and three files."))
    p.add_argument("model", metavar="MODEL", help="original checkpoint folder or owner/model[@REVISION]")
    p.add_argument("new", type=Path, metavar="NEW", help="a new .litertlm file")
    p.add_argument("--kv-cache", choices=("int8",), help="store keys and values in 8 bits in every file built by choose. "
                   "The trusted file given with --from stays as it is. Needs LiteRT-LM 0.21.0 or later")
    p.add_argument("--from", dest="old", type=Path, metavar="OLD", help="use this trusted .litertlm file as the yardstick and fallback")
    p.add_argument("--work", type=Path, metavar="FOLDER", help="empty or matching work folder (default NEW.work)")
    p.add_argument("--forms", type=choose_forms, metavar="LIST", help="try row,down,fit in your order. down uses row,down:32. CPU tries fit first")
    p.add_argument("--kinds", type=names, metavar="LIST", help="comma-separated kinds for pieces, such as en,fr,python (default as for pieces)")
    p.add_argument("--cpu", action="store_true", help="write for a CPU and use it throughout, with the same comparisons")
    add_threads(p, "writing, timing, reading and asking")
    p.add_argument("--first", type=above_zero, metavar="N", help="ask the first N per set only. A partial run can reject a form but cannot select it")
    p.add_argument("--think", action="store_true", help="ask with thinking on and room for up to 3000 tokens per answer")
    p.add_argument("--hours", type=float, metavar="H", help="skip light forms estimated to exceed H hours of work including earlier steps")
    p.add_argument("--keep-all", action="store_true", help="keep rejected files in the work folder too")
    p.add_argument("--json", type=Path, metavar="REPORT", help="write the decision, measurements and reasons to a new file")
    p.set_defaults(run=run)
