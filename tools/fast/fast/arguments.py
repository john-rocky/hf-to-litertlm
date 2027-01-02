"""The arguments that several commands have in common."""
import argparse
import difflib
import os
from pathlib import Path

from .line_ends import FORM
from .message_text import FORM as MESSAGES
from .stop_list import FORM as STOPS
from .thought_marks import FORM as THOUGHTS

TEXT = "text.original"
OUTSIDE = "weights.outside"
KEEP_FULL = "activations.fp32"  # no edit: whoever names it has decided that the file goes on asking for 32-bit numbers
CPU_TABLE = "picture_table.cpu"


def above_zero(text):
    if not text.isdigit() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text} is not a number above 0")
    return int(text)


def form_name(text):
    """The name of a form, as the ledger spells it. A slip of the finger ends here, and does not look like a model that this tool can not take."""
    from .forms import load

    if text == "order":
        return text
    place, _, name = text.rpartition(":")
    entries = load()["forms"]
    names = sorted({entry["id"] for entry in entries if entry["status"] != "model"})
    if name not in names and any(entry["id"] == name for entry in entries):
        raise argparse.ArgumentTypeError(f"{name} is a model part and cannot be selected with --form.")
    if name not in names or place not in ("", "prompt", "decode"):
        near = difflib.get_close_matches(name.strip().lower(), names, 1, 0.5)
        raise argparse.ArgumentTypeError(f"there is no form {text!r}; " + (f"did you mean {near[0]}?" if near else f"the forms are {', '.join(names)}"))
    if place:
        if name.startswith("picture_"):
            raise argparse.ArgumentTypeError(f"Give --form {name} without a prefix for the picture encoder.")
        from .inplace import forms_in_place

        if name in ("expert_bias.centred", "head.int4", "gates.joined", "router.with_gate", "gate.one_row", "gate.four_rows") or name in forms_in_place():
            raise argparse.ArgumentTypeError(f"{name} goes into all graphs of a file at once; ask for it without {place}: in front of it")
    return text


def file_form(text):
    if text.endswith(":" + TEXT):
        raise argparse.ArgumentTypeError(f"Give --form {TEXT} without a graph name because it updates the whole file.")
    return text if text in (FORM, STOPS, THOUGHTS, MESSAGES, TEXT, KEEP_FULL, OUTSIDE) else form_name(text)


def keep_full(a):
    """Take KEEP_FULL out of the forms, because no graph changes for it."""
    from .errors import Unusable

    a.keep_full = KEEP_FULL in a.form
    if a.keep_full:
        a.form = [name for name in a.form if name != KEEP_FULL]
        if other := next((name for name in a.form if name.startswith("activations.") or name in (FORM, STOPS, THOUGHTS, MESSAGES, TEXT)), None):
            raise Unusable(f"{KEEP_FULL} keeps the numbers of the graph as they are. Give it without --form {other}.")


def picture_forms(names):
    from .errors import Unusable

    chosen = [s for s in names if s.startswith("picture_")]
    if "picture_parts.few" in chosen and "picture_parts.many" in chosen:
        raise Unusable("Choose either picture_parts.few or picture_parts.many.")
    if "picture_tiles.small" in chosen and "picture_tiles.tiny" in chosen:
        raise Unusable("Choose either picture_tiles.small or picture_tiles.tiny.")
    for form in ("picture_tiles.small", "picture_tiles.tiny"):
        if "picture_parts.few" in chosen and form in chosen:
            raise Unusable(f"Choose either picture_parts.few or {form}.")
    if "picture_numbers.half" in chosen and "picture_numbers.half_accum" in chosen:
        raise Unusable("Choose either picture_numbers.half or picture_numbers.half_accum.")
    if CPU_TABLE in chosen and any(s.rpartition(":")[2] == "input.tokens" for s in names):
        raise Unusable("Choose either picture_table.cpu or input.tokens.")
    return chosen


def add_forms(parser, parse=form_name, finished=False, *, order=True):
    """The arguments that choose how the graph is written."""
    help_text = ("a graph form from fast/forms.json, for example decode:attention.one_operator. "
                 "Use prompt: or decode: in front of it to change only that graph, as in decode:experts.by_rank. May be given more than once. "
                 "Use gates.joined, gate.one_row, gate.four_rows and router.with_gate without a prefix. "
                 "Use experts.awake for long prompts with large expert tables.")
    if order:
        help_text += " Add --form order to arrange GPU operations last and show step counts. It is off by default."
    if finished:
        help_text += f" Use {FORM} alone to fix line ends without changing the graph."
        help_text += f" Use {THOUGHTS} alone to separate thoughts at different strengths of thinking."
        help_text += f" Use {STOPS} alone to keep the last mark of a reply without changing the graph."
        help_text += f" Use {MESSAGES} alone to mend a chat template that loses the text of a message."
        help_text += f" Use {OUTSIDE} alone to put the matrices of picture and sound graphs into sections of their own."
        help_text += f" Use {TEXT} alone with --original MODEL to update the chat settings and tokenizer."
        help_text += f" Use {KEEP_FULL} for a file that has to go on asking a GPU for 32-bit numbers."
    parser.add_argument("--form", type=file_form if finished else parse, action="append", default=[], metavar="NAME", help=help_text)
    parser.add_argument("--path", choices=("webgpu", "metal", "opencl", "cpu"),
                        help="make the file for one way of computing. The released runtime uses webgpu on a Mac, on Windows and on Linux, and opencl on Android. "
                             "For cpu the language model can use two products for attention. A draft model can still use one attention operator. "
                             "That can make LiteRT-LM choose a different CPU library for the whole decoder.")
    parser.add_argument("--runtime", metavar="VERSION", help="make the file for this version of LiteRT-LM, for example 0.21.0")
    parser.add_argument("--why", action="store_true", help="give the reason for each chosen form, with its timing, and what has not been timed")


def add_in_place(parser):
    parser.add_argument("--in-place", action="store_true", help="apply supported edits to the existing graphs without rebuilding the decoder")


class NamedOption(argparse.Action):
    """Remember explicit choices even when they match the default."""

    def __call__(self, parser, namespace, value, option=None):
        setattr(namespace, self.dest, value)
        setattr(namespace, self.dest + "_named", True)


def add_threads(parser, used="the rounding and the test"):
    parser.add_argument("--threads", type=above_zero, default=min(8, os.cpu_count() or 1), metavar="N", help=f"CPU threads for {used} (default %(default)s)")


def add_past(parser, finished=False):
    help_text = ("prompt (default) keeps the original cache behavior. With author, LiteRT-LM 0.21.0 reads each affected turn again "
                 "to remove the empty thought from history. Use for short text chats with channel filtering enabled.")
    if finished:
        help_text += f" Give --past author alone to change the chat metadata of a recognized file, or either choice with --form {TEXT}."
    parser.add_argument("--past", choices=("author", "prompt"), default=None if finished else "prompt", help=help_text)


def add_original(parser, writes=True):
    parser.set_defaults(change=None)
    help_text = "original checkpoint folder or repository for --form head.int4"
    if writes:
        help_text += f", or a folder or owner/model[@REVISION] for --form {TEXT} (only settings, template and tokenizer)"
    parser.add_argument("--original", metavar="PATH", help=help_text)
    if writes:
        add_past(parser, finished=True)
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
    p.add_argument("--rounding", choices=("plain", "text"), default="plain", action=NamedOption,
                   help=f"plain rounds from weight values alone. Text works at 4 bits and also at 8 bits for LFM experts and Qwen3 Next. It uses {TEXT} (up to {MOST} with --text, {MANY:,} for a model with "
                        "experts except Flint and Bailing) to reduce error in projection "
                        "products. Text is on trial: it can lose right answers on tasks unlike its text, so compare both files on your own questions.")
    p.add_argument("--text", type=Path, metavar="FILE",
                   help="with --rounding text, your own talks in place of the ones that come with the tool: a JSON list of [question, answer], the kinds mixed, up to "
                        f"{MOST * LONG:,} tokens, or {MANY * LONG:,} for a model with experts except Flint and Bailing. Take the "
                        "languages and the kinds of text that the file will be used for: what the text does not hold can lose the most. "
                        "sample_text_ko_ar.json, beside this tool's code in fast/, is the tool's own text with 42 talks in Korean and Arabic between them")
    p.add_argument("--spread", action="store_true",
                   help="with --rounding text: spread the few large numbers of the hidden state over all of them first. Before the rounding the scores stay the same. Most "
                        "matrices of a layer then get one scale a row: q, k, v, gate and up. The two others, o and down, get what --scales fit would give them; with "
                        "--scales, all get what it says. A model that shares its token table with the output or normalizes between passes gets a small 8-bit matrix more. "
                        "Not for models with a norm behind the attention or the feed-forward part (Olmo 2 and 3, LFM 3)")
    p.add_argument("--scales", metavar="WORD[,ROLE:N...]",
                   help="with --bits 4, weights per scale (default 32, more if the scales exceed the graph limit). With --rounding text the default is 128, or fit for models with experts, and fewer where needed. "
                        "fit chooses 128, 64 or 32 for each dense matrix for a large Mac GPU. row takes one 32-bit scale a row, mixed takes 32 for dense gate and up. "
                        "Both need --rounding text. With plain rounding, fit uses a block that divides both expert widths. With text, fit, row and mixed "
                        "take one 16-bit scale a row for experts unless a layer needs finer scales. Add exceptions such as row,down:32. Use 128, 64, 32 or row for a role. A number must divide every "
                        "affected width. An exception applies to every role in its matrix. A role with row needs --rounding text. Use --output-scales for head and embed.")
    p.add_argument("--output-scales", choices=("128", "64", "32", "row"),
                   help="with --bits 4, how many weights share one scale in the output matrix and in a 4-bit token table (default 32, more if the default layer scales cannot fit even at 128). More make the "
                        "file about one percent smaller and round these matrices more coarsely. row: one 32-bit scale a row, which needs --rounding text")
    p.add_argument("--output-bits", type=int, choices=(4, 8),
                   help="with --bits 4, override the output matrix choice from a short sample (8 by default for Qwen 3.5). 8 bits read more bytes per reply token "
                        "but can save space by sharing an 8-bit token table")
    p.add_argument("--long-outputs", type=int, choices=(4, 8),
                   help="with --bits 4, bits of the few matrices that write a vector at least 4 times as long as the hidden state that a later layer reads at the same token "
                        "(default 8 for models with Mamba-2 layers, else 4). The original reads the beginnings of 16 conversations to find them. In a model with Mamba-2 "
                        "layers, 4 bits in one such matrix can cost the texts more than in all others together")
    p.add_argument("--table", type=int, choices=(8, 4),
                   help="bits of the token table (default 8). With --rounding text it starts at the initial output width. A separate table keeps that width "
                        "if the sample changes the output, and defaults to 8 with --output-scales row without --spread. On tied weights --table 4 requires a 4-bit output")
    p.add_argument("--passes", type=int, help="visits to the recurrent layers of dory2 (default 2)")
    p.add_argument("--context", type=context_length, metavar="N",
                   help=f"room for this many tokens of prompt and answer, a multiple of 4 (default {hf_config.CONTEXT}; a little less where that is also a size of the model, "
                        f"and less if the model was made for less). With `open` the app that opens the file chooses, up to {hf_config.CONTEXT}, "
                        "or up to N with `open:N` where N is a positive multiple of 256")
    p.add_argument("--template", type=Path, metavar="FILE", help="a chat template to use in place of the author's. `plain` gives the model your text as it is, for a model that only goes on with a text")
    add_past(p)
    p.add_argument("--type", choices=metadata.TYPES, default=metadata.TYPES[0], action=NamedOption,
                   help="the model's type as the runtime calls it. With a name other than generic_model, the runtime may let a GPU round the inputs of the matrices with one "
                        "scale a row to 8 bits while it reads a prompt, to save time at the risk of worse answers: time both files on your GPU, and ask both the same "
                        "questions. It then also reads the calls of tools as it does for that family. For Qwen3, Qwen2.5 and MiniCPM5 and models made from them")


def context_length(text):
    """A fixed length, or a request to let the app choose."""
    from .given import Open

    if text == "open":
        return Open()
    try:
        if not text.startswith("open:"):
            return int(text)
        most = int(text[5:])
        if most > 0 and most % 256 == 0:
            return Open(most)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Give a number, open, or open:N where N is a positive multiple of 256.")


def add_open_context(parser):
    parser.add_argument("--context", choices=("open",), help="let the app that opens the file choose the room for prompt and answer, up to the room of OLD, which has to be a multiple of 256. "
                                                             "A shorter one takes less memory. On a CPU, a file with the form of --path cpu also replies faster with it")


def choose_forms(text):
    names = [s.strip() for s in text.split(",")]
    if len(names) > 3 or len(set(names)) != len(names) or set(names) - {"row", "down", "fit"}:
        raise argparse.ArgumentTypeError("name up to three different forms from row,down,fit")
    return names


def run_choose(a):
    from .choosing import run
    from .errors import Unusable

    if vars(a).keys() & {"phone", "phone_program", "adb"}:
        if not (getattr(a, "from_folder", False) and getattr(a, "phone", "") and hasattr(a, "phone_program")):
            raise Unusable("Give --phone SERIAL and --phone-program PATH together with --from-folder, adding --adb PATH if needed.")
    return run(a)


def add_choose_command(parsers):
    from .pieces import names

    p = parsers.add_parser("choose", help="choose a checked 4-bit file", formatter_class=argparse.RawDescriptionHelpFormatter,
                           usage="%(prog)s [-h] MODEL NEW [options]\n"
                                 "       %(prog)s MODEL FOLDER --for-another-gpu [options]\n"
                                 "       %(prog)s --from-folder FOLDER NEW [--threads N] [--json REPORT]\n"
                                 "                     [--phone SERIAL --phone-program PATH [--adb PATH]]\n"
                                 "       %(prog)s --same-weights OLD NEW [--threads N] [--json REPORT]",
                           description="""choose MODEL NEW
  Write a careful 4-bit file and keep the first useful form that clears
  both comparisons, or the careful file. NEW is a new .litertlm file.
  Allow the download and three files. Repeat to resume with NEW.work.
  Also allow space for rejected files with --keep-all.

choose MODEL FOLDER --for-another-gpu
  On a GPU, save the careful file and all forms that clear both checks
  in a new or empty FOLDER, without timing. Allow the download and up to
  nine files for three forms. Repeat to resume with FOLDER.work.
  Keep --work separate and put any --json report outside FOLDER.

choose --from-folder FOLDER NEW
  Give the copied FOLDER with forms.json and a new .litertlm name for NEW.
  This GPU checks and times the files. Of the forms that pass, keep the
  one with the fastest median reply rate. If none passes, keep careful.
  Allow one extra file for delivery.
  Repeat to resume. NEW.work stays until NEW and any report are in place.
  Use --threads and --json if needed. To time on an Android phone, add
  --phone SERIAL --phone-program PATH and, if needed, --adb PATH.

choose --same-weights OLD NEW
  OLD is a finished .litertlm file. Write NEW only for faster replies
  with the same weights. No checkpoint is needed. Allow up to three
  temporary files beside NEW. After a stop it starts from the beginning.
  The GPU checks short texts and longer ones past 512 and 2,048 tokens
  where they fit. Only --threads and --json apply here.

MODEL is a checkpoint folder or owner/model[@REVISION]. Both builds write
only the text model. Each chooses its output matrix width as model does.
If plain rounding loses answers, rounding again by text takes longer.""")
    p.add_argument("model", metavar="MODEL, OLD or FOLDER")
    p.add_argument("new", type=Path, metavar="NEW or FOLDER")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--same-weights", action="store_true", default=argparse.SUPPRESS, help="time the ways to write reply attention on this GPU")
    modes.add_argument("--for-another-gpu", action="store_true", default=argparse.SUPPRESS, help="count on this GPU")
    modes.add_argument("--from-folder", action="store_true", default=argparse.SUPPRESS, help="time on this GPU")
    p.add_argument("--phone", metavar="SERIAL", default=argparse.SUPPRESS, help="with --from-folder: time on this Android phone")
    p.add_argument("--phone-program", type=Path, metavar="PATH", default=argparse.SUPPRESS, help="the folder with LiteRT-LM's program for that phone")
    p.add_argument("--adb", metavar="PATH", default=argparse.SUPPRESS, help="the adb to use with --phone")
    p.add_argument("--kv-cache", choices=("int8",), help="store keys and values in 8 bits in every file built by choose. "
                   "The trusted file given with --from stays as it is. Needs LiteRT-LM 0.21.0 or later")
    p.add_argument("--from", "--fr", "--fro", dest="old", type=Path, metavar="OLD", help="use this trusted .litertlm file as the yardstick and fallback")
    p.add_argument("--work", type=Path, metavar="FOLDER", help="empty or matching work folder instead of NEW.work or FOLDER.work")
    p.add_argument("--forms", "--fo", "--for", type=choose_forms, metavar="LIST", help="try row,down,fit in your order. down uses row,down:32. CPU tries fit first")
    p.add_argument("--original-side", action="store_true", default=argparse.SUPPRESS,
                   help="also ask the original on a PyTorch GPU and warn if the careful file repeats itself more often")
    p.add_argument("--kinds", type=names, metavar="LIST", help="kinds of text (en,fr,python) or question sets (sums,only,copies,problems,long), separated by commas. Omit either list to use its defaults")
    p.add_argument("--cpu", action="store_true", help="write for a CPU and use it throughout, with the same comparisons")
    add_threads(p, "writing, timing, reading and asking")
    p.add_argument("--first", type=above_zero, metavar="N", help="ask the first N per set only. A partial run can reject a form but cannot select it")
    p.add_argument("--think", action="store_true", help="ask with thinking on and room for up to 3000 tokens per answer")
    p.add_argument("--hours", type=float, metavar="H", help="skip light forms estimated to exceed H hours of work including earlier steps")
    p.add_argument("--keep-all", action="store_true", help="keep rejected files in the work folder too")
    p.add_argument("--json", type=Path, metavar="REPORT", help="write the decision, measurements and reasons to a new file")
    p.set_defaults(run=run_choose)
