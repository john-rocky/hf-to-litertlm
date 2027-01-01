"""Options and follow-up commands for speculative decoding."""
import argparse

from . import draft_settings
from .arguments import above_zero, add_forms, add_threads, form_name
from .drafted import MOST
from .next_steps import quoted, runtime


def draft_form(name):
    if name == "order":
        raise argparse.ArgumentTypeError("Run file --form order on the result of draft.")
    if name.rpartition(":")[2] == "head.int4":
        raise argparse.ArgumentTypeError("Use file --form head.int4 --original MODEL before draft.")
    name = form_name(name)
    if name.startswith("picture_"):
        raise argparse.ArgumentTypeError(f"Use model --pictures --form {name} before draft. Draft copies the picture graphs.")
    return name


def add_draft_command(parsers):
    from .check import add_gpu_options
    from .drafting import DRAFTS, __doc__ as description, run

    p = parsers.add_parser("draft", help="copy earlier text or add DSpark, DFlash, DFlash 2 or a Qwen 3.5 look-ahead layer for speculative decoding", description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", metavar="OLD", help="the .litertlm file, kept unchanged")
    p.add_argument("drafter", metavar="DRAFTER", help="auto to search Hugging Face, copy for prompt lookup, or a draft model for this language model. Give a folder or owner/model[@revision]. Use ./auto for a folder called auto or owner/auto for a repository")
    p.add_argument("new", metavar="NEW", nargs="?", help="the new .litertlm file to write. Omit only with auto to list drafts without writing a file")
    p.add_argument("--mask-token", type=int, metavar="N", help="supply a missing mask_token_id from the maker's GGUF metadata or config.json for this draft model. Do not infer it from the target's padding token")
    p.add_argument("--drafts", action=draft_settings.DraftCount, type=above_zero, metavar="N", help=f"tokens to draft for each pass, 1 to {MOST}, up to 8 for LFM2 with experts, up to 7 for Inkling and Spark DSpark, or up to 15 for copy without linear attention or short convolutions. Default 3 for copy, 7 for Inkling, 5 for other DFlash 2, 3 for a look-ahead layer, {DRAFTS} otherwise")
    p.add_argument("--inkling-embedding-norm", action="store_true", help="apply Inkling's embedding norm to the draft anchor and mask rows before scaling")
    p.add_argument("--original", dest="author", metavar="MODEL", help="the language model as its author published it, a folder or a name on Hugging Face. The command says when it needs that")
    p.add_argument("--json", metavar="REPORT", help="write a report for programs into this new file")
    add_forms(p, draft_form, order=False)
    add_gpu_options(p)
    p.add_argument("--no-command", action="store_true", help="omit the command line from JSON. Other fields can still contain names and paths")
    p.add_argument("--no-test", action="store_true", help="skip precision and reply tests. Draft model calibration still uses LiteRT-LM to tokenize samples. Copy needs no calibration. Graph and byte checks still run")
    add_threads(p, "the rounding of the draft model and the test")
    p.set_defaults(run=run)


def next_lines(new, gpu_only=False, looped=False, *, copy=False):
    """What the reader does now with the file."""
    gpu = " --backend gpu" if gpu_only or looped else ""
    yield f'talk to it  {runtime()} run {quoted(new)}{gpu} --speculative-decoding adaptive --prompt "Hello"'
    backend = "backend=litert_lm.Backend.GPU(), " if gpu_only else ""
    if looped and not gpu_only:
        backend = "enable_ynnpack=True, "
    yield f"in Python   litert_lm.Engine(..., {backend}speculative_decoding_config=litert_lm.SpeculativeDecodingConfig(mode=litert_lm.SpeculativeDecodingMode.ADAPTIVE))"
    yield "            ADAPTIVE is meant to draft only while that is measured to be faster, ON drafts for every token. Free prose or a high temperature can make both slower. Time your own prompts"
    if copy:
        yield "try it      ask for a corrected page or a long quotation with drafts on and off"
    else:
        yield "share it    name both models and both licences beside the file. The terms of the draft model hold for it as well"


def opened_on_gpu(checks):
    return any(row["passed"] and (row.get("gpu") or row["name"] == "opens" and row.get("software") is False) for row in checks)


def ours(name, begins):
    """The name that a weight has in a model which is nothing but a decoder."""
    begin = next((x for x in begins if name.startswith(x)), None)
    return name if begin is None else begins[begin] + name[len(begin):]
