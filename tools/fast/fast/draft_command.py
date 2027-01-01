"""Options and follow-up commands for speculative decoding."""
import argparse

from . import draft_settings
from .arguments import above_zero, add_forms, add_threads, form_name
from .drafted import MOST
from .errors import Unusable
from .next_steps import quoted, runtime


DRAFTS = 4  # for a pass, where the user names no number: later ones are seldom right, and each of them makes every pass longer
RUNTIME = "0.21.0"  # the first release of LiteRT-LM that has run such files
VERIFY = ("verify:attention.rows", "verify:attention.pairs")


def decoder_options(a):
    """Keep verify options out of prompt and decode form selection."""
    forms = getattr(a, "form", ()) or ()
    checks = set(forms).intersection(VERIFY)
    if len(checks) > 1:
        raise Unusable("Choose only one attention form for verify.")
    if not checks:
        return a
    return argparse.Namespace(**(vars(a) | {"form": [s for s in forms if s not in checks]}))


def verification(a):
    for form in getattr(a, "form", ()) or ():
        if form in VERIFY:
            return form.split(".")[-1]
    return "rows" if a.path == "metal" else "one_operator"


def draft_form(name):
    if name in VERIFY:
        return name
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
    from .drafting import __doc__ as description, run

    p = parsers.add_parser("draft", help="copy earlier text or add EAGLE 3, DSpark, DFlash, DFlash 2 or a Qwen 3.5 look-ahead layer for speculative decoding", description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", metavar="OLD", help="the .litertlm file, kept unchanged")
    p.add_argument("drafter", metavar="DRAFTER", help="auto to search Hugging Face, copy for prompt lookup, or a draft model for this language model. Give a folder or owner/model[@revision]. Use ./auto for a folder called auto or owner/auto for a repository")
    p.add_argument("new", metavar="NEW", nargs="?", help="the new .litertlm file to write. Omit only with auto to list drafts without writing a file")
    p.add_argument("--mask-token", type=int, metavar="N", help="supply a missing mask_token_id from the maker's GGUF metadata or config.json for this draft model. Do not infer it from the target's padding token")
    p.add_argument("--drafts", action=draft_settings.DraftCount, type=above_zero, metavar="N", help=f"tokens to draft for each pass, 1 to {MOST}, up to 8 for LFM2 with experts, up to 7 for EAGLE 3, Inkling and Spark DSpark, or up to 15 for copy without linear attention or short convolutions. Default 3 for copy, 7 for Inkling, 5 for other DFlash 2, 3 for a look-ahead layer or EAGLE 3, {DRAFTS} otherwise")
    p.add_argument("--inkling-embedding-norm", action="store_true", help="apply Inkling's embedding norm to the draft anchor and mask rows before scaling")
    p.add_argument("--draft-bits", type=int, choices=(4, 8), help="bits for EAGLE 3 matrices, including fc and the head (default 4)")
    p.add_argument("--eagle-taps", metavar="I,J,K", help="three zero-based target layer outputs in training order")
    p.add_argument("--eagle-residual", choices=("raw", "normalized"), help="which EAGLE 3 state to add to attention")
    p.add_argument("--eagle-position", choices=("state", "token"), help="rotate the first pair at the state (0) or successor (1)")
    p.add_argument("--original", dest="author", metavar="MODEL", help="the language model as its author published it, a folder or a name on Hugging Face. The command says when it needs that")
    p.add_argument("--json", metavar="REPORT", help="write a report for programs into this new file")
    add_forms(p, draft_form, order=False)
    p.epilog = ("Metal uses verify:attention.rows for three or more rows and multiple heads up to 128 numbers wide. "
                "Use --form verify:attention.pairs for two rows at a time. Both keep attention written as two products.")
    add_gpu_options(p)
    p.add_argument("--no-command", action="store_true", help="omit the command line from JSON. Other fields can still contain names and paths")
    p.add_argument("--no-test", action="store_true", help="skip precision and reply tests. Draft model calibration still uses LiteRT-LM to tokenize samples. Copy needs no calibration. Graph and byte checks still run")
    add_threads(p, "the rounding of the draft model and the test")
    p.set_defaults(run=run)


def language_name(system):
    from . import origin

    if named := origin.named_model(system):
        return "@".join(filter(None, named))


def table_lines(result):
    from .look_ahead import GROUPS

    yield f"table     the best word is among the {result.get('candidates', GROUPS)} for {result['share']:.2%} of {result['held_out']:,} held-out states"
    if result["share"] < 0.95:
        yield "look at   The small table misses more than 5% of the best words. This can reduce the number of accepted drafts."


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
    """A real GPU that refused the file or did not end in time is in the line `opens`, too."""
    return any(row["passed"] and (row.get("gpu") or row["name"] == "opens" and row.get("opened") is True and row.get("software") is False) for row in checks)


def ours(name, begins):
    """The name that a weight has in a model which is nothing but a decoder."""
    begin = next((x for x in begins if name.startswith(x)), None)
    return name if begin is None else begins[begin] + name[len(begin):]
