"""The second file of `model`: the same model with a draft model in it.

The first file has no drafts. A draft model makes many replies faster, but short answers and free prose can get slower with one.
So it goes into a file of its own, and the first one stays as it is. Only a look-ahead layer, of the original weights or of the model that they were trained
from, and a draft model from the same account on Hugging Face are taken without asking, and only while everybody can download them. For any other the
command is printed: its licence and its quality are for you to judge. The command is printed, too, where nothing here could show a reply of the second file.
A folder is not looked up: its settings can name a repository that nobody meant to tell.

Nothing that goes wrong here changes how `model` ends: its own file is written and checked by then."""
import json
import os
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import NamedTuple

from . import draft_auto, draft_hub, draft_search, interrupted, origin, precision
from .container import Container
from .draft_command import opened_on_gpu
from .errors import Refused, Unusable
from .find_model import find_model
from .names import failed_name, waiting_name
from .next_steps import quoted
from .read_hf import INDEX, ONE

NAME = "-drafts"
TRAINED = "base_model:finetune:"
OPTION = "--no-draft-file"
CLOSED = "is private or asks for consent on Hugging Face, so it is not taken without asking"


class Found(NamedTuple):
    drafter: str  # for `draft`, with the revision that was looked at
    said: str
    why: str = ""  # why it is not taken without asking
    settings: dict | None = None  # of the draft model, as the search has read them


class Marked:
    """A mark before every line of the second part, for a script that looks for the lines about the first file."""
    MARK = "drafts  | "

    def __init__(self, out):
        self.out, self.begins = out, True

    def write(self, text):
        for line in text.splitlines(keepends=True):
            self.out.write(self.MARK + line if self.begins and line.strip() else line)
            self.begins = line.endswith("\n")
        return len(text)

    def __getattr__(self, name):
        return getattr(self.out, name)


def add_option(parser):
    parser.add_argument(OPTION, action="store_true",
                        help="write only NEW. Otherwise, where the original has a look-ahead layer or its account on Hugging Face has a public draft model "
                             f"that fits, and its replies can be tested here, a second file NEW{NAME}.litertlm gets it")


def beside(new):
    new = Path(new)
    return new.with_name(new.stem + NAME + new.suffix)


def why_not(a):
    """Why no second file is looked for, or None."""
    if getattr(a, "kv_cache", None):
        return "a file with an 8-bit cache takes no drafts"
    if getattr(a, "path", None) == "cpu":
        return "drafts were timed on GPUs only. The command draft can still add them"
    for name in (str(beside(a.new)), waiting_name(beside(a.new)), failed_name(beside(a.new))):
        if Path(name).exists():
            return f"{name} is there already, and it may belong to an earlier file with this name"
    if getattr(a, "json", None) and beside(a.json).exists():
        return f"{beside(a.json)} is there already"
    return None


def names(folder):
    """The names of the original weights. `model` has read them by now, so the files are here."""
    if (folder / INDEX).is_file():
        return json.loads((folder / INDEX).read_bytes()).get("weight_map", {})
    if not (folder / ONE).is_file():
        return ()
    with open(folder / ONE, "rb") as file:
        return json.loads(file.read(int.from_bytes(file.read(8), "little")))


def settings_of(folder):
    return json.loads((Path(folder) / "config.json").read_bytes())


def made_from(a, system):
    """The model with the revision that the first file was made from: the repository can have changed since."""
    if Path(a.model).is_dir():
        return str(a.model)
    if system.get("made_from") == "a folder":  # never ask a server for the name of a folder
        raise Unusable("the folder of the original is not here now, so no draft model was looked for")
    named = origin.named_model(system)
    return "@".join(filter(None, named)) if named else str(a.model)


def folder_of(model):
    return Path(model).is_dir()


def licence(x):
    return f"licence {x.licence or 'unknown'}"


def looks_ahead(model):
    """The model whose look-ahead layer `draft` can take, or None. A model that somebody trained further can have lost the layer although its settings still
    name it. Then the layer of the parent fits, when the card declares the parent."""
    from .look_ahead_weights import KINDS

    source = find_model(model, small=["config.json", INDEX])
    folder = Path(source.folder)
    if settings_of(folder).get("model_type") not in KINDS:
        return None
    if any(name.startswith("mtp.") for name in names(folder)):
        return Found(model, f"the look-ahead layer of the original weights, {licence(source)}")
    if folder_of(model) or not (named := draft_auto.supplied(model)):
        return None
    parents = {tag[len(TRAINED):] for tag in card(*named).tags if tag.startswith(TRAINED)}
    if len(parents) != 1 or not draft_hub.repository(parent := parents.pop()):
        return None
    theirs = card(parent)
    if not theirs.revision:  # without it the download could bring another state than the one that is looked at here
        return None
    source = find_model(theirs.reference, small=["config.json", INDEX])
    settings = settings_of(source.folder)
    if settings.get("model_type") not in KINDS or settings.get("text_config", settings).get("mtp_num_hidden_layers") != 1:
        return None
    return Found(theirs.reference, f"the look-ahead layer of {parent}, from which this model was trained, {licence(source)}", "" if theirs.public else CLOSED)


def card(name, revision=None):
    """Asked for alone, for the answers to a search leave out a licence of the makers' own."""
    return draft_hub.card(draft_hub.fetch("/api/models/" + name + (f"/revision/{revision}" if revision else "")))


def find(a, model, language):
    """What fits, or a sentence that nothing does."""
    from .drafting import DRAFTS

    if not folder_of(model) and os.environ.get("HF_ENDPOINT", draft_hub.HUB).rstrip("/") != draft_hub.HUB.rstrip("/"):
        return "HF_ENDPOINT names another server, and the search for draft models asks huggingface.co only"
    if found := looks_ahead(model):
        return found
    if folder_of(model):
        original = dotted(model) if draft_auto.supplied(model) else "OWNER/MODEL"
        return ("the original is a folder, so nothing was looked for on Hugging Face. To see the draft models there:\n"
                f"          {line(['draft', dotted(a.new), 'auto', '--original', original])}")
    if not (named := draft_auto.supplied(model)):
        return "the original has no name on Hugging Face, so no draft model was looked for"
    _, rows = draft_search.search(*named, language, None, DRAFTS)
    fit = [row for row in rows if not row.reason]
    if not fit:
        return f"no draft model that fits was found for {named[0]}"
    row = next((row for row in fit if row.own), fit[0])
    theirs = card(row.item.name, row.item.revision)
    if theirs.name.casefold() != row.item.name.casefold():
        raise draft_hub.Unreadable(draft_hub.INCOMPLETE)
    whose = "from the same account on Hugging Face" if row.own else f"from another account ({row.item.maker})"
    why = CLOSED if not theirs.public else "" if row.own else "fits by its settings"
    if not theirs.revision and not why:
        why = "the card gives no revision to download"
    return Found(theirs.reference, f"{theirs.name}, {row.kind} {whose}, {licence(theirs)}", why, row.settings)


def only_a_gpu(box, language):
    """With drafts, no CPU runs this model."""
    notes = [s.items.get("backend_constraint") for s in box.sections if s.kind == "TFLiteModel"]
    return bool(getattr(language, "conv_layers", ()) and not getattr(language, "parts", ()) or any(map(precision.gpu_only, notes)))


def unseen(a, box, language):
    """Why no reply of the second file could be seen here, or None. It would get its final name without having answered once."""
    if getattr(a, "no_test", False):
        return "With --no-test nobody would see a reply of the second file, so it is not written without asking"
    if only_a_gpu(box, language) and not seen_by_a_gpu(a):
        return "With drafts, only a GPU can run this model, and no GPU has opened the first file here"
    return None


def dotted(path):
    """A name that begins with a dash is no option, and a folder called copy or auto is no word of the command."""
    path = str(path)
    alone = Path(path).is_dir() and not Path(path).is_absolute() and not path.startswith(("./", "../", ".\\", "..\\"))
    return f"./{path}" if alone or path.startswith("-") else path


def words(a, model, drafter):
    """What `draft` needs to know of the first command."""
    found = ["draft", dotted(a.new), dotted(drafter), dotted(beside(a.new)), *([] if getattr(a, "holds_all", False) else ["--original", dotted(model)])]
    for name in ("path", "runtime"):
        if (value := getattr(a, name, None)) is not None:
            found += ["--" + name, str(value)]
    return found


def line(words):
    return "uv run fast.py " + " ".join(word if word.startswith("--") else quoted(word) for word in words)


def seen_by_a_gpu(a):
    """The first check opens the file on the GPU, unless the file is large. The comparison of the forms can have run it there all the same."""
    report = getattr(a, "report", {})
    choice = report.get("choice") or {}
    if choice.get("selected") == "eight" and choice.get("eight", {}).get("ran_on_gpu"):
        return True
    return opened_on_gpu(report.get("test", {}).get("checks", ())) or any(
        row.get("ran_on_gpu") and row["form"] == choice.get("selected") for row in choice.get("forms", ()))


def switches(a):
    """The GPU answers the questions of the last check only where it has answered for the first file: many files with drafts run on nothing else."""
    found = []
    if getattr(a, "threads", None):
        found += ["--threads", str(a.threads)]
    if getattr(a, "json", None):
        found += ["--json", dotted(beside(a.json))]
    found.append("--gpu" if seen_by_a_gpu(a) else "--no-gpu")
    return found + ["--" + name.replace("_", "-") for name in ("no_test", "no_command") if getattr(a, name, False)]


def ended(a, b, code):
    """What the second file is good for, in the words of its own report."""
    first, second = str(a.new), str(b.new)
    test = getattr(b, "report", {}).get("test", {})
    if code and test.get("passed") is None:
        return (f"drafts    the test of the second file is not finished, so it is called {waiting_name(second)}. No check has found a fault. "
                f"{first} is finished and not touched by this")
    if code:
        return f"drafts    the second file did not pass its checks and is called {failed_name(second)}. {first} is finished and not touched by this"
    if getattr(b, "report", {}).get("range", {}).get("acceptance", {}).get("random_level"):
        return f"which one  {first}: the guesses in {second} were no better than chance in the samples"
    return (f"which one  {second} can be faster on a GPU for lists, code and facts, and slower for free prose and short answers. {first} has no drafts. "
            "Time your own questions with both" + (". Its replies were not checked here" if "replies" in test.get("not_run", ()) else ""))


def write(a, parse):
    """Look for a draft model and write the second file. `parse` is the parser of `draft`."""
    if a.no_draft_file:
        return
    _write(a, parse)
    if text := getattr(a, "last_word", None):  # that no GPU has run the first file counts for more than the second one
        print(text, flush=True)


def _write(a, parse):
    if why := why_not(a):
        print(f"drafts    no second file: {why}", flush=True)
        return
    b = None
    try:
        box = Container(str(a.new))
        model = made_from(a, box.system)
        language, a.holds_all = draft_auto.language_of(str(a.new), box)
        found = find(a, model, language)
        if isinstance(found, str):
            print(f"drafts    no second file: {found}", flush=True)
            return
        blind = unseen(a, box, language)
        if found.why or blind:
            why = ". ".join(filter(None, (found.why, blind)))
            asks = [*words(a, model, found.drafter), *(["--gpu"] if only_a_gpu(box, language) else [])]
            print(f"drafts    no second file: {found.said}{'. ' if blind and not found.why else ', '}{why}. To write it{' on a machine with a GPU' if '--gpu' in asks else ''}:\n          {line(asks)}", flush=True)
            return
        print(f"drafts    {found.said}. {beside(a.new)} gets it; {a.new} is finished and stays as it is ({OPTION} leaves this out)", flush=True)
        b = parse([*words(a, model, found.drafter), *switches(a)])
        if found.settings is not None:  # as `draft auto` does: a conflict of the tokenizers or settings that changed meanwhile stop the second file
            b.auto_settings = found.settings
        with redirect_stdout(Marked(sys.stdout)):
            code = b.run(b)
        print(ended(a, b, code), flush=True)
    except BrokenPipeError:
        raise
    except BaseException as e:
        if interrupted.asked(e):
            left = interrupted.sentence(b) if b else "Stopped."
            print(f"drafts    {a.new} is finished. The second file: {left}", flush=True)
            raise
        if not isinstance(e, (Refused, Unusable, OSError)):  # a lost connection or a full disk is no fault of the tool
            sys.stdout.flush()
            traceback.print_exc()
            print("This is a fault of the tool, not of your file. Please report it with the lines above.", file=sys.stderr)
        print(f"drafts    no second file: {' '.join(str(e).split()) or type(e).__name__}\n          {a.new} is finished and not touched by this", flush=True)
