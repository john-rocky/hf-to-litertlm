"""The last lines of a command: what the reader does now with a file that has passed."""
import os
import shlex
import shutil
import sys
from importlib import metadata
from pathlib import Path

from . import precision
from .container import Container
from .names import FAILED, WAITING

# What begins behind a line of the test and can take minutes. Nothing is printed while it runs, so it is said before.
NEXT = {
    "scores": "spread: the original reads some tokens in both coordinates",
    "spread": "weights: every number of the file is compared with the original's",
    "numbers": "weights: every number of the file is compared with the original's",
    "kernels": "logits: the new graph is compared with a plain decoder, layer by layer",
    "control": "limits: the scores of every attention are looked at",
    "prompts": "agreement: the original itself reads a short text, in numbers of 32 bits",
    "agreement": "answers: the released runtime does some small tasks on this CPU",
    "products": "texts: the original and the numbers of the file read short texts in 20 kinds",
    "texts": "answers: the released runtime does some small tasks on this CPU",
}


def runtime():
    """The command of the runtime, in the version that the test has used. Without uv it is the one beside this Python."""
    if not shutil.which("uvx") and (here := shutil.which("litert-lm", path=str(Path(sys.executable).parent))):
        try:
            near = os.path.relpath(here) if Path(here).is_relative_to(Path.cwd()) else here
        except OSError:  # the current folder is gone
            near = here
        if os.name == "nt":  # PowerShell takes a quoted name as a text, not as a command
            return f'& "{near}"' if " " in near else near
        return quoted(near)
    try:
        return f"uvx litert-lm@{metadata.version('litert-lm')}"
    except metadata.PackageNotFoundError:
        return "uvx litert-lm"


def quoted(path):
    """A name as a shell takes it, and as no option of a command."""
    return shlex.quote(f"./{path}" if str(path).startswith("-") else str(path))


def try_it(new, old=None):
    """How to talk to the file, and how to time it, beside the old one if there is one."""
    parts = Container(new).sections if Path(new).is_file() else []
    gpu = any(precision.gpu_only(s.items.get("backend_constraint")) for s in parts)
    pictures = any(s.model_type == "tf_lite_vision_encoder" for s in parts)
    backend = " --backend gpu" if gpu else ""
    task = next((s.items["picture_prompt"] for s in parts if s.model_type == "tf_lite_vision_encoder"
                 and s.items.get("picture_prompt") in ("<doclang>", "Convert this page to docling.", "OCR: ", "Multi page parsing.")), None)
    if task == "Multi page parsing.":
        yield 'prepare     uv run --no-project --python 3.12 --with-requirements requirements.txt --with pillow python -c \'from PIL import Image; import numpy as np; from fast.ocr_eye import prepare_page; Image.fromarray(prepare_page(np.asarray(Image.open("page.png").convert("RGB")), 256)).save("prepared.png")\''
        yield f'a page      {runtime()} run {quoted(new)}{backend} --attachment prepared.png --prompt "{task}"'
        yield "look at     The checks cover the file and its calculations. Check the reading against the page."
        yield "limit       The runner can cut off the reply at the context limit without saying so."
        return
    if task:
        yield f'a page      {runtime()} run {quoted(new)}{backend} --attachment page.png --prompt "{task}"'
        if task == "OCR: ":
            yield f'formatted   {runtime()} run {quoted(new)}{backend} --attachment page.png --prompt "OCR with format: "'
    else:
        yield f'talk to it  {runtime()} run {quoted(new)}{backend} --prompt "Hello"'
    if pictures and not task:
        yield f'a picture   {runtime()} run {quoted(new)}{backend} --attachment picture.png --prompt "What is in this picture?"'
    if old is None:
        yield f"time it     {runtime()} benchmark {quoted(new)} --backend gpu"
    else:
        yield f"time both   {runtime()} benchmark {quoted(old)} --backend gpu, then the same with {quoted(new)}; twice each"


def read_it(new, kinds, named=True):
    """For a file whose rounding followed a text: how to see what it lost. The checks of this tool find only gross faults."""
    yield "read it     has it lost a language, or the thread in a longer text? Fetch text in the languages that it is made for, let this file and one"
    yield "            that you trust read it, and lay the two side by side (GOOD.litertlm stands for the file that you trust):"
    yield f"            uv run fast.py pieces pieces.json --kinds {','.join(kinds)}"
    yield f"            uv run fast.py read {quoted(new)} pieces.json new.json"
    yield "            uv run fast.py read GOOD.litertlm pieces.json good.json"
    yield "            uv run fast.py compare good.json new.json"
    if not named:
        yield "            No language was found in the model's card. Is it made for others than English? Put their codes in front: --kinds ja,de,..."


def beside_eight(model, new, options=()):
    """For a new 4-bit file: its checks find only gross faults, and no step of `model` compares it with an 8-bit file of the same original."""
    yield "ask both    nothing compared this file with one of 8 bits, which stays closer to the original. Before others get it, see what the 4 bits cost:"
    eight, old, answers = (quoted(Path(new).with_name(Path(new).stem + end)) for end in (".8bit.litertlm", ".8bit.replies", ".replies"))
    yield f"            uv run fast.py model {quoted(model)} {eight} {shlex.join(['--bits', '8', *map(str, options)])}"
    yield f"            uv run fast.py ask {eight} {old}"
    yield f"            uv run fast.py ask {quoted(new)} {answers}"
    yield f"            uv run fast.py compare {old} {answers}"


def own_name(path):
    """The name that a file gets when it has passed, or None where it has it already."""
    path = Path(path)
    for mark in (WAITING, FAILED):
        if path.stem.endswith(mark):
            return path.with_name(path.stem.removesuffix(mark) + path.suffix)
    return None


def after_a_test(old, new, on_a_gpu):
    """The lines behind a test that has passed. A file that asks a GPU for other numbers than the old one keeps its name until a GPU has answered.
    `old` can be the folder of the original model. Then only products in 16 bits wait for a GPU, because a CPU computes them in 32."""
    name, folder = own_name(new), Path(old).is_dir()
    if name and not on_a_gpu and (_half_products(new) if folder else _asks(old) != _asks(new)):
        what = "computes this file's large products in 32 bits" if folder else "can not show what this file changes"
        yield f"unchecked   a CPU {what}; add --gpu on a machine with the GPU that it is for"
        return
    if name and name.exists():
        yield f"its name    {quoted(name)} is another file already; give this one a name of its own, so that neither is lost"
        name = None
    elif name:
        yield f"rename it   mv -n {quoted(new)} {quoted(name)}"
    yield from try_it(name or new, None if folder else old)


def _asks(path):
    """The numbers that a file asks a GPU to compute in."""
    return [s.items.get(precision.NOTE) for s in Container(path).sections if s.kind == "TFLiteModel"]


def _half_products(path):
    return any(s.items.get("products") == "fp16" for s in Container(path).sections)


def say_what_is_usual(found):
    """The floor is a choice, set well below what right files of small models reach."""
    if found.get("places"):
        print(f"{'':18}that is {found['same'] / found['places']:.0%}. Small models usually have about 70 % with --bits 4 and 90 % with --bits 8, "
              f"which makes a larger file; below {found['floor']:.0%} the file fails")


def say_next(what):
    print(f"next      {what}; with a large model this takes minutes", flush=True)
