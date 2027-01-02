"""Notes in the header of a new file that say how it was made. `litert-lm-peek` prints them.

made_by    this tool: its version, and the first digits of a SHA-256 over all of its files
made_from  the old file with its SHA-256, or the model on Hugging Face with its revision
made_with  the words of the command that decide what the new file holds
checkpoint_sha256  the decoder tensor mark added when model opens the checkpoint
model_sha256  binds that mark and command to the section notes and their hashes

A folder has a digest of its settings and weights instead of a revision. Paths of this machine are left out.
"""
import hashlib
import os
import platform
import re
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from threading import Event

from . import progress, tiles
from .arguments import KEEP_FULL
from .loops import running
from .errors import Refused, Unusable
from .pack import GRAPH, ORIGIN, RUN, digest_of
from .report import tool

REPO = re.compile(r"([\w.-]+/[\w.-]+)(?:@([\w./-]+))?")
NAME = "old_made_from"


def named_model(system):
    """A draft file and a renewed one keep the language model's name under old_made_from."""
    for key in ("made_from", NAME):
        if match := REPO.fullmatch(str(system.get(key, ""))):
            return match.groups()
    for key in ("made_with", GRAPH, "old_made_with"):
        words = str(system.get(key, "")).split()
        for option, value in zip(words, words[1:]):
            if option == "--original" and (match := REPO.fullmatch(value)):
                return match.groups()
    return None


def notes(made_from, *words):
    mine = tool()
    return dict(zip(ORIGIN, (f"hf-to-litertlm/tools/fast {mine['version']}, sha256 {mine['sha256'][:12]}", made_from, " ".join(map(str, words)))))


def graph_words(system):
    return system.get(GRAPH, system.get("made_with", ""))


def chose_lengths(system):
    return "--prompt-lengths" in graph_words(system).split()


def copied(system, origin):
    """The notes of a file that is written again around the same graphs of its language model."""
    kept = system | (origin or {})
    if origin and (named := named_model(system)):
        kept[NAME] = "@".join(filter(None, named))
    if words := graph_words(system):
        kept[GRAPH] = words
    return kept


def new_graph(system, origin):
    kept = {k: v for k, v in system.items() if k != GRAPH}
    if origin and (named := named_model(system)):
        kept[NAME] = "@".join(filter(None, named))
    return kept | origin


def input_digest(path):
    try:
        return digest_of(path)
    except OSError:
        raise Unusable(f"{path} can not be read.") from None


def checkpoint_state(folder, names):
    from .read_hf import INDEX

    files = ["config.json", *names]
    if (folder / INDEX).is_file():
        files.append(INDEX)
    try:
        state = {}
        for name in files:
            stat = (folder / name).stat()
            state[name] = stat.st_size, stat.st_mtime_ns
        return state
    except OSError as why:
        raise Unusable(f"Cannot read the checkpoint ({why}). Check the original folder.") from None


def check_checkpoint(folder, before, path):
    from .check_stopped import NotFinished
    from .read_hf import weight_files

    try:
        if checkpoint_state(folder, weight_files(folder)) == before:
            return
    except (OSError, Refused, Unusable):
        pass
    raise NotFinished(f"The checkpoint changed or became unreadable. The file remains at {path}. Try again with a stable copy of the folder.")


def checkpoint_digest(source, threads):
    """Hash the files that the model reads, in name order even when they finish out of order."""
    stop = Event()
    chunk = min(RUN, tiles.current.get().bytes)

    def line(name):
        if stop.is_set():
            return ""
        path = source.folder / name
        try:
            size, digest = path.stat().st_size, hashlib.sha256()
            with open(path, "rb") as file:
                while not stop.is_set() and (piece := file.read(chunk)):
                    digest.update(piece)
                    del piece
            return f"{name} {size} {digest.hexdigest()}\n"
        except BaseException:
            stop.set()
            raise

    progress.step("hashing config.json and the checkpoint weights")
    try:
        # Each reader holds a large buffer, regardless of the number of shards.
        pool = ThreadPoolExecutor(min(4, threads))
        try:
            jobs = [pool.submit(line, name) for name in sorted(["config.json", *source.read])]
            if wait(jobs, timeout=5, return_when=FIRST_EXCEPTION).not_done and not stop.is_set():
                progress.say("working   Computing the SHA-256 of the checkpoint for the file header.")
            return hashlib.sha256("".join(job.result() for job in jobs).encode()).hexdigest()
        finally:
            stop.set()
            pool.shutdown(cancel_futures=True)
    except OSError as why:
        raise Unusable(f"Cannot read the checkpoint ({why}). Check the original folder.") from None


def of_a_file(a, sha256, source=None):
    """For the command `file`."""
    words = ["file", *(["--in-place"] if a.in_place else []), *choices(a)]
    if a.original:
        name = "FOLDER" if os.path.isdir(a.original) else a.original
        words += ["--original", source.in_a_note() if source and source.revision else name]
    if a.keep_table:
        words.append("--keep-table")
    if template := getattr(a, "template", None):
        words += ["--template", f"FILE (sha256 {input_digest(template)})"]
    return notes(f"{os.path.basename(a.old)}, sha256 {sha256}", *words)


def reading_words(a):
    """Where the text was read. This has a say in the last bit of the sums."""
    if getattr(a, "device", "cpu") != "cpu" or getattr(a, "torch_cpu", False):
        return ["--device", a.device, *(["--torch-cpu"] if a.torch_cpu else []), *(["--room", a.room] if a.room is not None else [])]
    if loops := getattr(a, "table_loops", None):
        return [loops]
    return ["--loops", running()] if running() else [f"(on {platform.machine()})"]


def read_elsewhere(a, before):
    """Mend the note of a model whose text is read on another device than planned. `before` are the reading_words of the plan."""
    old, new = (" ".join(map(str, words)) for words in (before, reading_words(a)))
    a.origin["made_with"] = a.origin["made_with"].replace(old, new, 1)


def of_a_model(a, source):
    """For the command `model`, before its plan settles the scales matrix by matrix."""
    words = ["model", "--bits", a.bits]
    if getattr(a, "pictures", False):
        cells = a.picture_cells
        if getattr(a, "automatic_cells", False):
            from . import minicpm_eye, read_hf
            outer = read_hf.read_json(source.folder, "config.json")
            from .ocr import KINDS
            from .wholes import LLAVA
            if getattr(a, "picture_grid", None) and outer.get("model_type") in KINDS:
                cells = None  # The grid fixes the cell count of a page.
            elif outer.get("model_type") in (*LLAVA, "phi3_v", "granite_docling", "got_ocr2", "idefics3", "smolvlm", "internvl", "internvl_chat"):
                cells = None  # The checkpoint fixes the cell count per tile.
            else:
                cells = minicpm_eye.budgets(a, outer, source.folder)
        words.append("--pictures")
        if cells:
            words += ["--picture-cells", ",".join(map(str, cells))]
        words += ["--picture-bits", a.picture_bits]
        if grid := getattr(a, "picture_grid", None):
            words += ["--picture-grid", "x".join(map(str, grid))]
        if mode := getattr(a, "picture_mode", None):
            words += ["--picture-mode", mode]
        words += ["--picture-default", usual] if (usual := getattr(a, "picture_default", None)) else []
    if where := getattr(a, "picture_weights", None):
        words += ["--picture-weights", where]
    if getattr(a, "kv_cache", None):
        words += ["--kv-cache", a.kv_cache]
        if a.rounding == "plain":
            from .text_inputs import SAMPLE
            words.append(f"(sample text, sha256 {digest_of(SAMPLE)[:12]})")
    if a.bits == 4:
        scales = ["--spread"] if a.scales == "spread" else [*(["--spread"] if a.spread else []), "--scales", a.scales]
        words += ["--rounding", a.rounding, *scales, *(["--output-scales", a.output_scales] if a.output_scales else []), "--output-bits", a.output_bits, "--table", a.table]
        words += ["--long-outputs", bits] if (bits := getattr(a, "long_outputs", None)) else []
        if a.rounding == "text":  # which loops added the sums has a say in what the file holds
            words += reading_words(a)
            if not a.text:  # the text that comes with the tool can change
                from .text_inputs import SAMPLE  # not at the top: it needs jinja2, and `file --no-test` does without

                words.append(f"(sample text, sha256 {digest_of(SAMPLE)[:12]})")
    elif getattr(a, "rounding", None) == "text":
        words += ["--rounding", "text"]
        if not a.text:
            from .text_inputs import SAMPLE
            words.append(f"(sample text, sha256 {digest_of(SAMPLE)[:12]})")
    if getattr(a, "passes", None) is not None:
        words += ["--passes", a.passes]
    if a.context:
        words += ["--context", a.context]
    if a.type != "generic_model":
        words += ["--type", a.type]
    if text := getattr(a, "table_text", None):
        words.append(text)
    if getattr(a, "one_question", False):
        words.append("--one-question")
    for name in ("text", "template", "example"):
        from .template_render import is_plain  # needs Jinja, which the other commands do without
        if name == "template" and is_plain(a.template):
            words += ["--template", "plain"]
        elif path := getattr(a, name, None):
            words += [f"--{name}", f"FILE (sha256 {input_digest(path)})"]
    return notes(f"{source.name}@{source.revision}" if source.revision else "a folder", *words, *choices(a))


def choices(a):
    """The words that both commands know."""
    words = [word for name in (*a.form, *([KEEP_FULL] if getattr(a, "keep_full", False) else [])) for word in ("--form", name)]
    if getattr(a, "past", None) == "author":
        words += ["--past", "author"]
    if lengths := getattr(a, "prompt_lengths", None):
        words += ["--prompt-lengths", ",".join(map(str, lengths))]
    if getattr(a, "context", None) == "open":
        words += ["--context", "open"]
    return words + [word for name in ("path", "runtime") if getattr(a, name) for word in (f"--{name}", getattr(a, name))]
