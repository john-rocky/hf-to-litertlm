"""What the reader does now. Every line of a test that fails ends with it."""
import shlex

ISSUE = "if this tool wrote the new one, open an issue with the output of: uv run fast.py test OLD NEW --json"
KEEP = f"keep the old file; {ISSUE}"
OLD_ANGLES = "`--form rotation.computed` keeps the old way of computing the angles; in this test the new file then gives the same scores as the old one"
MODEL_ISSUE = "open an issue with the name of the model and the report that --json REPORT writes"

FOR_TWO_FILES = {
    "control": f"keep the old file, because the test can not judge these two; {ISSUE}",
    "answers on a GPU": f"keep the old file for this GPU, on a CPU the new one passed; {ISSUE}",
}
FOR_A_MODEL = {
    "weights": f"do not use the file, and {MODEL_ISSUE}",
    "prompts": f"do not use the file for conversations, and {MODEL_ISSUE}",
    "answers": f"update litert-lm and run this again; if that does not help, {MODEL_ISSUE}",
    "agreement": f"do not use the file. You can try --bits 8 and {MODEL_ISSUE}",
}


def advised(name, line, model=False, *, gpu_only=False, options=()):
    """The line with the advice. A check that knows better than these lists puts its own under "now" into the details."""
    if line.passed is not False or line.details.get("status") == "not run" or not line.details.get("finished", True):
        return line
    now = line.details.get("now") or (_other_form(line, model, options) if name == "limits" and line.details.get("faults") else None)
    if not now and model:
        now = FOR_A_MODEL.get(name, FOR_A_MODEL["weights"])
    elif not now:
        now = FOR_TWO_FILES.get("answers on a GPU" if name == "answers" and line.details.get("backend") == "gpu" else name, KEEP)
    if gpu_only:
        now = now.replace("test OLD NEW --json", "test OLD NEW --gpu --json")
    return line._replace(sentence=f"{line.sentence.rstrip('.')}. Now: {now}", details=line.details | {"now": now})


def for_test(line, gpu_only=False):
    """The advice of `model` for the command `test`, which prints its report and writes none."""
    now = line.details.get("now", "")
    if MODEL_ISSUE not in now:
        return line
    said = now.replace("the report that --json REPORT writes", f"the output of: uv run fast.py test MODEL NEW{' --gpu' if gpu_only else ''} --json")
    return line._replace(sentence=line.sentence.replace(now, said), details=line.details | {"now": said})


def retry_options(a):
    """Keep command-line values before the plan fills in defaults and expands scale choices."""
    from . import metadata

    words = []
    defaults = {"rounding": "plain", "device": "auto", "type": metadata.TYPES[0]}
    for name, value in vars(a).items():
        if name in ("command", "run", "model", "new", "no_test", "type_named", "rounding_named", "sums_first", "original_side", "report", "holds_all") or value is False or value == defaults.get(name):
            continue
        if name == "json":
            value = "RETRY.json"
        elif name == "picture_grid":
            value = "x".join(map(str, value))
        elif name in ("prompt_lengths", "picture_cells"):
            value = ",".join(map(str, value))
        for item in value if name == "form" else [value]:
            words.append("--" + name.replace("_", "-"))
            if item is not True:
                words.append(str(item))
    return words


def _other_form(line, model, options):
    from .plans import other_attention

    forms = " ".join(f"--form {name}" for name in other_attention(line.details))
    if model and not options:  # test MODEL FILE has no record of the writer's local paths and options
        return f"repeat the model command with the same options, a new output name and {forms}"
    command = "model MODEL RETRY.litertlm " + shlex.join(options) if model else "file OLD RETRY.litertlm"
    return f"write a new file with another form of attention. Run uv run fast.py {command} {forms}"
