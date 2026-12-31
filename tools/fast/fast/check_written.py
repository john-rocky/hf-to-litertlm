"""The checks of a file that the command `model` has just written, one line after the other."""
import itertools

from . import progress
from .check_opens import ran_on_gpu, reason_not_to_ask
from .check_original import checks, ends_told, opens_alone
from .check_sums import summary
from .check_texts import reading_work
from .container import Source
from .errors import Refused, Unusable
from .lists import each_once
from .next_steps import NEXT, say_next, say_what_is_usual
from .old_graph import Model
from .read_lm import read
from .report import collected, weights_hash


def test(a, path, matrices, chat, original, report, clock, by_text, author=None, *, graph):
    """True when every check passes; the first one that fails is the last one."""
    progress.step("reading the numbers again from the new file")
    same = report["same_weights"] = compare(path, matrices, graph, original.config.parts)
    clock.stop("read again")
    result = "every byte as computed" if same["same"] else same["after"].get("why", "NOT as computed")
    print(f"numbers   {same['before']['matrices']} matrices and rows, read again from the new file: {result}", flush=True)
    if a.no_test:
        print("answers   not tested")
    if a.no_test or not same["same"]:
        return same["same"]
    report["test"] = {"passed": False, "checks": []}
    say_next(NEXT["scores" if author else "numbers"])
    half, sums = report["form"]["decode"].get("products") == "fp16", a.bits == 4 and not a.no_sums
    reads = reading_work(by_text, sums)
    lines = itertools.chain(checks(path, chat, original, a.threads, by_text, author, no_sums=a.no_sums), [("opens", opens_alone(path, reason_not_to_ask(a)))])
    for name, line in ends_told(lines):
        stopped = not line.details.get("finished", True)
        word = line.details.get("status") or (("ok" if line.details.get("shown", True) else "--") if line.passed else "STOPPED" if stopped else "FAILED")
        print(f"look at   {line.sentence}" if name == "look at" else f"{name:9} {word:7} {line.sentence}", flush=True)
        clock.stop(name)
        report["test"]["checks"].append({"name": name, "passed": line.passed, "sentence": line.sentence, "seconds": clock.parts[name]} | line.details)
        if "cache_clipping" in line.details and "kv_cache" in report:
            report["kv_cache"]["held_out"] = line.details["cache_clipping"]
        if not line.passed and word != "not run":
            return None if stopped else False  # a run that was stopped says nothing about the file
        if name == "agreement":
            say_what_is_usual(line.details)
        if reads and name == ("products" if by_text else "agreement"):
            say_next(f"the original and the numbers of the file read {reads}")
        elif name == ("sums" if sums else "texts" if by_text else "agreement"):
            say_next("control checks that a wrong scale changes the scores" if half else NEXT["texts"])
        elif name in NEXT and name not in ("agreement", "products", "texts"):
            say_next(NEXT[name])
    if note := summary(report["test"]):
        report["test"]["verdict"] = note
        print(f"note      {note}", flush=True)
    if half and not a.no_gpu and not ran_on_gpu(report["test"]["checks"]):
        return None
    report["test"]["passed"] = True
    return True


def compare(path, matrices, graph=None, parts=()):
    before = collected(matrices) if all(hasattr(m, "codes_hash") for m in matrices.values()) else weights_hash(matrices)
    try:
        if parts:
            from .pass_checks import stored
            after = weights_hash(stored(path, matrices))
            return {"before": before, "after": after, "same": before == after}
        new = read(path)
        each_once(new.model.table)
        if graph is not None:
            new.model.check_constants(Model(Source(graph)))
        # Do not fault in every page of a large mapping just to hash its weights.
        with open(path, "rb") as file:
            after = weights_hash(new.matrices, file)
    except (Refused, Unusable) as e:
        after = {"why": f"FAILED, this tool does not understand it: {e}"}
    return {"before": before, "after": after, "same": before == after}
