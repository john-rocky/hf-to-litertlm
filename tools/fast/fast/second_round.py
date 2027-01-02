"""A second file of the same model, when the first form does not suit it."""
import os

from . import attention_scores, progress
from .coverage import remember
from .errors import Refused, Unusable
from .plans import other_attention
from .publish import is_still


def second_round(a, line, folder, rounding, report, clock, checked):
    """The same model with another attention, because its scores are too low for the kernels of a GPU. The first file goes away."""
    from .model import write_and_test
    path = report["output"]["path"]
    mine = getattr(a, "failed_identity", None)
    if mine is None and os.path.lexists(path):
        mine = os.lstat(path)
    remember(report, line, a)
    report["first_round"].update(seconds=clock.total(), seconds_by_part=clock.parts.copy(), peak_memory_by_part=clock.memory.copy())
    names = other_attention(line)
    if report.get("attention_choice") and attention_scores.PRODUCTS not in names:
        names.append(attention_scores.PRODUCTS)
    print(f"again     that form is not for this model, so the file is written once more with {' and '.join(names)}", flush=True)
    try:
        progress.step("building the new graph")
        plan = attention_scores.rebuild(checked, a, folder, names)
    except (Refused, Unusable) as e:
        report["why_not"] = f"Could not build the second graph. {e}"
        print(f"FAILED    {e}")
        return False
    if not mine or not is_still(mine, path):
        raise Unusable(f"{path} changed before the second build, so it stays in place.")
    os.remove(path)
    report["first_round"]["removed"] = True
    for key in ("output", "media", "test", "same_weights"):
        report.pop(key, None)
    report["changed"] = False
    return write_and_test(a, plan, folder, rounding, report, clock)
