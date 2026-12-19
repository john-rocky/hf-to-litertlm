"""Model-free gate. Aggregate edit counts before comparing inclusive limits."""
from fractions import Fraction

LIMITS = dict(min_equal_ids=.95, max_cer_delta=.005, max_disagreement=.01, max_source_cer=.15)
SILENT = ("silence", "noise", "tone")


def decide(totals, expected, observed, emptiness, focus=None):
    n = totals["units"]
    original = totals["original_edits"]
    actual = totals["litert_edits"]
    chars = totals["original_units"]
    complete = (len(set(expected)) == len(expected) == len(observed)
                and set(expected) == set(observed) and totals["clips"] == len(expected))
    limits = {k: Fraction(str(v)) for k, v in LIMITS.items()}
    inconclusive = not n or original > n * limits["max_source_cer"]
    failures = []
    if not complete or not n or not chars:
        failures.append("missing or duplicate clips or empty corpus")
    if inconclusive:
        failures.append("inconclusive")
    if totals["equal_ids"] < len(expected) * limits["min_equal_ids"]:
        failures.append("token ids")
    if actual - original > n * limits["max_cer_delta"]:
        failures.append("CER increase")
    if totals["vs_original"] > chars * limits["max_disagreement"]:
        failures.append("character disagreement")
    if set(emptiness) != set(SILENT) or not all(emptiness.values()):
        failures.append("non-speech")
    if focus is not None and not all(focus.get(key) for key in ("mix", "control", "neutral")):
        failures.append("speaker")
    return dict(totals, passed=not failures, failures=failures, inconclusive=inconclusive,
                complete=complete, emptiness=emptiness, focus=focus,
                equal_fraction=totals["equal_ids"]/len(expected) if expected else None,
                original_cer=original/n if n else None, litert_cer=actual/n if n else None,
                disagreement=totals["vs_original"]/chars if chars else None)
