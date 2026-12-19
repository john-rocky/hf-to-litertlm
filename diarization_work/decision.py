"""All rates are fractions. Use sums of durations, never a mean of DERs."""

from math import fsum, isfinite

LIMITS = dict(
    frame_agreement=0.999,
    recording_frame_agreement=0.995,
    f32_cosine=0.9999,
    fp16_cosine=0.999,
    int8_cosine=0.9999,
    recording_der=0.01,
    der=0.005,
    truth_increase=0.005,
    reference_der=0.30,
)


def decide(rows, expected, pipeline, precision, gpu=False):
    rules = {"recordings": bool(expected) and set(rows) == set(expected)}
    totals = {}
    if rules["recordings"]:
        values = list(rows.values())
        rules["complete"] = all(
            r.get("frames", 0) > 0 and not r.get("error") and (not r["reference_speech"] or r["speech"])
            for r in values
        )
        if rules["complete"]:

            def total(key):
                return sum(r[key] for r in values)

            totals["frame_agreement"] = total("matched") / total("frames")
            rules["frame_agreement"] = totals["frame_agreement"] >= LIMITS["frame_agreement"]
            rules["recording_frame_agreement"] = all(
                r["matched"] / r["frames"] >= LIMITS["recording_frame_agreement"] for r in values
            )
            if pipeline:
                minimum = LIMITS["fp16_cosine" if gpu else precision + "_cosine"]
                rules["embedding_cosine"] = all(
                    isfinite(r["embedding_cosine"])
                    and r["embedding_cosine"] >= minimum
                    and r["embeddings"] == r["expected_embeddings"]
                    for r in values
                )
                rules["speakers"] = all(r["speakers"] == r["reference_speakers"] for r in values)
                rules["recording_der"] = all(r["der"] <= LIMITS["recording_der"] for r in values)
                for key, base in [
                    ("der", "reference_time"),
                    ("truth_der", "truth_time"),
                    ("reference_der", "truth_time"),
                ]:
                    totals[key] = total(key + "_error") / total(base) if total(base) else 1.0
                rules["der"] = totals["der"] <= LIMITS["der"]
                rules["truth"] = totals["truth_der"] <= totals["reference_der"] + LIMITS["truth_increase"]
                rules["sound_reference"] = totals["reference_der"] <= LIMITS["reference_der"]
            else:
                duration = fsum(r["activity_time"] for r in values)
                for key in ("activity_error", "reference_activity_error"):
                    totals[key] = fsum(r[key] for r in values) / duration if duration else 1.0
                reference = totals["reference_activity_error"]
                rules["sound_reference"] = reference <= LIMITS["reference_der"]
                rules["truth"] = totals["activity_error"] <= reference + LIMITS["truth_increase"]
    passed = all(rules.values())
    reason = (
        "pass"
        if passed
        else (
            "inconclusive"
            if rules.get("sound_reference") is False
            else ", ".join(k for k, v in rules.items() if not v)
        )
    )
    return dict(passed=passed, reason=reason, rules=rules, totals=totals, limits=LIMITS)
