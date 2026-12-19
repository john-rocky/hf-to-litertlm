"""All thresholds inclusive. Inputs are counts, never rounded rates."""
from collections import Counter

LIMITS = dict(frames=0.995, each_clip=0.98, character_edits=0.005, exact=0.98, within_one=0.995,
              published=0.99, english_references=10, recordings=60, joins=3,
              languages=6, per_language=10)
COUNTS = ("frames", "same", "chars", "edits", "boundaries", "exact", "within_one",
          "token_frames", "token_matches")


def decide(rows, expected, languages):
    failures = []
    totals = dict.fromkeys(COUNTS, 0)
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(expected) or len(ids) != len(expected):
        failures.append("missing or duplicate clip")
    speech = Counter(r.get("language") for r in rows if r.get("kind") == "speech")
    if (not 1 <= len(languages) <= LIMITS["languages"] or len(set(languages)) != len(languages)
            or set(speech) != set(languages) or any(n < LIMITS["per_language"] for n in speech.values())):
        failures.append("language coverage")
    if sum(speech.values()) < LIMITS["recordings"]:
        failures.append("recordings")
    if sum(r.get("kind") == "join" and r.get("windows", 0) > 1 for r in rows) < LIMITS["joins"]:
        failures.append("joins")
    silence = [r for r in rows if r.get("kind") == "silence"]
    if len(silence) != 1 or silence[0].get("same_emptiness") is not True:
        failures.append("silence")
    published = speech_chars = 0
    for r in rows:
        if r.get("kind") == "external":
            if (r.get("error") or r.get("language") != "en_us" or
                    any(type(r.get(k)) is not int for k in ("frames", "token_frames", "token_matches")) or
                    not 0 <= r["token_matches"] <= r["token_frames"] <= r["frames"] or not r["token_frames"]):
                failures.append("invalid external reference")
                continue
            published += 1
            for k in ("token_frames", "token_matches"):
                totals[k] += r[k]
            continue
        if (r.get("error") or any(type(r.get(k)) is not int or r[k] < 0 for k in COUNTS)
                or not 0 < r["frames"] or r["same"] > r["frames"]
                or not r["exact"] <= r["within_one"] <= r["boundaries"]
                or not r["token_matches"] <= r["token_frames"] <= r["frames"]
                or (r.get("kind") != "silence" and not r["boundaries"])):
            failures.append(f"invalid reference or result {r.get('id')}")
            continue
        if r.get("kind") == "speech":
            speech_chars += r["chars"]
        if r["token_frames"]:
            if r.get("language") != "en_us" or r.get("kind") != "speech":
                failures.append("invalid external reference")
            published += 1
        if r["same"] / r["frames"] < LIMITS["each_clip"]:
            failures.append(f"clip frames {r['id']}")
        for k in COUNTS:
            totals[k] += r[k]
    if not speech_chars:
        failures.append("empty speech reference")
    if published < LIMITS["english_references"]:
        failures.append("English aligner references")
    rates = {}
    for metric, num, den in (("frames", "same", "frames"), ("character_edits", "edits", "chars"),
                             ("exact", "exact", "boundaries"), ("within_one", "within_one", "boundaries"),
                             ("published", "token_matches", "token_frames")):
        value = totals[num] / totals[den] if totals[den] else None
        rates[metric] = value
        if value is None or (value > LIMITS[metric] if metric == "character_edits" else value < LIMITS[metric]):
            failures.append(metric)
    return dict(passed=not failures, failures=failures, limits=dict(LIMITS), totals=totals,
                rates=rates, speech_chars=speech_chars, recordings_by_language=dict(speech),
                english_references=published, clips=len(rows))
