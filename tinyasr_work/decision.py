"""The whole pinned cohort is required in both precisions."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from . import run

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_text())
FAMILY = "tinyasr_zipformer"
COUNTS = {"en_us": 10, "es_419": 5, "it_it": 5, "pt_br": 5}
EXPECTED = [
    (f"{locale}/{i}", locale, lang) for lang, locale in enumerate(COUNTS) for i in range(COUNTS[locale])
]


def identity(path):
    with path.open("rb") as stream:
        return dict(size=path.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def valid_ids(ids, lang, frames):
    allowed = set(run.allowed(lang))
    return (
        isinstance(ids, list)
        and 0 < len(ids) <= 3 * frames
        and all(type(i) is int and i != 0 and i in allowed for i in ids)
    )


def valid_result(hyp, lang, frames):
    if not isinstance(hyp, dict) or hyp.get("error"):
        return False
    times = hyp.get("emission_frames")
    return (
        type(hyp.get("length")) is int
        and hyp["length"] == frames
        and valid_ids(hyp.get("ids"), lang, frames)
        and isinstance(times, list)
        and len(times) == len(hyp["ids"])
        and all(type(t) is int and 0 <= t < frames for t in times)
        and times == sorted(times)
        and max(Counter(times).values()) <= 3
    )


def decide(rows):
    return evaluate(rows, ("fixed", *run.VARIANTS))


def evaluate(rows, stages):
    """Intermediate checks stop conversion before a failed stage can feed the next one."""
    failures = []
    seen = set()
    waveforms = set()
    matches = dict.fromkeys(stages, 0)
    if len(rows) != len(EXPECTED) or not EXPECTED:
        failures.append("missing or extra clips")
    for row, (key, locale, lang) in zip(rows, EXPECTED):
        n = row.get("frames")
        digest = row.get("input_sha256")
        wav = row.get("wav_sha256")
        if (
            row.get("id") != key
            or row.get("language") != locale
            or type(row.get("lang_id")) is not int
            or row["lang_id"] != lang
            or row.get("error")
            or type(n) is not int
            or not 16 <= n <= run.WINDOW
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or digest in seen
            or not isinstance(wav, str)
            or not re.fullmatch("[0-9a-f]{64}", wav)
            or wav in waveforms
            or type(row.get("samples")) is not int
            or (row["samples"] + 80) // 160 != n
            or not isinstance(row.get("transcript"), str)
            or not row["transcript"].strip()
        ):
            failures.append(f"{key} invalid clip or duplicate input")
            continue
        seen.add(digest)
        waveforms.add(wav)
        valid = run.length(n)
        ref = row.get("pytorch")
        if not valid_result(ref, lang, valid):
            failures.append(f"{key} invalid PyTorch reference")
            continue
        for stage in stages:
            got = row.get(stage)
            if not valid_result(got, lang, valid):
                failures.append(f"{key} invalid {stage} result")
            elif (
                got["ids"] != ref["ids"]
                or got["emission_frames"] != ref["emission_frames"]
                or got.get("ids_equal", True) is not True
            ):
                failures.append(f"{key} {stage} token or emission mismatch")
            else:
                matches[stage] += 1
    return dict(
        passed=not failures,
        failures=failures,
        clips=len(rows),
        matches=matches,
        required_by_language=COUNTS,
        fleurs=PINS["fleurs"],
        reference="PyTorch FP32 CPU, unpadded",
    )
