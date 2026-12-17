"""Paired transcript decisions shared by Qwen3-ASR and Speech2TextMetadata."""
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "asr"))
from smoke import edits, words

CHARACTERS = {"cmn_hans_cn", "yue_hant_hk", "ja_jp", "th_th", "km_kh", "lo_la", "my_mm"}


def units(text, lang):
    """Keep the LibriSpeech scorer, retaining combining marks in non-English words."""
    if lang == "en":
        return words(text)
    s = unicodedata.normalize("NFKC", text).lower()
    if lang in CHARACTERS:
        return [c for c in s if not (unicodedata.category(c)[0] in "PZ" or c.isspace())]
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in s).split()


def score(rows, expected, lang, *, chat=True):
    """Score one language. Use integer counts for both inclusive boundaries."""
    ids = [r["id"] for r in rows]
    complete = sorted(ids) == sorted(expected) and len(set(ids)) == len(expected)
    failures = []
    for r in rows:
        ref, original, lite = (units(r[key], lang) for key in ("reference", "original", "litert"))
        n = len(ref)
        r.update(units=n, original_units=len(original), original_edits=edits(ref, original))
        if chat:
            r["chat_edits"] = edits(ref, units(r["chat"], lang))
        r.update(litert_edits=edits(ref, lite), vs_original=edits(original, lite),
                 identical=lite == original, exact_text=r["original"] == r["litert"])
        if (original and not lite) or (r["original"].strip() and not r["litert"].strip()):
            failures.append(dict(id=r["id"], reason="empty"))
        if 2 * r["litert_edits"] > n >= 2 * r["original_edits"]:
            failures.append(dict(id=r["id"], reason="crossed 0.5"))
    totals = {key: sum(r[key] for r in rows)
              for key in ("units", "original_units", "original_edits", "litert_edits", "chat_edits",
                          "vs_original", "identical", "exact_text") if chat or key != "chat_edits"}
    n = totals["units"]
    for key in (("original", "chat", "litert") if chat else ("original", "litert")):
        totals[key + "_rate"] = totals[key + "_edits"] / n if n else None
    totals["vs_original_rate"] = (totals["vs_original"] / totals["original_units"]
                                  if totals["original_units"] else None)
    if 10 * totals["original_edits"] > 3 * n:
        failures.append(dict(id=None, reason="the source model itself is above 0.3 with this prompt"))
    totals["pass"] = bool(complete and n and not failures and
                          100 * (totals["litert_edits"] - totals["original_edits"]) <= n)
    return dict(totals, metric="CER" if lang in CHARACTERS else "WER", clips=len(rows),
                complete=complete, failures=failures)
