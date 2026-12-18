"""Unlimited-OCR runtime evidence, tag parsing and page exceptions."""
from itertools import zip_longest
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ocr_check import compact, decide, distance

EOS = 1  # Checked against config, generation config and tokenizer at preflight.
LIMIT = 1024
# Only CR, LF and CRLF start lines. A header consumes the entire line
# prefix through its delimiter, including any indentation and page marker.
H = r"[ \t]*"
COORD = r"(1000|[0-9]{1,3})"
HEADER = re.compile(
    rf"(?:\A|(?<=[\r\n])){H}(?:(<\|det\|>)|(?:<PAGE>{H})?<BLOCK>)"
    rf"(?>{H})([^\r\n\[\]<>]+?)(?:<LEVEL[0-9]+>)?{H}"
    rf"\[{H}{COORD}{H},{H}{COORD}{H},{H}{COORD}{H},{H}{COORD}{H}\]{H}"
    r"(?(1)<\|/det\|>|<FORK>)", re.ASCII
)
SAFE_HEADER = re.compile(r"[ -~\t]+", re.ASCII)
STRAY = re.compile(r"<[ \t]*\|?[ \t]*/?[ \t]*det\b|\|/?det\|>|<BLOCK>|<FORK>", re.ASCII | re.I)
REF_TAG = re.compile(r"<\|(/?)ref\|>", re.ASCII)

# The cell separator uses Unicode White_Space. Line trimming instead
# includes the four information separators and excludes next-line.
SEPARATORS = (" \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
              "\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000")
SPACE = rf"[\t-\r\x85{SEPARATORS}]"
TRIM = "\t\n\v\f\r\x1c\x1d\x1e\x1f" + SEPARATORS
V1 = re.compile(r"<\|det\|>[^<]*<\|/det\|>", re.ASCII)
V2 = re.compile(rf"<BLOCK>[^<\[]*(?:<LEVEL[0-9]+>)?{SPACE}*(?:\[[^\]]*\])?<FORK>", re.ASCII)
CELL = re.compile(rf"</t[dh]>{SPACE}*<t[dh][^>]*>", re.ASCII)
TAG = re.compile(r"<[^>]*>", re.ASCII)
LINES = re.compile(r"\r\n?|\n", re.ASCII)
SPACES = re.compile(r" {2,}", re.ASCII)


def stream_prefix(text):
    """Hide unfinished markup once, before splitting the reply into boxes."""
    for opening, closing in (("<|det|>", "<|/det|>"), ("<BLOCK>", "<FORK>"), ("<", ">")):
        start = text.rfind(opening)
        if start >= 0 and text.find(closing, start) < 0:
            text = text[:start]
    return text


def clean_text(text):
    """Render a segment of the visible reply, before OCR normalization."""
    text = V1.sub("\n", text)
    text = V2.sub("\n", text)
    text = CELL.sub(" | ", text).replace("</tr>", "\n")
    lines = LINES.split(TAG.sub(" ", text))
    return "\n".join(SPACES.sub(" ", line) for raw in lines if (line := raw.strip(TRIM)))


def paired_refs(raw):
    """Check reference boundaries without removing their visible contents."""
    inside = False
    for tag in REF_TAG.finditer(raw):
        if bool(tag[1]) != inside:
            return False
        inside = not inside
    return not inside


def emitted_ids(page):
    ids = page.get("bundle_ids")
    if (page.get("bundle_ids_from") == "emitted" and isinstance(ids, list)
            and len(ids) <= LIMIT and all(type(i) is int and i >= 0 for i in ids)
            and EOS not in ids[:-1]):
        return ids
    return None


def parse(text):
    """Split only at kept line headers. Any tag left in the text invalidates the reply."""
    blocks = []
    visible = stream_prefix(text)
    # A truncated header is still a malformed reply.
    valid = not STRAY.search(text[len(visible):])

    def content(raw):
        nonlocal valid
        if STRAY.search(raw) or not paired_refs(raw):
            valid = False
        return clean_text(raw)

    start = 0
    current = preamble = {}
    for match in HEADER.finditer(visible):
        if not SAFE_HEADER.fullmatch(match[0]):
            continue  # Unconsumed openers always invalidate the reply.
        _, label, *coords = match.groups()
        label = label.strip(" \t")
        left, top, right, bottom = (min(int(n), 999) for n in coords)
        if not label or left >= right or top >= bottom:
            continue  # The unconsumed tag will be caught by content().
        current["text"] = content(visible[start:match.start()])
        current = dict(label=label, box=[left, top, right, bottom])
        blocks.append(current)
        start = match.end()
    current["text"] = content(visible[start:])
    return preamble["text"], blocks, valid


def compare_layout(a, b, prefix_a, prefix_b):
    same_count = len(a) == len(b)
    same_labels = [x["label"] for x in a] == [x["label"] for x in b]
    deltas = []
    if same_count:
        deltas = [[abs(x - y) for x, y in zip(left["box"], right["box"])] for left, right in zip(a, b)]
    # Count unmatched text against an empty string even when the box count already fails.
    prefix_edits = distance(compact(prefix_a), compact(prefix_b))
    text_edits = [distance(compact(left["text"]), compact(right["text"]))
                  for left, right in zip_longest(a, b, fillvalue={"text": ""})]
    return dict(original=a, bundle=b, deltas=deltas, same_count=same_count, same_labels=same_labels,
                original_preamble=prefix_a, bundle_preamble=prefix_b, preamble_edits=prefix_edits,
                text_edits=text_edits, grouped_edits=prefix_edits + sum(text_edits),
                passed=same_labels and all(max(d) <= 20 for d in deltas))


def near_tie(page):
    stats = dict(step=None, margin=None, second=False, repeat=None, eligible=False)
    ref = page.get("original_ids")
    hyp = emitted_ids(page)
    if not isinstance(ref, list) or hyp is None:
        return stats
    # The reference stores EOS separately. Align the actual generation steps.
    expected = ref + ([EOS] if page.get("original_finish") == "stop" else [])
    step = next((i for i, (a, b) in enumerate(zip(expected, hyp)) if a != b), None)
    stats["step"] = step
    if step is not None and step < len(page.get("top2", [])):
        ids, logits = page["top2"][step]
        margin = logits[0] - logits[1]
        repeat = page.get("repeat_ids")
        threads = page.get("repeat_threads")
        stable = None if repeat is None else (type(threads) is int and threads == 4 and repeat == ref
                                              and page.get("original_finish") in ("stop", "length")
                                              and page.get("repeat_finish") == page["original_finish"])
        stats.update(margin=margin, second=hyp[step] == ids[1], repeat=stable, best_id=ids[0],
                     second_id=ids[1], bundle_id=hyp[step],
                     eligible=0 <= margin < .1 and expected[step] == ids[0] and hyp[step] == ids[1] and stable is True)
    return stats


def score(pages, languages):
    def reading(prefix, boxes):
        # A newline also keeps normalization from composing across boxes.
        return "\n".join(filter(None, [prefix, *(box["text"] for box in boxes)]))

    prepared = []
    for p in pages:
        prefix_a, left, original_ok = parse(p.get("original_raw") or "")
        prefix_b, right, bundle_ok = parse(p.get("bundle_raw") or "")
        a = reading(prefix_a, left)
        b = reading(prefix_b, right)
        layout = compare_layout(left, right, prefix_a, prefix_b)
        layout.update(original_valid=original_ok, bundle_valid=bundle_ok)
        layout["passed"] &= original_ok and bundle_ok
        row = dict(p, layout=layout, tie=near_tie(p),
                   original=dict(text=a, finish=p.get("original_finish"), tokens=p.get("original_tokens"),
                                 sampled_tokens=p.get("original_sampled_tokens"), finish_source="token_ids"),
                   bundle=dict(p.get("bundle") or {}, text=b, finish=p.get("bundle_finish"),
                               tokens=p.get("bundle_tokens")))
        if not all(isinstance(p.get(k), str) for k in ("original_raw", "bundle_raw")):
            row["error"] = "missing reply"
        prepared.append(row)
    result = decide(prepared, .02, .02, [lang for lang in languages if lang != "multilingual"])
    result.update(near_tie=[p["file"] for p in result["pages"] if p["near_tie"]],
                  layout_limit=20, margin_limit=.1)
    return result
