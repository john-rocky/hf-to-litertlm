"""Line headers, text boundaries and replay of saved CPU check reports."""
import json
import os
from pathlib import Path
import random
import re
import unicodedata

import pytest

from test_unlimited_ocr import example
from ocr_check import fixtures
from unlimitedocr1_work.score import clean_text, parse, score, stream_prefix


# Independent line-by-line display reader. Check the delimiter after matching.
COORD = r"(1000|[0-9]{1,3})"
HEADER = re.compile((
    r"^[ \t]*(?:(<\|det\|>)|(?:<PAGE>[ \t]*)?<BLOCK>)[ \t]*([^\[\]<>]+?)(?:<LEVEL[0-9]+>)?[ \t]*"
    r"\[[ \t]*COORD[ \t]*,[ \t]*COORD[ \t]*,[ \t]*COORD[ \t]*,[ \t]*COORD[ \t]*\][ \t]*"
).replace("COORD", COORD), re.ASCII)


def read_line(line):
    match = HEADER.match(line)
    if not match:
        return None
    det, label, *values = match.groups()
    delimiter = "<|/det|>" if det else "<FORK>"
    if not line.startswith(delimiter, match.end()):
        return None
    end = match.end() + len(delimiter)
    if any(c != "\t" and not " " <= c <= "~" for c in line[:end]):
        return None
    x1, y1, x2, y2 = [min(999, int(value)) for value in values]
    label = label.strip(" \t")
    if label and x1 < x2 and y1 < y2:
        return label, [x1, y1, x2, y2], end


def display_boxes(reply):
    for line in re.split(r"\r\n|\r|\n", reply, flags=re.ASCII):
        if header := read_line(line):
            yield header[:2]


def check_boxes(reply):
    prefix, boxes, valid = parse(reply)
    assert [(b["label"], b["box"]) for b in boxes] == list(display_boxes(reply))
    return prefix, boxes, valid


def test_saved_replies():
    """Set UNLIMITED_OCR_CHECKS to a path list of saved ocr_check.json files."""
    reports = os.environ.get("UNLIMITED_OCR_CHECKS")
    if not reports:
        pytest.skip("requires saved CPU check reports")
    replies = []
    for path in reports.split(os.pathsep):
        pages = json.loads(Path(path).read_text(encoding="utf-8"))["pages"]
        assert pages
        for page in pages:
            for side in ("original_raw", "bundle_raw"):
                reply = page[side]
                replies.append(reply)
                check_reading(reply)
        print(path, len(pages) * 2, "replies checked")
    for reply in mix_replies(replies):
        check_reading(reply)
    print("10000 randomized replies checked")


@pytest.fixture
def notice():
    units = next(p["units"] for p in fixtures([]) if p["file"] == "notice.png")
    tags = [f"<|det|>title [10,{y},20,{y+10}]<|/det|>" for y in range(10, 90, 20)]
    text = "\n".join(tag + line for tag, line in zip(tags, units, strict=True))
    return dict(example(), units=units, original_raw=text, bundle_raw=text), tags


@pytest.mark.parametrize("side", ["original_raw", "bundle_raw"])
@pytest.mark.parametrize("change", ["moved", "joined", "prefix", "reverse_x", "reverse_y", "zero_height", "zero_width"])
def test_lost_box(notice, side, change):
    row, tags = notice
    text = row[side]
    row[side] = {
        "moved": text.replace(tags[1], "").replace(tags[2], tags[1] + tags[2]),
        "joined": text.replace("\n", "", 1),
        "prefix": "x" + text,
        "reverse_x": text.replace("[10,10,20,20]", "[20,10,10,20]"),
        "reverse_y": text.replace("[10,10,20,20]", "[10,20,20,10]"),
        "zero_height": text.replace("[10,10,20,20]", "[10,10,20,10]"),
        "zero_width": text.replace("[10,10,20,20]", "[10,10,10,20]"),
    }[change]
    _, boxes, valid = check_boxes(row[side])
    assert len(boxes) == 3 and not valid
    result = score([row], [])
    page = result["pages"][0]
    assert not result["passed"] and not page["passed"] and not page["rules"]["layout"]
    assert page["tie"]["eligible"] and not page["near_tie"]
    assert not page["rules"]["complete"] and page["readable"] == (side != "original_raw")


def test_equivalent_lines(notice):
    row, tags = notice
    row["original_raw"] = row["original_raw"].replace("\n", "\n\n", 1)
    row["bundle_raw"] = row["bundle_raw"].replace(tags[1], tags[1] + "\n")
    result = score([row], [])
    assert result["passed"] and result["edits"] == 0 and not result["near_tie"]
    assert result["pages"][0]["layout"]["text_edits"] == [0] * 4


@pytest.mark.parametrize("side", ["original_raw", "bundle_raw"])
@pytest.mark.parametrize("change", ["count", "label", "order", "malformed"])
def test_structure_cannot_be_excused(notice, side, change):
    row, tags = notice
    title = tags[0].replace("title", "heading")
    text = row["original_raw"] = row["bundle_raw"] = row[side].replace(tags[0], title)
    row[side] = {
        "count": text + "\n" + tags[-1],
        "label": text.replace("heading", "body"),
        "order": text.replace("title", "heading", 1).replace("heading", "title", 1),
        "malformed": text + "\n<BLOCK> [1,2,3,4]<FORK>",
    }[change]
    page = score([row], [])["pages"][0]
    assert page["tie"]["eligible"] and not page["near_tie"]
    assert not page["passed"] and not page["rules"]["layout"]


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
def test_line_grammar(newline):
    text = newline.join(["intro", "\t<PAGE>\t<BLOCK> part 1 <LEVEL2> [ 0, 01, 1000, 3 ] <FORK>body",
                         "more", "<|det|>123[0,0,1,1]<|/det|>", "<BLOCK>-[0,0,1,1]<FORK>end"])
    prefix, boxes, valid = check_boxes(text)
    assert valid and prefix == "intro"
    assert boxes == [
        dict(label="part 1", box=[0, 1, 999, 3], text="body\nmore"),
        dict(label="123", box=[0, 0, 1, 1], text=""),
        dict(label="-", box=[0, 0, 1, 1], text="end"),
    ]


@pytest.mark.parametrize("bad", [
    "before<BLOCK>text[1,2,3,4]<FORK>", "<PAGE><|det|>text[1,2,3,4]<|/det|>",
    "<BLOCK>text[1,2,3,4]<|/det|>", "<|det|>text[1,2,3,4]<FORK>", "<BLOCK>text[1,2,3,4]",
    "<BLOCK>text[999,0,1000,1]<FORK>", "<BLOCK>text[01,02,0003,04]<FORK>",
    "<BLOCK>text[1,\n2,3,4]<FORK>", "<BLOCK>text\n[1,2,3,4]<FORK>",
    "<|ref|><BLOCK>text[1,2,3,4]<FORK><|/ref|>", "<|det|>text [[1,2,3,4]]<|/det|>",
    "\u2028<BLOCK>text[1,2,3,4]<FORK>", "<|/det|>", "<FORK>",
])
def test_unconsumed_tags(bad):
    _, boxes, valid = check_boxes(bad)
    assert not boxes and not valid


def test_preamble_and_boxes_contribute_separately():
    tag = "<BLOCK>text[1,2,3,4]<FORK>"
    original = "Ａz\n" + tag + "read here" + "x" * 100 + "\n" + tag + "tail"
    bundle = "A\n" + tag + "zread here" + "x" * 100 + "\n" + tag + "tail"
    row = dict(example(), original_raw=original, bundle_raw=bundle, repeat_ids=None)
    result = score([row], [])
    layout = result["pages"][0]["layout"]
    assert result["passed"] and result["edits"] == 2
    assert layout["preamble_edits"] == 1 and layout["text_edits"] == [1, 0]
    row["bundle_raw"] = bundle.replace("x\n", "\n").replace("tail", "xtail")
    result = score([row], [])
    assert result["edits"] == 4 and not result["rules"]["page"] and not result["rules"]["pool"]


def test_prefix_and_label_whitespace():
    text = "<|ref|>note<|/ref|>\n<BLOCK> \tname \t[1,2,3,4]<FORK>body"
    prefix, boxes, valid = check_boxes(text)
    assert valid and prefix == "note" and boxes[0]["label"] == "name"
    assert not check_boxes(text.replace("\n", ""))[2]


def test_empty_box_still_counts(notice):
    row, tags = notice
    row["original_raw"] += "\n" + tags[0]
    row["bundle_raw"] = row["original_raw"]
    assert score([row], [])["passed"]
    row["bundle_raw"] = row["bundle_raw"].removesuffix(tags[0])
    result = score([row], [])
    assert not result["passed"] and not result["near_tie"] and result["edits"] == 0


def reference_text(raw, *, whole=True):
    """Independent reading text, with streaming cutoffs only on a complete input."""
    if whole:
        for start, end in [("<|det|>", "<|/det|>"), ("<BLOCK>", "<FORK>"), ("<", ">")]:
            before, marker, after = raw.rpartition(start)
            if marker and end not in after:
                raw = before
    gap = r"[\x09-\x0d \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*"
    for pattern in (r"<\|det\|>[^<]*<\|/det\|>", r"<BLOCK>[^<\[]*(?:<LEVEL[0-9]+>)?" + gap + r"(?:\[[^]]*\])?<FORK>"):
        raw = re.sub(pattern, "\n", raw, flags=re.ASCII)
    raw = re.sub(r"</t[dh]>" + gap + r"<t[dh][^>]*>", " | ", raw, flags=re.ASCII)
    raw = re.sub("<[^>]*>", " ", raw.replace("</tr>", "\n"), flags=re.ASCII)

    def trim(c):
        return unicodedata.category(c).startswith("Z") or 9 <= ord(c) <= 13 or 28 <= ord(c) <= 31

    result = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        left, right = 0, len(line)
        while left < right and trim(line[left]):
            left += 1
        while right > left and trim(line[right - 1]):
            right -= 1
        if left < right:
            result.append(" ".join(filter(None, line[left:right].split(" "))))
    return "\n".join(result)


def check_reading(reply):
    expected = reference_text(reply)
    assert clean_text(stream_prefix(reply)) == expected
    prefix, boxes, valid = check_boxes(reply)
    assert valid
    # Cell breaks can span a removed header in a whole reply. Compare
    # each segment independently, preserving its original line endings.
    segments = [""]
    for line in re.split(r"(\r\n|\r|\n)", reply, flags=re.ASCII):
        if header := read_line(line):
            segments.append(line[header[2]:])
        else:
            segments[-1] += line
    assert [prefix, *(b["text"] for b in boxes)] == [reference_text(s, whole=False) for s in segments]


def test_cell_break_stops_at_box_boundary():
    raw = "first</td>\n<|det|>text[1,2,3,4]<|/det|><td>second"
    check_reading(raw)
    assert reference_text(raw) == "first | second"
    assert parse(raw)[0] == "first" and parse(raw)[1][0]["text"] == "second"


def mix_replies(replies):
    rng = random.Random(703)
    headers, tags, cells, words = [], [], [], []
    for raw in replies:
        headers.extend(re.findall(r"<\|det\|>[^<]*<\|/det\|>", raw, re.ASCII))
        body = re.sub(r"<\|det\|>[^<]*<\|/det\|>", "", raw, flags=re.ASCII)
        tags.extend(re.findall(r"<[^>]*>", body, re.ASCII))
        cells.extend(re.findall(r"<t[dh]>[^<]*</t[dh]>", body, re.ASCII))
        words.extend(re.sub("<[^>]*>", " ", body, flags=re.ASCII).split())
    refs = [f"<|ref|>{word}<|/ref|>" for word in words]
    groups = [tags, cells, words, refs, [" ", "   ", "\t", "\xa0", "\u3000"], ["\n", "\r", "\r\n"]]

    def segment():
        return "".join(rng.choice(rng.choice(groups)) for _ in range(rng.randrange(16)))

    for _ in range(10_000):
        parts = [segment()]
        for _ in range(rng.randrange(4)):
            parts.extend([rng.choice(groups[-1]), rng.choice(headers), segment()])
        yield "".join(parts)


@pytest.mark.parametrize("side", ["original_raw", "bundle_raw"])
@pytest.mark.parametrize("bad", [
    "<|det|>text [٨٦, ٦٣, ٧٥٣, ٩١]<|/det|>", "\u180e<|det|>text [1,2,3,4]<|/det|>",
    "<PAGE>\xa0<BLOCK>text[1,2,3,4]<FORK>", "<BLOCK>字[1,2,3,4]<FORK>",
    "<BLOCK>text<LEVEL٢>[1,2,3,4]<FORK>", "<BLOCK>text[1,2,3,4]\u2009<FORK>",
    "<BLOCK>x\x00[1,2,3,4]<FORK>", "<BLOCK>x\x7f[1,2,3,4]<FORK>",
    "\v<BLOCK>text[1,2,3,4]<FORK>", "<BLOCK>\x85[1,2,3,4]<FORK>",
])
def test_unsafe_header(side, bad):
    row = example()
    row[side] = bad + "read here"
    page = score([row], [])["pages"][0]
    assert not page["layout"][side.removesuffix("_raw") + "_valid"]
    assert not page["passed"] and not page["near_tie"] and not page["rules"]["complete"]


def test_visible_reference_words(notice):
    row, _ = notice
    row.update(repeat_ids=None, bundle_raw=row["bundle_raw"] + "<|ref|>Additional paragraph<|/ref|>")
    result = score([row], [])
    page = result["pages"][0]
    assert page["rules"]["layout"] and page["rules"]["kept"]
    assert page["edits"] == 19 and not page["rules"]["page"] and not result["rules"]["pool"]
    assert not page["passed"] and not result["passed"]


def test_reference_words_count_for_units_and_completeness():
    row = dict(example(), original_raw="<|ref|>read here<|/ref|>", bundle_raw="<b> \n</b>")
    page = score([row], [])["pages"][0]
    assert page["readable"] and page["lost"] == ["read here"]
    assert not page["rules"]["complete"] and page["characters"] == page["edits"] == 8
    assert score([dict(row, bundle_raw="read here")], [])["passed"]


def test_table_headers_and_cells():
    raw = "<BLOCK>table[1,2,3,4]<FORK><tr><th>East</th><th>West</th></tr>"
    row = dict(example(), units=["East", "West"], original_raw=raw, bundle_raw=raw.replace("th", "td"))
    result = score([row], [])
    assert result["passed"] and result["edits"] == 0 and result["characters"] == 9
    assert result["pages"][0]["original"]["text"] == "East | West"


@pytest.mark.parametrize("tail", ["\n", "\r\n", " \t", "<b></b>", "\x85"])
def test_empty_image_with_readable_page(tail):
    image = "<|det|>image [0,0,9,9]<|/det|>"
    row = dict(example(), file="image", original_raw=image + tail, bundle_raw=image)
    result = score([row, example()], [])
    first, second = result["pages"]
    assert result["passed"] and first["rules"]["complete"] and first["passed"]
    assert first["characters"] == first["edits"] == 0 and not first["readable"] and second["readable"]


def test_streaming_is_whole_reply_only():
    raw = "before <unfinished\n<BLOCK>text[0,0,2,2]<FORK>after<unfinished"
    prefix, boxes, valid = parse(raw)
    assert valid and prefix == reference_text("before <unfinished", whole=False) == "before <unfinished"
    assert boxes[0]["text"] == "after"
    for suffix in ("<BLOCK>text", "<|det|>text", "<BLOCK>text<|det|>text", "<partial"):
        assert clean_text(stream_prefix("one" + suffix)) == reference_text("one" + suffix) == "one"


@pytest.mark.parametrize("gap", ["\t", "\v", "\x1c", "\x85", "\xa0", "\u180e", "\u2028", "\u2029", "\u3000"])
def test_unicode_body(gap):
    raw = f"{gap}前言{gap}\r<BLOCK>x[1,2,3,4]<FORK>中文</td>{gap}<th title='한'>한글{gap}٨٦😀"
    check_reading(raw)
    assert (" | " in parse(raw)[1][0]["text"]) == (gap not in ("\x1c", "\u180e"))
