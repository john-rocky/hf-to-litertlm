"""Synthetic page decisions, no model or Hub imports."""
from contextlib import nullcontext
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def page(size, errors=0):
    return dict(language="en", units=["read"], original=dict(text="read" + "a" * (size - 4), finish="stop"),
                bundle=dict(text="read" + "a" * (size - 4) + " " * errors, finish="stop"))


def score(*pages, languages=None):
    from ocr_check import decide
    return decide(pages, 0.01, 0.005, languages or [])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_page_boundary(n):
    # Two edits allowed, even at 299 characters. The second page keeps the pool below its limit.
    result = score(page(299, n), page(501))
    assert result["rules"]["pool"] and result["passed"] == (n <= 2)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_pool_boundary(n):
    result = score(page(400, n))
    assert result["rules"]["page"] and result["passed"] == (n <= 2)


def test_lost_unit():
    p = page(1000)
    p["bundle"]["text"] = "dead" + "a" * 996
    result = score(p)
    assert result["edits"] == 1 and result["failed_rules"] == ["kept"]
    assert result["pages"][0]["lost"] == ["read"]


def test_normalize_units_only():
    p = page(1000)
    p["units"] = ["ｒ e\na d", "xyz"]
    p["original"]["text"] += "xyz"
    p["bundle"]["text"] = "ｒ e\na d" + "a" * 996 + "xy!"
    result = score(p)
    row = result["pages"][0]
    assert row["reference_hits"] == p["units"] and row["kept"] == p["units"][:1]
    assert result["passed"] and result["edits"] == 5 and not row["lost"]


def test_sound_reference():
    p = dict(page(20), units=["absent"])
    assert score(p, page(20))["passed"]
    assert score(p, p, page(20))["verdict"] == "inconclusive"
    assert score(page(20), languages=["vi"])["verdict"] == "inconclusive"
    assert score(dict(p, language="vi"), page(20), languages=["vi"])["verdict"] == "inconclusive"


def test_missing_empty_crash_and_limit():
    assert not score()["passed"]
    for bad in (None, {}, dict(page(20), error="crash"), dict(page(20), bundle={"text": "", "finish": "stop"})):
        assert not score(page(5000), bad)["passed"]
    p = page(300)
    p["bundle"]["finish"] = "length"
    assert score(p)["failed_rules"] == ["finish"]
    p["original"]["finish"] = "length"
    assert score(p)["passed"]


def test_sequential_rope_regression():
    result = score(*(page(size, n) for size, n in zip([393, 116, 77, 65, 67], [2, 216, 2, 0, 1])))
    assert not result["passed"] and result["failed_rules"] == ["page", "pool"]
    assert result["characters"] == 718 and result["edits"] == 221
    assert [p["rules"]["page"] for p in result["pages"]] == [True, False, False, True, True]


def test_fixture_selection_and_integrity():
    import ocr_check as ocr
    rows = list(ocr.fixtures(ocr.EXTRA))
    assert len(rows) == 17 and not any("error" in row for row in rows)
    assert len(list(ocr.fixtures(["ne", "en"]))) == 9


def test_distinct_pages():
    import ocr_check as ocr
    pages = []
    for row in ocr.fixtures([]):
        if row["language"] == "en":
            text = " ".join(row["units"]) if row["file"] in {"paragraph.png", "label.png", "table.png"} else "?"
            reply = dict(text=text, finish="stop")
            pages.append(dict(row, original=reply, bundle=reply))
    structured = "Station,Morning,Evening\nHarbor,1540,1390\nCentral,2675,2830"
    flat = pages[1]["original"]["text"]
    for ordinary, probe, readable in [(structured, structured, 3), (structured, "?", 3),
                                      ("?", structured, 2), ("?", flat, 2)]:
        reply = dict(text=ordinary, finish="stop")
        pages[1] = dict(pages[1], original=reply, bundle=reply)
        extra = dict(text=probe, finish="stop")
        result = score(*pages, dict(pages[1], prompt=ocr.TABLE, original=extra, bundle=extra))
        assert result["verdict"] == "inconclusive"
        assert (result["readable"], result["eligible"]) == (readable, 7)
        if probe != structured:
            excluded, = result["table_probes"]
            assert excluded["original"]["text"] == probe


def test_decimal_allowance():
    from ocr_check import decide
    for errors in (29, 30):
        result = decide([page(100, errors)], 0.29, 1, [])
        assert result["pages"][0]["allowed"] == 29
        assert result["passed"] == (errors == 29)


def live(monkeypatch, tmp_path, rows, replies, languages=None):
    """Drive compare through the public conversation surface with scripted responses."""
    import ocr_check as ocr
    distribution = ocr.importlib.metadata.distribution

    def installed(name):
        if name in ("litert-lm", "litert-lm-api"):
            return SimpleNamespace(version="0.20.1")
        return distribution(name)

    monkeypatch.setattr(ocr.importlib.metadata, "distribution", installed)
    monkeypatch.setattr(ocr, "runtime_context", lambda conv: 1024)
    lm = MagicMock()
    monkeypatch.setitem(sys.modules, "litert_lm", lm)
    engine = lm.Engine.return_value.__enter__.return_value
    engine.eos_token_ids = [[2]]
    budgets = []

    def chat(*, sampler_config, max_output_tokens):
        budgets.append(max_output_tokens)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, count = reply
        conv = SimpleNamespace(send_message=lambda msg: SimpleNamespace(contents=text),
                               get_benchmark_info=lambda: SimpleNamespace(last_decode_token_count=count,
                                                                        last_prefill_token_count=1))
        return nullcontext(conv)

    engine.create_conversation.side_effect = chat
    settings = dict(languages=languages or [], stops=[2], ids={"OCR:": [1], ocr.TABLE: [1]})
    return ocr.compare("model", rows, settings, tmp_path, .01, .005, 512), budgets


@pytest.mark.parametrize("failure", [None, "reference", "bundle"])
def test_chinese_reply_cp1252(monkeypatch, tmp_path, failure):
    import ocr_check as ocr
    import paddleocr_vl_export as worker

    monkeypatch.setattr(ocr, "BASE", ("chinese",))
    chinese, = ocr.fixtures([])
    text = " ".join(chinese["units"])
    settings = dict(languages=["zh"], ids={"OCR:": [1]}, stops=[2])
    cfg = SimpleNamespace(image_token_id=1, text_config=SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(worker, "configuration", lambda path: cfg)
    monkeypatch.setattr(worker, "weights", lambda *args: {})
    monkeypatch.setattr(worker.torch, "set_num_threads", lambda n: None)
    model = MagicMock()
    model.float.return_value.eval.return_value.generate.return_value = worker.torch.tensor([[1, 3, 2]])
    transformers = SimpleNamespace(PaddleOCRVLForConditionalGeneration=lambda cfg: model)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    tokenizer = MagicMock()
    tokenizer.from_file.return_value.decode.return_value = text
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=tokenizer))
    error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "无效")
    if failure == "reference":
        tokenizer.from_file.return_value.decode.side_effect = error

    stdout = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(stdout, encoding="cp1252"))
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    worker.reference(tmp_path, tmp_path, settings)
    rows = json.loads((tmp_path / "pages.json").read_text(encoding="utf-8"))
    reply = error if failure == "bundle" else (text, 2)
    result, _ = live(monkeypatch, tmp_path, rows, [reply], languages=["zh"])
    row, = result["pages"]
    assert row["file"] == "chinese.png"
    if failure:
        assert not result["passed"] and not row["rules"]["complete"]
        assert row["error"].startswith(f"{failure}: UnicodeDecodeError")
    else:
        assert result["passed"] and row["original"]["text"] == row["bundle"]["text"] == text
        assert stdout.getvalue().count(text.encode("cp1252", errors="backslashreplace")) == 2


def table(text, prompt="Table Recognition:"):
    return dict(file="table.png", prompt=prompt, units=["Harbor"], original=dict(text=text, finish="stop"))


def test_structured_probe(monkeypatch, tmp_path):
    texts = ["Station | Morning\nHarbor | 1540", "<table><tr><td>Harbor</td></tr></table>",
             "<fcel>Harbor<fcel>1540<nl>"]
    replies = [*texts, "Harbor 1540"]
    rows = [table("Harbor", "OCR:")] + [table(t) for t in replies]
    result, calls = live(monkeypatch, tmp_path, rows, [("Harbor", 2)] + [(t, 8) for t in replies])
    assert calls == [513] * 5 and result["passed"]
    assert (result["characters"], result["edits"]) == (6, 0)
    checks = result["pages"][1:]
    assert [p["bundle"]["finish"] for p in checks] == ["stop"] * 3
    assert [p["original"]["text"] for p in checks] == texts
    assert all(not p["eligible"] and not p["readable"] for p in checks)
    probe, = result["table_probes"]
    assert probe["original"]["text"] == probe["bundle"]["text"] == "Harbor 1540"
    assert probe["reason"]


@pytest.mark.parametrize("message", ["", "crash"])
@pytest.mark.parametrize("side", ["original", "bundle"])
def test_probe_crash(monkeypatch, tmp_path, side, message):
    flat = table("Harbor", "OCR:")
    probe = table("<table>Harbor</table>")
    if side == "original":
        probe = dict(table("Harbor"), error=message)
    result, calls = live(monkeypatch, tmp_path, [flat, probe], [("Harbor", 2), RuntimeError(message)])
    assert not result["passed"] and not result["table_probes"]
    assert not result["rules"]["complete"] and result["pages"][-1]["error"]
    assert len(calls) == (1 if side == "original" else 2)
    assert result["eligible"] == 1
    assert (result["characters"], result["edits"]) == (6, 0)


def test_bundle_finish(monkeypatch, tmp_path):
    rows = [table("Harbor", "OCR:"), table("<tr>Harbor</tr>")]
    rows[1]["original"]["finish"] = "length"
    result, calls = live(monkeypatch, tmp_path, rows,
                         [("Harbor", 512), ("<tr>Harbor</tr>!", 513), ("<tr>Harbor</tr>", 512)])
    assert result["passed"] and calls == [513, 513, 512]
    assert [p["bundle"]["finish"] for p in result["pages"]] == ["stop", "length"]
    assert [p["bundle"]["tokens"] for p in result["pages"]] == [512, 512]
    assert result["pages"][1]["bundle"]["text"] == "<tr>Harbor</tr>"


@pytest.mark.parametrize("suffix", ["", " <table>", " <fcel>"])
def test_probe_cannot_rescue_fixture_readability(monkeypatch, tmp_path, suffix):
    import ocr_check as ocr
    rows = []
    for fixture in ocr.fixtures([]):
        readable = fixture["file"] in {"paragraph.png", "notice.png", "label.png"}
        text = " ".join(fixture["units"]) if readable else "?"
        rows.append(dict(fixture, original=dict(text=text, finish="stop")))
    flat = "Station Morning Evening Harbor 1540 1390 Central 2675" + suffix
    rows.append(dict(rows[1], prompt=ocr.TABLE, original=dict(text=flat, finish="stop")))
    result, _ = live(monkeypatch, tmp_path, rows, [(r["original"]["text"], 8) for r in rows])
    assert not result["passed"] and result["verdict"] == "inconclusive"
    assert (result["readable"], result["eligible"]) == (3, 7)
    assert result["failed_rules"] == ["sound"]
    assert bool(result["table_probes"]) == (not suffix)


@pytest.mark.parametrize("prose,structured", [
    ("This is a matching plain text response.", False),
    ("Sorry, the table is unreadable.\nPlease, send a clearer image.", True),
])
def test_probe_cannot_dilute_pool(monkeypatch, tmp_path, prose, structured):
    source = "Harbor".ljust(199, ".")
    rows = [table(source, "OCR:"), table(prose)]
    result, _ = live(monkeypatch, tmp_path, rows, [(source + "!", 20), (prose, 10)])
    assert not result["passed"] and result["failed_rules"] == ["pool"]
    assert (result["edits"], result["characters"]) == (1, 199)
    assert bool(result["table_probes"]) == (not structured)
    checked = result["pages"] if structured else result["table_probes"]
    assert checked[-1]["original"]["text"] == prose


@pytest.mark.parametrize("text", [
    "Station,Morning\nHarbor,1540", "Station;Morning\nHarbor;1540", "Station\tMorning\nHarbor\t1540",
    '"Station, city",Morning\r\nHarbor,1540\r\n',
    "|Station|Morning|\n|Harbor|1540|", "|Station|Morning|\n|Harbor|1540|\n",
    "[LOGO]\nStation,Morning\nHarbor,1540\nEnd", "Title\nStation | Morning\n--- | ---\nEnd",
    "~~~csv\nStation,Morning\nHarbor,1540\n~~~", "Harbor</TD>", "<colgroup>Harbor", "<xcel>Harbor",
    '"Title\nStation,Morning\nHarbor,1540', "| Harbor |\n| --- |",
])
def test_table_formats_scored(monkeypatch, tmp_path, text):
    result, _ = live(monkeypatch, tmp_path, [table("?", "OCR:"), table(text)], [("?", 1), ("wrong", 2)])
    assert not result["passed"] and not result["table_probes"]
    check = result["pages"][-1]
    assert check["original"]["text"] == text and check["characters"] == len(text) and check["edits"] > 0
    assert not check["rules"]["page"]
    assert (result["characters"], result["edits"]) == (1, 0)
    assert (result["readable"], result["eligible"]) == (0, 1)


@pytest.mark.parametrize("text", [
    "Harbor,1540", "Harbor,1540\n", "Harbor|1540", "",
    "Station,Morning\nHarbor,1540,other", "Station\nHarbor",
    '"This is one long paragraph, with several commas, all on one line, inside quotes."',
    '"Station,Morning"\n"Harbor,1540"', "Station,Morning\nHarbor;1540",
    "[LOGO]\nStation Morning Evening Harbor 1540 1390 2675 2830 2300 1200 1615 1245 1080 1245",
])
def test_unscored_table_probe(monkeypatch, tmp_path, text):
    other = "Station,Morning\nHarbor,1540"
    result, _ = live(monkeypatch, tmp_path, [table("Harbor", "OCR:"), table(text)], [("Harbor", 2), (other, 7)])
    assert result["passed"] and len(result["pages"]) == 1
    assert (result["characters"], result["edits"]) == (6, 0)
    probe, = result["table_probes"]
    assert probe["reason"] and probe["original"]["text"] == text and probe["bundle"]["text"] == other


def test_flat_probe_bundle_crash(monkeypatch, tmp_path):
    result, _ = live(monkeypatch, tmp_path, [table("Harbor", "OCR:"), table("Harbor")],
                     [("Harbor", 2), RuntimeError("decode failed")])
    assert not result["passed"] and not result["rules"]["complete"]
    assert not result["table_probes"] and "decode failed" in result["pages"][-1]["error"]


@pytest.mark.parametrize("text", [
    "```markdown\n| Station | Morning |\n| --- | --- |\n| Harbor | 1540 |\n```",
    '"Here is the table:\nStation,Morning\nHarbor,1540\n"',
    '"Here is the table:\nStation,Morning\nHarbor,1540\n',
    "Here is the table:\nStation,Morning\nHarbor,1540\nEnd of table.",
    'Intro\n"Station; name";Morning\nHarbor;1540\nEnd',
    'Intro\nStation\tMorning\nHarbor\t1540\nEnd',
    'Station,"Morning\ntime"\nHarbor,1540',
    'Station;"Morning\ntime"\nHarbor;1540',
    'Station\t"Morning\ntime"\nHarbor\t1540',
    "Station,Morning\n\nHarbor,1540",
    "Station,Morning\nA note\nHarbor,1540", "Station|Morning\nA note\nHarbor|1540",
    "Station,Morning\nOther,three,fields\nHarbor,1540",
    "```md\n| Station | Morning |\n|---|---|\n```",
    # Quoted prose absorbs both rows in a whole-reply parse. The middle
    # block has two CSV records but no adjacent physical pair.
    '"Introduction\n \nStation,Morning\nA note\nHarbor,1540\n\nEnd"',
    '"Unclosed introduction\nStation,Morning\nA note\nHarbor,1540',
])
def test_table_wrong_bundle(monkeypatch, tmp_path, text):
    import ocr_check as ocr
    rows = [dict(row, original=dict(text=" ".join(row["units"]), finish="stop")) for row in ocr.fixtures([])]
    replies = [(row["original"]["text"], 8) for row in rows]
    rows.append(dict(rows[1], prompt=ocr.TABLE, original=dict(text=text, finish="stop")))
    result, calls = live(monkeypatch, tmp_path, rows, [*replies, ("wrong", 2)])
    assert calls == [513] * 9 and result["verdict"] == "fail"
    assert result["rules"]["sound"] and result["rules"]["pool"] and result["edits"] == 0
    check = result["pages"][-1]
    assert not check["rules"]["page"] and not check["rules"]["kept"]
    assert check["characters"] == len(text) and check["edits"] == ocr.distance(text, "wrong")


@pytest.mark.parametrize("bundle,failures", [
    ("<td>Harbor!</td>", []),             # One allowed edit must stay out of the pool.
    ("<td>Harbor!!</td>", ["page"]),      # Over the page limit despite keeping Harbor.
    ("<td>HarboX</td>", ["kept"]),        # Within the page limit but loses a cell.
])
def test_table_checked_independently(monkeypatch, tmp_path, bundle, failures):
    rows = [table("Harbor", "OCR:"), table("<td>Harbor</td>")]
    result, _ = live(monkeypatch, tmp_path, rows, [("Harbor", 2), (bundle, 8)])
    assert result["failed_rules"] == failures and result["passed"] == (not failures)
    assert (result["characters"], result["edits"]) == (6, 0)
    assert result["pages"][-1]["edits"] > 0


def test_table_alone_cannot_pass():
    probe = table("<td>Harbor</td>")
    result = score(dict(probe, bundle=probe["original"]))
    assert result["verdict"] == "inconclusive"
    assert result["readable"] == result["eligible"] == result["characters"] == result["edits"] == 0
