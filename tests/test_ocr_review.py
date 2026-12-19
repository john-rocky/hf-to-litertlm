"""Regressions at the preflight, runtime and publication boundaries."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import ocr_check as ocr
import paddleocr_vl_route as route
from test_ocr_check import live, table
from test_paddleocr_vl_route import FILES, assert_ignored, checkpoint, invoke


# Both prompts would pass a check of rendered text alone.
LOOKALIKE = ('{{ cls_token }}User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>'
             '{{ messages[0].content[1].text }}{{ "\\nAssistant:\\n" }}')


@pytest.fixture
def source(tmp_path):
    (tmp_path / "chat_template.jinja").write_text(LOOKALIKE, encoding="utf-8", newline="\n")
    tok = MagicMock()
    tok.encode.return_value.ids = [1, 4, 5, 6, 301, 300, 302]
    tok.token_to_id.return_value = 1
    with patch("tokenizers.Tokenizer.from_file", return_value=tok):
        yield tmp_path


def test_unknown_template_is_never_evaluated(source):
    with (patch("jinja2.sandbox.ImmutableSandboxedEnvironment.from_string") as render,
          patch("chat_template_dual.render_native") as native,
          pytest.raises(ValueError, match=hashlib.sha256(LOOKALIKE.encode()).hexdigest())):
        route.prompts(convert, source, checkpoint()[0], 102000)
    render.assert_not_called()
    native.assert_not_called()


@pytest.mark.parametrize("digest", [
    "3ee24122758ef0db59e1d4eea16d2539bf8f393e76fe622e7bb840affb11f3d5",
    "c82659b24ae9baa397f978cb86324bf9491911a2b1d3a58a2f20298c9eb69aff",
])
def test_string_only_templates_are_unsupported(digest):
    # These templates concatenate a string with the entire message content.
    assert digest not in route.TEMPLATE_HASHES


def approved():
    return patch.object(route, "TEMPLATE_HASHES",
                        {hashlib.sha256(LOOKALIKE.encode()).hexdigest(): "Assistant:\n"})


def test_only_route_template_is_rendered(source):
    with approved(), patch("jinja2.sandbox.ImmutableSandboxedEnvironment.from_string",
                           side_effect=AssertionError("executed a checkpoint template")):
        result = route.prompts(convert, source, checkpoint()[0], 102000)
    assert hashlib.sha256(result["template"].encode()).hexdigest() == (
        "e27b059a57730e3a91ac756fe3cc03057a56c1b373fa449f10fb6f191c7372fb"
    )


@pytest.mark.parametrize("key,value", [
    ("stop_strings", ["END PAGE"]), ("max_time", 3),
    ("forced_eos_token_id", 1), ("stopping_criteria", ["custom"]), ("begin_suppress_tokens", [2]),
])
def test_non_eos_stop(source, key, value):
    (source / "generation_config.json").write_text(
        json.dumps({key: value, "eos_token_id": [2, 3]}), encoding="utf-8", newline="\n")
    with approved(), pytest.raises(ValueError, match=key):
        route.prompts(convert, source, checkpoint()[0], 102000)


@pytest.mark.parametrize("prompt", [3950, 4088, 4090])
def test_short_decode_near_context_is_ambiguous(tmp_path, monkeypatch, prompt):
    lm = MagicMock()
    monkeypatch.setitem(sys.modules, "litert_lm", lm)
    engine = lm.Engine.return_value.__enter__.return_value
    engine.eos_token_ids = [[2]]
    chat = engine.create_conversation.return_value.__enter__.return_value
    chat.send_message.return_value.contents = "Harbor"
    chat.get_benchmark_info.return_value = SimpleNamespace(last_prefill_token_count=prompt,
                                                           last_decode_token_count=20)
    settings = dict(languages=[], stops=[2], ids={"OCR:": [1] * prompt}, cache=4096)
    result = ocr.compare("model", [table("Harbor", "OCR:")], settings, tmp_path, .01, .005, 512)
    assert not result["passed"] and not result["rules"]["finish"]
    assert result["pages"][0]["bundle"]["finish"] == "unknown"


@pytest.mark.parametrize("text", ["Station,Morning\nHarbor,1540", "Harbor 1540"])
def test_table_probe_outcome(tmp_path, monkeypatch, text):
    result, calls = live(monkeypatch, tmp_path, [table("Harbor", "OCR:"), table(text)],
                         [("Harbor", 3), ("wrong", 3)])
    assert calls == [513, 513]
    assert (result["characters"], result["edits"]) == (6, 0)
    assert result["pages"][0]["prompt"] == "OCR:"
    if text == "Harbor 1540":
        assert result["passed"] and len(result["pages"]) == 1
        probe, = result["table_probes"]
        assert probe["original"]["text"] == text and probe["bundle"]["text"] == "wrong"
        assert probe["reason"] == "original reply is not a table"
    else:
        assert result["verdict"] == "fail" and not result["table_probes"]
        _, probe = result["pages"]
        assert probe["original"]["text"] == text and probe["edits"] > 0


def test_flat_reply_cannot_supply_fourth_readable_page(tmp_path, monkeypatch):
    rows = [dict(table("Harbor" if n < 3 else "?", "OCR:"), file=f"{n}.png") for n in range(6)]
    rows += [table("?", "OCR:"), table("Harbor 1540")]
    result, calls = live(monkeypatch, tmp_path, rows, [(r["original"]["text"], 3) for r in rows])
    assert calls == [513] * 8
    assert [p["bundle"]["finish"] for p in result["pages"]] == ["stop"] * 7
    assert (result["readable"], result["eligible"]) == (3, 7)
    assert not result["passed"] and result["verdict"] == "inconclusive"
    assert result["table_probes"][0]["original"]["text"] == "Harbor 1540"


@pytest.mark.parametrize("extra", ["archive/v2/model.safetensors", "ckpt/model.BIN", "weights.pt",
                                   "old/data.pth", "nested/MLX-8bit/config.json", "export/config.json"])
def test_other_weights_or_export_ignored(tmp_path, extra):
    assert_ignored(tmp_path, {extra})


def test_unindexed_root_weights():
    index = {"weight_map": {"a": "one.safetensors"}}
    with (patch.object(convert, "hub_text", return_value=json.dumps(index)),
          patch.object(route, "header") as header,
          pytest.raises(ValueError, match="other.safetensors")):
        route.inspect_weights(convert, "org/model", "sha", {route.INDEX, "one.safetensors", "other.safetensors"})
    header.assert_not_called()


@pytest.mark.parametrize("metadata", [None, [], {"format": 42}, {"valid": "yes", "nested": {}}])
def test_invalid_metadata(metadata):
    raw = json.dumps({"__metadata__": metadata}).encode()
    total = len(raw) + 8

    def response(start, body):
        reply = MagicMock(status=206, headers={"Content-Range": f"bytes {start}-{start+len(body)-1}/{total}"})
        reply.read.return_value = body
        return nullcontext(reply)

    with (patch.object(route, "urlopen", side_effect=[response(0, len(raw).to_bytes(8, "little")),
                                                     response(8, raw)]),
          pytest.raises(ValueError, match="__metadata__")):
        route.header("org/model", "sha", "model.safetensors")


def test_existing_report_replaced(tmp_path):
    prior = tmp_path / "convert_report.json"
    prior.write_text('{"status":"converted_pass"}', encoding="utf-8", newline="\n")
    with patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])):
        code, report = invoke(tmp_path, *checkpoint())
    assert code == 0 and report["status"] == "accepted"


def test_existing_output_untouched(tmp_path):
    prior = tmp_path / "convert_report.json"
    prior.write_text('{"status":"converted_pass"}', encoding="utf-8", newline="\n")
    bundle = tmp_path / "prior.litertlm"
    bundle.write_bytes(b"prior bundle")
    with patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])):
        code, report = invoke(tmp_path, *checkpoint())
    assert code == 2 and report["status"] == "started"
    assert bundle.read_bytes() == b"prior bundle"


@pytest.mark.parametrize("passed", [False, True])
def test_only_scored_bytes_published(tmp_path, passed):
    cfg, tensors = checkpoint()
    cv = MagicMock(LOCK_VERSION=1)
    cv.download_source.return_value = (tmp_path, set())
    cv.toolchain_info.return_value = dict(id="test")
    cv.bundle_identity.side_effect = lambda p: dict(size=p.stat().st_size, sha256=convert.sha256_file(p))
    args = SimpleNamespace(model="org/doc", recipe_given=False, check=False, no_gate=False,
                           smoke=False, reference=None, source_check=False, gate_script=None)
    report = dict(revision="b"*40, decisions=dict(commit_date="2026-01-01"))
    settings = dict(ids={"OCR:": [1]}, stops=[2])
    final = tmp_path / "doc.litertlm"
    seen = []

    def pack(cv, snapshot, work, settings, target, key, date):
        target.write_bytes(b"scored")

    def worker(cmd, **kwargs):
        if cmd[3] == "reference":
            (cmd[-1] / "pages.json").write_text("[]", encoding="utf-8", newline="\n")

    def compare(path, *args):
        seen.append((path, final.exists(), convert.sha256_file(path)))
        return dict(passed=passed, verdict="pass" if passed else "fail", failed_rules=[], pages=[])

    with (patch.object(route, "header", return_value=tensors), patch.object(route, "prompts", return_value=settings),
          patch.object(route, "pack", side_effect=pack), patch.object(route.subprocess, "run", side_effect=worker),
          patch.object(ocr, "write_phone"), patch.object(ocr, "compare", side_effect=compare)):
        code = route.run(cv, args, report, SimpleNamespace(card_data={}), None, tmp_path, cfg, FILES)
    [(staged, visible, digest)] = seen
    assert not visible and not staged.exists()
    assert code == (0 if passed else 1) and final.exists() == passed
    if passed:
        assert convert.sha256_file(final) == report["bundle_sha256"] == digest


@pytest.mark.parametrize("suffix", [" ", "\n"])
def test_prompt_forms(source, suffix):
    text = LOOKALIKE + "\n"
    (source / "chat_template.jinja").write_bytes(text.replace("\n", "\r\n").encode())
    digest = hashlib.sha256(text.encode()).hexdigest()
    prefix = "Assistant:" + suffix
    with patch.object(route, "TEMPLATE_HASHES", {digest: prefix}):
        result = route.prompts(convert, source, checkpoint()[0], 102000)
    assert result["template_sha256"] == digest
    assert result["assistant_prefix"] == prefix
    from tokenizers import Tokenizer
    encoded = [call.args[0] for call in Tokenizer.from_file.return_value.encode.call_args_list]
    assert encoded == ["<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
                       + prompt + "\nAssistant:" + suffix for prompt in ("OCR:", "Table Recognition:")]


def test_conflicting_templates(source):
    (source / "tokenizer_config.json").write_text(json.dumps({"chat_template": "other"}), encoding="utf-8", newline="\n")
    forms = {hashlib.sha256(LOOKALIKE.encode()).hexdigest(): "Assistant:\n",
             hashlib.sha256(b"other").hexdigest(): "Assistant: "}
    with patch.object(route, "TEMPLATE_HASHES", forms), pytest.raises(ValueError, match="conflicting"):
        route.check_template(convert, source)


def test_different_start(source):
    (source / "tokenizer_config.json").write_text('{"cls_token":"<s>"}', encoding="utf-8", newline="\n")
    with approved(), pytest.raises(ValueError, match="unexpected chat template token"):
        route.check_template(convert, source)
