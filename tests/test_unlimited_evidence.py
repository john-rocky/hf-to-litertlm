"""Exercise the runtime boundary, saved page evidence and HTTP header preflight."""
import io
import json
from math import prod
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from test_unlimited_ocr import config, example, layout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "unlimitedocr1_work"))
import unlimited_ocr_route as route
from unlimitedocr1_work import compare
from unlimitedocr1_work.score import score


def run_response(counts, *, version="0.20.1", context=4096, ngram=None, ids=None):
    lm = MagicMock()
    engine = lm.Engine.return_value
    response = MagicMock(contents="ab")
    response.get.return_value = ids
    response.__getitem__.return_value = ids
    conv = engine.create_conversation.return_value.__enter__.return_value
    conv.send_message.return_value = response
    conv.get_benchmark_info.side_effect = [
        SimpleNamespace(last_decode_token_count=n, last_prefill_token_count=277) for n in counts]
    with patch.object(compare.ocr_check, "installed_reader_version", return_value=version), \
            patch.object(compare.ocr_check, "runtime_context", return_value=context):
        reply = compare.decode(lm, engine, "page", dict(prompt=route.PROMPT, ngram=ngram, limit=1024))
    if ngram:
        lm.NoRepeatNgramConfig.assert_called_once_with(*ngram)
    else:
        lm.NoRepeatNgramConfig.assert_not_called()
    for call in conv.send_message.call_args_list:
        assert call.kwargs["no_repeat_ngram_config"] == (lm.NoRepeatNgramConfig.return_value if ngram else None)
    return reply, [call.kwargs["max_output_tokens"] for call in engine.create_conversation.call_args_list]


@pytest.mark.parametrize("ngram", [None, [35, 128]])
def test_eos_on_last_step(ngram):
    row, budgets = run_response([1024], ngram=ngram)
    assert row["finish"] == "stop" and budgets == [1025]
    assert row["finish_source"] == "decode_count_and_context"


def test_replay_at_scored_limit():
    row, budgets = run_response([1025, 1024], ngram=[35, 128])
    assert budgets == [1025, 1024] and row["finish"] == "length" and row["tokens"] == 1024


@pytest.mark.parametrize("settings", [{"context": None}, {"context": 406}, {"version": None}])
def test_unverified_finish(settings):
    row, _ = run_response([2], **settings)
    assert row["finish"] == "unknown"
    assert not score([dict(example(), bundle_finish=row["finish"])], [])["passed"]


def test_emitted_ids_only():
    row, _ = run_response([2], ids=[11, 1])
    assert row["bundle_ids_from"] == "emitted" and row["bundle_ids"] == [11, 1]
    row, _ = run_response([2])
    assert row["finish"] == "stop" and "bundle_ids" not in row


def page(x=1):
    return dict(example(x), bundle_ids_from="emitted", bundle_ids=[11, 1],
                bundle_finish="stop", original_finish="stop", repeat_finish="stop", repeat_threads=4)


def test_retokenization_cannot_earn_exception():
    # A text-only response has explicit EOS evidence, but "ab" can also be [12, 13].
    row = dict(page(22), bundle_ids_from="retokenized", bundle_ids=[11], bundle_end_reason="eos")
    result = score([row], [])
    assert result["rules"]["finish"]
    assert not result["passed"] and not result["pages"][0]["tie"]["eligible"]


def test_without_ids_no_exception():
    row = page(22)
    del row["bundle_ids"]
    assert not score([row], [])["passed"]


@pytest.mark.parametrize("threads", [1, None])
def test_repeat_requires_four_threads(threads):
    assert score([page(22)], [])["passed"]
    row = page(22)
    if threads is None:
        del row["repeat_threads"]
    else:
        row["repeat_threads"] = threads
    assert not score([row], [])["passed"]


@pytest.mark.parametrize("side", ["original_raw", "bundle_raw"])
def test_grid_bounds(side):
    row = dict(page(), original_raw=layout(999), bundle_raw=layout(999))
    assert score([row], [])["passed"]
    row[side] = layout(1000)
    clamped = score([row], [])
    assert clamped["passed"] and clamped["pages"][0]["layout"]["deltas"] == [[0, 0, 0, 0]]
    row[side] = layout(1001)
    result = score([row], [])
    assert not result["passed"] and not result["rules"]["layout"]
    assert result["pages"][0]["readable"] == (side != "original_raw")


@pytest.mark.parametrize("bad", ["[1,2,3]", "[[1,2,3,4]", "[1,-2,3,4]", "[1,x,3,4]"])
def test_malformed_detection_on_both_sides(bad):
    text = f"<|det|>text {bad}<|/det|>read here"
    result = score([dict(page(), original_raw=text, bundle_raw=text)], [])
    assert not result["passed"] and result["verdict"] == "inconclusive"
    assert not result["pages"][0]["readable"]


@pytest.mark.parametrize("label", ["", "  ", "\t"])
def test_malformed_detection_label(label):
    text = f"<|det|>{label} [1,2,3,4]<|/det|>read here"
    assert not score([dict(page(), original_raw=text, bundle_raw=text)], [])["passed"]


@pytest.mark.parametrize("side", ["original_raw", "bundle_raw"])
def test_unpaired_detection_cannot_be_excused(side):
    row = page()
    row[side] = row[side].replace("<|/det|>", "")
    result = score([row, dict(page(), original_raw="read here"*100, bundle_raw="read here"*100)], [])
    assert not result["pages"][0]["passed"] and not result["pages"][0]["near_tie"]
    assert result["pages"][0]["readable"] == (side != "original_raw")


def test_edits_within_boxes_use_page_and_pool_budgets():
    text = layout(2) + "x" * 50 + "\n" + layout(3) + "y" * 50
    changed = text.replace("xx", "xxx", 1).replace("y", "z", 1)
    result = score([dict(page(), original_raw=text, bundle_raw=changed, repeat_ids=None)], [])
    assert result["passed"] and result["edits"] == 2 and result["characters"] == 116
    assert result["pages"][0]["layout"]["text_edits"] == [1, 1]


def test_duplicate_cells_need_distinct_occurrences():
    text = "<td>East</td><td>East</td>" + "x"*100
    row = dict(page(), units=["East", "Ｅ ast"], original_raw=text, bundle_raw=text.replace("East", "Easx", 1))
    result = score([row], [])
    assert result["rules"]["pool"] and result["rules"]["page"]
    assert not result["passed"] and result["pages"][0]["lost"] == ["Ｅ ast"]
    row["original_raw"] = row["bundle_raw"]
    result = score([row], [])
    assert result["passed"] and result["pages"][0]["reference_hits"] == ["East"]


def tensors(cfg):
    start = 0
    result = {}
    for key, shape in route.shapes(cfg):
        end = start + 2 * prod(shape)
        result[key] = dict(dtype="BF16", shape=shape, data_offsets=[start, end])
        start = end
    return result


def inspect(rows, truncate=0, duplicate=False):
    payload = max(t["data_offsets"][1] for t in rows.values() if "data_offsets" in t)
    data = json.dumps(rows).encode()
    if duplicate:
        data = data.replace(b'"data_offsets":', b'"data_offsets": null, "data_offsets":', 1)
    blob = struct.pack("<Q", len(data)) + data

    def read(req, **kwargs):
        a, b = map(int, req.headers["Range"][6:].split("-"))
        assert (a, b) in ((0, 7), (8, len(blob)-1))
        response = io.BytesIO(blob[a:b+1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {a}-{b}/{len(blob)+payload-truncate}"}
        return response

    with patch.object(route.hub_retry, "urlopen", side_effect=read):
        return route.header("x/y", "a"*40, "model.safetensors")


@pytest.mark.parametrize("fault", ["float", "bool", "negative", "string", "missing", "overlap",
                                   "short", "past_end", "float_offset", "reversed", "duplicate"])
def test_header_refusal(fault):
    rows = tensors(config())
    assert len(inspect(rows)) == len(rows)
    head = rows["lm_head.weight"]
    if fault == "float":
        head["shape"][1] = 1280.
    elif fault == "bool":
        head["shape"][0] = True
    elif fault == "negative":
        head["shape"][1] = -1280
    elif fault == "string":
        head["shape"] = "1280"
    elif fault == "missing":
        del head["data_offsets"]
    elif fault == "overlap":
        rows["model.embed_tokens.weight"]["data_offsets"] = head["data_offsets"]
    elif fault == "short":
        head["data_offsets"][1] -= 1
    elif fault == "float_offset":
        head["data_offsets"][0] = 0.
    elif fault == "reversed":
        head["data_offsets"].reverse()
    with pytest.raises(ValueError):
        inspect(rows, truncate=int(fault == "past_end"), duplicate=fault == "duplicate")


@pytest.mark.parametrize("extra", ["unindexed.safetensors", "export/weights.safetensors"])
@pytest.mark.parametrize("name,dtype", [("model.norm.weight", "I8"), ("language_model.embed.weight", "BF16")])
def test_unindexed_export(extra, name, dtype):
    main = tensors(config())
    files = {"model.safetensors": main, extra: {name: dict(dtype=dtype, shape=[2], data_offsets=[0, 2])}}
    index = dict.fromkeys(main, "model.safetensors")
    with pytest.raises(ValueError, match="quantized|MLX"):
        route.inspect_weights(config(), set(files), index, files.__getitem__)


def test_oversized_config():
    with pytest.raises(ValueError, match="bytes|budget"):
        route.validate_config(dict(config(), num_hidden_layers=512), set())


def test_weight_budget_uses_actual_dtype():
    cfg = dict(config(), num_hidden_layers=10)
    rows = tensors(cfg)
    assert len(route.inspect_weights(cfg, {"m.safetensors"}, None, lambda _: rows)) == len(rows)
    for t in rows.values():
        t.update(dtype="F32", data_offsets=[2*v for v in t["data_offsets"]])
    with pytest.raises(ValueError, match="bytes|budget"):
        route.inspect_weights(cfg, {"m.safetensors"}, None, lambda _: rows)


@pytest.mark.parametrize("source", ["chat_template.jinja", "tokenizer_config.json"])
def test_changed_template_with_identical_output(tmp_path, source):
    template = "{% for n in range(2) %}{% endfor %}<image>document parsing."
    (tmp_path / source).write_text(template if source.endswith("jinja") else json.dumps({"chat_template": template}),
                                  encoding="utf-8")
    tok = Mock()
    tok.id_to_token.side_effect = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"] * 2
    tok.token_to_id.return_value = 128815
    tok.encode.return_value.ids = [2, 3, 4]
    with patch.object(route, "AUTHOR", {}), patch("tokenizers.Tokenizer.from_file", return_value=tok), \
            pytest.raises(ValueError, match="template"):
        route.inspect_metadata(tmp_path, {source}, config())


@pytest.mark.parametrize("change", [
    {"do_sample": True}, {"num_beams": 2}, {"min_new_tokens": 1}, {"repetition_penalty": 1.1},
    {"no_repeat_ngram_size": 35}, {"no_repeat_ngram_window_size": 128},
    {"no_repeat_ngram_size": True}, {"no_repeat_ngram_size": 35, "no_repeat_ngram_window_size": 256},
    {"max_new_tokens": 1024}, {"eos_token_id": 2}, {"bad_words_ids": [[9]]}, {"custom_option": 1},
])
def test_refuse_generation(change):
    with pytest.raises(ValueError):
        route.generation_settings(config(), {"eos_token_id": 1, **change})


@pytest.mark.parametrize("key", ["language_config", "text_config", "generation_config"])
def test_shadowed_generation(key):
    with pytest.raises(ValueError):
        route.generation_settings(dict(config(), **{key: {"no_repeat_ngram_size": 35}}), {"eos_token_id": 1})


def test_generation_defaults_and_window():
    cfg = config()
    assert route.generation_settings(cfg, None)["ngram"] is None
    assert route.generation_settings(cfg, {"eos_token_id": 1, "_from_model_config": True})["ngram"] is None
    base = dict(bos_token_id=0, eos_token_id=1, no_repeat_ngram_size=35, no_repeat_ngram_window_size=128,
                max_new_tokens=32768, use_cache=True)
    assert route.generation_settings(cfg, base)["ngram"] == [35, 128]


def test_reference_lookahead_and_processor(tmp_path):
    import torch
    from PIL import Image
    from unlimitedocr1_work import original

    image = tmp_path / "page.png"
    Image.new("RGB", (4, 4)).save(image)
    author = Mock()
    author.BasicImageTransform.return_value.return_value = torch.ones(3, 4, 4)
    tokenizer = Mock()
    tokenizer.encode.return_value.ids = [2, 3, 4]
    model = Mock(return_value=SimpleNamespace(logits=torch.tensor([[[0., 1., 2.]]])))
    result = original.generate(model, author, tokenizer, image, route.PROMPT, 2, None)
    assert result["original_finish"] == "length" and result["original_sampled_tokens"] == 3
    assert result["original_ids"] == [2, 2]
    author.SlidingWindowNoRepeatNgramProcessor.assert_not_called()
    author.SlidingWindowNoRepeatNgramProcessor.return_value.side_effect = [
        torch.tensor([[0., 1., 2.]]), torch.tensor([[0., 2., 1.]])]
    result = original.generate(model, author, tokenizer, image, route.PROMPT, 2, [35, 128])
    author.SlidingWindowNoRepeatNgramProcessor.assert_called_once_with(35, 128)
    assert result["original_finish"] == "stop" and result["original_tokens"] == 2
    assert result["original_ids"] == [2]
