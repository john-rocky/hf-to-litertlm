"""PaddleOCR-VL dispatch and refusals without fetching checkpoints."""
from contextlib import nullcontext
import datetime
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert

FILES = {"config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors"}


def checkpoint(vocab=102000):
    import paddleocr_vl_route as route
    cfg = dict(route.TEXT, model_type="paddleocr_vl", architectures=["PaddleOCRVLForConditionalGeneration"],
               vocab_size=vocab, image_token_id=300, vision_start_token_id=301, vision_end_token_id=302,
               rope_theta=500000, rope_scaling=dict(mrope_section=[16, 24, 24], rope_type="default"),
               vision_config=dict(route.VISION), tie_word_embeddings=False)
    tensors = {k: dict(dtype="BF16", shape=v) for k, v in route.shapes(vocab).items()}
    tensors["lm_head.weight"] = dict(dtype="F32", shape=[vocab, 1024])
    offset = 0
    for entry in tensors.values():
        width = 4 if entry["dtype"] == "F32" else 2
        end = offset + width * math.prod(entry["shape"])
        entry["data_offsets"] = [offset, end]
        offset = end
    return cfg, tensors


def invoke(tmp_path, cfg, tensors, files=FILES, extra=(), *, ranges=False):
    import paddleocr_vl_route as route
    info = SimpleNamespace(sha="b"*40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=k) for k in files], gated=False,
                           card_data={"license": "other", "language": ["ne"]})
    argv = ["convert.py", "org/unseen-ocr", "--revision", info.sha, "--check", "--out", str(tmp_path), *extra]
    source = (patch.object(route, "urlopen", side_effect=responses(tensors)) if ranges
              else patch.object(route, "header", return_value=tensors))
    with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info", return_value=info),
          patch.object(convert, "hub_text", return_value=json.dumps(cfg)),
          source as read,
          patch.object(convert, "download_source", return_value=(tmp_path, set())) as fetch,
          patch.object(convert, "verify_source"), pytest.raises(SystemExit) as stop):
        convert.main()
    if not ranges and read.called:
        read.assert_called_once_with(argv[1], info.sha, "model.safetensors")
    for call in fetch.call_args_list:
        assert call.args[3] == sorted(files & route.METADATA)
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("flags", [[], ["--recipe", "fp16"]])
def test_dispatch(tmp_path, flags):
    import paddleocr_vl_route as route
    cfg, tensors = checkpoint()
    with patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])):
        code, report = invoke(tmp_path, cfg, tensors, FILES, flags)
    d = report["decisions"]
    assert code == 0 and report["status"] == "accepted" and d["route"] == "paddleocr_vl"
    assert d["task"] == "document" and d["license"] == "other" and d["languages"] == ["ne"]
    assert not d["remote_code"] and d["head"] == "separate"


@pytest.mark.parametrize("change,detail", [
    ({"architectures": ["Other"]}, "architectures"),
    ({"quantization_config": {"quant_method": "affine"}}, "quantization_config"),
    ({"quantization": {"bits": 8}}, "quantization"), ({"hidden_size": 8}, "tiny"),
    ({"num_hidden_layers": 26}, "num_hidden_layers"), ({"vision_config": {"hidden_size": 128}}, "hidden_size"),
    ({"rope_theta": 10000}, "rope_theta"),
])
def test_config_refusal(tmp_path, change, detail):
    cfg, tensors = checkpoint()
    code, report = invoke(tmp_path, {**cfg, **change}, tensors)
    assert code == 2 and detail in report["refusal"]["detail"]


def assert_ignored(tmp_path, extras, files=FILES):
    import paddleocr_vl_route as route
    with patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])):
        code, report = invoke(tmp_path, *checkpoint(), files | extras)
    assert code == 0 and report["status"] == "accepted"
    assert report["decisions"]["ignored_files"] == {"count": len(extras), "names": sorted(extras)[:20]}


def test_extended_vocabulary_files(tmp_path):
    files = FILES | {"generation_config.json", "tokenizer_config.json"}
    assert_ignored(tmp_path, {".gitattributes", "README.md", "added_tokens_by_group.json", "build_summary.json",
                              "preprocessor_config.json", "processor_config.json", "warmup.log"}, files)


def test_training_files(tmp_path):
    assert_ignored(tmp_path, {"optimizer.pt", "training_args.bin", "trainer_state.json",
                              "checkpoint-100/model.safetensors", "runs/events.out"})


def test_ignored_sample_limit(tmp_path):
    assert_ignored(tmp_path, {f"runs/{i}/adapter_config.json" for i in range(26)})


@pytest.mark.parametrize("extra", ["extra.safetensors", "NOTICE.safetensors", "adapter_config.json"])
def test_ambiguous_or_adapter_before_header(tmp_path, extra):
    import paddleocr_vl_route as route
    with patch.object(route, "header") as header, pytest.raises(ValueError) as failure:
        route.inspect_weights(convert, "org/model", "sha", FILES | {extra})
    assert extra in str(failure.value)
    header.assert_not_called()


def test_nested_weights_cannot_replace_root(tmp_path):
    extras = {"checkpoint-100/model.safetensors", "model.gguf", "model.onnx"}
    code, report = invoke(tmp_path, *checkpoint(), (FILES - {"model.safetensors"}) | extras)
    assert code == 2 and "expected one safetensors" in report["refusal"]["detail"]
    assert report["decisions"]["ignored_files"] == {"count": len(extras), "names": sorted(extras)}


@pytest.mark.parametrize("file", ["tokenizer.json", "chat_template.jinja", "model.safetensors"])
def test_missing(tmp_path, file):
    code, report = invoke(tmp_path, *checkpoint(), FILES - {file})
    assert code == 2 and report["status"] == "refused"


@pytest.mark.parametrize("bad", ["integer", "shape", "missing", "unknown"])
def test_tensor_refusal(tmp_path, bad):
    cfg, tensors = checkpoint()
    key = "model.layers.17.self_attn.k_proj.weight"
    if bad == "integer":
        tensors[key]["dtype"] = "U32"
    elif bad == "shape":
        tensors[key]["shape"] = [1024, 1024]
    elif bad == "missing":
        del tensors[key]
    else:
        key = "other"
        tensors[key] = dict(dtype="F16", shape=[2])
    code, report = invoke(tmp_path, cfg, tensors)
    assert code == 2 and key in report["refusal"]["detail"]


def test_nested_tied_and_changed_vocabulary():
    import paddleocr_vl_route as route
    cfg, tensors = checkpoint(3560)
    cfg["text_config"] = dict(cfg, tie_word_embeddings=True)
    cfg["tie_word_embeddings"] = True
    vocab = route.configuration(cfg, FILES)
    assert route.validate(cfg, vocab, tensors) == "separate"
    del tensors["lm_head.weight"]
    tensors["model.language_model.embed_tokens.weight"] = tensors.pop("model.embed_tokens.weight")
    assert route.validate(cfg, vocab, tensors) == "tied"


def test_shard_map():
    import paddleocr_vl_route as route
    index = {"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}
    files = {route.INDEX, *index["weight_map"].values(), "nested/model.safetensors", "checkpoint.bin"}
    with (patch.object(convert, "hub_text", return_value=json.dumps(index)),
          patch.object(route, "header", side_effect=[{"a": {}}, {"b": {}}, {"c": {}}])):
        assert route.inspect_weights(convert, "org/repo", "sha", files)[0] == {"a": {}, "b": {}}
        with pytest.raises(ValueError, match="weight_map"):
            route.inspect_weights(convert, "org/repo", "sha", files)


@pytest.mark.parametrize("exports", [
    {"x.gguf", "x.onnx"}, {"openvino_model.xml"}, {"mlx/model.safetensors"}, {"x.litertlm"},
    {"export/ocr.xml", "export/ocr.bin"}, {"other/dir/a.XML", "other/dir/a.BIN"},
    {"other/MLX/model.safetensors"}, {"export/ocr.mlpackage/Manifest.json"},
])
def test_mixed_export(tmp_path, exports):
    assert_ignored(tmp_path, exports)


@pytest.mark.parametrize("bad", ["float", "absent", "fraction", "negative", "width", "overlap", "gap", "head"])
def test_header_fields(tmp_path, bad):
    import paddleocr_vl_route as route
    cfg, tensors = checkpoint()
    key = "lm_head.weight" if bad == "head" else "model.norm.weight"
    entry = tensors[key]
    start, end = entry["data_offsets"]
    if bad == "float":
        entry["shape"] = [1024.0]
    elif bad == "absent":
        del entry["data_offsets"]
    else:
        entry["data_offsets"] = dict(fraction=[float(start), end], negative=[-1, 2047],
                                     width=[start, end + 1], overlap=[start - 2, end - 2],
                                     gap=[start + 2, end + 2], head=[start, start + (end - start)//2])[bad]
    with patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])):
        code, report = invoke(tmp_path, cfg, tensors, ranges=True)
    assert code == 2 and key in report["refusal"]["detail"]


def responses(tensors, extra=0):
    raw = json.dumps(tensors).encode()
    payload_size = max(t.get("data_offsets", [0, 0])[1] for t in tensors.values())

    def response(start, data):
        reply = MagicMock(status=206, headers={"Content-Range":
                          f"bytes {start}-{start+len(data)-1}/{8 + len(raw) + payload_size + extra}"})
        reply.read.return_value = data
        return nullcontext(reply)

    return [response(0, len(raw).to_bytes(8, "little")), response(8, raw)]


def test_header_payload_extent():
    import paddleocr_vl_route as route
    tensors = dict(x=dict(dtype="F16", shape=[1], data_offsets=[0, 2]))
    with (patch.object(route, "urlopen", side_effect=responses(tensors, extra=1)),
          pytest.raises(ValueError, match="data_offsets")):
        route.header("org/model", "sha", "model.safetensors")


def test_reference_boundary_and_crash(tmp_path):
    import torch
    import ocr_check as ocr
    import paddleocr_vl_export as worker
    model = MagicMock()
    # A stop at 512 counts. A stop at 513 is outside the scored prefix.
    model.generate.side_effect = [torch.tensor([[1] + [3] * n + [2]]) for n in (511, 512)] + [RuntimeError()]
    settings = dict(languages=[], stops=[2], ids={"OCR:": [1], ocr.TABLE: [1]})
    cfg = SimpleNamespace(image_token_id=1, text_config=SimpleNamespace(pad_token_id=0))
    tokenizer = MagicMock()
    tokenizer.decode.side_effect = lambda ids, **kwargs: "a" * len(ids)
    with (patch.object(worker, "configuration", return_value=cfg), patch.object(worker, "weights", return_value={}),
          patch.dict(sys.modules, transformers=SimpleNamespace(PaddleOCRVLForConditionalGeneration=lambda cfg: model)),
          patch("tokenizers.Tokenizer.from_file", return_value=tokenizer),
          patch.object(ocr, "fixtures", return_value=list(ocr.fixtures([]))[:2])):
        model.float.return_value.eval.return_value = model
        worker.reference(tmp_path, tmp_path, settings)
    rows = json.loads((tmp_path / "pages.json").read_text(encoding="utf-8"))
    assert all(c.kwargs["return_dict_in_generate"] is False for c in model.generate.call_args_list)
    assert [c.kwargs["max_new_tokens"] for c in model.generate.call_args_list] == [513] * 3
    assert [r["original"]["finish"] for r in rows[:2]] == ["stop", "length"]
    assert [len(r["original"]["text"]) for r in rows[:2]] == [511, 512]
    assert rows[0]["original"]["stop_id"] == 2
    assert rows[2]["error"] and "original" not in rows[2]


@pytest.mark.parametrize("languages,third", [(["en", "zh"], "chinese.png"), (["en", "vi"], "vietnamese.png")])
def test_checked_phone_inputs(tmp_path, languages, third):
    import ocr_check as ocr
    import paddleocr_vl_route as route
    cfg, tensors = checkpoint()
    cv = MagicMock(LOCK_VERSION=1)
    cv.download_source.return_value = (tmp_path, set())
    cv.toolchain_info.return_value = dict(id="test")
    cv.bundle_identity.return_value = dict(size=1, sha256="a"*64)
    args = SimpleNamespace(model="org/doc", recipe_given=False, check=False, no_gate=False,
                           smoke=False, reference=None, source_check=False, gate_script=None)
    report = dict(revision="b"*40, decisions=dict(commit_date="2026-01-01"))
    info = SimpleNamespace(card_data=dict(language=languages))
    settings = dict(ids={"OCR:": [1]}, stops=[2])
    rows = list(ocr.fixtures(languages))
    for row in rows:
        row["original"] = row["bundle"] = dict(text=" ".join(row["units"]), tokens=20, finish="stop")
    scores = ocr.decide(rows, .01, .005, languages)
    scores["max_new_tokens"] = route.LIMIT

    def worker(cmd, **kwargs):
        if cmd[3] == "reference":
            (cmd[-1] / "pages.json").write_text(json.dumps(rows), encoding="utf-8", newline="\n")

    def pack(cv, snapshot, work, settings, target, key, date):
        target.write_bytes(b"x")

    with (patch.object(route, "header", return_value=tensors), patch.object(route, "prompts", return_value=settings),
          patch.object(route, "pack", side_effect=pack), patch.object(route.subprocess, "run", side_effect=worker),
          patch.object(ocr, "compare", return_value=scores)):
        assert route.run(cv, args, report, info, None, tmp_path, cfg, FILES | {"old/model.safetensors"}) == 0
    metadata = sorted(FILES - {"model.safetensors"})
    assert [call.args[3] for call in cv.download_source.call_args_list] == [metadata, metadata + ["model.safetensors"]]
    assert settings["weights"] == ["model.safetensors"]
    phone = tmp_path / "check/phone"
    manifest = json.loads((phone / "references.json").read_text(encoding="utf-8"))
    assert [p["file"] for p in manifest["pages"]] == ["paragraph.png", "table.png", third]
    for p in manifest["pages"]:
        assert (phone / p["file"]).read_bytes() == (ocr.ROOT / p["file"]).read_bytes()
        assert p["original"]["text"] == " ".join(p["units"]) and "bundle" not in p


@pytest.mark.parametrize("block", [{}, {"quant_method": None, "quant_type": "", "dense_quant_type": "",
                                       "act_quant_method": "abs_max", "weight_quant_method": "abs_max_channel_wise"}])
@pytest.mark.parametrize("change", ["native", "wrong shape", "integer"])
def test_inactive_quantization(tmp_path, block, change):
    import paddleocr_vl_route as route
    cfg, tensors = checkpoint()
    cfg["vision_config"]["quantization_config"] = block
    head = tensors["lm_head.weight"]
    if change == "wrong shape":
        head["shape"].reverse()
    elif change == "integer":
        head["dtype"] = "I32"
    with patch.object(route, "prompts", return_value=dict(ids={"OCR:": [1]}, stops=[2])):
        code, report = invoke(tmp_path, cfg, tensors)
    if change == "native":
        assert code == 0
    else:
        assert code == 2 and "lm_head.weight" in report["refusal"]["detail"]


@pytest.mark.parametrize("block", [{"bits": 8}, {"quant_type": "int4"}, {"method": "affine"},
                                   {"dense_quant_type": "fp8"}, {"weights": {"num_bits": 4}},
                                   {"load_in_4bit": True}, {"mode": "affine"}])
def test_active_quantization(tmp_path, block):
    cfg, tensors = checkpoint()
    cfg["vision_config"]["quantization_config"] = block
    code, report = invoke(tmp_path, cfg, tensors)
    assert code == 2 and "quantization_config" in report["refusal"]["detail"]
