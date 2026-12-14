"""SAM 3 CPU host semantics and pinned dispatch."""
import base64
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from tokenizers import Tokenizer
from transformers import CLIPTokenizer, Sam3ImageProcessor, Sam3Processor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sam3_route
from sam3_work.check import compare, raw_errors
from sam3_work.segment import preprocess, postprocess, postprocess_semantic


@pytest.fixture
def processor(tmp_path):
    # A local CLIP vocabulary exercises BPE, special tokens and right padding.
    tok = CLIPTokenizer(vocab={"<|startoftext|>": 3, "<|endoftext|>": 4,
                               "c": 0, "a": 1, "t</w>": 2}, merges=[])
    tok.save_pretrained(tmp_path)
    return Sam3Processor(Sam3ImageProcessor(), tok), Tokenizer.from_file(str(tmp_path / "tokenizer.json"))


@pytest.mark.parametrize("name", ["chelsea", "camera", "coffee", "horse"])
def test_host_image_and_phrase_match_processor(processor, name):
    source, tokenizer = processor
    image = Image.open(ROOT / "sam3_work/fixtures" / (name + ".png"))
    got = preprocess(image, "cat", tokenizer)
    expected = source(images=image.convert("RGB"), text="cat", return_tensors="pt")
    for key in got:
        np.testing.assert_array_equal(got[key], expected[key].numpy())


@pytest.mark.parametrize("presence", [-100.0, 1.0, None])
def test_postprocess_matches_source_with_empty_or_kept_masks(presence):
    args = dict(pred_logits=torch.tensor([[2., -1.]]), presence_logits=None if presence is None else torch.tensor([[presence]]),
                pred_boxes=torch.tensor([[[-.1, 0., 1., .7], [0., 0., .3, .3]]]),
                pred_masks=torch.tensor([[[[-1., 0.], [1., 2.]], [[2., 3.], [2., 0.]]]]))
    got = postprocess(args, (3, 5))
    expected = Sam3ImageProcessor().post_process_instance_segmentation(SimpleNamespace(**args), target_sizes=[(3, 5)])[0]
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key].numpy())


def test_semantic_postprocess_matches_source(processor):
    logits = torch.tensor([[[[-8., 0., 2.], [-1., 4., 0.]]]])
    expected = processor[0].post_process_semantic_segmentation(SimpleNamespace(semantic_seg=logits),
                                                               target_sizes=[(4, 9)])[0]
    np.testing.assert_array_equal(postprocess_semantic(logits, (4, 9)), expected.numpy())


@pytest.mark.parametrize("precision,px,score,passed", [
    ("float32", 1., .001, True), ("float32", 1.001, 0., False), ("float32", 0., .0011, False),
    ("int8", 2., .05, True), ("int8", 2.001, 0., False), ("int8", 0., .051, False),
])
def test_instance_limits(precision, px, score, passed):
    expected = dict(scores=np.array([0.]), boxes=np.array([[0., 0., 50., 50.]]), masks=np.ones((1, 10, 10), bool))
    actual = dict(scores=np.array([score]), boxes=expected["boxes"] + px, masks=expected["masks"])
    assert compare(expected, actual, precision)["passed"] is passed


@pytest.mark.parametrize("precision,area,changed,foreground,passed", [
    ("float32", 1000, 1, 100, True),   # IoU 0.99, changed share 0.001
    ("float32", 1000, 1, 99, False),   # IoU below minimum
    ("float32", 999, 1, 100, False),   # changed share above maximum
    ("int8", 500, 5, 100, True),       # IoU 0.95, changed share 0.01
    ("int8", 500, 5, 99, False),
    ("int8", 499, 5, 100, False),
])
def test_every_matched_mask(precision, area, changed, foreground, passed):
    masks = np.zeros((2, 1, area), dtype=bool)
    masks[0, 0, :foreground] = True
    expected = dict(scores=np.ones(2), boxes=np.ones((2, 4)), masks=masks)
    actual = {key: value[::-1].copy() for key, value in expected.items()}
    actual["masks"][1, 0, :changed] = False
    row = compare(expected, actual, precision)
    assert row["passed"] is passed
    assert row["masks"] == [
        dict(source_index=0, actual_index=1, changed_pixels=changed, changed_share=changed/area,
             iou=(foreground-changed)/foreground, passed=passed),
        dict(source_index=1, actual_index=0, changed_pixels=0, changed_share=0., iou=1., passed=True),
    ]


def test_instances_match_reordered_and_empty_sets():
    ref = dict(scores=np.array([.5, .75]), boxes=np.array([[0, 0, 4, 4], [5, 5, 9, 9]]),
               masks=np.eye(2, dtype=bool).reshape(2, 1, 2))
    assert compare(ref, {k: v[::-1] for k, v in ref.items()}, "float32")["passed"]
    empty = {k: v[:0] for k, v in ref.items()}
    assert compare(empty, empty, "int8")["passed"]
    assert not compare(ref, empty, "int8")["passed"]


def test_raw_error_at_zero_and_invalid_shape():
    values = dict(boxes=np.array([0., 2.]))
    assert raw_errors(values, dict(boxes=np.array([1e-5, 1.])))["boxes"] == pytest.approx(dict(max_abs=1., max_rel=10.))
    with pytest.raises(ValueError):
        raw_errors(values, dict(boxes=np.ones((1, 2))))


def test_only_pinned_repo_ids_auto_dispatch():
    assert sam3_route.selected("facebook/sam3", None)
    assert not sam3_route.selected("other/sam3", None)
    assert not sam3_route.selected("other/sam3", "image-segmentation")
    assert not sam3_route.selected("facebook/sam3", "text")


@pytest.mark.parametrize("model,opts,reason", [
    ("facebook/sam3.1", ["--revision", "other"], "sam3_source"),
    ("facebook/sam3", ["--revision", "other"], "sam3_source"),
    ("facebook/sam3.1", [], "sam3_weights"),
    ("facebook/sam3", ["--recipe", "int8-wo"], "sam3_precision"),
])
def test_refusal_before_fetch(tmp_path, model, opts, reason):
    proc = subprocess.run([sys.executable, ROOT / "scripts/convert.py", model, "--out", tmp_path,
                           "--check", *opts], capture_output=True, text=True)
    assert proc.returncode == 2, proc.stderr
    refusal = json.loads((tmp_path / "convert_report.json").read_text())["refusal"]
    assert refusal["reason"] == reason and sam3_route.COMMAND in refusal["action"]
    if reason == "sam3_source":
        assert sam3_route.PINS[model] in refusal["detail"]


@pytest.mark.parametrize("opts", [[], ["--task", "image-segmentation"]])
def test_same_video_config_at_other_repo_uses_standard_dispatch(tmp_path, monkeypatch, opts):
    from datetime import datetime, timezone
    import convert
    from huggingface_hub import HfApi
    info = SimpleNamespace(sha=sam3_route.PINS[sam3_route.MODEL], last_modified=datetime.now(timezone.utc),
                           siblings=[])
    monkeypatch.setattr(HfApi, "model_info", lambda *a, **kw: info)
    monkeypatch.setattr(convert, "_REPORT", None)
    monkeypatch.setattr(convert, "hub_text", lambda *a: json.dumps(dict(model_type="sam3_video", architectures=["Sam3VideoModel"])))
    monkeypatch.setattr(sys, "argv", ["convert.py", "other/copy", "--check", "--out", str(tmp_path), *opts])
    with pytest.raises(SystemExit):
        convert.main()
    report = json.loads((tmp_path / "convert_report.json").read_text())
    assert report["decisions"]["task"] == "text"


@pytest.mark.parametrize("side", ["source", "actual"])
@pytest.mark.parametrize("key,value", [
    ("masks", np.ones((1, 2, 1))), ("masks", np.full((1, 2, 2), 2)),
    ("masks", np.empty((0, 2, 2))), ("scores", np.zeros(0)), ("boxes", np.zeros((2, 4))),
])
def test_reject_malformed_instances(side, key, value):
    valid = dict(masks=np.ones((1, 2, 2)), scores=np.zeros(1), boxes=np.zeros((1, 4)))
    bad = {**valid, key: value}
    pair = (bad, valid) if side == "source" else (valid, bad)
    assert not compare(*pair, "int8")["passed"]


def test_zero_scores_still_count_on_both_sides():
    one = dict(masks=np.ones((1, 2, 2)), scores=np.zeros(1), boxes=np.zeros((1, 4)))
    two = {k: np.repeat(v, 2, axis=0) for k, v in one.items()}
    for a, b in ((one, two), (two, one)):
        assert not compare(a, b, "int8")["passed"]


@pytest.mark.parametrize("identical", ["boxes", "masks"])
def test_assign_by_mask_iou_then_box_iou(identical):
    ref = dict(scores=np.array([.5, .9]), boxes=np.array([[0, 0, 4, 4], [5, 5, 9, 9]]),
               masks=np.eye(2, dtype=bool).reshape(2, 1, 2))
    ref[identical][1] = ref[identical][0]
    assert compare(ref, {k: v[::-1] for k, v in ref.items()}, "float32")["passed"]


def test_mask_iou_has_priority_over_better_boxes():
    masks = np.ones((2, 20, 20), dtype=bool)
    masks[0, 0, 0] = False
    ref = dict(scores=np.array([.4, .8]), boxes=np.array([[0, 0, 2, 2], [1, 0, 3, 2]]), masks=masks)
    got = {**ref, "boxes": ref["boxes"][::-1]}
    row = compare(ref, got, "float32")
    assert row["passed"] and row["min_iou"] == 1 and row["max_corner_px"] == 1


def test_long_prompt_with_configured_tokenizer(processor):
    source, tokenizer = processor
    phrase = "cat " * 40
    assert source(text=phrase, return_tensors="pt").input_ids.shape[1] > 32
    tokenizer.enable_truncation(max_length=32)
    with pytest.raises(ValueError, match=r"32-token limit of the exported text encoder"):
        preprocess(Image.new("RGB", (2, 2)), phrase, tokenizer)


@pytest.mark.parametrize("color", [False, True])
def test_16_bit_png_refused(tmp_path, processor, color):
    path = tmp_path / "depth.png"
    if color:
        # A one-pixel RGB16 PNG. Pillow exposes it as mode RGB.
        path.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAIAAADA54+dAAAAD0lEQVR4nGNgZPjPwPAfAAUIAgDAL1BeAAAAAElFTkSuQmCC"))
    else:
        Image.fromarray(np.array([[0, 255], [256, 65535]], dtype=np.uint16)).save(path)
    with Image.open(path) as image, pytest.raises(ValueError, match="16-bit PNG"):
        preprocess(image, "cat", processor[1])


@pytest.fixture
def tiny_check(tmp_path, monkeypatch, processor):
    from sam3_work import check
    (tmp_path / "stage.tflite").write_bytes(b"mock")
    monkeypatch.setattr(check.fb.Model, "GetRootAsModel", lambda *_: None)
    monkeypatch.setattr(check, "inspect_graph", lambda _: 0)
    monkeypatch.setattr(check, "PAIRS", [("image", "a", "b")])
    Image.new("RGB", (2, 2)).save(tmp_path / "image.png")
    raw = dict(pred_logits=np.zeros((1, 1)), presence_logits=np.zeros((1, 1)),
               pred_boxes=np.zeros((1, 1, 4)), pred_masks=np.zeros((1, 1, 2, 2)),
               semantic_seg=np.zeros((1, 1, 2, 2)))
    for pair in ("image-a", "image-b"):
        folder = tmp_path / pair
        folder.mkdir()
        np.savez(folder / "instances.npz", **postprocess(raw, (2, 2)))
        np.savez(folder / "raw.npz", **raw)
    monkeypatch.setattr(check, "run", lambda *_: raw)

    def run(precision, count):
        monkeypatch.setattr(check, "inspect", lambda _: {"direct_int8": {"FULLY_CONNECTED_direct_int8": count}})
        return check.check(tmp_path, tmp_path, tmp_path, precision, tmp_path / "comparison.json",
                           tmp_path / "tokenizer.json")
    return raw, run


@pytest.mark.parametrize("precision,count", [("int8", 0), ("float32", 1)])
def test_check_rejects_mislabeled_graphs(tiny_check, precision, count):
    _, run = tiny_check
    assert not run(precision, count)


@pytest.mark.parametrize("key", ["pred_logits", "presence_logits", "pred_boxes", "pred_masks", "semantic_seg"])
@pytest.mark.parametrize("precision", ["int8", "float32"])
def test_check_enforces_raw_head_limits(tiny_check, tmp_path, precision, key):
    raw, run = tiny_check
    bounded = precision == "float32" and key in ("pred_logits", "presence_logits", "pred_boxes")
    raw[key].fill(-.001)
    assert run(precision, int(precision == "int8"))
    # Leave the thresholded masks and kept instances unchanged.
    error = np.nextafter(.001, np.inf) if bounded else 1000.
    raw[key].fill(-error)
    assert run(precision, int(precision == "int8")) is (not bounded)
    row = json.loads((tmp_path / "comparison.json").read_text())["pairs"]["image-a"]
    assert row["raw"][key]["max_abs"] == error
    assert row["raw_exceeded"] == ([key] if bounded else [])


@pytest.mark.parametrize("precision,max_changed", [("float32", 1), ("int8", 10)])
def test_semantic_limit_with_no_kept_instances(tiny_check, tmp_path, precision, max_changed):
    raw, run = tiny_check
    Image.new("RGB", (50, 20)).save(tmp_path / "image.png")
    raw["semantic_seg"] = np.zeros((1, 1, 20, 50))
    for pair in ("image-a", "image-b"):
        np.savez(tmp_path / pair / "raw.npz", **raw)
    for changed in (max_changed, max_changed + 1):
        raw["semantic_seg"].ravel()[:changed] = 1.
        passed = changed == max_changed
        assert run(precision, int(precision == "int8")) is passed
        row = json.loads((tmp_path / "comparison.json").read_text())["pairs"]["image-a"]
        assert row["instances_passed"] and not row["masks"]
        assert row["semantic"] == dict(iou=0., changed_pixels=changed, changed_share=changed/1000, passed=passed)
        assert row["masks_passed"] is passed and row["passed"] is passed


@pytest.fixture
def local_route(tmp_path, monkeypatch):
    import convert
    monkeypatch.setattr(sam3_route, "WORK", tmp_path)
    (tmp_path / "source-sha256.json").write_text("{}")
    monkeypatch.setenv("SAM3_SNAPSHOT", str(tmp_path))
    monkeypatch.setattr(convert, "_REPORT", None)
    monkeypatch.setattr(convert, "write_report", lambda _: None)
    args = SimpleNamespace(model=sam3_route.MODEL, revision=None, recipe="float32", reference=False,
                           check_script=None, source_check=False, smoke=False, curated=False,
                           check=False, build_only=False)
    return lambda: sam3_route.run(convert, args, {"decisions": {}}, tmp_path)


def test_list_of_omp_threads(local_route, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2,4")
    monkeypatch.setattr(sam3_route.shutil, "which", lambda _: "/bin/uv")

    def reference(cmd, env):
        assert env["OMP_NUM_THREADS"] == "2"
        raise StopIteration

    monkeypatch.setattr(subprocess, "run", reference)
    with pytest.raises(StopIteration):
        local_route()


def test_missing_uv_message(local_route, monkeypatch, capsys):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(SystemExit):
        local_route()
    assert "requires uv on PATH" in capsys.readouterr().err


def test_quantize_shared_weight_buffer(tmp_path):
    from sam3_work.quantize import fb, OP, TT, quantize, load_tflite, pack_model
    from ai_edge_litert.interpreter import Interpreter
    m = fb.ModelT()
    m.version = 3
    m.buffers = [fb.BufferT(), fb.BufferT()]
    weights = np.eye(2, dtype=np.float32)
    m.buffers[1].data = weights.ravel().view(np.uint8)
    code = fb.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = OP.FULLY_CONNECTED
    code.version = 1
    m.operatorCodes = [code]
    sg = fb.SubGraphT()
    m.subgraphs = [sg]
    sg.tensors, sg.operators = [], []
    for name, buf in (("input", 0), ("a", 1), ("b", 1), ("float_copy", 1), ("x", 0), ("y", 0), ("z", 0)):
        tensor = fb.TensorT()
        tensor.name, tensor.type, tensor.shape, tensor.buffer = name, TT.FLOAT32, [2, 2], buf
        sg.tensors.append(tensor)
    sg.inputs, sg.outputs = [0], [4, 5, 6, 3]
    for weight, output in [(1, 4), (2, 5), (1, 6)]:
        op = fb.OperatorT()
        op.inputs, op.outputs = [0, weight, -1], [output]
        op.builtinOptionsType = fb.BuiltinOptions.FullyConnectedOptions
        op.builtinOptions = fb.FullyConnectedOptionsT()
        sg.operators.append(op)
    src, dst = tmp_path / "src.tflite", tmp_path / "quant.tflite"
    src.write_bytes(pack_model(m))
    quantize(src, dst)
    model, _, _ = load_tflite(dst)
    sg = model.subgraphs[0]
    assert all(sg.tensors[i].type == TT.INT8 for i in (1, 2))
    assert all(op.builtinOptions.asymmetricQuantizeInputs for op in sg.operators)
    it = Interpreter(model_path=str(dst))
    it.allocate_tensors()
    it.set_tensor(0, weights)
    it.invoke()
    for i in sg.outputs:
        np.testing.assert_allclose(it.get_tensor(int(i)), weights, atol=.01)
