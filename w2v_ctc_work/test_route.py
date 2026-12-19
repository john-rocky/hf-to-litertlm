"""Offline tests. Run with uv run --frozen --with pytest python -m pytest w2v_ctc_work."""
import datetime
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "scripts"), str(HERE.parent)]
import convert

CFG = dict(model_type="wav2vec2", architectures=["Wav2Vec2ForCTC"], vocab_size=4, conv_bias=False,
           conv_dim=[4], conv_kernel=[3], conv_stride=[2], num_hidden_layers=1, num_attention_heads=2,
           hidden_size=4, intermediate_size=8, num_conv_pos_embedding_groups=2, num_conv_pos_embeddings=4)
FIX = json.loads((HERE / "fixture.json").read_text())
FILES = {"config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
         "model.safetensors", "onnx/model.onnx"}


def tensors():
    d = {}

    def put(name, *shape):
        d[name] = dict(dtype="F32", shape=list(shape))

    def affine(name, rows, *cols):
        put(name + ".weight", rows, *cols)
        put(name + ".bias", rows)

    f = "wav2vec2.feature_extractor.conv_layers.0"
    put(f + ".conv.weight", 4, 1, 3)
    affine(f + ".layer_norm", 4)
    affine("wav2vec2.feature_projection.layer_norm", 4)
    affine("wav2vec2.feature_projection.projection", 4, 4)
    affine("wav2vec2.encoder.layer_norm", 4)
    p = "wav2vec2.encoder.pos_conv_embed.conv."
    put(p + "bias", 4)
    put(p + "weight_g", 1, 1, 4)
    put(p + "weight_v", 4, 2, 4)
    base = "wav2vec2.encoder.layers.0."
    for name in ("q", "k", "v", "out"):
        affine(base + "attention." + name + "_proj", 4, 4)
    affine(base + "layer_norm", 4)
    affine(base + "final_layer_norm", 4)
    affine(base + "feed_forward.intermediate_dense", 8, 4)
    affine(base + "feed_forward.output_dense", 4, 8)
    affine("lm_head", 4, 4)
    return d


def entry(out, *, config=CFG, files=FILES, tok=None, vocab=None, weights=None, flags=(), card=None, hint=None):
    import w2v_ctc_route as route
    info = SimpleNamespace(sha="7" * 40, last_modified=datetime.datetime.now(datetime.timezone.utc),
                           siblings=[SimpleNamespace(rfilename=n) for n in files], config=hint, card_data=card)
    small = {"config.json": config, "tokenizer_config.json": tok or {}, "preprocessor_config.json": {},
             "vocab.json": vocab or FIX["vocab"]}

    def read(repo, file, rev):
        assert file in small and rev == info.sha
        return json.dumps(small[file])

    with patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", side_effect=read), patch.object(convert, "_REPORT", None), \
            patch.object(convert, "download_source", side_effect=AssertionError("touched weights")), \
            patch.object(route, "header", return_value=weights or tensors()), \
            patch.object(sys, "argv", ["convert.py", "unknown/fresh", "--check", "--out", str(out), *flags]), \
            pytest.raises(SystemExit) as stopped:
        convert.main()
    return stopped.value.code, json.loads((out / "convert_report.json").read_text())


@pytest.mark.parametrize("flags", [[], ["--task", "asr"], ["--recipe", "int8"], ["--recipe", "fp16"]])
def test_dispatch(tmp_path, flags):
    rc, report = entry(tmp_path, flags=flags)
    assert rc == 0 and report["status"] == "accepted"
    assert report["recipe"] == ("int8" if "int8" in flags else "fp16")
    assert report["decisions"]["task"] == "asr"
    assert report["decisions"]["route"] == "wav2vec2_ctc"
    assert "onnx/model.onnx" not in report["decisions"]["source_files"]


@pytest.mark.parametrize("cfg", [{}, {"model_type": "whisper"}, {"model_type": "qwen3_asr"},
                                 {"model_type": "wav2vec2", "architectures": ["Wav2Vec2ForSequenceClassification"]}])
def test_non_dispatch(cfg):
    import w2v_ctc_route as route
    assert not route.selected(cfg, FILES)


@pytest.mark.parametrize("bad,why", [
    (dict(config=dict(CFG, add_adapter=True)), "adapter"),
    (dict(config=dict(CFG, adapter_attn_dim=8)), "adapter"),
    (dict(files=FILES | {"adapter_config.json"}), "adapter"),
    (dict(config=dict(CFG, auto_map={"AutoConfig": "evil.exec"})), "remote"),
    (dict(config=dict(CFG, quantization_config={})), "quantized"),
    (dict(files=FILES - {"model.safetensors"}), "ONNX"),
    (dict(files=(FILES - {"model.safetensors", "onnx/model.onnx"}) | {"converted.tflite"}), "TFLite"),
    (dict(files=FILES - {"vocab.json"}), "missing"),
    (dict(files=FILES - {"tokenizer_config.json"}), "missing"),
    (dict(files=FILES - {"preprocessor_config.json"}), "missing"),
    (dict(vocab={"a": 0, "b": 1}), "vocab"),
    (dict(config=dict(CFG, num_hidden_layers="__import__('os')")), "num_hidden_layers"),
    (dict(config=dict(CFG, __class__={"x": "bad"})), "configuration"),
    (dict(tok=dict(vocab_file="../../outside")), "unsafe"),
    (dict(tok={"extra": {"tokenizer_file": "/outside"}}), "unsafe"),
    (dict(tok={"auto_map": {"AutoTokenizer": ["custom.Tokenizer", None]}}), "remote"),
    (dict(weights={**tensors(), "lm_head.weight": dict(dtype="F16", shape=[3, 4])}), "lm_head"),
    (dict(weights={**tensors(), "lm_head.weight": dict(dtype="I8", shape=[4, 4])}), "quantized"),
    (dict(weights={**tensors(), "adapter.weight": dict(dtype="F32", shape=[4])}), "unexpected"),
])
def test_refusal(tmp_path, bad, why):
    rc, report = entry(tmp_path, **bad)
    assert rc == 2 and report["status"] == "refused"
    assert why in report["refusal"]["detail"]


def test_index_and_header_ranges():
    import w2v_ctc_route as route
    from w2v_ctc_work.layout import shards
    with pytest.raises(ValueError):
        shards({"../evil.safetensors"}, {"weight_map": {"x": "../evil.safetensors"}})
    body = json.dumps(tensors()).encode()
    data = len(body).to_bytes(8, "little") + body
    ranges = []

    def response(req, **kwargs):
        start, end = map(int, req.get_header("Range").split("=")[1].split("-"))
        ranges.append((start, end))
        f = io.BytesIO(data[start:end + 1])
        f.status = 206
        f.headers = {"Content-Range": f"bytes {start}-{end}/12345"}
        return f

    with patch.object(route.hub_retry, "urlopen", side_effect=response):
        assert route.header("org/repo", "a" * 40, "model.safetensors") == tensors()
    assert ranges == [(0, 7), (8, len(data) - 1)]


def rows():
    return [dict(id=str(i), kind="speech" if i < 60 else "join" if i < 63 else "silence",
                 windows=2, frames=1000, same=1000, chars=1000, edits=0, language="en_us",
                 boundaries=200, exact=200, within_one=200, same_emptiness=True,
                 token_frames=100 if i < 10 else 0, token_matches=100 if i < 10 else 0)
            for i in range(64)]


@pytest.mark.parametrize("edge", ["frames", "each_clip", "character_edits", "exact", "within_one", "published"])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_inclusive_limits(edge, delta):
    from w2v_ctc_work.decision import decide
    data = rows()
    if edge == "frames":
        for r in data:
            r["same"] = 995
        data[0]["same"] += delta
    elif edge == "each_clip":
        data[0]["same"] = 980 + delta
    elif edge == "character_edits":
        data[0]["edits"] = 320 - delta
    elif edge == "exact":
        for r in data:
            r["exact"] = 196
        data[0]["exact"] += delta
    elif edge == "within_one":
        data[0].update(exact=130, within_one=136 + delta)
    else:
        data[0]["token_matches"] = 90 + delta
    assert decide(data, [r["id"] for r in data], ["en_us"])["passed"] == (delta >= 0)


@pytest.mark.parametrize("change", ["missing", "duplicate", "short", "silence", "crash", "unsound", "empty"])
def test_incomplete(change):
    from w2v_ctc_work.decision import decide
    data = rows()
    expected = [r["id"] for r in data]
    if change == "missing":
        data.pop()
    elif change == "duplicate":
        data[12] = data[13]
    elif change == "short":
        data[0].update(token_frames=0, token_matches=0)
    elif change == "silence":
        data[-1]["same_emptiness"] = False
    elif change == "crash":
        data[0]["error"] = "runtime failure"
    elif change == "unsound":
        data[0]["token_matches"] = 101
    else:
        for r in data:
            r["chars"] = 0
    assert not decide(data, expected, ["en_us"])["passed"]


def test_alignment():
    from w2v_ctc_work import run
    p, v = FIX["params"], FIX["vocab"]
    ids, spans = run.normalize(FIX["text"], v, p)
    assert ids == FIX["ids"] and [list(x) for x in spans] == FIX["spans"]
    x = np.asarray(FIX["logits"], np.float32)
    logp = x - np.log(np.exp(x).sum(1, keepdims=True))
    path, bounds = run.align(logp, ids, spans, list(range(4)), p)
    assert path.tolist() == FIX["path"] and bounds.tolist() == FIX["bounds"]
    assert run.greedy(path, v, p) == "AA B"
    assert run.normalize(FIX["text"], v, dict(p, word_separator=None))[0] == [1, 1, 2]
    with pytest.raises(ValueError):
        run.viterbi(logp[:2], [1, 1], 0)


def test_windows():
    from w2v_ctc_work import run
    p = dict(window=256000, receptive_field=400, overlap_frames=100, stride=320, group=True,
             first_conv=[10, 5], do_normalize=False, vocab_size=3)
    for n in [400, 32000, 255999, 256000, 256320, 16000 * 1800]:
        signal = np.zeros(n, np.float32)
        signal[::320] = np.arange(len(signal[::320]))
        offsets = []
        for x, keep in run.windows(signal, p):
            values = run.inputs(x, p)
            assert values["audio"].shape == (1, p["window"])
            assert values["samples"].sum() == (len(x) - 10) // 5 + 1
            offsets.extend(x[::320][keep])
        np.testing.assert_array_equal(offsets, np.arange(run.frame_count(n, p)))
    frames, scores = run.emissions(signal, p, [0, 2], lambda x: np.zeros((run.frame_count(len(x), p), 3), np.float32))
    assert scores.shape == (89999, 2)
    assert len(run.viterbi(scores, [1], 0)) == len(frames)


def test_audio_normalization():
    from w2v_ctc_work import run
    p = dict(window=6, stride=1, receptive_field=2, group=False)
    x = np.array(FIX["samples"], np.float32)
    for norm in [False, True]:
        a = run.inputs(x, dict(p, do_normalize=norm))
        np.testing.assert_allclose(a["audio"][0], (FIX["standardized"] if norm else x.tolist()) + [0] * 3,
                                   atol=1e-6)
        assert a["valid"].sum() == 2 and (a["bias"] < 0).sum() == 3


def test_phone_scoring():
    from w2v_ctc_work.phone import score
    args = FIX["text"], FIX["vocab"], FIX["params"]
    x = np.array(FIX["logits"], np.float32)
    assert score(x, x, *args)["passed"]
    assert not score(x, x[::-1], *args)["passed"]
    with pytest.raises(ValueError):
        score(x, x * np.nan, *args)


def test_language_filter():
    from w2v_ctc_work.languages import languages
    pins = json.loads((HERE.parent / "asr/fleurs_test.json").read_text())
    assert languages({"language": ["ar", "en", "ru"]}, pins, FIX["vocab"]) == (["en_us"], ["ar_eg", "ru_ru"])


@pytest.mark.parametrize("group,stable,variant", [(True, True, "fp16"), (False, False, "float32"),
                                                 (True, False, "int8"), (False, True, "fp16")])
def test_tiny_export(tmp_path, group, stable, variant):
    """No Hub data. Exercise both norms independently and the entire graph chain."""
    from w2v_ctc_work import export, layout, run
    from safetensors.numpy import save_file
    cfg = layout.config(dict(CFG, feat_extract_norm="group" if group else "layer",
                             do_stable_layer_norm=stable), FILES)
    p = layout.parameters(cfg, FIX["vocab"], {}, {"do_normalize": False})
    p.update(window=64, graphs=["front.tflite", "encoder.tflite"], overlap_frames=4)
    rng = np.random.default_rng(4)
    weights = {name: rng.normal(0, .2, item["shape"]).astype(np.float32) for name, item in tensors().items()}
    save_file(weights, tmp_path / "model.safetensors")
    plan = dict(params=p, config=cfg, variant=variant, weights=["model.safetensors"], chunk=1)
    export.export(tmp_path, tmp_path, plan)
    runner = run.Runner(tmp_path, p)
    assert all("GELU" in {op["op_name"] for op in vm._get_ops_details()} for vm in runner.graphs)
    for n in (29, 64, 137):
        x = rng.normal(size=n).astype(np.float32)
        frames, scores = run.emissions(x, p, [0, 1], runner)
        assert scores.shape == (run.frame_count(n, p), 2)
        assert len(frames) == len(scores) and np.isfinite(scores).all()


def test_phone_missing_input(tmp_path, monkeypatch):
    from w2v_ctc_work.phone import main
    monkeypatch.delenv("W2V_CTC_RUNNER", raising=False)
    assert main("fixture", str(tmp_path), "cpu", "fp16") == 2
    assert list(tmp_path.iterdir()) == []


def test_external_only_does_not_affect_paired_totals():
    from w2v_ctc_work.decision import decide
    data = rows()
    for r in data:
        r.update(language="fr_fr", token_frames=0, token_matches=0)
    data.extend(dict(id=f"external{i}", language="en_us", kind="external", token_frames=100,
                     token_matches=99, frames=500) for i in range(10))
    expected = [r["id"] for r in data]
    verdict = decide(data, expected, ["fr_fr"])
    assert verdict["passed"] and verdict["totals"]["frames"] == 64000
    data[-1]["token_matches"] -= 1
    assert not decide(data, expected, ["fr_fr"])["passed"]
