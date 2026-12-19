"""Offline checkpoint headers, dispatch and OCR layout checks."""
import datetime
import io
import json
from math import prod
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as Namespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]


def config():
    return dict(model_type="unlimited-ocr", architectures=["UnlimitedOCRForCausalLM"],
                hidden_size=1280, num_attention_heads=10, num_key_value_heads=10, num_hidden_layers=2,
                n_routed_experts=72, n_shared_experts=2, num_experts_per_tok=6, first_k_dense_replace=1,
                sliding_window_size=128, vocab_size=129280, intermediate_size=6848, moe_intermediate_size=896,
                topk_method="greedy", use_mla=False, bos_token_id=0, eos_token_id=1,
                projector_config=dict(input_dim=2048, n_embed=1280, projector_type="linear"),
                vision_config=dict(image_size=1024, model_name="deeplip_b_l", width={
                    "sam_vit_b": dict(width=768, heads=12, layers=12, global_attn_indexes=[2, 5, 8, 11],
                                      downsample_channels=[512, 1024]),
                    "clip-l-14-224": dict(width=1024, heads=16, layers=24, patch_size=14)}))


def invoke(out, cfg, files, flags=()):
    import convert
    info = Namespace(sha="a"*40, last_modified=datetime.datetime.now(datetime.timezone.utc), gated=False,
                     card_data={"language": ["ko"], "license": "mit"}, siblings=[Namespace(rfilename=f) for f in files])
    argv = ["convert.py", "new-org/new-model", "--revision", info.sha, "--check", "--out", str(out), *flags]
    with patch.object(convert, "_REPORT", None), patch.object(sys, "argv", argv), \
            patch("huggingface_hub.HfApi.model_info", return_value=info), \
            patch.object(convert, "hub_text", return_value=json.dumps(cfg)), \
            patch.object(convert, "download_source", return_value=(out, set())) as download, \
            patch.object(convert, "verify_source"), pytest.raises(SystemExit) as stop:
        convert.main()
    for call in download.call_args_list:
        assert not any(f.endswith(".safetensors") for f in call.args[3])
    return stop.value.code, json.loads((out / "convert_report.json").read_text(encoding="utf-8"))


FILES = {"config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors"}


@pytest.mark.parametrize("spelling,flags", [("unlimited_ocr", []), ("unlimited-ocr", ["--recipe", "int8"])])
def test_dispatch(tmp_path, spelling, flags):
    import unlimited_ocr_route as route
    cfg = dict(config(), model_type=spelling)
    tensors = {k: dict(dtype="BF16", shape=s) for k, s in route.shapes(cfg)}
    with patch.object(route, "header", return_value=tensors), patch.object(route, "inspect_metadata", return_value={}):
        rc, report = invoke(tmp_path, cfg, FILES, flags)
    d = report["decisions"]
    assert rc == 0 and d["task"] == "document" and d["route"] == "unlimited-ocr"
    assert d["experts"] == 72 and d["layers"] == 2 and d["languages"] == ["ko"] and d["license"] == "mit"


@pytest.mark.parametrize("change,extra,reason", [
    ({"sparse_attention_config": {"dash_router": "x"}}, set(), "second generation"),
    ({"quantization_config": {}}, set(), "quantization_config"),
    ({}, {"quantization_config.json"}, "quantization_config"),
    ({"hidden_size": 64}, set(), "tiny"),
    ({"sliding_window_size": 32}, set(), "sliding_window_size"),
    ({"use_mla": True}, set(), "use_mla"),
    ({"architectures": ["Other"]}, set(), "architectures"),
    ({"num_key_value_heads": 1}, set(), "num_key_value_heads"),
    ({"n_routed_experts": 3}, set(), "num_experts_per_tok"),
    ({}, {"export/model.onnx"}, "ONNX"), ({}, {"openvino_model.xml"}, "OpenVINO"),
    ({}, {"model.gguf"}, "GGUF"),
])
def test_refuse_before_weights(tmp_path, change, extra, reason):
    rc, report = invoke(tmp_path, dict(config(), **change), FILES | extra)
    assert rc == 2 and reason in report["refusal"]["detail"]
    assert report["refusal"]["reason"] == "unlimited_source"


@pytest.mark.parametrize("file,reason", [("tokenizer.json", "tokenizer"), ("chat_template.jinja", "template"),
                                        ("model.safetensors", "safetensors")])
def test_missing(tmp_path, file, reason):
    rc, report = invoke(tmp_path, config(), FILES - {file})
    assert rc == 2 and reason in report["refusal"]["detail"]
    assert report["refusal"]["reason"] == "unlimited_source"


@pytest.mark.parametrize("key,dtype,reason", [("model.norm.weight", "I8", "integer"),
                                             ("language_model.model.embed_tokens.weight", "BF16", "MLX"),
                                             ("lm_head.weight", "F32", "lm_head.weight")])
def test_bad_tensor(tmp_path, key, dtype, reason):
    import unlimited_ocr_route as route
    with patch.object(route, "header", return_value={key: dict(dtype=dtype, shape=[1])}):
        rc, report = invoke(tmp_path, config(), FILES)
    assert rc == 2 and reason in report["refusal"]["detail"]
    assert report["refusal"]["reason"] == "unlimited_source"


def test_unrelated_scripts(tmp_path):
    import unlimited_ocr_route as route
    scripts = {"dash_attention.py", "_sparse_base_impl.py", "custom_generate/generate.py",
               "demo/example.py", "helper.py"} | {f"other/{i}.py" for i in range(20)}
    tensors = {k: dict(dtype="BF16", shape=s) for k, s in route.shapes(config())}
    with patch.object(route, "header", return_value=tensors), patch.object(route, "inspect_metadata", return_value={}):
        rc, report = invoke(tmp_path, config(), FILES | scripts)
    assert rc == 0
    assert report["decisions"]["ignored_files"] == dict(count=len(scripts), names=sorted(scripts)[:20])


def test_unknown_code(tmp_path):
    import hashlib
    import unlimited_ocr_route as route

    stage = tmp_path / "source"
    stage.mkdir()
    original = tmp_path / "original"
    original.write_bytes(b"original")
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    changed = "deepencoder.py"
    for name in route.AUTHOR:
        (tmp_path / name).write_bytes(b"unknown" if name == changed else b"original")
    files = set(route.AUTHOR) | {"extra.py", "demo/example.py"}
    with patch.dict(route.ORIGINAL, dict.fromkeys(route.AUTHOR, digest)), \
            patch.dict(route.AUTHOR, dict.fromkeys(route.AUTHOR, {digest})), \
            patch("huggingface_hub.hf_hub_download", return_value=original) as fetch:
        modules = route.author_modules(tmp_path, files, stage)
        fetch.assert_called_once_with(route.ORIGINAL_REPO, changed, revision=route.ORIGINAL_REVISION)
        assert modules[changed] == dict(checkpoint_sha256=hashlib.sha256(b"unknown").hexdigest(),
                                        selected_sha256=digest, copy="pinned original")
        assert modules["conversation.py"]["copy"] == "checkpoint"
        assert {f.name for f in stage.iterdir()} == set(route.AUTHOR)
        assert all(f.read_bytes() == b"original" for f in stage.iterdir())
        original.write_bytes(b"changed")
        with pytest.raises(ValueError, match="SHA-256"):
            route.author_modules(tmp_path, files)


def test_ranges_and_shards():
    import unlimited_ocr_route as route
    c = config()
    tensors = {k: dict(dtype="F16", shape=v) for k, v in route.shapes(c)}
    tensors[route.POS] = dict(dtype="I64", shape=[1, 257])
    index = {k: f"p{i%2}.safetensors" for i, k in enumerate(tensors)}

    def read(req, **kwargs):
        name = req.full_url.split("/")[-1]
        shard = {}
        offset = 0
        for key, tensor in tensors.items():
            if index[key] == name:
                end = offset + prod(tensor["shape"]) * (8 if key == route.POS else 2)
                shard[key] = dict(tensor, data_offsets=[offset, end])
                offset = end
        data = json.dumps(shard).encode()
        blob = struct.pack("<Q", len(data)) + data
        a, b = map(int, req.headers["Range"][6:].split("-"))
        assert a == 0 and b == 7 or a == 8 and b == len(blob)-1
        response = io.BytesIO(blob[a:b+1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {a}-{b}/{len(blob)+offset}"}
        return response

    with patch.object(route.hub_retry, "urlopen", side_effect=read) as request:
        assert route.inspect_weights(c, set(index.values()), index,
                                     lambda f: route.header("x/y", "a"*40, f)) == index
    assert request.call_count == 4


def layout(x, label="text"):
    return f"<|det|>{label} [0, 2, {x}, 4]<|/det|>read here"


def example(x=1):
    return dict(file="test", language="en", units=["read here"], original_raw=layout(1), bundle_raw=layout(x),
                original_ids=[10], original_finish="stop", bundle_ids=[11, 1], bundle_ids_from="emitted",
                bundle_finish="stop", repeat_ids=[10], repeat_threads=4, repeat_finish="stop", top2=[[[10, 11], [.09, 0]]])


@pytest.mark.parametrize("x,ok", [(20, True), (21, True), (22, False)])
def test_layout_limit(x, ok):
    from unlimitedocr1_work.score import score
    result = score([dict(example(x), repeat_ids=None)], [])
    assert result["passed"] == ok and result["edits"] == 0


@pytest.mark.parametrize("margin,ok", [(.0999, True), (.1, False), (.1001, False)])
def test_near_tie_margin(margin, ok):
    from unlimitedocr1_work.score import score
    r = score([dict(example(30), top2=[[[10, 11], [margin, 0]]])], [])
    assert r["passed"] == ok and r["pages"][0]["near_tie"] == ok


def test_order_stability_and_tie_cap():
    from unlimitedocr1_work.score import score
    p = example(22)
    assert score([p, p], [])["passed"] and not score([p, p, p], [])["passed"]
    for change in (dict(bundle_ids=[12]), dict(repeat_ids=[11]), dict(repeat_ids=None),
                   dict(bundle_raw=layout(22).replace("here", "gone")), dict(original_finish="stop",
                                                                                     bundle_finish="length")):
        assert not score([dict(p, **change)], [])["passed"]


def test_page_exception_keeps_pool_and_truth():
    from unlimitedocr1_work.score import score
    p = dict(example(), bundle_raw=layout(1) + "!!")
    assert not score([p], [])["passed"]
    other = dict(example(), original_raw="read here"*20, bundle_raw="read here"*20)
    assert score([p, other], [])["passed"]
    assert not score([dict(p, bundle_raw="read there"), other], [])["passed"]


def test_top_level_rope_settings(tmp_path):
    sys.path.insert(0, str(ROOT / "unlimitedocr1_work"))
    from uocr1_decoder import cfg_from_hf
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(language_config=config(), rope_theta=20000., rms_norm_eps=.0001)), encoding="utf-8")
    cfg = cfg_from_hf(str(path))
    assert (cfg.rope_theta, cfg.eps, cfg.n_experts, cfg.n_layers) == (20000., .0001, 72, 2)


@pytest.mark.parametrize("experts,steps", [(1, 1), (3, 1), (5, 7)])
def test_separate_expert_scales_preserve_float_projection(experts, steps):
    import torch
    sys.path.insert(0, str(ROOT / "unlimitedocr1_work"))
    from uocr1_decoder import ExpertDownSum, split_expert_down, ud
    cfg = Namespace(hidden=8, n_experts=experts, moe_inter=4, top_k=min(experts, 2),
                    n_shared=1, shared_in_experts=False)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(0)
        moe = ud.FusedMoE(cfg)
        fused = moe.experts_down
        fused.weight[:, :cfg.moe_inter].mul_(16)
        x = torch.randn(1, steps, cfg.hidden)
        expected = moe(x)
        dense = ud.DenseMLP(cfg.hidden, 16)
        layers = [Namespace(mlp=dense), Namespace(mlp=moe)]
        split_expert_down(Namespace(cfg=cfg, layers=layers))
        assert layers[0].mlp is dense and isinstance(moe.experts_down, ExpertDownSum)
        parts = moe.experts_down.projections
        assert len(parts) == experts
        for part, block in zip(parts, fused.weight.split(cfg.moe_inter, dim=1), strict=True):
            assert part.weight.is_contiguous() and torch.equal(part.weight, block)
            assert part.weight.data_ptr() != block.data_ptr()
        torch.testing.assert_close(moe(x), expected)


def test_incomplete_expert_down_block():
    import torch
    sys.path.insert(0, str(ROOT / "unlimitedocr1_work"))
    from uocr1_decoder import ExpertDownSum
    with pytest.raises(ValueError, match="complete"):
        ExpertDownSum(torch.nn.Linear(7, 8, bias=False), 3)
