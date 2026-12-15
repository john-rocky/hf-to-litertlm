"""Download-free gates and small executable fragments of the Needle 3 graph."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import needle3_route as route
import needle3_writer as writer


def invoke(tmp_path, *options, revision=route.REVISION, files=route.FILES):
    info = SimpleNamespace(sha=revision, last_modified=datetime.now(timezone.utc),
                           siblings=[SimpleNamespace(rfilename=f) for f in files])
    args = ["convert.py", route.MODEL, "--out", str(tmp_path), "--check", *options]
    with (patch.object(sys, "argv", args), patch.object(convert, "_REPORT", None),
          patch("huggingface_hub.HfApi.model_info", return_value=info) as model_info,
          patch("huggingface_hub.hf_hub_download") as download, pytest.raises(SystemExit) as stop):
        convert.main()
    download.assert_not_called()
    assert model_info.call_args.kwargs["revision"] == revision
    return stop.value.code, json.loads((tmp_path / "convert_report.json").read_text())


@pytest.mark.parametrize("options,recipe", [
    ([], "int8"), (["--task", "text", "--recipe", "float32"], "float32"), (["--int4"], "int4")
])
def test_pinned_text_dispatch(tmp_path, options, recipe):
    code, report = invoke(tmp_path, *options)
    assert code == 0 and report["status"] == "accepted"
    assert report["decisions"]["route"] == "needle3" and report["recipe"] == recipe
    assert not any(name.endswith(".cact") for name in route.FILES)


def test_refusals(tmp_path):
    assert invoke(tmp_path, "--recipe", "gpu")[0] == 2
    assert invoke(tmp_path, "--revision", "other", revision="other")[0] == 2
    assert invoke(tmp_path, files=["config.json", "needle3.cact"])[0] == 2


def test_changed_source_rejected_before_export(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{}")
    args = SimpleNamespace(recipe="int4", check_script=None, reference=None, source_check=False,
                           base=None, check=False)
    report = dict(decisions={}, revision=route.REVISION)
    with (patch.object(convert, "_REPORT", None), patch("huggingface_hub.hf_hub_download", return_value=path)
          as download, patch.object(writer, "export") as export, pytest.raises(SystemExit) as stop):
        route.run(convert, args, report, tmp_path, set(route.FILES))
    assert stop.value.code == 3
    download.assert_called_once_with(route.MODEL, "config.json", revision=route.REVISION, token=False)
    export.assert_not_called()


def test_tool_call_gate():
    for case in json.loads(route.CASES.read_text()):
        text = "<think>text</think>\n<tool_call>" + json.dumps(case["expected"]) + "</tool_call><|im_end|>"
        assert route.calls(text) == case["expected"]
        assert route.calls(text + text) is None
        assert route.calls(text[:-1]) is None
    assert route.calls("<tool_call>{bad}</tool_call><|im_end|>") is None


def inputs(tokens, start):
    return dict(tokens=np.array([tokens], np.int32), input_pos=np.arange(start, start+len(tokens), dtype=np.int32),
                mask=np.zeros((1, 1, len(tokens), writer.CACHE), np.float32))


def test_hash_and_dilated_history_across_padded_prefill():
    model = writer.NeedleWriter({}, "float32")
    for t in (12, 1):
        graph = writer.Decoder(model, t)
        indices, valid = graph.ngrams()
        x = graph.cast(graph.reshape(graph.tokens, t, 1), writer.FLOAT)
        result = graph.conv(1, x, np.array([[1], [2], [3], [4]]), 3)
        graph.outputs.update(indices=indices, valid=valid, conv=result)
        graph.finish()
    engine = Interpreter(model_content=bytes(model.header()))
    state = {f"kv_cache_c_{i}": np.zeros((writer.CACHE, 1), np.float32) for i in (0, 1)}
    ids = [2, 8121, 0, 7, 9, 117, 8100, 1, 7623, 3, 8191, 334]
    for start, chunk in [(0, ids[:10] + [0, 0]), (10, ids[10:11]), (11, ids[11:])]:
        run = engine.get_signature_runner("decode" if start else "prefill_12")
        out = run(**inputs(chunk, start), **state)
        state = {key: out[key] for key in state}
        for i in range(1 if start else 10):
            pos = start + i
            assert out["conv"][i, 0] == sum((j+1)*ids[pos-3*j] for j in range(4) if pos >= 3*j)
            for head in range(6):
                order = 2 + head//3
                assert bool(out["valid"][6*i+head, 0]) == (pos+1 >= order)
                h = (head+1)*0x9E3779B9
                for j in range(order):
                    h = ((h ^ (ids[pos-j] if pos >= j else 0))*0x01000193) & 0xffffffff
                assert out["indices"][6*i+head] == head*writer.SLOTS + (h ^ (h >> 15)) % writer.SLOTS


@pytest.mark.parametrize("recipe", ["float32", "int8", "int4"])
def test_tied_table_and_projection(recipe):
    table = np.random.default_rng(42).standard_normal((16, 64), dtype=np.float32)
    table[0] = 0
    model = writer.NeedleWriter({}, recipe)
    graph = writer.Decoder(model, 1)
    ids = graph.reshape(graph.tokens, 1)
    x = graph.lookup_rows(table, ids, "embedding")
    graph.outputs.update(row=x, logits=graph.linear(x, table.T, "embedding"))
    graph.finish()
    engine = Interpreter(model_content=bytes(model.header()))
    run = engine.get_signature_runner("decode")
    restored = np.vstack([run(**inputs([i], 0))["row"] for i in range(len(table))])
    np.testing.assert_allclose(restored, table, atol={"float32": 0, "int8": 0.02, "int4": 0.28}[recipe])
    np.testing.assert_array_equal(restored[0], np.zeros(64))
    np.testing.assert_allclose(run(**inputs([1], 0))["logits"][0], restored @ restored[1], atol=0.3)
