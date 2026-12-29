"""Files with stored 8-bit weights are compared on both CPU kernels."""

from collections import Counter
import math
from pathlib import Path

import numpy as np
import pytest

from faster_tflite import auto, cut
from faster_tflite.accept import ComparisonFailed, Gate, passes, verify
from faster_tflite.model import Model, OP, Signature, TYPE, small_weights
from faster_tflite.runtime import Case, CpuRunner
from test_tool import Builder, S, cli, fc


def hybrid(path, n=8, sign=1):
    b = Builder()
    x = b.tensor("x", (n, 64))
    weights = np.random.default_rng(42).integers(-127, 128, (32, 64), dtype=np.int8)
    w = b.tensor("w", weights.shape, TYPE.INT8, sign * weights)
    b.graph.tensors[w].quantization = S.QuantizationParametersT(scale=[1/128], zeroPoint=[0])
    y = b.tensor("y", (n, 32))
    b.graph.inputs, b.graph.outputs = [x], [y]
    b.op(OP.FULLY_CONNECTED, [x, w, -1], y, S.FullyConnectedOptionsT(keepNumDims=True))
    return b.save(path)


def test_same_and_changed_weights(tmp_path, capsys):
    old = hybrid(tmp_path / "old.tflite")
    new = hybrid(tmp_path / "new.tflite", sign=-1)
    assert small_weights(Model(old).model)
    assert cli("check", old, old) == 0
    assert capsys.readouterr().out.count("inf dB  max_abs=0") == 2
    assert cli("check", old, new) == 1
    assert "-6.02 dB" in capsys.readouterr().out
    with pytest.raises(ComparisonFailed, match="changed output"):
        verify(Model(old), Model(new))


def fake_cpu(monkeypatch, old, change, plain=None):
    calls = Counter()

    def init(self, source, sig, *, reference=False):
        def run(values):
            calls[source.path, reference] += 1
            y = np.ones((len(values["x"]), 32), np.float32)
            if reference:
                if plain and source.path != old:
                    plain(y)
            else:
                if source.path == old:
                    y *= 1.1
                else:
                    change(y)
            return {"y": y}
        self.call = run

    monkeypatch.setattr(CpuRunner, "__init__", init)
    return calls


def test_fast_only_failure_and_cached_answers(tmp_path, capsys, monkeypatch):
    old, new = hybrid(tmp_path / "a"), hybrid(tmp_path / "b")
    calls = fake_cpu(monkeypatch, old, lambda y: y.fill(2))
    assert cli("check", old, new) == 1
    out = capsys.readouterr().out
    assert "inf dB  max_abs=0" in out and "FAIL" in out
    assert "answers differ on the fast kernels" in out and "1.74 dB" in out and "limit 14.00 dB" in out
    assert cli("check", old, new, "--min-db", 1) == 0
    with pytest.raises(ComparisonFailed, match="fast kernels"):
        verify(Model(old), Model(new), reference=True)
    calls.clear()
    forms = auto.full_forms(Model(old), [], tmp_path)
    for _ in range(2):
        result = auto.compare(old, new, forms, "cpu")
        assert result["db"] == math.inf and "fast kernels" in result["fast_failure"]
    assert calls == {(old, True): 2, (old, False): 2, (new, True): 4, (new, False): 4}


def test_agreement_of_the_fast_kernels_is_enough(tmp_path, capsys, monkeypatch):
    old, new = hybrid(tmp_path / "a"), hybrid(tmp_path / "b")
    fake_cpu(monkeypatch, old, lambda y: np.multiply(y, 1.1, out=y), lambda y: y.fill(1.02))
    assert cli("check", old, new) == 0
    assert capsys.readouterr().out.count("inf dB  max_abs=0") == 2
    verify(Model(old), Model(new), reference=True)
    fake_cpu(monkeypatch, old, lambda y: y.fill(1.12), lambda y: y.fill(1.02))
    assert cli("check", old, new) == 1


def test_cut_uses_same_prefix_for_both_checks(tmp_path, monkeypatch):
    old, new = hybrid(tmp_path / "a"), hybrid(tmp_path / "b", n=4)

    def change(y):
        y.fill(1.3)
        y[-1] = 10

    fake_cpu(monkeypatch, old, change)
    x = np.ones((8, 64), np.float32)
    cases = [Case(Path(str(n)), dict(x=x, valid=np.array(n))) for n in (3, 4)]
    rows = cut.compare_cut(old, new, cases)
    assert all(m[0] == math.inf for _, _, m in rows)
    assert passes(rows[:1], 60) and not passes(rows[1:], 60)
    assert cut.limit_on_cases(old, new, "main", 8, 4, None, cases, rows, 60) == 3
    np.savez(tmp_path / "short.npz", x=x[:4])
    assert cli("check", old, new, "--zero-pad", "--inputs", tmp_path / "short.npz") == 1


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
def test_nonfinite_fast_answer_even_with_zero_signal(bad):
    sig = Signature("main", 0, {}, {"y": 0})
    zero = {"y": np.zeros(1)}
    gate = Gate(60)
    gate.compare(sig, "silent", zero, zero, fast=({"y": np.ones(1)}, {"y": np.array([bad])}))
    assert gate.broken and not gate.passed
    with pytest.raises(ComparisonFailed, match="fast kernels"):
        gate.require("rewrite")


def test_floor_is_per_case_and_output():
    sig = Signature("main", 0, {}, {"a": 0, "b": 1})
    truth = dict(a=np.ones(1), b=np.ones(1))
    changed = dict(a=np.array([1.1]), b=np.array([1.1]))
    gate = Gate(60)
    gate.compare(sig, "first", truth, truth, fast=(changed, dict(a=np.array([1.3]), b=np.ones(1))))
    assert gate.passed
    gate.compare(sig, "second", truth, truth, fast=(dict(changed, b=np.ones(1)), changed))
    assert gate.db == math.inf
    with pytest.raises(ComparisonFailed, match="main/b on second.*limit 60.00"):
        gate.require("rewrite")


def test_float_to_int8_still_uses_plain_against_fast(tmp_path, monkeypatch):
    old = fc(tmp_path / "float")
    new = tmp_path / "int8"
    assert cli("int8", old, new) == 0
    calls = fake_cpu(monkeypatch, old, lambda y: y.fill(2))
    assert cli("check", old, new) == 1
    assert calls == {(old, True): 2, (new, False): 2}


def test_auto_rejects_fast_only_difference(tmp_path, monkeypatch):
    from faster_tflite.cli import parser

    old, new = hybrid(tmp_path / "a"), hybrid(tmp_path / "b")
    fake_cpu(monkeypatch, old, lambda y: y.fill(2))
    args = parser().parse_args(["auto", str(old), "--out", str(tmp_path / "out")])
    run = auto.Run(args, tmp_path)
    run.source = Model(old)
    forms = auto.full_forms(run.source, [], tmp_path)
    monkeypatch.setattr(auto, "isolated", lambda fn, *args: fn(*args))
    row = dict(step="final check", change="one form", result="answers differ")
    assert not run.check(row, new, forms)
    assert "answers differ on the fast kernels" in auto._table([row])


def test_hybrid_stream(tmp_path):
    old = hybrid(tmp_path / "full.tflite")
    assert cli("stream", old, tmp_path / "pieces.tflite", "--chunk", 4, "--axis", "x:0") == 0


def test_hybrid_cache_rows(tmp_path):
    from faster_tflite.model import append_buffer, append_tensor, operation
    from test_kvstep import pack, toy

    model = toy(d=4)
    graph = model.subgraphs[0]
    w = append_tensor(graph, "w", TYPE.INT8, (4, 4), append_buffer(model, np.eye(4, dtype=np.int8)))
    graph.tensors[w].quantization = S.QuantizationParametersT(scale=[1.], zeroPoint=[0])
    y = append_tensor(graph, "projection", TYPE.FLOAT32, (2, 1, 4))
    graph.operators.append(operation(model, OP.FULLY_CONNECTED, [graph.outputs[0], w, -1], [y],
                                     S.FullyConnectedOptionsT(keepNumDims=True)))
    graph.outputs.append(y)
    model.signatureDefs[0].outputs.append(S.TensorMapT(name=b"projection", tensorIndex=y))
    path = tmp_path / "step"
    path.write_bytes(pack(model))
    assert cli("kvstep", path, tmp_path / "rows", "--rows") == 0
