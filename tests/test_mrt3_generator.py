import numpy as np
import pytest
from mrt3_work.check import FixtureError
from mrt3_work.generator_check import score_pair


def sample():
    tokens = np.zeros((50, 12), dtype=np.int32)
    logits = np.zeros((1, 1, 12, 1024), dtype=np.float32)
    return tokens, logits


def test_generator_scores_each_pair():
    tokens, logits = sample()
    actual = tokens.copy()
    actual[-1, -1] = 1
    assert score_pair(tokens, tokens, logits, logits, "float32")["pass"]
    row = score_pair(tokens, actual, logits, logits, "float32")
    assert row["matches"] == 599 and not row["pass"]
    assert score_pair(tokens, actual, logits, logits, "int8")["pass"]
    assert not score_pair(tokens, tokens, logits, logits + 0.0011, "float32")["pass"]


@pytest.mark.parametrize("index", range(4))
def test_generator_rejects_broadcastable_shapes(index):
    tokens, logits = sample()
    arrays = [tokens, tokens, logits, logits]
    arrays[index] = arrays[index][..., :1]
    with pytest.raises(FixtureError):
        score_pair(*arrays, "float32")


def test_generator_rejects_nonfinite_logits():
    tokens, logits = sample()
    logits[..., 0] = np.nan
    with pytest.raises(FixtureError):
        score_pair(tokens, tokens, logits, logits, "float32")


def test_fixed_int8_boundary():
    tokens, logits = sample()
    actual = tokens.copy()
    actual.flat[:30] = 1
    assert score_pair(tokens, actual, logits, logits, "int8")["pass"]
    actual.flat[30] = 1
    assert not score_pair(tokens, actual, logits, logits, "int8")["pass"]


def test_condition_separates_style_audio_role_and_scales():
    from mrt3_work.generator_check import condition

    style = np.arange(12, dtype=np.int64)
    audio = np.arange(1000, 1008, dtype=np.int32)
    row = condition(style, audio)
    assert row.shape == (1, 1, 24) and row.dtype == np.int32
    assert row[0, 0].tolist() == [*range(7, 19), *range(1007, 1015), 6, 26, 16, 21]
    with pytest.raises(FixtureError):
        condition(style, audio[None, :])
    with pytest.raises(FixtureError):
        condition(style, audio.astype(np.uint64) + 2**32)


def test_generator_roundtrips_external_float32_affine_and_reciprocal_root(tmp_path, monkeypatch):
    """Exercise the same matrix layout and reciprocal-root trace flags as the real step."""
    from pathlib import Path

    from ai_edge_litert.interpreter import Interpreter

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "mrt3_work"))
    from generator_lower import TT, GeneratorGraph, add_tensor

    matrix = np.arange(256 * 8, dtype=np.float32).reshape(256, 8) / 256 + 1
    x = np.ones((1, 256), np.float32)
    path = tmp_path / "step.tflite"
    with path.open("wb") as f:
        graph = GeneratorGraph(f)
        idx = add_tensor(graph.model, graph.sg, "input", TT.FLOAT32, x.shape)
        graph.sg.inputs = [idx]
        affine = graph.node("Matmul", [], [idx, matrix], [], (1, 8), "float32")
        result = graph.node("Sqrt", [True], [affine], [], (1, 8), "float32")
        graph.sg.outputs = [result]
        graph.finish()
    assert path.stat().st_size >= graph.first_weight + matrix.nbytes
    runtime = Interpreter(model_path=str(path))
    runtime.allocate_tensors()
    runtime.set_tensor(idx, x)
    runtime.invoke()
    outputs = runtime.get_tensor(result)
    assert outputs.shape == (1, 8)
    np.testing.assert_allclose(outputs, 1 / np.sqrt(x @ matrix), atol=1e-7, rtol=0)


@pytest.mark.parametrize("precision,limit", [("float32", 0.01), ("float16", 0.0625)])
def test_rollout_drift_changes_pair_verdict(precision, limit):
    tokens, logits = sample()
    assert score_pair(tokens, tokens, logits, logits, precision, limit)["pass"]
    assert not score_pair(tokens, tokens, logits, logits, precision, limit + 1e-8)["pass"]


@pytest.mark.parametrize("fault", ["wrong_id", "dtype", "shape", "nan", "missing"])
def test_step_validates_own_argmax_and_returned_state(fault):
    from mrt3_work.generator_check import checked_step, SAMPLE, OFFSETS

    tokens, scores = sample()
    state = [np.zeros((2,), np.float32)]
    ids = (tokens[:1] + OFFSETS)[None]
    next_state = state.copy()
    if fault == "wrong_id":
        ids[0, 0, 8] += 1
    elif fault == "missing":
        next_state = []
    else:
        next_state = [
            {
                "dtype": np.zeros(2, np.int32),
                "shape": np.zeros(1, np.float32),
                "nan": np.full(2, np.nan, np.float32),
            }[fault]
        ]
    runner = lambda *_: [ids, scores, *next_state]
    with pytest.raises(FixtureError):
        checked_step(runner, None, SAMPLE, state)


def test_float16_weight_roundtrip(tmp_path, monkeypatch):
    from pathlib import Path
    from ai_edge_litert.interpreter import Interpreter

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "mrt3_work"))
    from generator_lower import GeneratorGraph, TT, add_tensor

    path = tmp_path / "half.tflite"
    weights = np.linspace(-1, 1, 8192, dtype=np.float32).reshape(2, 4096)
    with path.open("wb") as stream:
        graph = GeneratorGraph(stream, "float16")
        idx = add_tensor(graph.model, graph.sg, "input", TT.FLOAT32, (1, 2))
        graph.sg.inputs = [idx]
        result = graph.node("Matmul", [], [idx, graph.parameter(weights)], [], (1, 4096), "float32")
        graph.sg.outputs = [result]
        graph.finish()
    assert path.stat().st_size == graph.first_weight + weights.size * 2
    assert "float16" in graph.model.description
    rt = Interpreter(model_path=str(path))
    rt.allocate_tensors()
    activations = np.array([[1.000125, 0.0]], np.float32)
    rt.set_tensor(idx, activations)
    rt.invoke()
    rounded = weights.astype("float16").astype("float32")
    expected = activations @ rounded
    assert not np.array_equal(expected, activations.astype("float16").astype("float32") @ rounded)
    np.testing.assert_array_equal(rt.get_tensor(result), expected)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "late_logits",
        "argmax",
        "last_shape",
        "last_dtype",
        "last_nan",
        "last_finite_wrong_state",
        "continuation",
        "force",
        "bass",
        "musiccoca",
        "audio",
        "role",
    ],
)
def test_checked_rollout_with_conditioning_and_warm_state(tmp_path, monkeypatch, fault):
    from mrt3_work import generator_check as gc

    # The second codebook depends on the actual first decision. Frame 51
    # reads the counter from frame 50. Each conditioning channel affects logits.
    def step(condition, force, counter, *, defect=None):
        n = int(counter.flat[0])
        row = condition.ravel()
        base = np.array([6, 26, 16, 21], np.int32)
        channels = row[-4:].copy()
        names = ["bass", "musiccoca", "audio", "role"]
        if defect in names:
            j = names.index(defect)
            channels[j] = base[j]
        scores = np.zeros((1, 1, 12, 1024), np.float32)
        level0 = int(channels.sum() + (0 if n == 50 and defect == "continuation" else n)) % 1024
        scores[..., 0, level0] = 1
        raw = np.argmax(scores, axis=-1).astype(np.int32)
        ids = raw + gc.OFFSETS
        if defect != "force":
            ids = np.where(force == -1, ids, force)
        next_code = (int(ids[0, 0, 0]) + 1) % 1024
        scores[..., 1, next_code] = 1
        ids[..., 1] = np.where(force[..., 1] == -1, next_code + gc.OFFSETS[1], force[..., 1])
        if n == 39 and defect == "late_logits":
            scores += np.float32(0.02)
        if n == 41 and defect == "argmax":
            scores[..., 5, 78] = np.float32(0.001)
        following = np.asarray([n + 1], np.float32)
        if n == 49:
            if defect == "last_shape":
                following = following[None]
            if defect == "last_dtype":
                following = following.astype(np.int32)
            if defect == "last_nan":
                following[0] = np.nan
            if defect == "last_finite_wrong_state":
                following[0] = 0
        return ids, scores, following

    initial = [np.zeros(1, np.float32)]
    style = np.zeros(12, np.int32)
    codes = np.zeros((100, 64), np.int32)
    inputs = gc.condition(style, codes[0, :8])
    archive = {}
    previous = initial
    tokens, logits = [], []
    for n in range(51):
        ids, scores, *previous = step(inputs, gc.SAMPLE, *previous)
        if n == 50:
            archive.update(continuation_ids=ids, continuation_logits=scores)
        else:
            tokens.append(ids[0, 0] - gc.OFFSETS)
            logits.append(scores[0, 0])
    clip = tmp_path / "libri1"
    clip.mkdir()
    np.save(clip / "codes.npy", codes)
    np.savez(tmp_path / "style-0.npz", tokens=style)
    np.savez(
        clip / "generator-0.npz",
        tokens=tokens,
        logits=logits[0][None, None],
        rollout_logits=logits,
        **archive,
    )
    probes = {}
    for name in ("forced", "forced_next", "bass", "musiccoca", "audio", "role"):
        cond, force = inputs.copy(), gc.SAMPLE.copy()
        if name == "forced":
            force[0, 0] = (tokens[0][0] + 1) % 1024 + gc.OFFSETS[0]
        if name in ("bass", "musiccoca", "audio", "role"):
            cond[..., 20 + ("bass", "musiccoca", "audio", "role").index(name)] += 1
        state = initial if name != "forced_next" else forced_state
        ids, scores, *following = step(cond, force, *state)
        if name == "forced":
            forced_state = following
        probes.update(
            {name + "_condition": cond, name + "_force": force, name + "_ids": ids, name + "_scores": scores}
        )
    np.savez(tmp_path / "generator-probes.npz", **probes)
    for i in range(1, 5):
        (tmp_path / f"style-{i}.npz").hardlink_to(tmp_path / "style-0.npz")
    for clip_name in gc.CLIPS:
        folder = tmp_path / clip_name
        folder.mkdir(exist_ok=True)
        if folder != clip:
            (folder / "codes.npy").hardlink_to(clip / "codes.npy")
        for i in range(5):
            path = folder / f"generator-{i}.npz"
            if not path.exists():
                path.hardlink_to(clip / "generator-0.npz")
    monkeypatch.setattr(gc, "initial", lambda *_: initial)
    monkeypatch.setattr(gc, "GeneratorRunner", lambda _: lambda *args: step(*args, defect=fault))
    result = tmp_path / "result.json"
    assert gc.check(tmp_path, tmp_path, "float32", result) == (fault is None)
    if fault is None:
        import json

        record = json.loads(result.read_text())
        assert "samples differently by design" in record["scope"]
        assert record["sampling"]["checked"] == {"temperature": 0, "top_k": 1}
        assert record["sampling"]["upstream_default"] == {"temperature": 1.3, "top_k": 40}
        assert (
            record["generator_probes"]["forced"]["forced_id"]
            != record["generator_probes"]["forced"]["greedy_id"]
        )
        row = record["generator"]["libri1"][gc.STYLES[0]]
        assert len(row["step_logit_errors"]) == 50 and row["continuation_matches"] == 12


def test_int8_export_labels_precision_and_ships_credits(tmp_path, monkeypatch):
    from pathlib import Path
    import subprocess
    import sys

    work = Path(__file__).resolve().parents[1] / "mrt3_work"
    monkeypatch.syspath_prepend(str(work))
    from generator_lower import GeneratorGraph, TT, add_tensor
    from gpu_graph_retrofit import load_tflite

    source, target = (tmp_path / p / "generator.tflite" for p in ("float32", "int8"))
    for path in (source, target):
        path.parent.mkdir()
    matrix = np.ones((128, 64), np.float32)
    with source.open("wb") as stream:
        graph = GeneratorGraph(stream)
        x = add_tensor(graph.model, graph.sg, "input", TT.FLOAT32, (1, 128))
        graph.sg.inputs = [x]
        graph.sg.outputs = [graph.node("Matmul", [], [x, matrix], [], (1, 64), "float32")]
        graph.finish()
    for name in ("ATTRIBUTION.md", "LICENSE", "MODEL-CARD.md"):
        (source.parent / name).write_text(name)
    subprocess.run([sys.executable, work / "generator_int8.py", source, target], check=True)
    model, _, _ = load_tflite(target)
    assert b"dynamic int8" in model.description
    for name in ("ATTRIBUTION.md", "LICENSE", "MODEL-CARD.md"):
        assert (target.parent / name).read_text() == name
    adjacent = source.with_name("generator-int8.tflite")
    subprocess.run([sys.executable, work / "generator_int8.py", source, adjacent], check=True)
    stray = target.parent / "LICENSE"
    stray.write_text("user file")
    rejected = target.with_name("another.tflite")
    proc = subprocess.run([sys.executable, work / "generator_int8.py", source, rejected])
    assert proc.returncode and stray.read_text() == "user file" and not rejected.exists()


def test_mixed_precision_retains_only_the_named_checkpoint_weight(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "mrt3_work"))
    from generator_lower import GeneratorGraph

    kept = np.array([1.000125], dtype=np.float32)
    other = np.array([1.00025], dtype=np.float32)
    retained = {"decoder/projection/kernel": hashlib.sha256(kept.tobytes()).hexdigest()}
    with (tmp_path / "model").open("wb") as stream:
        graph = GeneratorGraph(stream, "float16", retained)
        np.testing.assert_array_equal(graph.parameter(kept), kept)
        assert graph.parameter(other).dtype == np.float16
        assert "retained float32" in graph.model.description
        graph.finish()
    with (tmp_path / "missing").open("wb") as stream:
        graph = GeneratorGraph(stream, "float16", retained)
        graph.parameter(other)
        with pytest.raises(ValueError, match="decoder/projection/kernel"):
            graph.finish()
