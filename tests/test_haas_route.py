"""Offline Haas route, decisions, numerical steps and native-runner scoring."""
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]


def layout():
    return json.loads((ROOT / "haas_work/layout.json").read_text())


def archive_file(path, config, bad=None):
    data = config if isinstance(config, bytes) else json.dumps(config).encode()
    with tarfile.open(path, "w") as tar:
        f = tarfile.TarInfo("./model_config.yaml")
        f.size = len(data)
        tar.addfile(f, io.BytesIO(data))
        if bad:
            tar.addfile(bad)


@pytest.mark.parametrize("config", [
    {}, {"decoder": None}, {"decoder": ["kda"]},
    {"decoder": {"prednet": {"kda_num_heads": 5}}},
    {"decoder": {"_target_": "nemo.collections.asr.modules.RNNTDecoder",
                 "prednet": {"kda_conv_size": 4}}},
    {"decoder": {"_target_": "other.KDATransducerDecoder"}},
    {"comment": "haas_asr.prednet.KDATransducerDecoder"},
    b"invalid: [", b"!!python/object/apply:builtins.print [hello]",
])
def test_not_kda(tmp_path, config):
    import haas_route
    archive_file(tmp_path / "weights.nemo", config)
    assert not haas_route.is_kda(tmp_path / "weights.nemo")


@pytest.mark.parametrize("speaker", [False, True])
def test_kda_decoder(tmp_path, speaker):
    import haas_route
    cfg = layout()
    if speaker:
        cfg["speaker_condition"] = json.loads((ROOT / "haas_work/speaker.json").read_text())
    archive_file(tmp_path / "weights.nemo", cfg)
    assert haas_route.is_kda(tmp_path / "weights.nemo")


@pytest.mark.parametrize("name,kind", [
    ("../escape", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE),
    ("dir/../../escape", tarfile.REGTYPE), ("link", tarfile.SYMTYPE),
    ("hard", tarfile.LNKTYPE), ("fifo", tarfile.FIFOTYPE),
    ("model_config.yaml", tarfile.REGTYPE),
])
def test_hostile_tar(tmp_path, name, kind):
    from haas_work.archive import members, Unsupported
    bad = tarfile.TarInfo(name)
    bad.type, bad.linkname = kind, "../escape"
    archive_file(tmp_path / "x", {}, bad)
    with tarfile.open(tmp_path / "x") as tar, pytest.raises(Unsupported):
        members(tar)


@pytest.mark.parametrize("payload", [
    b"!!python/object/apply:builtins.print [hello]",
    b"target: bad\ntarget: good\n",
    b"foo: &a [*a]",
])
def test_hostile_yaml(tmp_path, payload):
    from haas_work.archive import members, read_config, Unsupported
    archive_file(tmp_path / "x", payload)
    with tarfile.open(tmp_path / "x") as tar, pytest.raises(Unsupported):
        read_config(tar, members(tar))


@pytest.mark.parametrize("path,value,message", [
    ("decoder._target_", "nemo.collections.asr.modules.RNNTDecoder", "Parakeet"),
    ("encoder._target_", "other.Encoder", "allow-list"),
    ("encoder.n_layers", 12, "n_layers"),
    ("decoder.random_state_sampling", True, "random"),
    ("decoder.prednet.rnn_hidden_size", 16, "rnn_hidden_size"),
    ("decoder.prednet.kda_head_dim", 128, "head_dim"),
    ("decoder.prednet.kda_conv_size", 3, "conv_size"),
    ("joint.num_extra_outputs", 1, "extra_outputs"),
    ("decoding.durations", [0, 1, 2], "durations"),
    ("speaker_condition", {"layers":[2]}, "FiLM"),
    ("mode_tags", {"default":"x"}, "verbatim"),
    ("target", "untrusted.model", "allow-list"),
    ("loss.hook", [{"_target_": "untrusted.code"}], "allow-list"),
    ("loss.resolver", "${oc.env:EXAMPLE}", "interpolation"),
    ("quantization_config", {}, "quantization"),
])
def test_layout(path, value, message):
    from haas_work.archive import validate, Unsupported
    cfg = layout()
    validate(cfg)
    parent = cfg
    for part in path.split(".")[:-1]:
        parent = parent[part]
    parent[path.split(".")[-1]] = value
    with pytest.raises(Unsupported, match=message):
        validate(cfg)


def test_hostile_pickle(tmp_path):
    import torch
    from haas_work.archive import load_weights, Unsupported
    sentinel = tmp_path / "executed"
    class Payload:
        def __reduce__(self):
            return Path.touch, (sentinel,)
    buf = io.BytesIO()
    torch.save({"x": Payload()}, buf)
    buf.seek(0)
    with pytest.raises(Unsupported, match="weights-only"):
        load_weights(buf, {"x": (1,)})
    assert not sentinel.exists()


@pytest.mark.parametrize("keys,size,integer,reason", [
    ([], 1, False, "missing"), (["x", "y"], 1, False, "left over"),
    (["x"], 2, False, "shape"), (["x"], 1, True, "quantized"),
])
def test_weights(keys, size, integer, reason):
    import torch
    from haas_work.archive import load_weights, Unsupported
    buf = io.BytesIO()
    torch.save({k: torch.zeros(size, dtype=torch.int8 if integer else torch.float32) for k in keys}, buf)
    buf.seek(0)
    with pytest.raises(Unsupported, match=reason):
        load_weights(buf, {"x": (1,)})


def verdict(**changes):
    from haas_work.gate import decide, SILENT
    ids = list(range(1000))
    totals = dict(units=1000, original_units=1000, original_edits=100, litert_edits=100,
                  vs_original=0, equal_ids=1000, clips=1000)
    actual = changes.pop("actual", ids)
    empty = changes.pop("empty", dict.fromkeys(SILENT, True))
    focus = changes.pop("focus", None)
    return decide(totals | changes, ids, actual, empty, focus)


@pytest.mark.parametrize("field,bound,sign", [
    ("equal_ids", 950, -1), ("litert_edits", 105, 1),
    ("original_edits", 150, 1), ("vs_original", 10, 1)])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_inclusive(field, bound, sign, offset):
    result = verdict(**{field: bound+offset})
    assert result["passed"] == (offset*sign <= 0)
    assert result["inconclusive"] == (field == "original_edits" and offset > 0)


def test_missing_and_controls():
    assert not verdict(actual=list(range(999)))["passed"]
    assert not verdict(actual=list(range(999))+[0])["passed"]
    assert not verdict(empty={"noise": True, "tone": True})["passed"]
    assert not verdict(empty={"noise": True, "tone": True, "silence": False})["passed"]
    assert not verdict(focus={"neutral": False, "mix": True, "control": True})["passed"]


@pytest.mark.parametrize("n,expected", [(0, []), (319, []), (320, [10]), (160000, [10]),
                                         (160001, [30]), (480000, [30]), (480319, [30]),
                                         (480320, [30, 10]), (1152000, [30, 30, 30])])
def test_windows(n, expected):
    from haas_work.transcribe import windows
    assert [sec for sec, _ in windows(range(n))] == expected


def test_graph_steps(tmp_path):
    import numpy as np
    from haas_work.fixtures import inputs, HERE
    from haas_work.export import Export, Model
    from haas_work.transcribe import Runner
    from haas_work.build import decoder

    w, audio, enc = inputs()
    golden = json.loads((HERE / "golden.json").read_text())
    model = Model("f32")
    Export(model, "serving_default", w).mel(10)
    path = tmp_path / "mel.tflite"
    model.write(path)
    mel = Runner(path, 1)(audio=np.pad(audio, (0, 160000-len(audio)))[None],
                          n_valid=np.array([len(audio)], "i"))
    np.testing.assert_allclose(mel["features"][0, ::16, :16], golden["mel"], atol=5e-5)
    assert mel["frame_mask"].sum() == 2 and mel["mel_mask"].sum() == 16
    decoder(tmp_path, w, "f32")
    dec = Runner(tmp_path / "decoder_f32.tflite", 1)
    state = {f"kda{i}_{name}": np.zeros(shape, "f") for i in range(2)
             for name, shape in (("conv", (1,960,4)), ("rec", (1,5,64,64)))}
    for i, label in enumerate([3072, 4, 6]):
        pred = dec("predict", token=np.array([[label]], "i"), **state)
        state = {k: pred[k+"_out"] for k in state}
        logits = dec("joint", enc_frame=enc, dec_out=pred["dec_out"])["logits"]
        ref = golden[str(i)]
        np.testing.assert_allclose(pred["dec_out"].ravel()[::40], ref["pred"], atol=3e-5)
        np.testing.assert_allclose(logits.ravel()[::192], ref["logits"], atol=3e-5)
        for k, sl in (("conv", slice(3,None,320)), ("rec", slice(0,None,1024))):
            actual = np.stack([state[f"kda{j}_{k}"] for j in range(2)]).ravel()
            np.testing.assert_allclose(actual[sl], ref[k], atol=3e-5)


@pytest.mark.parametrize("matches,rc,passed", [(10,0,True), (9,0,True), (8,0,False), (10,1,False)])
def test_phone(matches, rc, passed):
    from haas_work.phone import score
    refs = {str(i): [1] for i in range(10)}
    records = [dict(clip=i, ids=[1 if i<matches else 2], ms=1) for i in range(10)]
    result = score(refs, records, str, rc)
    assert result["passed"] is passed and result["matches"] == matches
    assert result["images"]["9"]["character_edits"] == int(matches < 10)
    assert not score(refs, records[:-1], str, rc)["passed"]

@pytest.mark.parametrize("ext", ["gguf", "tflite", "litertlm", "onnx", "safetensors"])
def test_converted(ext):
    from haas_work.archive import converted
    assert converted({"subfolder/model." + ext, "LICENSE"}) == "subfolder/model." + ext
    assert not converted({"LICENSE"})


def test_missing_phone_input(tmp_path):
    import subprocess
    script = ROOT / "haas_work/phone_check.sh"
    p = subprocess.run([script, "stub", tmp_path, "cpu", "fp16"],
                       env={"PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin"},
                       capture_output=True, text=True)
    assert p.returncode == 2 and "FAIL" in p.stderr
