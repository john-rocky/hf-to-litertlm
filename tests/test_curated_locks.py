"""Exercise the indexed shell cases and replay without contacting the Hub."""
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import convert
import curated_build
import gen_curated_index
import verify_lock

BASE = "Qwen/Qwen2.5-3B-Instruct"
GPTQ = BASE + "-GPTQ-Int4"
PHI = "microsoft/Phi-4-mini-reasoning"
SPARK = "XHToken/Spark-X2.5-4B"
MODELS = json.loads(convert.CURATED_INDEX.read_text())["models"]
REVISIONS = {repo: hashlib.sha1(repo.encode()).hexdigest() for repo in MODELS}


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["convert.py", *map(str, args)])
    with pytest.raises(SystemExit) as stopped:
        convert.main()
    return stopped.value.code


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    from huggingface_hub import HfApi
    root = tmp_path / "fixture checkout"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    for name in ("reproduce_llm.sh", "curated_build.py", "convert.py"):
        (scripts / name).symlink_to(SCRIPTS / name)
    (root / "spark_work").mkdir()
    (root / "spark_work" / "convert_spark.py").symlink_to(SCRIPTS.parent / "spark_work/convert_spark.py")
    (root / "spark_work" / "patch_modeling.py").write_text(
        "import shutil, sys\nshutil.copytree(sys.argv[1], sys.argv[2])\n")
    (scripts / "ingest_gptq_dequant.py").write_text("""
import sys
from pathlib import Path
quant, base, out = map(Path, sys.argv[1:4])
assert 'GPTQ' in quant.name and 'GPTQ' not in base.name
out.mkdir()
(out / 'model.safetensors').write_bytes((quant / 'model.safetensors').read_bytes()
                                      + (base / 'model.safetensors').read_bytes())
""")
    # A real, small container. Its metadata depends on the source, actual case
    # arguments and recipe switches, so replaying another output will DIFF.
    (scripts / "export_simple_template.py").write_text("""
import hashlib, os, sys
from pathlib import Path
from litert_lm_builder import LitertLmFileBuilder
from curated_build import pin_header
src, out = map(Path, sys.argv[1:3])
assert os.environ['HF_HUB_OFFLINE'] == '1' and 'MIXED' not in os.environ
assert not (src / 'stale.safetensors').exists()
if src.name == 'phi4-mini-reasoning':
    import json
    assert json.loads((src / 'config.json').read_text())['sliding_window'] is None
out.mkdir(parents=True)
pb = out / 'fixture.pbtext'
digest = hashlib.sha256((src / 'model.safetensors').read_bytes()).hexdigest()
pb.write_text('jinja_prompt_template: "' + digest + sys.argv[4] + '"')
bundle = out / 'model.litertlm'
pin_header(bundle)
with bundle.open('wb') as stream:
    LitertLmFileBuilder().add_llm_metadata(str(pb)).build(stream)
""")
    (scripts / "convert_nanbeige42.py").symlink_to(scripts / "export_simple_template.py")
    (scripts / "extract_text_backbone.py").write_text(
        "import shutil, sys\nshutil.copytree(sys.argv[1], sys.argv[2])\n")
    (root / "tools").symlink_to(SCRIPTS.parent / "tools")
    snapshots = {}
    for model, rev in REVISIONS.items():
        snap = tmp_path / rev
        snap.mkdir()
        (snap / "config.json").write_text('{"sliding_window": 16}')
        (snap / "model.safetensors").write_bytes(model.encode())
        (snap / "stale.safetensors").write_bytes(b"unverified cache entry")
        snapshots[model] = snap

    # A cached derived checkout and old output in the real checkout must never be inputs.
    old = root / "src_models/qwen25-3b-gptq-dequant"
    old.mkdir(parents=True)
    (old / "model.safetensors").write_bytes(b"unversioned")
    (root / "out").mkdir()
    (root / "out/stale.litertlm").touch()

    calls = []
    def model_info(self, repo, revision=None, **kwargs):
        calls.append((repo, revision))
        assert revision in (None, "release", REVISIONS[repo])
        return SimpleNamespace(sha=REVISIONS[repo], last_modified=datetime.datetime(
            2026, 1, 1, tzinfo=datetime.timezone.utc))

    def tree(self, repo, *, revision, recursive):
        assert revision == REVISIONS[repo] and recursive
        rows = []
        for name in ("config.json", "model.safetensors"):
            data = (snapshots[repo] / name).read_bytes()
            oid = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            rows.append(SimpleNamespace(path=name, size=len(data), blob_id=oid, lfs=None))
        return rows

    def download(repo, *, revision, **kwargs):
        assert revision == REVISIONS[repo]
        return str(snapshots[repo])

    monkeypatch.setattr(HfApi, "model_info", model_info)
    monkeypatch.setattr(HfApi, "list_repo_tree", tree)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setattr(convert, "REPO_ROOT", root)
    monkeypatch.setattr(convert, "OUT_ROOT", root / "out")
    monkeypatch.setattr(convert, "_REPORT", None)
    identity = {"repo_commit": "e" * 40, "sha256": convert.sha256_file(SCRIPTS / "convert.py")}
    monkeypatch.setattr(convert, "converter_info", lambda: identity)
    monkeypatch.setattr(convert, "toolchain_info", lambda: {"id": "fixture"})
    monkeypatch.setenv("MIXED", "unrecorded override")
    return root, calls


def verify(monkeypatch, path, tmp_path):
    # Only the outer Python process is inlined to share the fixture Hub API.
    # Bash, all preparation steps and each pack still run as child processes.
    run = subprocess.run
    def rebuild(cmd, **kwargs):
        if cmd[:2] == [sys.executable, str(convert.REPO_ROOT / "scripts/convert.py")]:
            return SimpleNamespace(returncode=cli(monkeypatch, *cmd[2:]))
        return run(cmd, **kwargs)
    result = tmp_path / "result.json"
    with monkeypatch.context() as m:
        m.setattr(subprocess, "run", rebuild)
        m.setattr(sys, "argv", ["verify_lock.py", str(path), "--json", str(result)])
        rc = verify_lock.main()
    return rc, json.loads(result.read_text())


@pytest.mark.parametrize("model", sorted(MODELS))
def test_build_and_replay(model, checkout, monkeypatch, tmp_path):
    root, calls = checkout
    out = tmp_path / "output dir"
    assert cli(monkeypatch, model, "--curated", "--revision", "release", "--out", out) == 0
    paths = sorted(out.rglob("*.lock.json"))
    multi = MODELS[model] in {"spark-x2.5-1.7b", "spark-x2.5-4b", "granite42-3b"}
    assert len(paths) == (2 if multi else 1)
    assert {Path(p) for p in json.loads((out / "convert_report.json").read_text())["locks"]} == set(paths)
    assert (tmp_path / REVISIONS[PHI] / "config.json").read_text() == '{"sliding_window": 16}'
    assert (root / "src_models/qwen25-3b-gptq-dequant/model.safetensors").read_bytes() == b"unversioned"
    digests = set()
    for path in paths:
        lock = json.loads(path.read_text())
        file = path.parent / lock["bundle"]["file"]
        assert file.relative_to(out / "curated").as_posix() == lock["recipe"]["output"]
        assert lock["converter"] == convert.converter_info()
        assert lock["source"]["revision"] == REVISIONS[model]
        assert lock["recipe"]["id"] == convert.curated_key(model)
        assert lock["recipe"]["sha256"] == convert.sha256_file(SCRIPTS / "reproduce_llm.sh")
        extra = lock["source"].get("additional", [])
        assert {p["repo"] for p in extra} == ({BASE, GPTQ} - {model} if model in (BASE, GPTQ) else set())
        for source in [lock["source"], *extra]:
            assert source["revision"] == REVISIONS[source["repo"]]
            row = next(r for r in source["files"] if r["path"] == "model.safetensors")
            assert row["sha256"] == hashlib.sha256(source["repo"].encode()).hexdigest()
            assert row["size"] == len(source["repo"])
        assert lock["bundle"]["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
        assert lock["bundle"]["size"] == file.stat().st_size
        digests.add(lock["bundle"]["sha256"])
        calls.clear()
        rc, result = verify(monkeypatch, path, tmp_path)
        assert (rc, result["verdict"]) == (0, "MATCH")
        assert calls == [(model, REVISIONS[model])]  # additional inputs also use immutable pins
    assert len(digests) == len(paths)


def test_local_refusal_before_hub(checkout, tmp_path, monkeypatch, capsys):
    _, calls = checkout
    assert cli(monkeypatch, tmp_path, "--curated") == 2
    assert "unpinned local source" in capsys.readouterr().err
    assert not calls


def test_no_partial_publication(checkout, tmp_path, monkeypatch):
    root, _ = checkout
    exporter = root / "scripts/export_simple_template.py"
    with exporter.open("a") as stream:
        stream.write("if sys.argv[4] != 'dynamic_wi8_afp32': raise SystemExit(1)\n")
    out = tmp_path / "failed"
    assert cli(monkeypatch, SPARK, "--curated", "--out", out) != 0
    assert not (out / "curated").exists()
    assert list(out.rglob("*.lock.json")) == []


def test_replay_validates_case_command_and_path():
    source = {"repo": BASE, "revision": REVISIONS[BASE], "additional": [{"repo": GPTQ, "revision": REVISIONS[GPTQ]}]}
    spec = {"recipe": {"id": "qwen25-3b", "launcher": curated_build.LAUNCHER, "output": "q/model.litertlm"},
            "source": source, "bundle": {"file": "model.litertlm"},
            "command": f"{convert.REPO_COMMAND} {BASE} --curated --curated-key qwen25-3b --revision {REVISIONS[BASE]} "
                       f"--curated-input {GPTQ}@{REVISIONS[GPTQ]}"}
    curated_build.replay(convert, spec)
    for change in ({"command": f"bash {curated_build.LAUNCHER} qwen25-3b"},
                   {"source": {**source, "additional": []}},
                   {"source": {**source, "revision": "main"}},
                   {"recipe": {**spec["recipe"], "id": "other-case"}},
                   {"recipe": {**spec["recipe"], "output": "../model.litertlm"}}):
        with pytest.raises(ValueError):
            curated_build.replay(convert, {**spec, **change})


def test_live_index():
    index = json.loads(convert.CURATED_INDEX.read_text())
    assert gen_curated_index.build() == index
    assert index["models"][BASE] == index["models"][GPTQ] == "qwen25-3b"


def test_replay_reports_byte_difference(checkout, tmp_path, monkeypatch):
    out = tmp_path / "build"
    assert cli(monkeypatch, PHI, "--curated", "--out", out) == 0
    path, = out.rglob("*.lock.json")
    lock = json.loads(path.read_text())
    lock["bundle"]["sha256"] = "0" * 64
    path.write_text(json.dumps(lock))
    rc, result = verify(monkeypatch, path, tmp_path)
    assert (rc, result["verdict"]) == (1, "DIFF")
    rebuilt = Path(result["rebuild_dir"]) / path.relative_to(out)
    assert json.loads(rebuilt.read_text())["bundle"]["sha256"] == result["sha256"]["rebuild"]


def test_repeated_publication_keeps_earlier_build(checkout, tmp_path, monkeypatch):
    out = tmp_path / "runs"
    for dirname in ("curated", "curated-2"):
        assert cli(monkeypatch, PHI, "--curated", "--out", out) == 0
        path, = (out / dirname).rglob("*.lock.json")
        assert json.loads((out / "convert_report.json").read_text())["locks"] == [str(path)]
    assert len(list(out.rglob("*.lock.json"))) == 2
