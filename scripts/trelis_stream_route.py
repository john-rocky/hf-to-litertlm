"""Pinned 480 ms streaming ASR with explicit encoder and decoder state."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "trelis_stream_work"
MODEL = "Trelis/streaming-transcription-1"
REVISION = "653644a05787ee9443c39587f748c41a292c4f36"
CLIPS = {"url": "https://www.openslr.org/resources/12/test-clean.tar.gz",
         "sha256": "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"}
GRAPHS = ("audio", "embed", "head", *(f"block{i}" for i in range(7)))


def refuse_source(cv, report):
    report["decisions"].update(task="asr", model_type="qwen3_asr")
    cv.refuse(report, "trelis_source",
              "Only the pinned Trelis model is supported. Its encoder processes 480 ms chunks and the "
              "decoder answers chunk by chunk. The offline Qwen3-ASR form uses a different protocol.",
              f"{cv.COMMAND} {MODEL} --revision {REVISION}")


def source(cv, report):
    from huggingface_hub import hf_hub_download

    hashes = json.loads((WORK / "source-sha256.json").read_text())
    # Check all metadata before requesting the single weight file.
    for name in sorted(hashes, key=lambda n: n.endswith(".safetensors")):
        path = Path(hf_hub_download(MODEL, name, revision=REVISION, token=False))
        if not path.is_file() or cv.sha256_file(path) != hashes[name]:
            cv.refuse(report, "trelis_digest", f"missing or different pinned file {name}",
                      "remove the damaged cache entry and retry the pinned revision")
    return path.parent, hashes


def verified_only(snapshot, hashes, folder):
    """A folder of links to the hashed files: transformers would also read other files of a cached snapshot."""
    folder.mkdir()
    for name in hashes:
        (folder / name).symlink_to((snapshot / name).resolve())
    return folder


def archive(cv):
    from huggingface_hub.constants import HF_HOME

    cache = Path(HF_HOME) / "trelis-stream"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "test-clean.tar.gz"
    if not target.exists():
        with TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / target.name
            with urlopen(CLIPS["url"], timeout=120) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out)
            if cv.sha256_file(part) != CLIPS["sha256"]:
                cv.fail("test-clean download SHA-256 mismatch", stage="fetch")
            part.replace(target)
    elif cv.sha256_file(target) != CLIPS["sha256"]:
        cv.fail(f"test-clean SHA-256 mismatch in {target}", stage="fetch", hint="remove the damaged archive")
    return target


def run(cv, args, report, out):
    command = f"{cv.COMMAND} {MODEL} --revision {REVISION}"
    report["decisions"].update(task="asr", route="trelis_stream", model_type="qwen3_asr", chunk_ms=480,
                               params=2349217408, check_backend="cpu", threads=4)
    if args.model != MODEL or args.revision != REVISION:
        refuse_source(cv, report)
    report["revision"] = REVISION
    if args.task not in (None, "asr"):
        cv.refuse(report, "trelis_task", "the streaming model requires --task asr", command)
    if args.recipe not in ("int8", "float32"):
        detail = "use dynamic int8 or float32 on CPU"
        if args.recipe == "gpu":
            detail += ". The check covers CPU only. GPU is unverified"
        cv.refuse(report, "trelis_precision", detail, command)
    if args.smoke or args.reference or args.source_check or args.check_script or args.voice or args.curated:
        cv.refuse(report, "trelis_check", "the streaming route uses its own 40-clip LibriSpeech check", command)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    out = out.resolve()
    if any(p.name != "convert_report.json" for p in out.iterdir()):
        cv.fail("choose a fresh streaming output folder", stage="fetch")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("VIRTUAL_ENV", None)

    def execute(stage, cmd, cwd=None):
        report["stage"] = stage
        cv.write_report(report)
        print(stage, *cmd, flush=True)
        proc = subprocess.run(cmd, env=env, cwd=cwd, check=False)
        if proc.returncode:
            cv.fail(f"{Path(cmd[0]).name} exited {proc.returncode} during {stage}", stage=stage,
                    hint="inspect the preceding subprocess output")

    snapshot, hashes = source(cv, report)
    gate = None
    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        snapshot = verified_only(snapshot, hashes, work / "source")
        dest = work / "artifacts"
        shutil.copytree(WORK / "phone", dest / "phone")
        shutil.copyfile(WORK / "host.py", dest / "host.py")
        for name in ("LICENSE", "streaming_config.json"):
            shutil.copyfile(snapshot / name, dest / name)
        if not args.no_gate:
            execute("fetch", ["uv", "run", "--frozen", "--project", ROOT / "asr", "python",
                              WORK / "clips.py", archive(cv), work])
            execute("load", ["c++", "-std=c++17", "-O3", "-ffp-contract=off",
                             WORK / "features.cpp", "-o", work / "features"])
        start = time.monotonic()
        execute("convert", [sys.executable, WORK / "tables.py", snapshot, dest])
        for name in GRAPHS:
            execute("convert", [sys.executable, WORK / "export.py", snapshot, dest / f"{name}.tflite", args.recipe])
        report["export_seconds"] = round(time.monotonic() - start, 2)
        artifacts = {p.name: dict(size=p.stat().st_size, sha256=cv.sha256_file(p))
                     for p in sorted(dest.iterdir()) if p.is_file()}
        if not args.no_gate:
            start = time.monotonic()
            execute("gate", [work / "features", *sorted(work.glob("*.pcm"))[:10]], cwd=dest)
            execute("gate", [sys.executable, WORK / "check.py", "original", snapshot, dest, work])
            execute("gate", [sys.executable, WORK / "check.py", "litert", dest, work])
            gate = json.loads((dest / "asr_gate.json").read_text())["summary"]
            report.update(gate=gate, gate_seconds=round(time.monotonic() - start, 2),
                          comparison="asr_gate.json", check={"backend": "cpu", "pass": gate["pass"]})
        scripts = [Path(__file__).resolve(), ROOT / "asr/uv.lock",
                   *(p for p in WORK.rglob("*") if p.suffix in (".py", ".sh", ".cpp", ".h", ".json"))]
        recipe = dict(id=args.recipe, quantization="dynamic_wi8_afp32" if args.recipe == "int8" else None,
                      scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)})
        lock = out / "streaming-transcription-1.lock.json"
        for path in sorted(dest.iterdir()):
            path.replace(out / path.name)
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task="asr", kind="trelis-stream",
                                 command=cv.lock_command(MODEL, REVISION, "asr", args.recipe),
                                 source=dict(repo=MODEL, revision=REVISION, files=hashes), recipe=recipe,
                                 converter=cv.converter_info(), toolchain=cv.toolchain_info(),
                                 artifacts=artifacts, evaluation=CLIPS, gate=gate))
    report.update(lock=lock.name, artifacts=artifacts)
    if gate is not None and not gate["pass"]:
        report["status"] = "converted_gate_failed"
        report["failure"] = cv.failure("gate", f"streaming ASR WER {gate['litert_wer']} "
                                       f"vs labels, {gate['wer_vs_original']} vs original, "
                                       f"{gate['lost_text']} lost transcripts",
                                       hint="inspect asr_gate.json", **cv.failure_fields())
        cv.write_report(report)
        print(report["failure"]["line"], file=sys.stderr)
        return 1
    report.update(status="converted_pass" if gate else "built", stage=None)
    cv.write_report(report)
    print(report["status"], out, gate or "")
    return 0
