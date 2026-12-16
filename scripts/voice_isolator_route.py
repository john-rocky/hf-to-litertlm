"""Pinned Inworld Voice Isolator offline and stateful realtime CPU graphs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "voice_isolator_work"
MODEL = "inworld/voice-isolator"
REVISION = "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970"
SOURCE = "c73b3fab81a870410cbac50d2f05f25edc4d10aa"
ARCHIVE_SHA256 = "a17ddbcf69110631361b9cb54f597597dfbac93063bf645a5c1236bd7877c58b"
TASK = "voice-isolation"
CHECKPOINTS = ("denoiser", "denoiser_realtime")


def sources(cv, report, work):
    """Read public files anonymously. Verify the archive before extracting any Python."""
    from huggingface_hub.constants import HF_HOME

    cache = Path(HF_HOME) / "voice-isolator"
    hashes = json.loads((WORK / "source-sha256.json").read_text())

    def fetch(path, url, expected):
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                part = Path(tmp) / path.name
                with urlopen(url, timeout=120) as response, part.open("wb") as dest:
                    shutil.copyfileobj(response, dest)
                if cv.sha256_file(part) != expected:
                    cv.fail(f"SHA-256 mismatch downloading {path.name}", stage="fetch")
                part.replace(path)
        elif cv.sha256_file(path) != expected:
            cv.fail(f"SHA-256 mismatch in cache at {path}", stage="fetch")

    snapshot = cache / REVISION
    files = []
    for name, digest in hashes.items():
        path = snapshot / name
        fetch(path, f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", digest)
        files.append(dict(path=name, size=path.stat().st_size, sha256=digest))
    report["source_files"] = files
    archive = cache / f"{SOURCE}.tar.gz"
    fetch(archive, f"https://codeload.github.com/inworld-ai/voice-isolator/tar.gz/{SOURCE}", ARCHIVE_SHA256)
    prefix = f"voice-isolator-{SOURCE}/"
    with tarfile.open(archive) as tar:
        for item in tar:
            if item.isfile() and item.name.startswith((prefix + "src/inworld/", prefix + "demo/examples/")):
                tar.extract(item, work, filter="data")
    return snapshot, work / prefix


def failed_checks(rows, precision):
    """Require both clips, including every emitted sample of each continuous stream."""
    expected = {f"{name}-{precision}.tflite" for name in CHECKPOINTS}
    if rows.keys() != expected:
        raise ValueError("Incomplete graph comparison")
    failures = []
    for graph, row in rows.items():
        if row["clips"].keys() != {"sample_14", "sample_15"}:
            raise ValueError(f"Incomplete clip comparison for {graph}")
        for clip, result in row["clips"].items():
            chunks = result.get("chunks", [])
            if graph.startswith("denoiser_realtime-"):
                end = 0
                for chunk in chunks:
                    if chunk["offset"] != end or chunk["samples"] <= 0:
                        raise ValueError("Misaligned streaming comparison")
                    end += chunk["samples"]
                if len(chunks) < 2 or end != result["samples"] or (clip == "sample_14" and end < 480000):
                    raise ValueError("Incomplete streaming comparison")
            for item in [result, *chunks]:
                if item["passed"] is not True:
                    failures.append(dict(graph=graph, clip=clip, offset=item.get("offset"),
                                         max_abs=item["max_abs"], cosine=item["cosine"],
                                         stft_relative_l2=item["stft_relative_l2"]))
    return failures


def run(cv, args, report, out):
    command = f"{cv.COMMAND} {MODEL} --revision {REVISION}"

    def refuse(reason, detail):
        cv.refuse(report, "isolator_" + reason, detail, command, print_report=args.check)

    report["decisions"].update(task=TASK, route="voice_isolator", check_backend="cpu", threads=4)
    if args.model != MODEL or args.revision != REVISION:
        refuse("source", f"Only {MODEL} at {REVISION} is supported")
    report["revision"] = REVISION
    if args.recipe not in ("float32", "int8"):
        refuse("precision", "Use float32 or dynamic int8")
    if args.check_script or args.reference or args.smoke or args.source_check or args.curated:
        refuse("check", "Voice isolation uses its own waveform and STFT comparisons")
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    out = out.resolve()
    if any(p.name != "convert_report.json" for p in out.iterdir()):
        cv.fail("Choose a fresh voice isolation output directory", stage="fetch")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    env.pop("VIRTUAL_ENV", None)

    def execute(stage, script, *values):
        report["stage"] = stage
        cv.write_report(report)
        print(f"Voice Isolator {stage}", flush=True)
        cmd = ["uv", "run", "--frozen", "--project", WORK, "python", WORK / script, *values]
        result = subprocess.run(cmd, env=env)
        if result.returncode and not (stage == "check" and result.returncode == 1):
            cv.fail(f"{script} exited {result.returncode}", stage=stage)
        return result.returncode

    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        snapshot, source = sources(cv, report, work)
        env["PYTHONPATH"] = str(source / "src")
        dest, check = work / "artifacts", work / "check"
        dest.mkdir()
        quant = args.recipe == "int8"
        for name in CHECKPOINTS:
            fp = (work if quant else dest) / f"{name}-float32.tflite"
            execute("export", "export.py", snapshot / f"{name}.safetensors", fp)
            if quant:
                execute("quantize", "export.py", "--quantize", fp, dest / f"{name}-int8.tflite")
        for name in ("LICENSE", "NOTICE"):
            shutil.copyfile(snapshot / name, dest / name)
        shutil.copyfile(WORK / "host.py", dest / "host.py")
        artifacts = {p.name: dict(size=p.stat().st_size, sha256=cv.sha256_file(p))
                     for p in sorted(dest.iterdir())}
        if not args.build_only or quant:
            execute("reference", "reference.py", snapshot, source / "demo/examples", check)
            shutil.copyfile(source / "demo/examples/sources/LICENSE.txt", check / "LibriSpeech-LICENSE.txt")
            rc = execute("check", "check.py", dest, check, args.recipe)
            metrics = check / "compare.json"
            if not metrics.is_file():
                cv.fail("Missing waveform comparison", stage="check")
            rows = json.loads(metrics.read_text())
            check.rename(out / "check")
            report["comparison"] = str(out / "check/compare.json")
            failures = failed_checks(rows, args.recipe)
            if failures:
                report["failed_checks"] = failures
                if quant:
                    refuse("int8", f"Dynamic int8 missed the audio limits: {failures}")
            if rc or failures or any(r["passed"] is not True for r in rows.values()):
                cv.fail(f"Waveform check failed. See {report['comparison']}", stage="check", code=1)
        scripts = [Path(__file__).resolve(), ROOT / "scripts/quantizer_compat.py", *WORK.glob("*.py"), WORK / "source-sha256.json",
                   WORK / "pyproject.toml", WORK / "uv.lock"]
        lock = dest / "voice-isolator.lock.json"
        cv.write_lock(lock, dict(
            lock_version=cv.LOCK_VERSION, task=TASK,
            command=cv.lock_command(MODEL, REVISION, TASK, args.recipe),
            source=dict(repo=MODEL, revision=REVISION, files=report["source_files"],
                        code_revision=SOURCE, archive_sha256=ARCHIVE_SHA256),
            recipe=dict(id=args.recipe, quantization="dynamic_wi8_afp32" if quant else None,
                        scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)}),
            converter=cv.converter_info(), toolchain=cv.toolchain_info(), artifacts=artifacts,
        ))
        for name in [*artifacts, lock.name]:
            (dest / name).replace(out / name)
        report.update(status="built" if args.build_only else "converted_pass",
                      stage=None, lock=str(out / lock.name))
        cv.write_report(report)
        print(f"{report['status']} {out}")
    return 0
