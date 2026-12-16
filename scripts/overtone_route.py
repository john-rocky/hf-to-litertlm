"""Pinned Overtone stereo bandwidth extension, checked on five full card inputs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "overtone_work"
TASK = "overtone"
MODEL = "mrfakename/overtone"
REVISION = "779a51098736eab030fc2985e0e359009a55e47a"
SOURCE = "61fa5b7069d7b17a7230debda6c37b4e92a8534e"
ARCHIVE_SHA256 = "fd3bf5493105dc8881e24058f10f98261cf4abec40fb3e9d778442cf038993b0"
VARIANTS = ("base", "small")


def source_code(cv, work):
    archive = os.environ.get("OVERTONE_ARCHIVE")
    if not archive:
        archive = work / "source.tar.gz"
        url = f"https://codeload.github.com/fakerybakery/overtone/tar.gz/{SOURCE}"
        with urlopen(url, timeout=120) as response, archive.open("wb") as f:
            shutil.copyfileobj(response, f)
    if cv.sha256_file(Path(archive)) != ARCHIVE_SHA256:
        cv.fail("Overtone source archive SHA-256 mismatch", stage="fetch")
    package = work / "code/overtone"
    package.mkdir(parents=True)
    # Only the five pinned inference modules enter the child interpreter.
    with tarfile.open(archive) as tar:
        for name in ("__init__", "blocks", "inference", "models", "spectral"):
            filename = name + ".py"
            with tar.extractfile(f"overtone-{SOURCE}/overtone/{filename}") as f:
                (package / filename).write_bytes(f.read())
    return package.parent


def summarize(rows, clips):
    if rows.keys() != set(clips):
        raise ValueError("Expected a comparison for each Overtone card input")
    return dict(max_abs=max(r["max_abs"] for r in rows.values()),
                cosine=min(r["cosine"] for r in rows.values()),
                high_rel_l2=max(r["high_rel_l2"] for r in rows.values()),
                passed=all(r["passed"] is True for r in rows.values()))


def run(cv, args, report, out):
    command = f"{cv.COMMAND} {MODEL} --revision {REVISION}"
    if args.model != MODEL or args.revision not in (None, REVISION):
        cv.refuse(report, "overtone_source", f"Overtone requires {MODEL} at {REVISION}", command)
    if args.recipe not in ("float32", "int8"):
        cv.refuse(report, "overtone_precision", "Overtone supports float32 and a gated dynamic int8 trial", command)
    if args.check_script or args.reference or args.source_check or args.smoke or args.curated:
        cv.refuse(report, "overtone_check", "Overtone uses its own five-clip CPU check", command)
    report["revision"] = REVISION
    report["decisions"].update(task=TASK, route=TASK, check_backend="cpu", precision=args.recipe)
    hashes = json.loads((WORK / "source-sha256.json").read_text())
    local = os.environ.get("OVERTONE_SNAPSHOT")
    if args.check and not local:
        from huggingface_hub.constants import HF_HUB_CACHE
        local = Path(HF_HUB_CACHE) / "models--mrfakename--overtone/snapshots" / REVISION
    if not local:
        from huggingface_hub import snapshot_download
        local = snapshot_download(MODEL, revision=REVISION, allow_patterns=list(hashes),
                                  max_workers=1, token=False)
    snapshot = Path(local).resolve()
    missing = []
    for name, digest in hashes.items():
        path = snapshot / name
        if args.check and not os.environ.get("OVERTONE_SNAPSHOT") and not path.exists():
            missing.append(name)
        elif not path.is_file() or cv.sha256_file(path) != digest:
            cv.refuse(report, "overtone_source", f"Missing or different pinned file {name}", command)
    if args.check:
        report.update(status="accepted", stage=None)
        report["decisions"].update(verified_files=len(hashes) - len(missing), uncached_files=missing)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    out = out.resolve()
    # A build-only replay must not inherit old comparisons or int8 candidates.
    if any(p.name != "convert_report.json" for p in out.iterdir()):
        cv.fail("Choose a fresh Overtone output directory", stage="fetch")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", MKL_CBWR="AVX2",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    if sys.platform == "linux":
        env["ATEN_CPU_CAPABILITY"] = "avx2"
    env.pop("VIRTUAL_ENV", None)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    python = ["uv", "run", "--project", str(WORK), "--frozen", "python", "-m"]
    quantize = args.recipe == "int8"
    # Never release an unchecked int8 file, including on a verifier rebuild.
    check = not args.build_only or quantize
    with TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        code = source_code(cv, work)
        rows = {}
        for stage in (["export", "check"] if check else ["export"]):
            report["stage"] = stage
            cv.write_report(report)
            for variant in VARIANTS:
                print(f"Overtone {stage} {variant}", flush=True)
                subprocess.run([*python, f"overtone_work.{stage}", code, snapshot, work, variant, args.recipe],
                               cwd=ROOT, env=env, check=True)
                if stage == "check":
                    rows.update(json.loads((work / f"{variant}.json").read_text()))

        names = [f"overtone-{v}-f32.tflite" for v in VARIANTS]
        candidates = [f"overtone-{v}-int8.tflite" for v in VARIANTS] if quantize else []
        refused = False
        if check:
            clips = [Path(p).name for p in hashes if p.startswith("samples/")]
            summary = {name: summarize(rows[name], clips) for name in names + candidates}
            cv.write_json(work / "check/compare.json", dict(model=MODEL, revision=REVISION, files=rows))
            (work / "check").rename(out / "check")
            report.update(comparison=str(out / "check/compare.json"), metrics=summary)
            if not all(summary[n]["passed"] for n in names):
                cv.fail(f"Overtone float32 failed: {summary}", stage="check", code=1)
            refused = any(not summary[n]["passed"] for n in candidates)
        if not refused:
            names.extend(candidates)
        names.append("hann.npy")
        artifacts = {n: dict(size=(work / n).stat().st_size, sha256=cv.sha256_file(work / n)) for n in names}
        scripts = [Path(__file__).resolve(), ROOT / "scripts/quantizer_compat.py", ROOT / "mrt3_work/phone/ordinals.py", *(WORK / n for n in (
            "host.py", "fft.py", "export.py", "check.py", "source-sha256.json", "pyproject.toml", "uv.lock"))]
        recipe = "float32" if refused else args.recipe
        lock = work / "overtone.lock.json"
        cv.write_lock(lock, dict(
            lock_version=cv.LOCK_VERSION, task=TASK,
            command=cv.lock_command(MODEL, REVISION, TASK, recipe),
            source=dict(repo=MODEL, revision=REVISION, files=hashes, code_revision=SOURCE,
                        archive_sha256=ARCHIVE_SHA256),
            recipe=dict(id=recipe, scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in scripts}),
            toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=artifacts))
        for name in [*names, lock.name]:
            (work / name).replace(out / name)
    report.update(lock=str(out / lock.name), stage=None, status="built" if args.build_only else "converted_pass")
    if refused:
        errors = ", ".join(f"{n} {summary[n]['high_rel_l2']:.6g}" for n in candidates)
        cv.refuse(report, "overtone_precision", f"Dynamic int8 9-24 kHz relative L2 exceeds 0.02: {errors}. "
                  "Retained only the checked float32 graphs.", command)
    cv.write_report(report)
    print(f"{report['status']} {out}")
    return 0
