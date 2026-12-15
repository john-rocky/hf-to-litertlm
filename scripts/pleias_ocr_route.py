"""Pinned Pleias-OCR document route. Verify every Python source before importing it."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "pleias_ocr_work"
MODEL = "PleIAs/Pleias-OCR"
PIN = "1b64b7684b082493708657aab7dd6fb39103ef70"
TASK = "document"
HOST_DEPS = ["opencv-python-headless==5.1.0.95", "onnxruntime==1.24.4"]


def fetch(cv, report, source, command, preflight):
    files = json.loads((WORK / "source.json").read_text())
    if preflight:
        files = {k: files[k] for k in ("README.md", "torch/manifest.json")}
    local = os.environ.get("PLEIAS_OCR_SNAPSHOT")
    for name, digest in files.items():
        # Stage only listed files. Never import from an arbitrary local checkout.
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if local:
            original = Path(local).expanduser() / name
            if original.is_file():
                shutil.copyfile(original, path)
        else:
            with urlopen(f"https://huggingface.co/{MODEL}/resolve/{PIN}/{name}", timeout=120) as response:
                with path.open("wb") as dst:
                    shutil.copyfileobj(response, dst)
        if not path.is_file() or cv.sha256_file(path) != digest:
            cv.refuse(report, "pleias_digest", f"Missing or different pinned file {name}", command)
    return files


def stage(cv, report, name, *args):
    report["stage"] = name
    cv.write_report(report)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4")
    deps = [arg for dep in HOST_DEPS for arg in ("--with", dep)]
    cmd = ["uv", "run", "--frozen", *deps, "python", "-u", "-m", "pleias_ocr_work." + name, *args]
    result = subprocess.run(cmd, cwd=ROOT, env=env, stderr=subprocess.PIPE, text=True)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="", flush=True)
    if result.returncode and not (name == "check" and (args[-1] / "comparison.json").is_file()):
        if name == "export" and (args[-1] / "blocking-network.txt").is_file():
            report["blocking_network"] = (args[-1] / "blocking-network.txt").read_text()
        detail = result.stderr.strip().splitlines()
        reason = detail[-1] if detail else f"exit {result.returncode}"
        network = report.get("blocking_network", "")
        cv.fail(f"Pleias-OCR {name} {network}: {reason}", stage=name, context=result.stderr)
    return result.returncode


def run(cv, args, report, out):
    command = cv.lock_command(MODEL, PIN, TASK, "float32")
    if args.model != MODEL or args.revision != PIN:
        cv.refuse(report, "pleias_source", f"Pleias-OCR requires {MODEL} at {PIN}", command)
    if args.recipe != "float32":
        cv.refuse(report, "pleias_precision", "Pleias-OCR supports float32 only", command)
    if args.reference or args.source_check or args.check_script or args.smoke or args.curated:
        cv.refuse(report, "pleias_check", "Pleias-OCR checks the eight pinned sample pages", command)

    out = out.resolve()
    with TemporaryDirectory(dir=out) as tmp:
        source, folder, check = (Path(tmp) / name for name in ("source", "graphs", "check"))
        files = fetch(cv, report, source, command, args.check)
        report["revision"] = PIN
        report["decisions"].update(task=TASK, model_type="pleias_ocr", backend="cpu", threads=4,
                                   verified_source=list(files), license="MIT", omr_runtime="Apache-2.0")
        if args.check:
            report.update(status="accepted", stage=None)
            cv.write_report(report)
            print(json.dumps(report, indent=2))
            return 0

        stage(cv, report, "export", source, folder)
        shutil.copytree(source / "pleias_ocr", folder / "pleias_ocr")
        shutil.copyfile(source / "README.md", folder / "MODEL_CARD.md")
        if not args.build_only:
            code = stage(cv, report, "check", source, folder, check)
            comparison = json.loads((check / "comparison.json").read_text())
            (out / "check").mkdir(exist_ok=True)
            for path in check.iterdir():
                path.replace(out / "check" / path.name)
            report["comparison"] = str(out / "check/comparison.json")
            if code or not comparison["passed"]:
                report.update(status="converted_check_failed")
                cv.write_report(report)
                print(f"Pleias-OCR parity failed, see {report['comparison']}")
                return 1

        artifacts = {p.relative_to(folder).as_posix(): dict(size=p.stat().st_size, sha256=cv.sha256_file(p))
                     for p in sorted(folder.rglob("*")) if p.is_file()}
        scripts = [Path(__file__), WORK / "source.json", *WORK.glob("*.py")]
        lock = folder / "Pleias-OCR.lock.json"
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task=TASK, command=command,
                                 source=dict(repo=MODEL, revision=PIN, files=files),
                                 recipe=dict(id=args.recipe, host_deps=HOST_DEPS, scripts={
                                     p.relative_to(ROOT).as_posix(): cv.sha256_file(p) for p in sorted(scripts)}),
                                 toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=artifacts))
        for name in artifacts:
            dst = out / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            (folder / name).replace(dst)
        lock.replace(out / lock.name)
        report.update(status="built" if args.build_only else "converted_pass", stage=None,
                      lock=str(out / lock.name))
        cv.write_report(report)
        print(f"{report['status']} {out}")
        return 0
