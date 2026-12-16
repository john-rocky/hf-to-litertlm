"""Pinned Cactus Mirage document graph route. No authentication or checkpoint code."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import Request

from hub_retry import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "mirage_work"
MODEL = "Cactus-Compute/mirage"
PIN = "3d03cee88c0acbe4e71b94b567ab14e6e55f40c9"
TASK = "document"
HASHES = {
    "README.md": "9c69381d336583e6b4069663f4028aeee9c0512d5abc6781c63d96ff54554d4f",
    "config.json": "f7a3c37642086f954b1000fe80edb544a153c76fe68fb1b8173ddb97d465e915",
    "mirage.safetensors": "6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd",
    "labels.bin": "11fa0efcea0f387b42575f28da8bfe695c2cb2853fd66a06ff4fc63041a099c5",
}
# Entries 804 and 805 only. The 306 character codes and token vocabulary
# are absent from the safetensors metadata and config.
LABEL_RANGE = "21500480-21611042"


def fetch(folder, name):
    labels = name == "labels.bin"
    filename = "mirage.cact" if labels else name
    request = Request(f"https://huggingface.co/{MODEL}/resolve/{PIN}/{filename}")
    if labels:
        request.add_header("Range", "bytes=" + LABEL_RANGE)
    with urlopen(request, timeout=120) as response:
        if labels and response.headers.get("Content-Range") != f"bytes {LABEL_RANGE}/21611043":
            raise ValueError("Expected only Mirage alphabet and vocabulary bytes")
        with (folder / name).open("wb") as target:
            shutil.copyfileobj(response, target)


def run(cv, args, report, out):
    command = cv.lock_command(MODEL, PIN, TASK, args.recipe)
    if args.model != MODEL or args.revision not in (None, PIN):
        cv.refuse(report, "mirage_source", f"Mirage requires {MODEL} at {PIN}", command)
    if args.recipe not in ("float32", "int8"):
        cv.refuse(report, "mirage_precision", "Choose float32 or mixed int8 for Mirage", command)
    if args.reference or args.source_check or args.check_script or args.smoke or args.curated:
        cv.refuse(report, "mirage_check", "Mirage checks eight fixed document pages", command)

    out = out.resolve()
    names = ["README.md", "config.json"] if args.check else list(HASHES)
    with TemporaryDirectory(dir=out) as temp:
        local = os.environ.get("MIRAGE_SNAPSHOT")
        source = Path(local).expanduser().resolve() if local else Path(temp)
        for name in names:
            if not local:
                fetch(source, name)
            path = source / name
            if not path.is_file() or cv.sha256_file(path) != HASHES[name]:
                cv.refuse(report, "mirage_digest", f"Missing or different pinned file {name}", command)

        report["revision"] = PIN
        report["decisions"].update(task=TASK, model_type="mirage", backend="cpu", verified_source=names,
                                   context=512, width=512, height=512, license="Apache-2.0")
        if args.check:
            report.update(status="accepted", stage=None)
            cv.write_report(report)
            print(json.dumps(report, indent=2))
            return 0

        folder = Path(temp) / "graphs"
        env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
        for stage, params in [("export", [source, folder, args.recipe]), ("check", [folder])]:
            if stage == "check" and args.build_only:
                continue
            report["stage"] = stage
            cv.write_report(report)
            proc = subprocess.run([sys.executable, "-m", "mirage_work." + stage, *params], cwd=ROOT, env=env)
            if proc.returncode:
                if stage == "check" and (folder / "comparison.json").exists():
                    (folder / "comparison.json").replace(out / "failed-comparison.json")
                    cv.fail("Mirage parity failed, see failed-comparison.json", stage=stage, code=1)
                cv.fail(f"Mirage {stage} exited {proc.returncode}", stage=stage)

        comparison = folder / "comparison.json"
        artifacts = {p.name: dict(sha256=cv.sha256_file(p), size=p.stat().st_size)
                     for p in sorted(folder.iterdir()) if p != comparison}
        files = [Path(__file__), ROOT / "tools/gpu_graph/gpu_graph_retrofit.py",
                 ROOT / "nemoparse_work/graph.py", ROOT / "unlimitedocr2_work/lev_fast.py",
                 ROOT / "LICENSE", WORK / "ATTRIBUTION.md", WORK / "reference.json", *WORK.glob("*.py"),
                 *WORK.glob("fixtures/*.png"), *ROOT.glob("docling_v2_work/fixtures/*.png")]
        lock = folder / "mirage.lock.json"
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task=TASK, command=command,
                                 source=dict(repo=MODEL, revision=PIN, files=HASHES,
                                             labels_range="mirage.cact:" + LABEL_RANGE),
                                 recipe=dict(id=args.recipe, scripts={p.relative_to(ROOT).as_posix():
                                             cv.sha256_file(p) for p in sorted(files)}),
                                 toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=artifacts))
        for name in artifacts:
            (folder / name).replace(out / name)
        if "scales.npy" not in artifacts:
            (out / "scales.npy").unlink(missing_ok=True)
        if comparison.exists():
            comparison.replace(out / comparison.name)
            report["comparison"] = str(out / comparison.name)
        else:
            (out / comparison.name).unlink(missing_ok=True)
        lock.replace(out / lock.name)
        report.update(status="built" if args.build_only else "converted_pass", stage=None,
                      lock=str(out / lock.name))
        cv.write_report(report)
        print(f"{report['status']} {out}")
        return 0
