"""Build an image-only SAM 3 detector from a locally supplied pinned checkpoint."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "sam3_work"
sys.path.insert(0, str(ROOT))
from sam3_work.contract import PINS

MODEL = "facebook/sam3"
TASK = "image-segmentation"
COMMAND = f"uv run python scripts/convert.py {MODEL} --revision {PINS[MODEL]}"
SCRIPTS = ["scripts/sam3_route.py", "pixai_work/export.py", "pixai_work/check.py",
           "tools/gpu_graph/gpu_graph_retrofit.py", "tools/gpu_graph/fc_int8.py"]


def selected(model, task):
    return model in PINS and task in (None, TASK)


def run(cv, args, report, out):
    pin = PINS[args.model]
    if args.revision not in (None, pin):
        cv.refuse(report, "sam3_source", f"{args.model} requires pinned revision {pin}", COMMAND)
    if args.model == "facebook/sam3.1":
        cv.refuse(report, "sam3_weights", "Transformers 5.14.1 cannot load sam3.1_multiplex.pt as Sam3Model",
                  COMMAND)
    report["revision"] = PINS[MODEL]
    report["decisions"].update(task=TASK, route="sam3", check_backend="cpu", precision=args.recipe)
    if args.recipe not in ("float32", "int8"):
        cv.refuse(report, "sam3_precision", "SAM 3 supports float32 and dynamic int8", COMMAND)
    if args.reference or args.check_script or args.source_check or args.smoke or args.curated:
        cv.refuse(report, "sam3_check", "SAM 3 compares eight image and text pairs to Transformers", COMMAND)

    # Prefer the explicit location, then the local Hub cache. Neither path requests remote metadata.
    snapshot = os.environ.get("SAM3_SNAPSHOT")
    if not snapshot:
        from huggingface_hub.constants import HF_HUB_CACHE
        snapshot = Path(HF_HUB_CACHE) / "models--facebook--sam3" / "snapshots" / PINS[MODEL]
    snapshot = Path(snapshot).expanduser().resolve()
    hashes = json.loads((WORK / "source-sha256.json").read_text())
    for name, digest in hashes.items():
        file = snapshot / name
        if not file.is_file():
            cv.refuse(report, "sam3_local_source", f"Missing {file}", f"set SAM3_SNAPSHOT to the local snapshot and run {COMMAND}")
        if cv.sha256_file(file) != digest:
            cv.refuse(report, "sam3_digest", f"{name} differs from revision {PINS[MODEL]}", COMMAND)
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        return 0

    def stage(name):
        report["stage"] = name
        cv.write_report(report)
        print(f"SAM 3 {name}", flush=True)

    def checked(command):
        result = subprocess.run(command, env=env)
        if result.returncode:
            cv.fail(f"{Path(command[0]).name} exited {result.returncode} during SAM 3 {report['stage']}",
                    stage=report["stage"])

    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
    threads = min(6, max(1, int(env.get("OMP_NUM_THREADS", "4").split(",")[0])))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        env[key] = str(threads)
    out = out.resolve()
    with TemporaryDirectory(dir=out) as scratch:
        work = Path(scratch)
        dest = work / "artifacts"
        full = dest if args.recipe == "float32" else work / "float32"
        check = work / "check"
        fixtures = WORK / "fixtures"
        if not args.build_only:
            stage("reference")
            uv = shutil.which("uv")
            if not uv:
                cv.fail("SAM 3 reference requires uv on PATH", stage="reference", hint="install uv and retry")
            checked([uv, "run", "--script", WORK / "reference.py", snapshot, fixtures, check])
        stage("export")
        checked([sys.executable, WORK / "backbone.py", snapshot, full])
        # Release each compiler's working memory before tracing the next head.
        for head in ("pyramid", "encoder", "decoder", "mask"):
            checked([sys.executable, WORK / "heads.py", snapshot, full, head])
        if args.recipe == "int8":
            checked([sys.executable, WORK / "quantize.py", full, dest])
        for file in ("LICENSE", "tokenizer.json"):
            shutil.copyfile(snapshot / file, dest / file)
        if not args.build_only:
            stage("compare")
            scored = subprocess.run([sys.executable, WORK / "check.py", dest, fixtures, check,
                                     check / "comparison.json", dest / "tokenizer.json", args.recipe], env=env)
            if scored.returncode:
                measurements = check / "comparison.json"
                if measurements.is_file():
                    measurements.replace(out / "sam3-failed-comparison.json")
                cv.fail("SAM 3 CPU comparison failed", stage="check", code=1)
            report["comparison"] = str(out / "check/comparison.json")
        scripts = SCRIPTS + [str(p.relative_to(ROOT)) for p in sorted(WORK.rglob("*"))
                             if p.suffix in (".py", ".png", ".json")]
        files = {p.name: dict(size=p.stat().st_size, sha256=cv.sha256_file(p)) for p in sorted(dest.iterdir())}
        lock = work / "sam3.lock.json"
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task=TASK,
                      command=cv.lock_command(MODEL, PINS[MODEL], TASK, args.recipe),
                      source=dict(repo=MODEL, revision=PINS[MODEL], files=hashes),
                      recipe=dict(id=args.recipe, scripts={p: cv.sha256_file(ROOT / p) for p in scripts}),
                      toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=files))
        final = out / "check"
        if final.exists():
            old = work / "previous-check"
            final.replace(old)
        if check.exists():
            check.replace(final)
        for filename in files:
            (dest / filename).replace(out / filename)
        lock.replace(out / lock.name)
    report.update(lock=str(out / lock.name), status="built" if args.build_only else "converted_pass", stage=None)
    cv.write_report(report)
    print(f"{report['status']} {out}", flush=True)
    return 0
