"""Convert and check the pinned BEN3 foreground segmentation generator."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "ben3_work"
MODEL = "PramaLLC/BEN3"
PIN = "65375e59851e9ce58ca5033bfa44f4ff75aa00d5"
TASK = "segmentation"
EXTRA_DETAIL = "BEN3 requires OpenCV"
EXTRA_HINT = 'uv sync --extra segmentation (wheel: pip install "hf-to-litertlm[segmentation]")'
SOURCE_HASHES = {
    "config.json": "9a270ad870ea66b78168243334ba82bee09ebe0219fb99bf198423bff77ff858",
    "ben3.py": "25899bbc4264f5834334cefa23df77ea64ec6b4fe38e50e6ff47ce9e625eb53f",
    "ben3.safetensors": "07f3d2081eed076edc66ee9fd70531f507f6b9ee6d56e9ebc0627889b6d5dc9e",
}


def opencv_available():
    try:
        import cv2  # noqa: F401 — the pinned BEN3 source uses Lanczos4
    except ImportError:
        return False
    return True


def run(cv, args, report, out):
    command = cv.lock_command(MODEL, PIN, TASK, args.recipe)

    upsample = args.upsample or "transpose"
    if upsample == "subpixel":
        command += " --upsample subpixel"

    def refuse(reason, message):
        cv.refuse(report, reason, message, command)

    if args.model != MODEL or args.revision not in (None, PIN):
        refuse("ben3_source", f"BEN3 requires {MODEL} at {PIN}")
    if args.recipe not in ("float32", "fp16", "int8"):
        refuse("ben3_precision", "Choose float32, fp16 or int8 for BEN3")
    if args.reference or args.source_check or args.check_script or args.smoke or args.curated:
        refuse("ben3_check", "BEN3 uses its eight photograph references")

    if not opencv_available():
        cv.refuse(report, "ben3_dependency", EXTRA_DETAIL, EXTRA_HINT, print_details=False)

    local = os.environ.get("BEN3_SNAPSHOT")
    if local:
        snapshot = Path(local).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        # A preflight reads only the pinned configuration.
        names = ["config.json"] if args.check else list(SOURCE_HASHES)
        snapshot = Path(snapshot_download(MODEL, revision=PIN, allow_patterns=names,
                                          max_workers=1, token=False))
    try:
        cfg = json.loads((snapshot / "config.json").read_text())
    except (ValueError, OSError) as exc:
        refuse("ben3_config", str(exc))
    if not isinstance(cfg, dict) or cfg.get("model_type") != "ben3":
        refuse("ben3_config", "Expected model_type ben3")
    verified = []
    for name, digest in SOURCE_HASHES.items():
        path = snapshot / name
        if args.check and not local and not path.exists():
            continue
        if not path.is_file() or cv.sha256_file(path) != digest:
            refuse("ben3_digest", f"Missing or different pinned file {name}")
        verified.append(name)

    report["revision"] = PIN
    report["decisions"].update(task=TASK, model_type="ben3", precision=args.recipe,
                               upsample=upsample, check_backend="cpu", verified_source=verified)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    threads = str(min(8, max(1, int(os.environ.get("OMP_NUM_THREADS", "4").split(",")[0]))))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS=threads,
               MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS="1")

    def execute(stage, script, *arguments):
        report["stage"] = stage
        cv.write_report(report)
        result = subprocess.run([sys.executable, WORK / script, *arguments], env=env)
        if result.returncode:
            if stage == "compare" and comparison.is_file():
                comparison.replace(out / f"ben3-{args.recipe}-failed-comparison.json")
                cv.fail("BEN3 float32 comparison exceeded its limits", stage=stage, code=1)
            cv.fail(f"BEN3 {stage} exited {result.returncode}", stage=stage)

    out = out.resolve()
    with TemporaryDirectory(dir=out) as scratch:
        temp = Path(scratch)
        fixtures = temp / "fixtures"
        full = temp / ("ben3-subpixel.tflite" if upsample == "subpixel" else "ben3-float32.tflite")
        artifact = full if args.recipe == "float32" else temp / f"ben3-{args.recipe}.tflite"
        if not args.build_only:
            execute("reference", "check.py", "reference", snapshot, fixtures)
        proof = temp / f"ben3-{args.recipe}-equivalence.json"
        execute("export", "export.py", snapshot, full, *([] if args.build_only else [fixtures, proof]),
                "--upsample", upsample)
        if args.recipe != "float32":
            execute("quantize", "quantize.py", full, artifact, args.recipe)
        comparison = temp / f"ben3-{args.recipe}-comparison.json"
        if not args.build_only:
            execute("compare", "check.py", "compare", snapshot, fixtures, "--model", artifact,
                    "--precision", args.recipe, "--output", comparison)
        files = {artifact.name: dict(size=artifact.stat().st_size, sha256=cv.sha256_file(artifact))}
        scripts = [*WORK.glob("*.py"), *(WORK / "fixtures").iterdir(), Path(__file__),
                   ROOT / "irodori_tts_work/graph_tools.py", ROOT / "sam3_work/quantize.py",
                   ROOT / "tools/gpu_graph/gpu_graph_retrofit.py", ROOT / "tools/gpu_graph/fc_int8.py"]
        lock = temp / "BEN3.lock.json"
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task=TASK, command=command,
                                 source=dict(repo=MODEL, revision=PIN, files=SOURCE_HASHES),
                                 recipe=dict(id=args.recipe, scripts={p.relative_to(ROOT).as_posix():
                                             cv.sha256_file(p) for p in sorted(scripts)}),
                                 toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=files))
        artifact.replace(out / artifact.name)
        if proof.exists():
            proof.replace(out / proof.name)
            report["rewrite_equivalence"] = str(out / proof.name)
        if comparison.exists():
            comparison.replace(out / comparison.name)
            report["comparison"] = str(out / comparison.name)
        lock.replace(out / lock.name)
        status = "converted_pass" if args.recipe == "float32" else "converted_measured"
        report.update(status="built" if args.build_only else status, stage=None, lock=str(out / lock.name))
        cv.write_report(report)
    print(f"{report['status']} {out}")
    return 0
