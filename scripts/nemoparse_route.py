"""Pinned NVIDIA document parser with a standalone sequence of LiteRT graphs."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "nemoparse_work"
MODEL = "nvidia/NVIDIA-Nemotron-Parse-2.0"
PIN = "4e021c03edc92e715d5d788921a927d0cbb4b4d1"
TASK = "document"
HASHES = {
    "config.json": "568e28a61bc734468141d469bdbcb62a6dcb443c7448fe762fb95eaa7990d749",
    "LICENSE": "f805259a0eb4b495c5f10b2eb1fc6450ad7b2baaa7fa5f809dba2b9b27eb068b",
    "generation_config.json": "0ec0669b5d3df6c4f2fcbf41334c3d64f44fdee1d1e5f158a33b112edf1646c3",
    "preprocessor_config.json": "7625a9f653a66e1c60c84abecfd11e53a41afcdfbcf25a47e204361347ccf156",
    "tokenizer.json": "0eb85625af305756051f5a470977eed1c510f799d5cf40e16849ee8cb6a7bfd4",
    "model.safetensors": "8257a724e949ce2609bd36afbc31707a8f36b5e9008b7bc5d26b7d4557afe3ba",
}


def run(cv, args, report, out):
    command = cv.lock_command(MODEL, PIN, TASK, args.recipe)
    if args.model != MODEL or args.revision not in (None, PIN):
        cv.refuse(report, "nemoparse_source", f"Document parsing requires {MODEL} at {PIN}", command)
    if args.recipe not in ("float32", "int8"):
        cv.refuse(report, "nemoparse_precision", "Choose float32 or int8 for Nemotron Parse", command)
    if args.reference or args.source_check or args.check_script or args.smoke or args.curated:
        cv.refuse(report, "nemoparse_check", "Nemotron Parse uses the four Docling pages", command)

    names = ["config.json", "LICENSE"] if args.check else list(HASHES)
    local = os.environ.get("NEMOPARSE_SNAPSHOT")
    if local:
        snapshot = Path(local).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(MODEL, revision=PIN, allow_patterns=names, token=False))
    for name in names:
        path = snapshot / name
        if not path.is_file() or cv.sha256_file(path) != HASHES[name]:
            cv.refuse(report, "nemoparse_digest", f"Missing or different pinned file {name}", command)

    report["revision"] = PIN
    report["decisions"].update(task=TASK, model_type="nemotron_parse", verified_source=names,
                               backend="cpu", width=1024, height=1280, context=1024)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        print(json.dumps(report, indent=2))
        return 0

    out = out.resolve()
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
    with TemporaryDirectory(dir=out) as scratch:
        temp = Path(scratch)
        for stage, params in [("export", [snapshot, temp, args.recipe]), ("check", [temp])]:
            if stage == "check" and args.build_only:
                continue
            report["stage"] = stage
            cv.write_report(report)
            proc = subprocess.run([sys.executable, "-m", f"nemoparse_work.{stage}", *params],
                                  cwd=ROOT, env=env)
            comparison = temp / "comparison.json"
            if proc.returncode:
                if stage == "check" and comparison.is_file():
                    comparison.replace(out / "failed-comparison.json")
                    cv.fail("Document comparison failed, see failed-comparison.json", stage=stage, code=1)
                cv.fail(f"Nemotron Parse {stage} exited {proc.returncode}", stage=stage)
        artifacts = {p.name: dict(sha256=cv.sha256_file(p), size=p.stat().st_size)
                     for p in sorted(temp.iterdir()) if p != comparison}
        scripts = [Path(__file__), ROOT / "tools/gpu_graph/gpu_graph_retrofit.py",
                   ROOT / "docling_v2_work/compare.py", *WORK.glob("*.py"),
                   WORK / "reference.json", *ROOT.glob("docling_v2_work/fixtures/*.png")]
        lock = temp / "NVIDIA-Nemotron-Parse-2.0.lock.json"
        cv.write_lock(lock, dict(lock_version=cv.LOCK_VERSION, task=TASK, command=command,
                                 source=dict(repo=MODEL, revision=PIN, files=HASHES),
                                 recipe=dict(id=args.recipe, scripts={p.relative_to(ROOT).as_posix():
                                             cv.sha256_file(p) for p in sorted(scripts)}),
                                 toolchain=cv.toolchain_info(), converter=cv.converter_info(), artifacts=artifacts))
        for name in artifacts:
            (temp / name).replace(out / name)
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
