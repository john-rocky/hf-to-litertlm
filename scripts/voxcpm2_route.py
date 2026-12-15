"""Pinned VoxCPM2 default-voice synthesis and CPU comparison."""

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from tts_route import GATE_TEXTS, WER_MARGIN

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tts" / "voxcpm2"
MODEL = "openbmb/VoxCPM2"
REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"


def selected(model, task):
    return model == MODEL and task in (None, "tts")


def passed(recipe, comparison, asr, texts):
    rows, scores = comparison["rows"], asr["rows"]
    if not texts or any([r["text"] for r in group] != texts for group in (rows, scores)):
        return False
    for row in rows:
        if min(row["patches"], row["ref_patches"]) < 4:
            return False
        if not all(math.isfinite(x) for x in (row["snr_db"], row["codec_snr_db"], row["rtf"])):
            return False
        if row["codec_snr_db"] < 60 or row["forced"]["overlap"] != row["ref_patches"]:
            return False
        for mode in ("free", "forced"):
            cosines = row[mode]["step_cosine"]
            if len(cosines) != 10 or not all(math.isfinite(c) for c in cosines):
                return False
            if recipe == "float32" and mode == "forced" and min(cosines) < 0.99:
                return False
    count = sum(s["words"] for s in scores)
    return count > 0 and sum(s["litert_errors"] - s["reference_errors"] for s in scores) <= WER_MARGIN * count


def run(cv, args, report, out):
    if args.revision not in (None, REVISION):
        cv.refuse(
            report, "voxcpm2_revision", "VoxCPM2 requires the pinned snapshot", f"use --revision {REVISION}"
        )
    if args.recipe not in ("float32", "int8", "int4"):
        cv.refuse(report, "voxcpm2_precision", "unsupported VoxCPM2 recipe", "use float32, int8 or int4")
    if args.voice or args.reference or args.gate_script or args.source_check or args.curated:
        cv.refuse(
            report, "voxcpm2_options", "VoxCPM2 uses its default voice and speech gate", "see docs/voxcpm2.md"
        )
    report.update(revision=REVISION)
    report["decisions"].update(route="voxcpm2", task="tts", voice="default", seed=42, steps=10)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    from huggingface_hub import hf_hub_download

    out = out.resolve()
    pins = json.loads((WORK / "sources.json").read_text())
    sources = {}

    def fetch(key):
        pin = pins[key]
        if key == "model" and (pin["repo"], pin["revision"]) != (MODEL, REVISION):
            cv.fail("inconsistent VoxCPM2 source pin", stage="fetch")
        files = []
        for name, digest in pin["files"].items():
            path = Path(hf_hub_download(pin["repo"], name, revision=pin["revision"], token=False))
            if not path.is_file() or cv.sha256_file(path) != digest:
                cv.fail(f"{key}/{name} differs from tts/voxcpm2/sources.json", stage="fetch")
            files.append({"path": name, "sha256": digest, "size": path.stat().st_size})
        sources[key] = {"repo": pin["repo"], "revision": pin["revision"], "files": files}
        return path.parent

    model = fetch("model")
    whisper = None if args.no_gate else fetch("whisper")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    }
    env.update(
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )

    def run_script(stage, script, *params):
        report["stage"] = stage
        cv.write_report(report)
        subprocess.run(
            [
                "uv",
                "run",
                "--frozen",
                "--project",
                str(WORK),
                "python",
                str(WORK / script),
                *map(str, params),
            ],
            check=True,
            env=env,
        )

    status = "built"
    with tempfile.TemporaryDirectory(dir=out) as temp:
        kit = Path(temp) / args.recipe
        run_script("convert", "export.py", model, kit, "--recipe", args.recipe)
        artifacts = {
            f"{args.recipe}/{p.name}": {"size": p.stat().st_size, "sha256": cv.sha256_file(p)}
            for p in sorted(kit.iterdir())
        }
        if whisper is not None:
            evidence = Path(tempfile.mkdtemp(prefix=f"{args.recipe}-gate-", dir=out))
            texts = GATE_TEXTS[:1] if args.smoke else GATE_TEXTS
            text_path = evidence / "texts.json"
            text_path.write_text(json.dumps(texts))
            ref, candidate = evidence / "reference", evidence / "candidate"
            report["gate"] = {"evidence": str(evidence), "texts": len(texts)}
            run_script("reference", "reference.py", model, text_path, ref)
            run_script("gate", "compare.py", kit, ref, candidate)
            run_script("asr", "score.py", whisper, ref, candidate)
            comparison = json.loads((candidate / "comparison.json").read_text())
            asr = json.loads((candidate / "asr.json").read_text())
            ok = passed(args.recipe, comparison, asr, texts)
            report["gate"].update(passed=ok, rtf=comparison["rtf"])
            status = "smoke_pass" if args.smoke else "converted_pass"
            if not ok:
                status = "converted_gate_failed"
                report["failure"] = cv.failure(
                    "gate",
                    "VoxCPM2 comparison failed",
                    hint=f"inspect comparison.json and asr.json in {candidate}",
                )
        destination = out / args.recipe
        destination.mkdir(exist_ok=True)
        lock_path = out / "VoxCPM2.lock.json"
        lock_path.unlink(missing_ok=True)
        for p in kit.iterdir():
            p.replace(destination / p.name)

    scripts = list(WORK.glob("*.py")) + [
        WORK / "sources.json",
        WORK / "pyproject.toml",
        WORK / "uv.lock",
        Path(__file__),
        ROOT / "scripts/tts_route.py",
        ROOT / "tts/asr_score.py",
    ]
    lock = {
        "lock_version": cv.LOCK_VERSION,
        "task": "voxcpm2-tts",
        "command": cv.lock_command(MODEL, REVISION, "tts", args.recipe),
        "source": sources["model"],
        "recipe": {
            "id": args.recipe,
            "scripts": {str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)},
        },
        "artifacts": artifacts,
        "toolchain": cv.toolchain_info(),
        "converter": cv.converter_info(),
    }
    if whisper is not None:
        lock["evaluation"] = sources["whisper"]
    cv.write_lock(lock_path, lock)
    report.update(status=status, stage=None, lock=str(lock_path))
    cv.write_report(report)
    print(status, destination, flush=True)
    return int(status == "converted_gate_failed")
