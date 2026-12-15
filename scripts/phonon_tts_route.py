"""Pinned Gradium Phonon English TTS route. The isolated project owns the exporter and the CPU check."""

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tts_route import GATE_TEXTS, WER_MARGIN

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "phonon_tts_work"
MODEL = "gradium/phonon-31m-en"
REVISION = "0a1604157a6c659480e779361a61f809451d0d49"


def selected(model, task):
    return model == MODEL and task in (None, "tts")


def passed(recipe, comparison, asr):
    rows = comparison["rows"]
    scores = asr["rows"]
    if not rows or [r["text"] for r in rows] != [s["text"] for s in scores]:
        return False
    if not all(r["samples"] > 0 and r["ref_samples"] > 0 for r in rows):
        return False
    codec_floor = 60 if recipe == "float32" else 12
    for row in rows:
        for metric in ("snr_db", "boundary_snr_db", "codec_snr_db", "codec_boundary_snr_db"):
            value = row[metric]
            if value is None and metric.endswith("boundary_snr_db") and row["samples"] <= 1920:
                continue
            if (
                value is None
                or not math.isfinite(value)
                or (metric.startswith("codec_") and value < codec_floor)
            ):
                return False
    if recipe == "float32" and not all(r["samples"] == r["ref_samples"] and r["snr_db"] >= 10 for r in rows):
        return False
    return sum(s["litert_errors"] - s["reference_errors"] for s in scores) <= WER_MARGIN * sum(
        s["words"] for s in scores
    )


def run(cv, args, report, out):
    pins = json.loads((WORK / "sources.json").read_text())
    if args.revision not in (None, REVISION):
        cv.refuse(
            report,
            "phonon_revision",
            "Phonon needs the audited English revision",
            f"use --revision {REVISION}",
        )
    if args.recipe not in ("float32", "int8"):
        cv.refuse(
            report,
            "phonon_precision",
            "supported Phonon recipes are float32 and int8",
            "see docs/phonon-tts.md",
        )
    if args.voice or args.gate_script or args.source_check or args.reference or args.curated:
        cv.refuse(
            report,
            "phonon_options",
            "Phonon uses the shipped default voice and a speech comparison",
            "see docs/phonon-tts.md",
        )
    report["revision"] = REVISION
    report["decisions"].update(task="tts", route="gradium_phonon_tts", voice="default", recipe=args.recipe)
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    out = out.resolve()
    sources = {}

    def fetch(key):
        pin = pins[key]
        names = list(pin["files"])
        path, cached = cv.download_source(report, pin["repo"], pin["revision"], names)
        rows = cv.verify_source(report, api, pin["repo"], pin["revision"], path, names, cached)
        if {row["path"]: row["sha256"] for row in rows} != pin["files"]:
            cv.fail(f"{key}: digest differs from phonon_tts_work/sources.json", stage="fetch")
        sources[key] = dict(repo=pin["repo"], revision=pin["revision"], files=rows)
        return path

    model, mimi = fetch("phonon"), fetch("mimi")
    side_env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    side_env.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        TF_NUM_INTRAOP_THREADS="2",
        TF_NUM_INTEROP_THREADS="1",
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
            env=side_env,
        )

    with tempfile.TemporaryDirectory(dir=out) as temp:
        scratch = Path(temp)
        kit = scratch / args.recipe
        run_script("convert", "export.py", model, mimi, kit, "--recipe", args.recipe)
        shutil.copyfile(WORK / "speak.py", kit / "speak.py")
        lock_path = out / "phonon-31m-en.lock.json"
        artifacts = {
            f"{args.recipe}/{p.name}": dict(size=p.stat().st_size, sha256=cv.sha256_file(p))
            for p in sorted(kit.iterdir())
        }
        success = True
        if not args.no_gate:
            whisper = fetch("whisper")
            reference, candidate = scratch / "reference", scratch / "candidate"
            texts = scratch / "texts.json"
            texts.write_text(json.dumps(GATE_TEXTS[:1] if args.smoke else GATE_TEXTS))
            run_script("reference", "reference.py", model, mimi, texts, reference)
            run_script("gate", "compare.py", kit, reference, candidate)
            run_script("asr", "score.py", whisper, reference, candidate)
            comparison = json.loads((candidate / "comparison.json").read_text())
            asr = json.loads((candidate / "asr.json").read_text())
            success = passed(args.recipe, comparison, asr)
            # Keep every completed gate together with the audio it measured.
            evidence = Path(tempfile.mkdtemp(prefix=f"{args.recipe}-gate-", dir=out))
            for path in (reference, candidate, texts):
                path.replace(evidence / path.name)
            report["gate"] = dict(
                passed=success, evidence=str(evidence), texts=len(asr["rows"]), rtf=comparison["rtf"]
            )

        destination = out / args.recipe
        destination.mkdir(exist_ok=True)
        lock_path.unlink(missing_ok=True)
        for path in kit.iterdir():
            path.replace(destination / path.name)
        scripts = [
            p
            for p in WORK.iterdir()
            if p.suffix == ".py" or p.name in ("pyproject.toml", "uv.lock", "sources.json", "NOTICE.txt")
        ]
        scripts += [Path(__file__), ROOT / "scripts/tts_route.py", ROOT / "tts/asr_score.py"]
        lock = dict(
            lock_version=cv.LOCK_VERSION,
            task="phonon-tts",
            command=cv.lock_command(MODEL, REVISION, "tts", args.recipe),
            source=dict(sources["phonon"], mimi=sources["mimi"]),
            recipe=dict(
                id=args.recipe, scripts={str(p.relative_to(ROOT)): cv.sha256_file(p) for p in sorted(scripts)}
            ),
            toolchain=cv.toolchain_info(),
            converter=cv.converter_info(),
            artifacts=artifacts,
        )
        if "whisper" in sources:
            lock["evaluation"] = sources["whisper"]
        cv.write_json(lock_path, lock)
        report["lock"] = str(lock_path)
    status = "built"
    if not args.no_gate:
        status = "smoke_pass" if args.smoke else "converted_pass"
        if not success:
            status = "converted_gate_failed"
            report["failure"] = cv.failure(
                "gate",
                "Phonon waveform or Whisper comparison failed",
                hint="inspect comparison.json and asr.json in the gate evidence",
            )
    report.update(stage=None, status=status)
    cv.write_report(report)
    print(f"{report['status']} {destination}", flush=True)
    return 0 if success else 1
