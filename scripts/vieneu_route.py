"""Convert the pinned two-layer VieNeu Turbo release with its preset and MOSS codec."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tts/vieneu"
PINS = json.loads((WORK / "sources.json").read_text())


def run(cv, args, report, out):
    src = PINS["model"]
    if (args.model, report["revision"]) != (src["repo"], src["revision"]):
        cv.refuse(
            report,
            "vieneu_source",
            "unsupported VieNeu checkpoint revision",
            f"use {src['repo']} --revision {src['revision']}",
        )
    if args.recipe_given and args.recipe != "int8":
        cv.refuse(
            report,
            "vieneu_precision",
            f"unsupported backbone recipe {args.recipe}",
            "use --recipe int8 for both float32 and int8 graphs",
        )
    voice = args.voice or "Minh Quân"
    if voice not in PINS["sdk"]["voices"]:
        cv.refuse(
            report,
            "vieneu_voice",
            f"unknown preset {voice!r}",
            "available voices: " + ", ".join(PINS["sdk"]["voices"]),
        )
    report["recipe"] = "int8"
    report["decisions"].update(task="tts", route="vieneu_v3_turbo", voice=voice, cache=1024)
    if args.check:
        report["status"] = "accepted"
        cv.write_report(report)
        return 0
    out = out.resolve()
    work = out / "tts_work"
    work.mkdir(parents=True, exist_ok=True)
    from filelock import FileLock

    with FileLock(work / ".vieneu-build.lock"), tempfile.TemporaryDirectory(dir=work) as tmp:
        return build(cv, args, report, out, work, Path(tmp), voice, src)


def build(cv, args, report, out, work, staging, voice, src):
    model_name = args.model.split("/")[-1]
    release = out / (model_name + "-litert")
    candidate_model = staging / release.name

    def stage(label):
        report["stage"] = label
        cv.write_report(report)
        print(f"VieNeu {label}", flush=True)

    def fetch(name):
        pin = PINS[name]
        path, _ = cv.download_source(report, pin["repo"], pin["revision"], list(pin["files"]))
        for filename, expected in pin["files"].items():
            if cv.sha256_file(path / filename) != expected:
                cv.fail(f"{pin['repo']}/{filename} SHA-256 mismatch", stage="fetch")
        return path

    stage("fetch")
    model, codec = fetch("model"), fetch("codec")
    sdk_pin = PINS["sdk"]
    sdk = work / sdk_pin["filename"]
    if not sdk.exists() or cv.sha256_file(sdk) != sdk_pin["sha256"]:
        with urlopen(sdk_pin["url"], timeout=90) as response:
            data = response.read()
        with tempfile.NamedTemporaryFile(dir=work, delete=False) as tmp:
            tmp.write(data)
        candidate = Path(tmp.name)
        if cv.sha256_file(candidate) != sdk_pin["sha256"]:
            candidate.unlink()
            cv.fail("VieNeu SDK wheel SHA-256 mismatch", stage="fetch")
        candidate.replace(sdk)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, (ROOT, sdk))),
        OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"),
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )
    for key in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV"):
        env.pop(key, None)
    side = ["uv", "run", "--project", str(WORK / "source"), "--frozen", "python"]
    smoke = ["--smoke"] if args.smoke else []

    def invoke(label, python, module, *argv):
        stage(label)
        proc = subprocess.run([*python, "-m", "tts.vieneu." + module, *map(str, argv)], env=env)
        if proc.returncode:
            cv.fail(
                f"VieNeu {module} exited {proc.returncode}", stage=label, code=1 if label == "gate" else 3
            )

    reference, wavs = work / "reference", work / "wavs"
    if not args.no_gate:
        asr = fetch("asr")
        invoke("reference", side, "reference", model, codec, reference, "--voice", voice, *smoke)
    invoke("convert", [sys.executable], "export", model, codec, sdk, candidate_model, "--voice", voice)
    if not args.no_gate:
        invoke("gate", side, "gate", candidate_model, reference, wavs, staging / "tts_gate.json", *smoke)
        invoke("asr", side, "score", asr, reference, wavs, staging / "tts_asr.json", *smoke)
    files = {
        str(p.relative_to(candidate_model)): {"size": p.stat().st_size, "sha256": cv.sha256_file(p)}
        for p in sorted(candidate_model.rglob("*"))
        if p.is_file()
    }
    sources = dict(src, codec=PINS["codec"], sdk=PINS["sdk"], phonemizer=PINS["phonemizer"])
    command = f"{cv.COMMAND} " + shlex.join(
        [args.model, "--revision", src["revision"], "--task", "tts", "--recipe", "int8", "--voice", voice]
    )
    lock = dict(
        lock_version=cv.LOCK_VERSION,
        task="vieneu-tts",
        command=command,
        source=sources,
        recipe=dict(
            id="int8",
            voice=voice,
            validation_asr=PINS["asr"],
            reference_lock=cv.sha256_file(WORK / "source/uv.lock"),
        ),
        toolchain=cv.toolchain_info(),
        converter=cv.converter_info(),
        artifacts=files,
    )
    dest = out / (model_name + ".lock.json")
    # Publish only the checked generation and write its byte inventory last.
    # Leave other files the caller keeps beside these artifacts alone.
    for name in files:
        target = release / name
        target.parent.mkdir(parents=True, exist_ok=True)
        (candidate_model / name).replace(target)
    if not args.no_gate:
        for name in ("tts_gate.json", "tts_asr.json"):
            (staging / name).replace(out / name)
    cv.write_lock(dest, lock)
    report.update(
        lock=str(dest),
        release={"dir": str(release), "files": len(files)},
        status="built" if args.no_gate else ("smoke_pass" if args.smoke else "converted_pass"),
    )
    report["stage"] = None
    cv.write_report(report)
    print(f"{report['status']} {release}", flush=True)
    return 0
