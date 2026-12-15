"""Pinned Kokoro generator and optional INNO speaker enrollment."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

MODEL = "hexgrad/Kokoro-82M"
PIN = "f3ff3571791e39611d31c381e3a41a3af07b4987"
TASK = "kokoro-tts"
INNO = "remsky/kokoro-inno-clone-tuner"
INNO_PIN = "af949e191a0c714653fbc5ded51045aa4d83bf7a"
ENROLL = "kokoro-enroll"
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "kokoro_work"
INNO_HASHES = {
    "config.json": "d0b221ee99fcce11958b56babffccc03b795c17caf297840768b837e0171a000",
    "model.safetensors": "71cb8e93544f697043197f27fa7f13f0f9f9161076b092aaff6d0894fec2b0e8",
}


def selected(model, task):
    return (
        task in (TASK, ENROLL)
        or (model == MODEL and task in (None, "tts"))
        or (model == INNO and task is None)
    )


def smoke(temp, enrollment):
    import numpy as np
    from kokoro_work.speak import Kokoro, Stage

    if enrollment:
        features = np.random.default_rng(42).standard_normal((80, 80), dtype=np.float32)
        (emb,) = Stage(temp / "speaker.tflite", 1)(features)
        (style,) = Stage(temp / "style_head.tflite", 1)(emb)
        if not np.isclose(np.linalg.norm(emb), 1.0, atol=1e-5) or not np.isfinite(style).all():
            raise ValueError("invalid INNO embedding or style")
        return dict(embedding_norm=float(np.linalg.norm(emb)), style_dimensions=style.size)
    audio, durations = Kokoro(temp).synthesize("həlˈO.")
    if (
        audio.size != 600 * sum(durations)
        or not np.isfinite(audio).all()
        or not np.any(np.abs(audio) > 0.001)
    ):
        raise ValueError("invalid Kokoro smoke waveform")
    return dict(phonemes="həlˈO.", durations=durations.tolist(), samples=audio.size)


def run(cv, args, report, out):
    enrollment = args.task == ENROLL or (args.model == INNO and args.task is None)
    model, pin, task = (INNO, INNO_PIN, ENROLL) if enrollment else (MODEL, PIN, TASK)
    command = cv.lock_command(model, pin, task, args.recipe)
    if args.model != model or args.revision not in (None, pin):
        cv.refuse(report, "kokoro_source", f"{task} requires {model} at {pin}", command)
    if args.reference or args.check_script or args.source_check or args.curated:
        cv.refuse(report, "kokoro_options", f"{task} uses its own CPU check", "see docs/kokoro.md")
    options = {}
    scripts = [
        "scripts/kokoro_route.py",
        "scripts/wemm_writer.py",
        "kokoro_work/export.py",
        "kokoro_work/speak.py",
    ]
    if enrollment:
        if args.voice or args.recipe != "float32":
            cv.refuse(
                report,
                "inno_options",
                "INNO exports a float32 reference tuner",
                "omit --voice and use --recipe float32",
            )
        hashes = INNO_HASHES
        scripts.extend(["kokoro_work/inno_export.py", "kokoro_work/enroll.py"])
        source = os.environ.get("KOKORO_INNO_SNAPSHOT")
    else:
        voice = args.voice or "af_heart"
        voice_file = f"voices/{voice}.pt"
        pins = json.loads((WORK / "source-sha256.json").read_text())
        if voice_file not in pins:
            cv.refuse(
                report, "kokoro_voice", f"unknown preset {voice!r}", "choose a preset in Kokoro v1.0 voices/"
            )
        if args.recipe not in ("float32", "fp16", "int8"):
            cv.refuse(
                report,
                "kokoro_precision",
                f"unsupported Kokoro recipe {args.recipe}",
                "choose float32, fp16 or int8",
            )
        hashes = {name: pins[name] for name in ("config.json", "kokoro-v1_0.pth", voice_file)}
        source = os.environ.get("KOKORO_SNAPSHOT")
        command += " --voice " + voice
        options["voice"] = voice

    report["revision"] = pin
    report["decisions"].update(task=task, precision=args.recipe, check_backend="cpu", **options)
    names = ["config.json"] if args.check else list(hashes)
    if source is None:
        from huggingface_hub import snapshot_download

        source = snapshot_download(model, revision=pin, allow_patterns=names, token=False)
    source = Path(source)
    for name in names:
        path = source / name
        if not path.is_file() or cv.sha256_file(path) != hashes[name]:
            cv.refuse(
                report,
                "kokoro_digest",
                f"missing or different pinned file {name}",
                "fetch the pinned snapshot",
            )
    if args.check:
        report.update(status="accepted", stage=None)
        cv.write_report(report)
        return 0

    report["stage"] = "export"
    cv.write_report(report)
    out = Path(out)
    with TemporaryDirectory(dir=out) as scratch:
        temp = Path(scratch)
        if enrollment:
            from kokoro_work.inno_export import export

            export(source, temp)
        else:
            from kokoro_work.export import export

            export(source, temp, voice, args.recipe)
        if not args.build_only:
            report["stage"] = "smoke"
            cv.write_report(report)
            report["smoke"] = smoke(temp, enrollment)
        artifacts = {
            p.name: dict(size=p.stat().st_size, sha256=cv.sha256_file(p)) for p in sorted(temp.iterdir())
        }
        lock = temp / (model.split("/")[-1] + ".lock.json")
        cv.write_lock(
            lock,
            dict(
                lock_version=cv.LOCK_VERSION,
                task=task,
                command=command,
                source=dict(repo=model, revision=pin, files=hashes),
                recipe=dict(
                    id=args.recipe, scripts={n: cv.sha256_file(ROOT / n) for n in scripts}, **options
                ),
                converter=cv.converter_info(),
                toolchain=cv.toolchain_info(),
                artifacts=artifacts,
            ),
        )
        for name in artifacts:
            (temp / name).replace(out / name)
        lock.replace(out / lock.name)
        report.update(
            status="built" if args.build_only else "converted_smoke", stage=None, lock=str(out / lock.name)
        )
        cv.write_report(report)
    print(f"{report['status']} {out}")
    return 0
