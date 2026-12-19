#!/usr/bin/env python3
"""Rebuild the bundle a lock describes and compare the bytes: MATCH or DIFF.

    uv run python scripts/verify_lock.py out/<model>/<model>.lock.json [--keep] [--json OUT]
    hf-to-litertlm verify out/<model>/<model>.lock.json    (the same, from the package)

1. This interpreter's toolchain must be the lock's (toolchain id, python, every installed
   package version, uv.lock sha256). Otherwise it stops with FAIL and lists what differs: a lock
   is only a test of the toolchain that wrote it (to move to another one, raise the toolchain as
   docs/one-command-lock.md says).
2. Replay the recorded conversion arguments with this interpreter, using a fresh directory under out/.
   Add --no-gate except for OpenOCRv2, which repeats its page checks with the recorded thread
   count. Commands from older text locks default to --task text.
3. The whole-file sha256 equal -> MATCH. Otherwise DIFF, with each section's sha256 and the
   header's uuid / creation_timestamp of both files; the rebuilt file is kept for a closer look
   (tools/tfl_compare/ compares two TFLite sections). Routes that write several files (.tflite
   kits) compare every listed file's size and sha256 instead; Waraqa and OpenOCRv2 also compare
   the recorded source and recipe.

Exit 0 = MATCH, 1 = DIFF or FAIL, 75 = rate limited during rebuild.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert  # noqa: E402  (toolchain_info, converter_info, REPO_ROOT, OUT_ROOT)
from hub_retry import EXIT_CODE as RATE_LIMIT_EXIT  # noqa: E402


def toolchain_diffs(want, have):
    out = [f"{k}: lock {want.get(k)!r}, here {have.get(k)!r}"
           for k in ("id", "python", "pinned_env", "uv_lock_sha256") if want.get(k) != have.get(k)]
    wp, hp = want.get("packages", {}), have.get("packages", {})
    out += [f"package {n}: lock {wp.get(n)}, here {hp.get(n)}"
            for n in sorted(set(wp) | set(hp)) if wp.get(n) != hp.get(n)]
    return out


def conversion_args(command, *, merged_voice=None):
    """Replay only the converter launchers and build arguments emitted by lock writers."""
    if not isinstance(command, str):
        raise ValueError("expected a converter command string")
    # The TTS writer interpolated the literal voice after --task tts --voice.
    # Only the non-default int8 recipe followed it. The writer also saved the
    # voice in recipe.merge, disambiguating quotes and option-like suffixes.
    prefix, voice_flag, voice = command.partition(" --task tts --voice ")
    if not voice_flag:
        return _shell_args(command)
    recipe = ""
    if voice != merged_voice and voice.endswith(" --recipe int8"):
        recipe = " --recipe int8"
        voice = voice.removesuffix(recipe)
    if voice != merged_voice:
        try:
            return _shell_args(command)
        except ValueError:
            pass  # A command-only lock can still contain an unquoted voice.
    args = _shell_args(prefix + " --task tts" + recipe)
    return args + ([f"--voice={voice}"] if voice.startswith("-") else ["--voice", voice])


def _shell_args(command, *, default_text=True):
    words = shlex.split(command)
    for launcher in (convert.REPO_COMMAND.split(), [convert.PACKAGE_COMMAND]):
        if words[:len(launcher)] == launcher:
            break
    else:
        raise ValueError("unrecognized converter command")
    args = words[len(launcher):]
    if not args or args[0].startswith("-"):
        raise ValueError("expected a model after the converter command")
    options = set()
    allowed = {"--revision", "--task", "--recipe", "--voice", "--granite-topk", "--size", "--upsample",
               "--parler-max-length", "--inkling-base-revision", "--finer-int8-lock", "--parakeet-window",
               "--cache", "--image-size"}
    for flag, value in zip(args[1::2], args[2::2], strict=True):
        if flag not in allowed or flag in options or value.startswith("-"):
            raise ValueError(f"invalid recorded option {flag}")
        options.add(flag)
    if "--revision" not in options:
        raise ValueError("missing pinned revision")
    if default_text and "--task" not in options:
        # Older stock text locks predate automatic image routing.
        args += ["--task", "text"]
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("lock")
    ap.add_argument("--keep", action="store_true", help="keep the rebuilt dir after a MATCH too")
    ap.add_argument("--json", help="write the comparison here")
    args = ap.parse_args()
    if not Path(args.lock).is_file():
        print(f"FAIL lock: no such file {args.lock} -> next: pass the <model>.lock.json "
              "that convert.py wrote next to the bundle")
        return 1
    lock = json.loads(Path(args.lock).read_text())
    repo, rev, rid = lock["source"]["repo"], lock["source"]["revision"], lock["recipe"]["id"]
    name = repo.split("/")[-1]
    result = {"lock": args.lock, "repo": repo, "revision": rev, "recipe": rid, "verdict": None}

    diffs = toolchain_diffs(lock["toolchain"], convert.toolchain_info())
    if diffs:
        print(f"FAIL toolchain: this environment is not the lock's ({len(diffs)} differences)")
        for d in diffs[:40]:
            print("  " + d)
        result.update(verdict="FAIL", toolchain_diffs=diffs)
        _write(args.json, result)
        return 1
    here = convert.converter_info()
    if here["sha256"] != lock["converter"]["sha256"]:
        print(f"WARNING: scripts/convert.py is not the file that wrote the lock "
              f"({lock['converter']['sha256'][:12]} at {lock['converter']['repo_commit']}, "
              f"here {here['sha256'][:12]}); its guards change bytes — rebuilding anyway")

    try:
        if lock.get("task") == "diarization":
            recorded_args = _shell_args(lock["command"], default_text=False)
            lock_file = f"{name}.lock.json"
        elif lock.get("kind") == "curated-build":
            from curated_build import replay
            recorded_args, lock_file = replay(convert, lock)
        elif lock.get("kind") == "openocrv2":
            recorded_args = _shell_args(lock["command"], default_text=False)
            lock_file = f"{name}.lock.json"
        elif lock.get("kind") == "unlimited-ocr":
            recorded_args = _shell_args(lock["command"], default_text=False)
            lock_file = f"{name}.lock.json"
        elif lock.get("kind") == "paddleocr_vl":
            recorded_args = _shell_args(lock["command"], default_text=False)
            # Older Paddle locks predate config-only dispatch.
            if "--task" in recorded_args:
                i = recorded_args.index("--task")
                if recorded_args[i + 1] != "document":
                    raise ValueError("unexpected task for PaddleOCR-VL")
                del recorded_args[i:i + 2]
            lock_file = f"{name}.lock.json"
        else:
            merged_voice = (lock["recipe"].get("merge") or {}).get("voice")
            recorded_args = conversion_args(lock["command"], merged_voice=merged_voice)
            if "--finer-int8-lock" in recorded_args:
                # Use the supplied lock itself, never a path supplied by its contents.
                recorded_args[recorded_args.index("--finer-int8-lock") + 1] = str(Path(args.lock).resolve())
            if lock.get("task") == "parler-tts" and "--parler-max-length" not in recorded_args:
                recorded_args += ["--parler-max-length", "96"]  # Original fixed-size exports.
            lock_file = f"{name}.lock.json"
    except (KeyError, TypeError, ValueError) as exc:
        print(f"FAIL lock command: {exc}")
        result.update(verdict="FAIL", error=f"lock command: {exc}")
        _write(args.json, result)
        return 1

    out_root = convert.OUT_ROOT
    out_root.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"{name}.verify-", dir=out_root))
    cmd = [sys.executable, str(convert.REPO_ROOT / "scripts" / "convert.py"),
           *recorded_args, "--out", str(tmp)]
    # OpenOCRv2 locks the measured default and reference fixtures too.
    options = {}
    if lock.get("kind") == "openocrv2":
        options["env"] = dict(os.environ, OMP_NUM_THREADS=str(lock["recipe"]["threads"]))
    else:
        cmd.append("--no-gate")
    print("rebuild: " + " ".join(cmd[1:]))
    t0 = time.time()
    if lock.get("task") == "diarization":
        # Replay the measured layout and precision without repeating the benchmark.
        replay = rid + "/" + lock["recipe"]["layout"]
        options["env"] = dict(options.get("env", os.environ), DIARIZATION_REPLAY=replay)
    proc = subprocess.run(cmd, **options)
    result["rebuild_seconds"] = round(time.time() - t0)
    try:
        rebuild_report = json.loads((tmp / "convert_report.json").read_text())
    except (OSError, ValueError):
        rebuild_report = None
    if isinstance(rebuild_report, dict) and rebuild_report.get("status") == "rate_limited":
        result.update(verdict="rate_limited", rebuild_dir=str(tmp))
        _write(args.json, result)
        return RATE_LIMIT_EXIT
    new_lock = tmp / lock_file
    named = Path(str((rebuild_report or {}).get("lock") or ""))
    if not new_lock.exists() and named.name.endswith(".lock.json") and named.parent == tmp:
        new_lock = named  # a route that names its lock by recipe (an int4 image bundle beside an int8 one)
    if proc.returncode != 0 or not new_lock.exists():
        print(f"FAIL rebuild: scripts/convert.py exit {proc.returncode} (output kept in {tmp})")
        result.update(verdict="FAIL", rebuild_dir=str(tmp))
        _write(args.json, result)
        return 1
    new = json.loads(new_lock.read_text())
    for part in ("source", "recipe"):
        if lock[part] != new[part]:
            print(f"NOTE: the rebuild's {part} differs from the lock's")
            result[f"{part}_differs"] = True

    for key in ("patch_sha256", "mrope_sha256"):
        if lock["recipe"].get(key) != new["recipe"].get(key):
            print(f"NOTE: recipe.{key} differs from the lock")
            result[f"{key}_differs"] = True

    artifact_family = {
        "diarization": "Pyannote",
        "image-segmentation": "SAM 3",
        "segmentation": "BEN3",
        "multimodal-embed": "Mistral Multimodal Embed",
        "document": {"Cactus-Compute/mirage": "Mirage", "PleIAs/Pleias-OCR": "Pleias-OCR"}.get(repo, "Nemotron Parse"),
        "mrt2-codec": "Magenta RealTime 2",
        "mrt3-codec": "Magenta RealTime 3",
        "image-tagger": "PixAI",
        "ocr-line-reader": "Waraqa",
        "ocr-detect-read": "OpenOCRv2",
        "voice-isolation": "Inworld Voice Isolator",
        "overtone": "Overtone",
        "forecast": "Chronos-3",
        "voxcpm2-tts": "VoxCPM2 TTS",
        "chotu-tts": "Chotu streaming TTS",
        "caramel-tts": "Caramel-2 TTS",
        "irodori-tts": "Irodori v5 Small TTS",
        "phonon-tts": "Gradium Phonon TTS",
        "kokoro-enroll": "INNO",
        "kokoro-tts": "Kokoro",
        "parler-tts": "Parler-TTS",
        "vieneu-tts": "VieNeu v3 Turbo",
    }.get(lock.get("task"))
    if lock.get("task") == "asr" and lock.get("kind") == "granite-nar":
        artifact_family = "Granite Speech NAR"
    if lock.get("task") == "asr" and lock.get("kind") == "haas_kda_tdt":
        artifact_family = "Haas KDA TDT"
    if lock.get("task") == "asr" and lock.get("kind") == "trelis-stream":
        artifact_family = "Trelis streaming ASR"
    if lock.get("kind") == "paddleocr_vl":
        artifact_family = None
    if lock.get("kind") == "unlimited-ocr":
        artifact_family = None
    if artifact_family:
        expected, rebuilt = lock["artifacts"], new["artifacts"]
        result["artifacts"] = {}
        for file in sorted(expected.keys() | rebuilt.keys()):
            pair = {"lock": expected.get(file), "rebuild": rebuilt.get(file)}
            result["artifacts"][file] = pair
            print(f"{file}: lock {pair['lock']}, rebuild {pair['rebuild']}")
        matches = expected == rebuilt
        if lock.get("task") == "ocr-line-reader":
            matches = matches and all(lock[k] == new[k] for k in ("reference", "recipe", "source"))
        if lock.get("kind") == "openocrv2":
            matches = matches and lock["source"] == new["source"] and lock["recipe"] == new["recipe"]
        summary = f"{len(expected)} {artifact_family} artifacts"
    else:
        a, b = lock["bundle"], new["bundle"]
        result["sha256"] = {"lock": a["sha256"], "rebuild": b["sha256"]}
        matches = a["sha256"] == b["sha256"]
        if lock.get("kind") == "inkling2_loop":
            matches = matches and new["source"] == lock["source"] and new["recipe"] == lock["recipe"]
        if lock.get("kind") == "curated-build":
            matches = (matches and a["size"] == b["size"] and a["file"] == b["file"]
                       and new.get("kind") == "curated-build"
                       and new["source"] == lock["source"] and new["recipe"] == lock["recipe"])
        summary = f"{a['file']} {a['size']:,} B sha256 {a['sha256']}"

    if matches:
        result["verdict"] = "MATCH"
        print(f"MATCH {summary} (rebuilt in {result['rebuild_seconds']} s)")
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            result["rebuild_dir"] = str(tmp)
        _write(args.json, result)
        return 0

    result["verdict"] = "DIFF"
    result["rebuild_dir"] = str(tmp)
    if artifact_family:
        print(f"DIFF {artifact_family} artifacts (rebuild kept in {tmp})")
        _write(args.json, result)
        return 1
    print(f"DIFF {a['file']}\n  lock    {a['sha256']} {a['size']:,} B\n"
          f"  rebuild {b['sha256']} {b['size']:,} B  ({tmp})")
    rows = []
    for i in range(max(len(a["sections"]), len(b["sections"]))):
        sa = a["sections"][i] if i < len(a["sections"]) else {}
        sb = b["sections"][i] if i < len(b["sections"]) else {}
        same = sa.get("sha256") == sb.get("sha256") and sa.get("type") == sb.get("type")
        rows.append({"index": i, "type": sa.get("type") or sb.get("type"), "same": same,
                     "lock": sa, "rebuild": sb})
        print(f"  section {i} {rows[-1]['type']:<22} {'SAME' if same else 'DIFF'}  "
              f"{sa.get('size')} -> {sb.get('size')}  "
              f"{(sa.get('sha256') or '')[:16]} {(sb.get('sha256') or '')[:16]}")
    result["sections"] = rows
    for k in ("uuid", "creation_timestamp"):
        va, vb = a["system_metadata"].get(k), b["system_metadata"].get(k)
        print(f"  system_metadata {k}: lock {va} | rebuild {vb}")
    result["system_metadata"] = {"lock": a["system_metadata"], "rebuild": b["system_metadata"]}
    _write(args.json, result)
    return 1


def _write(path, result):
    if path:
        Path(path).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
