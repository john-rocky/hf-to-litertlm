"""Run one 10 s bucket and compare ten fixed predictions with the desk run."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]


def score(references, records, decode, rc):
    from paired_asr import edits

    images = {}
    actual = [r for r in records if "clip" in r]
    for i, (name, ref) in enumerate(references.items()):
        predictions = [r for r in actual if r["clip"] == i]
        ids = predictions[0].get("ids") if len(predictions) == 1 else None
        valid = isinstance(ids, list) and all(type(k) is int and 0 <= k < 3072 for k in ids)
        same = valid and ids == ref
        error = None if same else "different token ids" if valid else "missing or invalid prediction"
        images[name] = dict(passed=same, error=error, equal_ids=same,
                            character_edits=edits(decode(ref), decode(ids)) if valid else None,
                            ms=predictions[0].get("ms") if valid else None, ids=ids)
    matches = sum(r["passed"] for r in images.values())
    passed = (rc == 0 and len(images) == len(actual) == 10 and matches >= 9
              and all(r["ms"] is not None for r in images.values()))
    return dict(passed=passed, images=images, matches=matches, runner=f"rc={rc}")


def prepare(out, variant, scratch):
    import numpy as np
    from haas_work.transcribe import Text

    report = json.loads((out / "convert_report.json").read_text())
    choices = report["decisions"]
    if (report["status"] != "converted_pass" or report["recipe"] != variant
            or choices["task"] != "asr" or choices["route"] != "haas_kda_tdt"):
        raise ValueError("expected a passed Haas conversion of the selected variant")
    graphs = ["mel10_f32.tflite", f"encoder10_{variant}.tflite", f"decoder_{variant}.tflite"]
    if choices["phone_graphs"] != graphs:
        raise ValueError("wrong phone graph list")
    lock = json.loads((out / Path(report["lock"]).name).read_text())
    for name in graphs + ["tokenizer.model"]:
        with (out / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != lock["artifacts"][name]["sha256"]:
                raise ValueError(f"{name} differs from lock")
    check = out / "check"
    comparison = (check / "comparison.json").read_bytes()
    digest = hashlib.sha256(comparison).hexdigest()
    if digest != lock["gate"]["comparison_sha256"] or digest != report["gate"]["comparison_sha256"]:
        raise ValueError("comparison.json differs from conversion")
    plan = json.loads(comparison)
    names = plan["phone"]
    if len(set(names)) != 10 or len(names) != 10:
        raise ValueError("expected ten phone clips")
    mode = choices["modes"][0]
    rows = plan["comparisons"][f"{variant}/{mode}"]["rows"]
    clips = {c["id"]: c["pcm_sha256"] for c in plan["clips"]}
    predictions = {r["id"]: r["litert_ids"] for r in rows}
    if len(clips) != len(plan["clips"]) or len(predictions) != len(rows):
        raise ValueError("duplicate clip in desk comparison")
    if len({clips[name] for name in names}) != len(names):
        raise ValueError("duplicate phone waveform")
    references = {}
    for i, name in enumerate(names):
        if not re.fullmatch("[0-9]+", name):
            raise ValueError("invalid clip name")
        audio = np.load(check / f"{name}.input.npy", allow_pickle=False)
        if (audio.ndim != 1 or audio.dtype != np.float32 or not 320 <= len(audio) <= 160000
                or not np.isfinite(audio).all()):
            raise ValueError(f"invalid waveform {name}")
        if hashlib.sha256(audio.tobytes()).hexdigest() != clips[name]:
            raise ValueError(f"waveform {name} differs from desk comparison")
        ref = np.load(check / f"{name}.reference.npy", allow_pickle=False)
        if ref.ndim != 1 or ref.dtype.kind not in "iu" or ref.tolist() != predictions[name]:
            raise ValueError(f"reference {name} differs from {variant}/{mode} desk comparison")
        audio.tofile(scratch / f"{i}.f32")
        references[name] = predictions[name]
    return graphs, references, Text(str(out / "tokenizer.model"))


def run(serial, out, backend, variant):
    if not serial or not out.is_dir() or backend not in ("cpu", "gpu") or variant not in ("fp16", "int8"):
        raise ValueError("expected SERIAL OUT_DIR cpu|gpu fp16|int8")
    target = out / "check" / f"phone_{variant}_{backend}.json"
    target.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        return check_phone(serial, out, backend, variant, Path(tmp), target)


def check_phone(serial, out, backend, variant, scratch, target):
    runner = Path(os.environ["HAAS_RUNNER"])
    libraries = Path(os.environ["HAAS_RUNNER_LIBS"])
    remote = os.environ.get("HAAS_REMOTE_DIR", f"/data/local/tmp/haas-{os.getpid()}")
    if not re.fullmatch(r"/data/local/tmp/[A-Za-z0-9_-][A-Za-z0-9_.-]*", remote):
        raise ValueError("use a dedicated folder under /data/local/tmp")
    libs = [libraries / "libLiteRt.so"]
    if backend == "gpu":
        libs.append(libraries / "libLiteRtClGlAccelerator.so")
    for f in [runner, *libs]:
        if not f.is_file():
            raise FileNotFoundError(f)
    if not shutil.which("adb"):
        raise FileNotFoundError("adb")
    graphs, references, decode = prepare(out, variant, scratch)
    log = target.with_suffix(".log")
    records, rc, cleanup = [], 1, False
    with log.open("w") as stream:
        def device(*args):
            result = subprocess.run(["adb", "-s", serial, *args], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            print(result.stdout, file=stream, flush=True)
            result.check_returncode()
            return result.stdout
        created = False
        try:
            # Only remove a directory that this invocation created.
            device("shell", f"mkdir {remote}")
            created = True
            device("push", str(runner), remote + "/runner")
            for lib in libs:
                device("push", str(lib), remote + "/")
            for name, role in zip(graphs, ("mel", "encoder", "decoder"), strict=True):
                device("push", str(out / name), remote + "/" + role + ".tflite")
            for f in sorted(scratch.glob("*.f32")):
                device("push", str(f), remote + "/")
            stdout = device("shell", f"cd {remote} && chmod 755 runner && "
                            f"LD_LIBRARY_PATH={remote} timeout 900 ./runner {backend} {remote}")
            rc = 0
            records = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
        except (subprocess.CalledProcessError, ValueError) as exc:
            rc = getattr(exc, "returncode", rc)
            print(exc, file=stream)
        finally:
            if created:
                try:
                    device("shell", "rm -rf " + remote)
                    cleanup = True
                except subprocess.CalledProcessError:
                    print("remote cleanup failed", file=stream)
    result = score(references, records, decode, rc)
    delegates = [r for r in records if "model" in r]
    peak = next((r["peak_kib"] for r in records if "peak_kib" in r), None)
    result.update(backend=backend, variant=variant, delegation=delegates, peak_kib=peak, cleaned=cleanup)
    result["passed"] &= bool(cleanup and peak and len(delegates) == 3)
    target.write_text(json.dumps(result, indent=2) + "\n")
    for item in delegates:
        print(json.dumps(item))
    for name, row in result["images"].items():
        print(name, row["ms"], "ms", row["error"] or "equal")
    print("peak KiB", peak)
    print("PASS" if result["passed"] else "FAIL", backend, variant, f"{result['matches']}/10")
    return int(not result["passed"])


if __name__ == "__main__":
    try:
        serial, folder, backend, variant = sys.argv[1:]
        sys.exit(run(serial, Path(folder).resolve(), backend, variant))
    except (OSError, KeyError, IndexError, ValueError, TypeError, ImportError, EOFError) as exc:
        print(f"FAIL input: {exc}", file=sys.stderr)
        sys.exit(2)
