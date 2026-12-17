"""Push only inputs and runtime files, then score the pulled JSONL on the host."""
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check import PHONE_CASES, edits, words
from host import NAMES


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(out, tmp, variant):
    report = json.loads((out / "convert_report.json").read_text())
    if report["status"] != "converted_pass" or report["decisions"]["route"] != "trelis_stream":
        raise ValueError("need a passing Trelis conversion")
    lock = json.loads((out / Path(report["lock"]).name).read_text())
    if lock["recipe"]["id"] != ("float32" if variant == "f32" else variant):
        raise ValueError("variant does not match the lock")
    kit = out / "phone"
    runner = Path(os.environ.get("TRELIS_RUNNER", kit / "runner"))
    library = Path(os.environ.get("TRELIS_RUNNER_LIBS", kit)) / "libLiteRt.so"
    for path, variable in ((runner, "TRELIS_RUNNER"), (library, "TRELIS_RUNNER_LIBS")):
        if os.environ.get(variable) == "" or not path.is_file():
            hint = f"check {variable}" if variable in os.environ else f"run {kit / 'build.sh'}"
            raise ValueError(f"missing {path} ({hint})")

    files, checksums, refs = {}, [], {}
    for name in [*(f"{n}.tflite" for n in NAMES), "tables.bin", "tokens.bin"]:
        path = out / name
        spec = lock["artifacts"][name]
        if path.stat().st_size != spec["size"] or digest(path) != spec["sha256"]:
            raise ValueError(f"wrong local size or SHA-256 for {name}")
        files[name] = path
        checksums.append(f"{spec['sha256']}  {name}\n")
    for key in PHONE_CASES:
        ref = json.loads((out / "check" / f"{key}.reference.json").read_text())
        with np.load(out / "check" / f"{key}.input.npz", allow_pickle=False) as data:
            pcm = data["pcm"]
        if (ref["id"] != key or pcm.dtype != "<i2" or pcm.shape != (ref["samples"],)
                or not len(pcm) or hashlib.sha256(pcm).hexdigest() != ref["pcm_sha256"]):
            raise ValueError(f"invalid reference or PCM for {key}")
        refs[key] = ref
        pcm.tofile(tmp / f"{key}.pcm")
    runtime = {"runner": runner, "libLiteRt.so": library,
               **{path.name: path for path in sorted(tmp.glob("*.pcm"))}}
    for name, path in runtime.items():
        checksums.append(f"{digest(path)}  {name}\n")
    files.update(runtime)
    manifest = tmp / "SHA256SUMS"
    manifest.write_text("".join(checksums))
    files[manifest.name] = manifest
    return files, refs


def compare(path, refs):
    images = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        ref = refs[key]
        seconds = row["wall_s"]
        if (key in images or row["samples"] != ref["samples"] or row["mode"] != "cpu4"
                or row["cpu_threads"] != 4 or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError(f"bad runner record for {key}")
        a, b = words(ref["transcript"]), words(row["transcript"])
        n = edits(a, b)
        images[key] = dict(passed=50 * n <= len(a), word_edits=n, words=len(a),
                           wer=n / len(a) if a else None, identical_token_ids=row["tokens"] == ref["tokens"],
                           seconds_per_audio_second=seconds * 16000 / ref["samples"])
    if images.keys() != refs.keys():
        raise ValueError("incomplete runner output")
    return images


def run(serial, out, backend, variant):
    if backend not in ("cpu", "gpu") or not serial or variant not in ("int8", "float32", "f32"):
        print("expected SERIAL OUT cpu int8 or float32", file=sys.stderr)
        return 1
    check = out / "check"
    dest = check / f"phone_{variant}_{backend}.json"
    result = dict(backend=backend, variant=variant, runner="not run", passed=False, images={})

    interrupted = defer_term = False

    def terminate(_signum, _frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            if not defer_term:
                raise InterruptedError("interrupted by SIGTERM")

    def adb(command, *args, finish_on_term=False):
        args = list(args)
        if windows_adb and command in ("push", "pull"):
            local = 0 if command == "push" else 1
            args[local] = subprocess.check_output(["wslpath", "-w", args[local]], text=True).rstrip("\r\n")
        return subprocess.run([adb_path, "-s", serial, command, *args], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, text=True, check=True,
                              start_new_session=finish_on_term, timeout=30 if finish_on_term else None).stdout

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        try:
            if backend == "gpu":
                raise ValueError("The check covers CPU only. GPU is unverified.")
            remote = os.environ.get("TRELIS_REMOTE_DIR", "/data/local/tmp/trelis-" + uuid.uuid4().hex)
            if not re.fullmatch(r"/data/local/tmp/[A-Za-z0-9_][A-Za-z0-9_.+-]*", remote):
                raise ValueError("TRELIS_REMOTE_DIR must be /data/local/tmp/ followed by one safe name")
            with TemporaryDirectory() as temp:
                tmp = Path(temp)
                files, refs = prepare(out, tmp, variant)
                adb_path = shutil.which("adb") or shutil.which("adb.exe")
                if adb_path is None:
                    raise ValueError("adb or adb.exe is required on PATH")
                windows_adb = Path(adb_path).name == "adb.exe"
                if adb("get-state").strip() != "device":
                    raise ValueError("missing device")
                created = False
                try:
                    # Finish mkdir before handling SIGTERM so ownership is known for cleanup.
                    defer_term = True
                    adb("shell", f"mkdir {remote}", finish_on_term=True)
                    created = True
                    defer_term = False
                    if interrupted:
                        raise InterruptedError("interrupted by SIGTERM")
                    for name, path in files.items():
                        adb("push", str(path.absolute()), f"{remote}/{name}")
                    adb("shell", f"cd {remote} && sha256sum -c SHA256SUMS && chmod 755 runner")
                    try:
                        adb("shell", f"cd {remote} && LD_LIBRARY_PATH=. ./runner cpu4 *.pcm > result.jsonl")
                        result["runner"] = "rc=0"
                    except subprocess.CalledProcessError as exc:
                        result["runner"] = f"rc={exc.returncode}"
                        raise
                    raw = tmp / "result.jsonl"
                    adb("pull", f"{remote}/result.jsonl", str(raw))
                    result["images"] = compare(raw, refs)
                finally:
                    defer_term = True
                    if created:
                        adb("shell", f"rm -rf {remote}", finish_on_term=True)
            result["passed"] = all(r["passed"] for r in result["images"].values())
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            result["error"] = str(exc)
        finally:
            defer_term = True
            if interrupted:
                result.update(passed=False, error="interrupted by SIGTERM")
            if "error" in result:
                print(result["error"], file=sys.stderr)
            if check.is_dir():
                dest.write_text(json.dumps(result, indent=2) + "\n")
                print(dest)
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: phone_check.sh SERIAL OUT BACKEND VARIANT")
    sys.exit(run(sys.argv[1], Path(sys.argv[2]).resolve(), *sys.argv[3:]))
