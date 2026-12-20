"""Check the entire locked desk cohort on Android, for one variant and backend."""

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tinyasr_work import check, run
from tinyasr_work.decision import decide, identity, valid_ids, FAMILY, PINS
from tinyasr_work.route import RECIPE


def verified(source, target, expected):
    shutil.copyfile(source, target)
    if identity(target) != expected:
        raise ValueError(f"{source.name} differs from lock")
    return target


def prepare(out, scratch, variant, backend):
    runner = Path(os.environ["TINYASR_RUNNER"])
    libs = Path(os.environ["TINYASR_RUNNER_LIBS"])
    files = [libs / "libLiteRt.so"]
    if backend == "gpu":
        files.append(libs / "libLiteRtClGlAccelerator.so")
    if not shutil.which("adb") or not all(f.is_file() for f in [runner, *files]):
        raise ValueError("missing adb, runner or runtime libraries")
    report = json.loads((out / "convert_report.json").read_text())
    d = report["decisions"]
    if report["lock"] != "TinyASR.lock.json":
        raise ValueError("unexpected lock name")
    lock = json.loads((out / report["lock"]).read_text())
    plan = lock["recipe"]["export"]
    if (
        report["status"] != "converted_pass"
        or lock["kind"] != FAMILY
        or d["route"] != FAMILY
        or d["task"] != "asr"
        or lock["task"] != "asr"
        or report["check"]["pass"] is not True
        or not report["model"] == lock["source"]["repo"] == PINS["repo"]
        or not report["revision"] == lock["source"]["revision"] == PINS["revision"]
        or not d["pack"] == plan["pack"] == PINS["pack"]
        or not report["recipe"] == lock["recipe"]["id"] == RECIPE
        or not d["phone_graphs"] == plan["phone_graphs"] == {v: run.graphs(v) for v in run.VARIANTS}
        or report["artifacts"] != lock["artifacts"]
        or lock["gate"]["passed"] is not True
    ):
        raise ValueError("expected matching passed TinyASR conversion")

    def fixture(name):
        return verified(out / "check" / name, scratch / name, lock["checks"][name])

    data = json.loads(fixture("comparison.json").read_text())
    rows = data.pop("rows")
    if not data == lock["gate"] == report["gate"] == decide(rows):
        raise ValueError("inconsistent comparison")
    for name in run.graphs(variant):
        verified(out / name, scratch / name, lock["artifacts"][name])
    for i, row in enumerate(rows):
        check.read_input(fixture(f"clip{i}.bin"), row)
    return runner, files, rows


def runner_rc(text):
    lines = [line for line in text.split("\n") if "TinyASR runner rc=" in line]
    match = re.fullmatch(r"TinyASR runner rc=(0|[1-9][0-9]{0,2})\r?", lines[0]) if len(lines) == 1 else None
    if not match or int(match[1]) > 255:
        raise ValueError("missing, malformed or duplicate runner exit status")
    return int(match[1])


def metrics(text, backend, count):
    delegates, clips = {}, {}
    for line in text.splitlines():
        if line.startswith("TinyASR delegate"):
            _, _, name, device, n, total, parts = line.split()
            n, total, parts = map(int, (n, total, parts))
            if (
                device != backend
                or name in delegates
                or not 0 < parts <= n <= total
                or (backend == "gpu" and n != total)
            ):
                raise ValueError("invalid delegate measurements")
            delegates[name] = dict(backend=device, nodes=n, total=total, partitions=parts)
        if line.startswith("TinyASR invoke"):
            _, _, index, seconds, rss = line.split()
            seconds, rss = float(seconds), int(rss)
            if index in clips or not math.isfinite(seconds) or seconds <= 0 or rss <= 0:
                raise ValueError("invalid timing or peak RSS")
            clips[index] = dict(seconds=seconds, peak_rss_kib=rss)
    if set(delegates) != set(run.PARTS) or set(clips) != {str(i) for i in range(count)}:
        raise ValueError("missing or extra delegate or clip measurements")
    return dict(delegates=delegates, clips=clips)


def score(path, index, row):
    try:
        data = json.loads(path.read_text())
        ref = row["pytorch"]
        if (
            type(data["clip"]) is not int
            or data["clip"] != index
            or type(data["length"]) is not int
            or data["length"] != ref["length"]
            or not valid_ids(data["ids"], row["lang_id"], ref["length"])
        ):
            raise ValueError("invalid clip number, length or token ids")
        same = data["ids"] == ref["ids"]
        return dict(passed=same, ids=data["ids"], error=None if same else "different token ids")
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        return dict(passed=False, error=str(exc))


def status(exc):
    return f"rc={exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else str(exc)


def device(serial, remote, scratch, runner, libs, rows, variant, backend, dest):
    logs, errors = [], []
    transport = "rc=0"
    cleanup = runner_status = "not run"
    measurements = {}

    def adb(*args):
        proc = subprocess.run(
            ["adb", "-s", serial, *map(str, args)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        output = proc.stdout.decode("utf-8", errors="replace")
        logs.append(output)
        proc.check_returncode()
        return output

    created = False
    try:
        adb("shell", f"mkdir {remote}")
        created = True
        adb("push", runner, remote + "/run")
        adb("shell", f"chmod 755 {remote}/run")
        for lib in libs:
            adb("push", lib, remote + "/")
        for part, name in zip(run.PARTS, run.graphs(variant), strict=True):
            adb("push", scratch / name, f"{remote}/{part}.tflite")
        for i in range(len(rows)):
            adb("push", scratch / f"clip{i}.bin", remote + "/")
        cmd = (
            f"cd {remote} || exit 1; LD_LIBRARY_PATH={remote} timeout 900 ./run {backend} {remote} {len(rows)}; "
            'rc=$?; echo; echo "TinyASR runner rc=$rc"'
        )
        runner_status = "unknown"
        output = adb("shell", cmd)
        rc = runner_rc(output)
        runner_status = f"rc={rc}"
        if not rc:
            measurements = metrics(output, backend, len(rows))
            outputs = [f"clip{i}.json" for i in range(len(rows))]
            # Report a bad file on stdout so an adb failure remains distinguishable.
            missing = adb(
                "shell",
                f"cd {remote} || exit 1; for f in {' '.join(outputs)}; do "
                'if [ ! -f "$f" ] || [ ! -s "$f" ]; then echo "$f"; fi; done',
            ).strip()
            if missing:
                raise ValueError(f"missing or empty runner output: {missing}")
            for name in outputs:
                adb("pull", f"{remote}/{name}", scratch / name)
    except ValueError as exc:
        errors.append(str(exc))
    except (OSError, subprocess.CalledProcessError) as exc:
        transport = status(exc)
    finally:
        if created:
            try:
                adb("shell", f"rm -rf {remote}")
                cleanup = "rc=0"
            except (OSError, subprocess.CalledProcessError) as exc:
                cleanup = status(exc)
    log = dest.with_suffix(".log")
    try:
        log.write_text("\n".join(logs), encoding="utf-8")
    except OSError as exc:
        print(f"Cannot write phone log {log}: {exc}", file=sys.stderr)
        return 1
    images = {row["id"]: score(scratch / f"clip{i}.json", i, row) for i, row in enumerate(rows)}
    passed = (
        runner_status == transport == cleanup == "rc=0"
        and not errors
        and bool(images)
        and all(rec["passed"] for rec in images.values())
    )
    result = dict(
        passed=passed,
        runner=runner_status,
        transport=transport,
        cleanup=cleanup,
        backend=backend,
        variant=variant,
        images=images,
        measurements=measurements,
        error=", ".join(errors) or None,
    )
    try:
        check.save(dest, result)
    except OSError as exc:
        print(f"Cannot write phone verdict {dest}: {exc}", file=sys.stderr)
        return 1
    print("PASS" if passed else "FAIL", backend, variant, dest)
    return 0 if passed else 1


def main(serial, directory, backend, variant):
    if variant not in run.VARIANTS or backend not in ("cpu", "gpu"):
        return 2
    out = Path(directory).resolve()
    dest = out / "check" / f"phone_{variant}_{backend}.json"
    try:
        dest.unlink(missing_ok=True)
    except OSError as exc:
        print(f"Cannot remove stale phone verdict {dest}: {exc}", file=sys.stderr)
        return 2
    remote = os.environ.get("TINYASR_REMOTE_DIR", f"/data/local/tmp/tinyasr-{uuid.uuid4().hex}")
    if not serial or not re.fullmatch(r"/data/local/tmp/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", remote):
        print("Expected a serial and private scratch directory under /data/local/tmp", file=sys.stderr)
        return 2
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        try:
            runner, libs, rows = prepare(out, scratch, variant, backend)
        except (
            KeyError, TypeError, ValueError, AttributeError, IndexError, OSError, OverflowError, RecursionError
        ) as exc:
            print(f"Missing or invalid input: {exc}", file=sys.stderr)
            return 2
        return device(serial, remote, scratch, runner, libs, rows, variant, backend, dest)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]) if len(sys.argv) == 5 else 2)
