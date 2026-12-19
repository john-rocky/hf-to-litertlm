"""Stage fixed desk fixtures, run each signature on the device, compare valid frames."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import BadZipFile

import numpy as np

if __package__:
    from . import run
else:
    import run

NAMES = [f"clip{i}" for i in range(5)]


def score(reference, got, transcript, vocab, p):
    if (reference.ndim != 2 or reference.shape != got.shape or not len(got)
            or not np.isfinite(reference).all() or not np.isfinite(got).all()):
        raise ValueError("invalid output")
    ids, spans = run.normalize(transcript, vocab, p)
    if not ids:
        raise ValueError("empty target")
    columns = sorted(set(ids) | {p["blank_id"]})

    def bounds(logits):
        x = logits - logits.max(1, keepdims=True)
        logp = x[:, columns] - np.log(np.exp(x).sum(1, keepdims=True))
        return run.align(logp, ids, spans, columns, p)[1]

    frames = float((reference.argmax(1) == got.argmax(1)).mean())
    boundaries = float((bounds(reference) == bounds(got)).mean())
    passed = frames >= .99 and boundaries >= .98
    return dict(passed=passed, error=None if passed else "agreement below threshold",
                frame_agreement=frames, boundary_agreement=boundaries)


def verified(source, target, identity):
    shutil.copyfile(source, target)
    with target.open("rb") as stream:
        if (target.stat().st_size != identity["size"]
                or hashlib.file_digest(stream, "sha256").hexdigest() != identity["sha256"]):
            raise ValueError(f"{source.name} differs from lock")
    return target


def prepare(out, scratch, variant, backend):
    runner = Path(os.environ["W2V_CTC_RUNNER"]).resolve()
    libs = Path(os.environ["W2V_CTC_RUNNER_LIBS"])
    files = [libs / "libLiteRt.so"]
    if backend == "gpu":
        files.append(libs / "libLiteRtClGlAccelerator.so")
    if not shutil.which("adb") or not all(f.is_file() for f in [runner, *files]):
        raise ValueError("missing adb, runner or runtime libraries")
    report = json.loads((out / "convert_report.json").read_text())
    d = report["decisions"]
    recipe = "float32" if variant == "f32" else variant
    lock = json.loads((out / Path(report["lock"]).name).read_text())
    if (d["route"] != "wav2vec2_ctc" or d["task"] != "asr" or report["status"] != "converted_pass"
            or lock["kind"] != d["route"] or lock["source"]["repo"] != report["model"]
            or lock["source"]["revision"] != report["revision"] or lock["recipe"]["id"] != recipe
            or report["recipe"] != recipe or lock["gate"]["passed"] is not True):
        raise ValueError("need a passed conversion of this variant")

    def artifact(file):
        return verified(out / file, scratch / file, lock["artifacts"][file])

    def fixture(file):
        return verified(out / "check" / file, scratch / file, lock["checks"][file])

    p = json.loads(artifact("params.json").read_text())
    vocab = json.loads(artifact("vocab.json").read_text())
    if d["phone_graphs"] != p["graphs"] or not p["graphs"] or p["vocab_size"] != len(vocab):
        raise ValueError("wrong phone graph list or vocabulary")
    for file in p["graphs"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.tflite", file):
            raise ValueError("invalid graph path")
        artifact(file)
    data = json.loads(fixture("comparison.json").read_text())
    rows = data.pop("rows")
    phone = data["reference"]["phone"]
    if (data != lock["gate"] or set(phone) != set(NAMES) or len(rows) < len(NAMES)
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("inconsistent desk comparison")
    waveforms = set()
    for name, row in zip(NAMES, rows):
        source = phone[name]
        n = row["samples"]
        valid = run.frame_count(min(n, p["window"]), p)
        if (row["kind"] != "speech" or row["id"] != source["id"] or not row["id"] or row.get("error")
                or not row["transcript"].strip() or row["frames"] != run.frame_count(n, p)
                or valid <= 0 or source["frames"] != valid):
            raise ValueError(f"invalid clip identity or frame count {name}")
        folder = scratch / name
        folder.mkdir()
        expected = run.inputs(np.zeros(min(n, p["window"]), np.float32), p)
        with np.load(fixture(f"{name}.input.npz")) as inputs:
            if set(inputs) != set(expected):
                raise ValueError("invalid input names")
            for key, value in inputs.items():
                if (value.dtype != np.float32 or value.shape != expected[key].shape or not np.isfinite(value).all()
                        or (key != "audio" and not np.array_equal(value, expected[key]))):
                    raise ValueError(f"invalid input {key}")
                if key == "audio":
                    digest = hashlib.sha256(value.tobytes()).hexdigest()
                    if digest != source["waveform_sha256"] or digest in waveforms or value[:, n:].any():
                        raise ValueError(f"changed or duplicate waveform {name}")
                    waveforms.add(digest)
                value.tofile(folder / (key + ".raw"))
        ref = np.load(fixture(f"{name}.reference.npy"), mmap_mode="r")
        if (ref.dtype != np.float32 or ref.shape != (valid, len(vocab)) or not np.isfinite(ref).all()
                or hashlib.sha256(ref.tobytes()).hexdigest() != source["logits_sha256"]):
            raise ValueError(f"invalid reference {name}")
    return runner, files, p, vocab, rows


def metrics(text):
    delegates = [dict(nodes=int(a), total=int(b), partitions=int(c), accelerator=d)
                 for a, b, c, d in re.findall(r"^CTC delegate (\d+) (\d+) (\d+) (\S[^\r\n]*)", text, re.M)]
    timing = re.search(r"^CTC invoke (\d+(?:\.\d+)?)?(?: (\d+))?\r?$", text, re.M)
    return dict(delegates=delegates, seconds=float(timing[1]) if timing and timing[1] else None,
                peak_rss_kib=int(timing[2]) if timing and timing[2] else None)


def main(serial, directory, backend, variant):
    out = Path(directory).resolve()
    check = out / "check"
    dest = check / f"phone_{variant}_{backend}.json"
    dest.unlink(missing_ok=True)
    remote = os.environ.get("W2V_CTC_REMOTE_DIR", f"/data/local/tmp/w2v-{os.getpid()}")
    if not re.fullmatch(r"(/[A-Za-z0-9_.-]+){2,}", remote) or any(x in (".", "..") for x in remote.split("/")):
        print("Expected an absolute private scratch directory", file=sys.stderr)
        return 2
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        try:
            runner, libs, p, vocab, rows = prepare(out, scratch, variant, backend)
        except (KeyError, TypeError, OSError, ValueError, IndexError, AttributeError, EOFError, BadZipFile) as exc:
            print(f"Missing or invalid input: {exc}", file=sys.stderr)
            return 2
        records, logs, errors = {}, [], []
        transport = "rc=0"
        cleanup = runner_status = "not run"
        completed = 0

        def adb(*args):
            proc = subprocess.run(["adb", "-s", serial, *map(str, args)], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            logs.append(proc.stdout)
            proc.check_returncode()
            return proc.stdout

        created = False
        try:
            adb("shell", f"mkdir {remote}")
            created = True
            adb("shell", f"mkdir {remote}/libs")
            adb("push", runner, remote + "/run")
            adb("shell", f"chmod 755 {remote}/run")
            for lib in libs:
                adb("push", lib, remote + "/libs/")
            for file in p["graphs"]:
                adb("push", scratch / file, remote + "/")
            for name in NAMES:
                adb("push", scratch / name, remote + "/")
                records[name] = {}
                for file in p["graphs"]:
                    cmd = (f"cd {remote} || exit 1; LD_LIBRARY_PATH={remote}/libs timeout 900 ./run {backend} "
                           f"{remote}/libs {file} {name} next.raw serving_default .raw; "
                           'rc=$?; echo; echo "CTC runner rc=$rc"')
                    start = time.monotonic()
                    # The remote shell reports the runner exit separately from adb's exit. Some adb
                    # wrappers deliver the phone's stderr after its stdout, so the marker is found
                    # on a line of its own anywhere in the output, and only once.
                    output = adb("shell", cmd)
                    status = re.findall(r"^CTC runner rc=(\d+)[ \t\r]*$", output, re.MULTILINE)
                    if len(status) != 1:
                        raise OSError("missing runner exit status")
                    rc = int(status[0])
                    records[name][file] = dict(metrics(output), rc=rc, wall_s=time.monotonic() - start)
                    if rc:
                        runner_status = f"rc={rc}"
                        break
                    missing = [k for k in ("delegates", "seconds", "peak_rss_kib") if not records[name][file][k]]
                    if missing:
                        errors.append(f"{name}/{file} missing {', '.join(missing)}")
                    completed += 1
                    runner_status = "rc=0" if completed == len(NAMES) * len(p["graphs"]) else "incomplete"
                    adb("shell", f"mv {remote}/next.raw {remote}/{name}/hidden.raw")
                if rc:
                    break
                adb("pull", f"{remote}/{name}/hidden.raw", scratch / (name + ".raw"))
        except (subprocess.CalledProcessError, OSError) as exc:
            transport = f"rc={exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        finally:
            if created:
                try:
                    adb("shell", f"rm -rf {remote}")
                    cleanup = "rc=0"
                except (subprocess.CalledProcessError, OSError) as exc:
                    cleanup = f"rc={exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        dest.with_suffix(".log").write_text("\n".join(logs))
        images = {}
        for name, row in zip(NAMES, rows):
            try:
                ref = np.load(scratch / f"{name}.reference.npy")
                got = np.fromfile(scratch / (name + ".raw"), np.float32)
                got = got.reshape(run.frame_count(p["window"], p), len(vocab))[:len(ref)]
                images[name] = score(ref, got, row["transcript"], vocab, p)
            except (OSError, ValueError, KeyError) as exc:
                images[name] = dict(passed=False, frame_agreement=None, boundary_agreement=None, error=str(exc))
        passed = (runner_status == transport == cleanup == "rc=0" and not errors
                  and all(v["passed"] for v in images.values()))
        result = dict(passed=passed, runner=runner_status, transport=transport, cleanup=cleanup,
                      backend=backend, variant=variant,
                      images=images, measurements=records, error=", ".join(errors) or None)
        dest.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
