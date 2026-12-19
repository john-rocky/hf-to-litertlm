"""Run every window of one pinned conversation and score the pulled outputs."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diarization_work import audio, run
from diarization_work.decision import decide
from diarization_work.score import compare, parse

NAME = audio.VOICES[0]


def score(check, cfg, raw, expected, wave, cmp, emb, target, variant, backend):
    tables = np.load(check.parent / "tables.npz") if cfg["pipeline"] else None
    turns, second = run.finish(raw, emb, cfg, tables, len(wave) / 16000)
    reference = parse((check / f"{NAME}.reference.rttm").read_text())
    truth = parse((check / f"{NAME}.truth.rttm").read_text())
    row = compare(NAME, cfg, raw, expected, turns, reference, truth, cmp, target)
    decision = decide({NAME: row}, [NAME], cfg["pipeline"], variant, backend == "gpu")
    row.update(
        passed=decision["passed"],
        error=None if decision["passed"] else decision["reason"],
        rules=decision["rules"],
        secondary=run.rttm(NAME, second),
    )
    return row


def main(serial, out, backend, variant):
    check = out / "check"
    result = check / f"phone_{variant}_{backend}.json"
    result.unlink(missing_ok=True)
    report = json.loads((out / "convert_report.json").read_text())
    d = report["decisions"]
    if (
        report["status"] != "converted_pass"
        or d.get("route") != "pyannote_diarization"
        or d["precision"] != variant
        or not shutil.which("adb")
    ):
        raise FileNotFoundError("need adb and a passed conversion for this variant")
    lock = json.loads((out / Path(report["lock"]).name).read_text())
    if lock["task"] != "diarization" or lock["recipe"]["id"] != variant:
        raise ValueError("wrong conversion lock")

    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        (tmp / "check").mkdir()

        def snapshot(name, entries):
            # Hash the private copy. Never reopen the source after verification.
            path = tmp / name
            shutil.copyfile(out / name, path)
            entry = entries[name]
            if path.stat().st_size != entry["size"] or audio.digest(path) != entry["sha256"]:
                raise ValueError("input differs from lock: " + name)
            return path

        cfg = json.loads(snapshot("parameters.json", lock["artifacts"]).read_text())
        graphs = ["segmentation.tflite"] + (["embedding.tflite"] if cfg["pipeline"] else [])
        if d.get("phone_graphs") != graphs:
            raise ValueError("wrong phone graph list")
        for name in graphs:
            snapshot(name, lock["artifacts"])
        if cfg["pipeline"]:
            snapshot("tables.npz", lock["artifacts"])
        for name in audio.phone_files(cfg["pipeline"]):
            snapshot(name, lock["phone_inputs"])
        return measure(serial, tmp, graphs, cfg, backend, variant, result)


def measure(serial, tmp, graphs, cfg, backend, variant, result):
    check = tmp / "check"
    runner = Path(os.getenv("DIARIZATION_RUNNER", ""))
    libs = Path(os.getenv("DIARIZATION_RUNNER_LIBS", ""))
    remote = os.getenv("DIARIZATION_REMOTE_DIR", f"/data/local/tmp/diarization-{os.getpid()}")
    if not re.fullmatch("/data/local/tmp/[A-Za-z0-9_-][A-Za-z0-9_.-]*", remote):
        print("Invalid remote directory", file=sys.stderr)
        return 2
    libraries = [libs / "libLiteRt.so"]
    linux_vm = libs / "_pywrap_tensorflow_interpreter_wrapper.so"
    if linux_vm.is_file():
        libraries.append(linux_vm)
    if backend == "gpu" and cfg["pipeline"]:
        libraries.append(libs / "libLiteRtClGlAccelerator.so")
    for f in [runner, *libraries]:
        if not f.is_file():
            raise FileNotFoundError(str(f))
    wave = run.audio(check / (NAME + ".wav"))
    expected = np.load(check / (NAME + ".reference.npy"))
    if len(wave) < 60 * 16000:
        raise FileNotFoundError("incomplete recording")
    if cfg["pipeline"]:
        with np.load(check / (NAME + ".inputs.npz")) as z:
            features, weights, target = z["features"], z["weights"], z["target"]
    record = dict(passed=False, error=None, frame_agreement=None, embedding_cosine=None, der=None)
    summary = dict(
        passed=False,
        runner="not run",
        backend=backend,
        variant=variant,
        images={NAME: record},
        measurements={},
    )
    log = result.with_suffix(".log")

    def adb(*args, invocation=False):
        process = subprocess.run(
            ["adb", "-s", serial, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if invocation:
            summary["runner"] = f"rc={process.returncode}"
        with log.open("a") as stream:
            stream.write(process.stdout)
        process.check_returncode()
        return process.stdout

    def execute(stage, device, inputs):
        with (tmp / "input.bin").open("wb") as stream:
            for batch in zip(*inputs, strict=True):
                for value in batch:
                    value.astype("<f4", copy=False).tofile(stream)
        adb("push", tmp / "input.bin", remote + "/input.bin")
        nodes = 0
        if stage == "segmentation":
            from ai_edge_litert import schema_py_generated as fb

            model = fb.Model.GetRootAsModel((tmp / "segmentation.tflite").read_bytes(), 0)
            nodes = model.Subgraphs(0).OperatorsLength()
        output = adb(
            "shell",
            f"cd {remote} && LD_LIBRARY_PATH={remote} ./runner {device} {remote} "
            f"{stage}.tflite input.bin output.bin {nodes}",
            invocation=True,
        )
        metrics = {
            k: float(v)
            for k, v in re.findall(
                r"(cpu_nodes|nodes|delegated|calls|median_ms|peak_kib)=([0-9.e+-]+)", output
            )
        }
        if metrics["calls"] != len(inputs[0]):
            raise ValueError("incomplete phone output")
        if stage == "embedding":
            metrics["ms_per_embedding"] = metrics["median_ms"] / len(cfg["classes"])
        summary["measurements"][stage] = metrics
        print(stage, device, metrics, flush=True)
        adb("pull", remote + "/output.bin", tmp / "output.bin")
        return np.fromfile(tmp / "output.bin", "<f4")

    log.write_text("")
    created = False
    try:
        adb("shell", "mkdir " + remote)
        created = True
        adb("push", runner, remote + "/runner")
        adb("shell", "chmod 755 " + remote + "/runner")
        for path in [*libraries, *(tmp / g for g in graphs)]:
            adb("push", path, remote + "/" + path.name)
        raw = execute("segmentation", "cpu", [run.chunks(wave, cfg)]).reshape(expected.shape)
        cmp = emb = target_data = None
        if cfg["pipeline"]:
            actual = run.masks(run.decode(raw, cfg), cfg)
            changed = np.any(actual != weights, axis=(1, 2))
            inputs = (
                np.concatenate([features, features[changed]]),
                np.concatenate([weights, actual[changed]]),
            )
            vectors = execute("embedding", backend, inputs).reshape(-1, *target.shape[1:])
            cmp = vectors[: len(weights)]
            emb = cmp.copy()
            emb[changed] = vectors[len(weights) :]
            target_data = target
        record.update(score(check, cfg, raw, expected, wave, cmp, emb, target_data, variant, backend))
        summary["passed"] = record["passed"]
    except Exception as exc:
        record["error"] = str(exc)
    finally:
        if created:
            try:
                adb("shell", "rm -rf " + remote)
            except subprocess.CalledProcessError:
                record.update(passed=False, error="remote cleanup failed")
                summary["passed"] = False
    result.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("PASS" if summary["passed"] else "FAIL", backend, variant, record["error"] or NAME)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:]))
    except (OSError, KeyError, ValueError) as exc:
        print("Missing or invalid input:", exc, file=sys.stderr)
        sys.exit(2)
