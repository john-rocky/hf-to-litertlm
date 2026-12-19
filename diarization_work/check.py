"""Measure both sequence layouts, then compare the deployable graphs end to end."""

import json
from concurrent.futures import ThreadPoolExecutor
import threading
import shutil
import time

import numpy as np

from diarization_work import audio, run
from diarization_work.decision import decide, LIMITS
from diarization_work.export import export
from diarization_work.score import compare, parse


class Workers:
    """One single-thread interpreter per worker, with independent LSTM state."""

    def __init__(self, path):
        self.path = path
        self.local = threading.local()

    def __call__(self, *values):
        if not hasattr(self.local, "graph"):
            self.local.graph = run.Graph(self.path)
        return self.local.graph(*values)

    def timed(self, wave):
        start = time.thread_time()
        y = self(wave)
        return y, (time.thread_time() - start) * 1000


def segment(root, cfg, out, precision, replay=None):
    target = out / "segmentation.tflite"
    trials = {}
    if replay:
        export(root / "segmentation.npz", target, cfg, precision, replay == "time_major")
        return replay, trials
    for layout in ("batch_major", "time_major"):
        path = root / (layout + ".tflite")
        export(root / "segmentation.npz", path, cfg, precision, layout == "time_major")
        graph = Workers(path)
        matches = frames = 0
        times, agreement = [], {}
        for name in audio.NAMES:
            windows = run.chunks(run.audio(root / (name + ".wav")), cfg)
            with ThreadPoolExecutor(7) as workers:
                outputs, elapsed = zip(*workers.map(graph.timed, windows))
            times.extend(elapsed)
            raw = np.stack(outputs)
            ref = np.load(root / (name + ".npy"))
            if raw.shape != ref.shape:
                raise ValueError(f"wrong shape {raw.shape}, expected {ref.shape}")
            same = (run.decode(raw, cfg) == run.decode(ref, cfg)).all(-1)
            agreement[name] = float(same.mean())
            matches += int(same.sum())
            frames += same.size
            np.save(root / (name + "." + layout + ".npy"), raw)
        passed = (
            min(agreement.values()) >= LIMITS["recording_frame_agreement"]
            and matches / frames >= LIMITS["frame_agreement"]
        )
        trials[layout] = dict(
            passed=passed,
            median_ms=float(np.median(times[1:])),
            frame_agreement=matches / frames,
            recordings=agreement,
            chunks=len(times),
        )
        print(precision, layout, trials[layout], flush=True)
    choice = min(trials, key=lambda k: (not trials[k]["passed"], trials[k]["median_ms"]))
    shutil.copyfile(root / (choice + ".tflite"), target)
    return choice, trials


def recording(root, check, cfg, name, layout, graph, tables):
    wave = run.audio(root / (name + ".wav"))
    raw = np.load(root / (name + "." + layout + ".npy"))
    expected = np.load(root / (name + ".npy"))
    reference, exclusive = json.loads((root / (name + ".json")).read_text())
    truth = parse((root / (name + ".rttm")).read_text())
    fixture = name == audio.VOICES[0]
    target = cmp = emb = None
    if graph is not None:
        windows = run.chunks(wave, cfg)
        masks = run.masks(run.decode(raw, cfg), cfg)
        original = run.masks(run.decode(expected, cfg), cfg)
        if not (root / (name + ".npz")).exists() and reference:
            raise ValueError("missing reference embeddings")
        if (root / (name + ".npz")).exists():
            with np.load(root / (name + ".npz")) as data:
                target = data["vectors"]
                if not np.array_equal(data["weights"], original):
                    raise ValueError("mask choice differs from pyannote.audio")
        window, mel = tables["window"], tables["mel"]

        def predict(x, oracle, prediction):
            fbank = run.fbank(x, window, mel)
            y = graph(fbank, oracle)
            z = y if np.array_equal(oracle, prediction) else graph(fbank, prediction)
            return y, z, fbank if fixture else None

        with ThreadPoolExecutor(7) as workers:
            cmp, emb, features = zip(*workers.map(predict, windows, original, masks))
        cmp, emb = np.stack(cmp), np.stack(emb)
        if target is None:
            target = np.empty((0, len(cfg["classes"]), 256), dtype="f")
            cmp = cmp[:0]
        if fixture:
            np.savez(
                check / (name + ".inputs.npz"), features=np.stack(features), weights=original, target=target
            )
    turns, second = run.finish(raw, emb, cfg, tables, len(wave) / 16000)
    if fixture:
        np.save(check / (name + ".reference.npy"), expected)
        shutil.copyfile(root / (name + ".wav"), check / (name + ".wav"))
    row = compare(name, cfg, raw, expected, turns, reference, truth, cmp, target)
    suffix = "exclusive" if cfg["pipeline"] else "local"
    row[suffix] = run.rttm(name, second)
    row["reference_" + suffix] = run.rttm(name, exclusive)
    for k in ("reference", "output", suffix, "reference_" + suffix, "truth"):
        (check / (name + "." + k + ".rttm")).write_text(row[k])
    row["seconds"] = len(wave) / 16000
    row["sha256"] = audio.digest(root / (name + ".wav"))
    return row


def evaluate(root, out, cfg, precision, replay=None):
    layout, trials = segment(root, cfg, out, precision, replay)
    graph = tables = None
    if cfg["pipeline"]:
        export(root / "embedding.npz", out / "embedding.tflite", cfg, precision)
        graph = run.Graph(out / "embedding.tflite")
        if any(len(t["shape"]) > 4 or -1 in t["shape_signature"] for t in graph.it.get_tensor_details()):
            raise ValueError("embedding requires static rank <= 4")
        graph = Workers(out / "embedding.tflite")
        tables = np.load(root / "tables.npz")
    if replay:
        return dict(layout=layout)
    check = out / "check"
    check.mkdir(exist_ok=True)
    rows = {}
    for name in audio.NAMES:
        row = rows[name] = recording(root, check, cfg, name, layout, graph, tables)
        print(precision, name, {k: v for k, v in row.items() if not isinstance(v, str)}, flush=True)
    decision = decide(rows, audio.NAMES, cfg["pipeline"], precision)
    result = dict(precision=precision, layout=layout, trials=trials, **decision)
    (check / "diarization_check.json").write_text(
        json.dumps(dict(**result, recordings=rows, collar=0, skip_overlap=False), indent=2, allow_nan=False)
    )
    return result
