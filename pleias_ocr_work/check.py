"""Compare independent pages, then replay every reference call with exactly the same tensors."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from .engine import Session, load


def score(reference, actual):
    # Levenshtein on Unicode code points. Strip equal ends only for the distance calculation.
    expected = len(reference.splitlines())
    observed = len(actual.splitlines())
    a, b = reference, actual
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    a, b = a[start:], b[start:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
    cer = row[-1] / max(1, len(reference))
    return dict(cer=cer, edits=row[-1], characters=len(reference), torch_lines=expected,
                litert_lines=observed, passed=cer <= 0.01 and expected == observed)


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError(f"output shapes differ: {a.shape} vs {b.shape}")
    # Accumulate in double precision, including for large CJK logits.
    a, b = a.ravel(), b.ravel()
    dot = lambda u, v: np.einsum("i,i->", u, v, dtype=np.float64)
    norm = np.sqrt(dot(a, a) * dot(b, b))
    error = float(np.max(np.abs(a - b)))
    cosine = float(dot(a, b) / norm) if norm else float(error == 0)
    if not np.isfinite([error, cosine]).all():
        raise ValueError("non-finite network output")
    return error, min(cosine, 1.0)


class Probe:
    def __init__(self, name, reference, folder, results):
        self.reference = reference
        self.lite = Session(folder, name, 4)
        self.stats = results[name] = dict(calls=0, max_abs=0., min_cosine=1., outputs=[])
        self.sample = None

    def __call__(self, *args):
        ref = self.reference(*args)
        actual = self.lite(*args)
        if self.lite.name == "rec_base" and self.sample is None:
            self.sample = tuple(a[:2].copy() for a in args)
        stats = self.stats
        stats["calls"] += 1
        if not stats["outputs"]:
            stats["outputs"] = [dict(max_abs=0., min_cosine=1.) for _ in ref]
        for x, y, output in zip(ref, actual, stats["outputs"], strict=True):
            error, cosine = compare(x, y)
            for row in (output, stats):
                row["max_abs"] = max(row["max_abs"], error)
                row["min_cosine"] = min(row["min_cosine"], cosine)
        return ref


def instrument(ocr, folder, results):
    def probe(name, obj, attr):
        setattr(obj, attr, Probe(name, getattr(obj, attr), folder, results))

    probe("det", ocr, "det")
    probe("orient2_page", ocr, "orient_page")
    probe("orient2_line", ocr, "orient_line")
    probe("route_v2_enc", ocr.router, "enc")
    probe("route_v2_page", ocr.router, "page_head")
    probe("math_enc", ocr.math_reader, "enc")
    probe("math_dec", ocr.math_reader, "dec")
    probe("rel2", ocr.layout, "sess")
    probe("linenet", ocr.linenet, "sess")
    rec = ocr.recognizer
    for k, v in rec.models.items():
        rec.models[k] = Probe("rec_" + k, v, folder, results)
    rec.hw_models["base"] = Probe("rec_hw_latin", rec.hw_models["base"], folder, results)


def check(source, folder, dest):
    import cv2

    cv2.setNumThreads(1)
    images = sorted((source / "samples").glob("*.jpg"))
    if len(images) != 8:
        raise ValueError("expected eight pinned pages")
    dest.mkdir(exist_ok=True)
    pages, metrics = {}, {}
    lite = load(folder)
    for path in images:
        start = time.perf_counter()
        text = lite.predict_file(path)["markdown"]
        ms = (time.perf_counter() - start) * 1000
        pages[path.name] = dict(litert_ms=round(ms, 2))
        (dest / f"{path.stem}.litert.md").write_text(text, encoding="utf-8")
        print(f"{path.name} {ms:.1f} ms", flush=True)
    del lite
    if "torch" in sys.modules:
        raise RuntimeError("the LiteRT pipeline imported torch")
    import torch
    from pleias_ocr.torch_engine import PleiasOCRTorch

    torch.set_num_threads(4)
    ref = PleiasOCRTorch(source / "torch", device="cpu")
    instrument(ref, folder, metrics)
    for path in images:
        text = ref.predict_file(path)["markdown"]
        (dest / f"{path.stem}.torch.md").write_text(text, encoding="utf-8")
        actual = (dest / f"{path.stem}.litert.md").read_bytes().decode()
        pages[path.name].update(score(text, actual))
        print(path.name, pages[path.name], flush=True)

    # No world-script or handwriting routes fire on the eight default runs.
    # Exercise them on real first-page data without affecting the page scores.
    rec = ref.recognizer
    for net in (rec.models["world"], rec.hw_models["base"]):
        if not net.stats["calls"]:
            net.stats["supplemental"] = "first two rec_base crops"
            net(*rec.models["base"].sample)
    if not metrics["linenet"]["calls"]:
        metrics["linenet"]["supplemental"] = images[0].name
        ref.linenet.detect_and_crop(cv2.imread(str(images[0]), cv2.IMREAD_GRAYSCALE), 1600)
    passed = (all(row["passed"] for row in pages.values()) and len(metrics) == 14
              and all(row["calls"] for row in metrics.values()))
    report = dict(passed=passed, threads=4, pages=pages, networks=metrics)
    (dest / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return passed


if __name__ == "__main__":
    sys.exit(0 if check(*map(Path, sys.argv[1:])) else 1)
