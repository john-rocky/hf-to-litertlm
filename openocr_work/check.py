"""Export, compare on the CPU and publish fixtures only for an accepted pair."""

import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import export_det
import export_rec
import numpy as np
import ocr
from ai_edge_litert.interpreter import Interpreter
from contract import PAGES, canvases, pages, save, within
from score import combined, errors, match, page_error, summary

THREADS = int(os.environ.get("OMP_NUM_THREADS", "4"))


def divisors(peaks):
    scales = {}
    for name, peak in peaks.items():
        if peak <= 16000:
            continue
        if not name.endswith(".downsample.norm"):
            raise ValueError(f"{name} square {peak} exceeds 16000 without an isolated projection")
        divisor = 2
        while peak / divisor**2 > 16000:
            divisor *= 2
        scales[name] = divisor
    return scales


def prove(source, rec, scales, examples):
    """Compare every output element on the fixed strips before rounding any weights."""
    with tempfile.TemporaryDirectory() as tmp:
        runners = []
        for i, factors in enumerate(({}, scales)):
            path = Path(tmp) / f"{i}.tflite"
            export_rec.export(source, path, rec, "fp32", factors)
            runners.append(Interpreter(model_path=str(path), num_threads=THREADS).get_signature_runner("ctc"))
        result = {}
        for stem, (inputs, _, meta) in examples.items():
            if meta["signature"] == "ctc":
                a, b = [ocr.run(r, inputs) for r in runners]
                result[stem] = float(np.abs(a - b).max())
                if not np.array_equal(a, b):
                    raise ValueError(f"{stem}: scaled float32 differs by {result[stem]}")
        return result


def compare(folder, cases, reference, accuracy_pages):
    engine = ocr.OCR(folder, THREADS)
    examples, results = {}, {}
    for profile in engine.config["shapes"]:
        rows = []
        candidates = [p["file"] for p in cases if reference[profile][p["file"]]["regions"]]
        chosen = "paragraph.png" if "paragraph.png" in candidates else next(iter(candidates), None)
        for page in cases:
            name = page["file"]
            rgb = ocr.H._read(PAGES / name, "rgb")
            ref = reference[profile][name]

            def detector(inputs, data, meta, profile=profile, name=name):
                if profile != "full" and name == chosen and meta["count"]:
                    examples["det_" + profile] = (
                        inputs,
                        data,
                        dict(meta, file="det.tflite", signature=profile, page=name),
                    )

            def strip(inputs, data, meta, name=name):
                i = sum(k.startswith("rec_") for k in examples)
                if i < 3:
                    examples[f"rec_{i}"] = (
                        inputs,
                        data,
                        dict(meta, file="rec.tflite", signature="ctc", page=name),
                    )

            regions = engine.detect(rgb, profile, detector)
            crops = ocr.crop(rgb, regions)
            own = ocr.crop(rgb, ref["regions"])
            original = [text for text, _ in engine.recognize(own, strip)]
            # Reuse inference only for byte-identical ordered crops.
            if len(crops) == len(own) and all(np.array_equal(a, b) for a, b in zip(crops, own)):
                lines = original
            else:
                lines = [text for text, _ in engine.recognize(crops)]
            row = dict(
                file=name,
                language=page["language"],
                matched=match(ref["regions"], regions),
                ref_boxes=len(ref["regions"]),
                lite_boxes=len(regions),
                exact=lines == ref["text"],
                same_crop=errors(ref["text"], original),
                truth=page_error(page, lines),
                reference_lines=ref["text"],
                converted_lines=lines,
                same_crop_lines=original,
            )
            rows.append(row)
            print(
                profile,
                name,
                row["matched"],
                row["ref_boxes"],
                row["lite_boxes"],
                row["same_crop"],
                row["exact"],
                row["truth"],
                flush=True,
            )
        stats = summary(rows, accuracy_pages)
        print(profile, stats, flush=True)
        results[profile] = dict(stats, rows=rows)
    return results, examples


def check(source, work, folder):
    det, rec = [json.loads((source / part / "config.json").read_text()) for part in ("det", "rec_ctc")]
    cases = pages()
    reference = json.loads((work / "reference.json").read_text())
    rows = [
        dict(
            file=p["file"],
            language=p["language"],
            **page_error(p, reference["pages"]["full"][p["file"]]["text"]),
        )
        for p in cases
    ]
    accuracy_pages = json.loads((work / "coverage.json").read_text())["pages"]
    truth = combined([r for r in rows if r["file"] in accuracy_pages])
    stats = dict(original_full=dict(truth, rows=rows), square_max=reference["square_max"], passed=False)
    print("original full", truth, flush=True)
    for profile in ("scene", "document"):
        if not any(p["regions"] for p in reference["pages"][profile].values()):
            return dict(stats, missing_example=True, reason=f"no original boxes for det_{profile}")
    if truth["edits"] * 10 > truth["chars"] * 3:
        return dict(stats, reason="the original does not read the check pages")
    scales = stats["divisors"] = divisors(reference["square_max"])
    print("RMS divisors", scales, flush=True)
    config = dict(
        shapes=canvases(det),
        strip=[64, 640],
        sources=json.loads((work / "source.json").read_text()),
        decode={k: det[k] for k in ("stride", "score_threshold", "nms_threshold", "max_candidates")},
        detector="float32",
        compute="float32",
        divisors=scales,
    )
    config["decode"]["min_box_side"] = det.get("min_box_side", 4)
    export_det.export(source / "det", folder, det, config["shapes"])
    save(folder / "characters.json", rec["characters"])
    for precision in ("fp16", "fp32"):
        config["recognizer"] = precision
        save(folder / "ocr.json", config)
        try:
            export_rec.export(source / "rec_ctc", folder / "rec.tflite", rec, precision, scales)
            results, examples = compare(folder, cases, reference["pages"], accuracy_pages)
        except FloatingPointError as exc:
            if precision != "fp16":
                raise
            stats["mixed_failure"] = dict(reason=str(exc))
            print(exc, "checking float32", flush=True)
            continue
        stats.update(signatures=results, precision=precision)
        if all(r["passed"] for r in results.values()) and within(results, truth):
            break
        if precision == "fp16":
            stats["mixed_failure"] = results
            print("mixed failed, checking float32", flush=True)
    for stem in ("det_scene", "det_document"):
        if stem not in examples:
            return dict(stats, missing_example=True, reason=f"no converted boxes on the selected {stem} page")
    if len(examples) != 5:
        return dict(stats, missing_example=True, reason="fewer than three strips with nonempty lines")
    if not all(r["passed"] for r in results.values()):
        return dict(stats, reason="page comparison failed")
    stats["fp32_max_abs_error"] = prove(source / "rec_ctc", rec, scales, examples)
    eligible = within(results, truth)
    if not eligible:
        return dict(stats, reason="no canvas within one CER point of the original")
    config["default"] = stats["default"] = eligible[0]
    save(folder / "ocr.json", config)
    check_dir = folder / "check"
    check_dir.mkdir()
    stats["examples"] = {}
    for stem, (inputs, data, meta) in examples.items():
        np.savez(check_dir / f"{stem}.input.npz", **inputs)
        np.save(check_dir / f"{stem}.reference.npy", data)
        stats["examples"][stem] = meta
    return dict(stats, passed=True)


if __name__ == "__main__":
    source, work, folder = map(Path, sys.argv[1:])
    save(
        work / "packages.json",
        dict(
            python=platform.python_version(),
            packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        ),
    )
    save(work / "metrics.json", check(source, work, folder))
