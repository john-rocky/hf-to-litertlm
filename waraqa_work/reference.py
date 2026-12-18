"""Select and execute a self-contained float ONNX reader in the locked check environment."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

import numpy as np
import onnx
from onnx import TensorProto as T
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

from preprocess import prepare
from read_lines import decode, run
from score import normalized, summarize

WORK = Path(__file__).resolve().parent


def precision(path, spec, alphabet):
    model = onnx.load(path, load_external_data=False)
    meta = {p.key: p.value for p in model.metadata_props}
    h = spec["line_height"]
    if "alphabet" not in meta or "line_height" not in meta:
        return None
    if json.loads(meta["alphabet"]) != alphabet or int(meta["line_height"]) != h:
        return None
    if "max_width" in meta and "max_width" in spec and not spec.get("max_width_defaulted"):
        if int(meta["max_width"]) != spec["max_width"]:
            return None
    if "version" in meta and spec.get("version") is not None and meta["version"] != spec["version"]:
        return None
    graph = model.graph
    inputs = {arg.name: arg.type.tensor_type for arg in graph.input}
    if set(inputs) != {"image", "widths"}:
        return None
    image, widths = inputs["image"], inputs["widths"]
    dims = [d.dim_value for d in image.shape.dim]
    if (image.elem_type != T.FLOAT or len(dims) != 4 or dims[1:3] != [1, h]
            or dims[0] not in (0, 1) or dims[3] or widths.elem_type != T.INT64
            or len(widths.shape.dim) != 1 or {o.name for o in graph.output} != {"logprobs", "lengths"}):
        return None
    if any(t.data_type in (T.INT8, T.UINT8) or t.external_data for t in graph.initializer):
        return None
    types = {t.data_type for t in graph.initializer if len(t.dims) >= 2}
    if not types or not types <= {T.FLOAT, T.FLOAT16}:
        return None
    if any(n.op_type in ("MatMulInteger", "ConvInteger", "DynamicQuantizeLinear",
                         "QuantizeLinear", "DequantizeLinear") for n in graph.node):
        return None
    return "float16" if T.FLOAT16 in types else "float32"


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path.read_bytes(), options, providers=["CPUExecutionProvider"])


def select(snapshot, names, spec, alphabet):
    candidates = []
    for name in names:
        try:
            kind = precision(snapshot / name, spec, alphabet)
            if kind:
                candidates.append((kind != "float32", name, kind))
        except Exception as exc:
            print(f"Skipping {name}: {exc}")
    usable = []
    for _, name, kind in sorted(candidates):
        if usable and kind != usable[0][1]:
            break
        try:
            oracle = session(snapshot / name)
            shape = spec["signatures"]["long_line"]
            scores, lengths = oracle.run(["logprobs", "lengths"], {
                "image": np.zeros(shape, np.float32), "widths": np.array([shape[-1]], np.int64)})
            if scores.shape != (1, shape[-1] // 4, len(alphabet) + 1) or lengths.tolist() != [shape[-1] // 4]:
                continue
        except Exception as exc:
            print(f"Cannot load {name}: {exc}")
            continue
        usable.append((name, kind))
    if usable:
        stem = Path(spec.get("sources", {}).get("checkpoint", "")).stem
        matches = [pair for pair in usable if Path(pair[0]).stem == stem] or usable
        if len(matches) > 1:
            return dict(error="several matching ONNX readers: " + ", ".join(name for name, _ in matches))
        name, kind = matches[0]
        packages = {d.name: d.version for d in importlib.metadata.distributions()}
        return dict(onnx=name, precision=kind,
                    toolchain=dict(python=platform.python_version(), packages=dict(sorted(packages.items()))))
    return dict(error="no usable floating-point ONNX reader: none loaded, ran and passed the alphabet, height, width, version and shape checks")


def compare(snapshot, kit, spec, alphabet):
    check = kit / "check"
    check.mkdir()
    oracle = session(snapshot / spec["sources"]["onnx"])
    fixtures = json.loads((WORK / "lines.json").read_text())
    signatures, rows, extra, cases = {}, {}, {}, []

    def add(name, forced=None):
        item = fixtures[name]
        path = WORK / "lines" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"fixture digest mismatch: {name}")
        stem = path.stem
        signature, inputs = prepare(path, spec, forced)
        scores, lengths = oracle.run(["logprobs", "lengths"],
                                     dict(image=inputs["image"], widths=inputs["width"].astype(np.int64)))
        valid = (int(inputs["width"][0]) + 3) // 4
        if lengths.tolist() != [valid] or scores.shape != (1, inputs["image"].shape[-1] // 4, len(alphabet) + 1):
            raise ValueError(f"{name}: invalid reference shape or frame count")
        finite = bool(np.isfinite(scores).all())
        scores = scores[0, :valid]
        ids, text = decode(scores, alphabet) if finite else ([], "")
        row = dict(text=item["text"], signature=signature, width=int(inputs["width"][0]),
                   original=dict(ids=ids, text=text, finite=finite))
        cases.append((row, inputs, scores))
        if forced:
            row["stem"] = stem
            extra[signature] = row
        else:
            rows[stem] = row
            signatures[stem] = signature
            np.savez(check / f"{stem}.input.npz", **inputs)
            np.save(check / f"{stem}.reference.npy", scores)

    for name in fixtures:
        add(name)
    for key in spec["signatures"]:
        if key not in signatures.values():
            add(next(iter(fixtures)), key)

    def result(kind):
        summary = summarize(rows.values(), kind)
        if extra:
            # A second pass over a crop must never rescue a failing fixture suite.
            combined = summarize([*rows.values(), *extra.values()], kind)
            combined["passed"] &= summary["passed"]
            combined["fixtures"] = summary
            return combined
        return summary

    results = {"original": result("original")}
    reason = None
    if not results["original"]["passed"]:
        missing = sum(c not in alphabet for row in rows.values() for c in normalized(row["text"]))
        original = results["original"]
        reason = (f"the original does not read the check lines: {original['char_edits']} character edits, "
                  f"CER {original['cer']:.2%}. The alphabet cannot write {missing} normalized characters "
                  f"in the check lines. Finite scores: {original['finite']}")
    else:
        for kind in ("f32", "int8"):
            engine = Interpreter(model_path=str(kit / f"reader-{kind}.tflite"), num_threads=4)
            for row, inputs, ref in cases:
                try:
                    scores = run(engine, row["signature"], inputs, len(alphabet) + 1)
                except ValueError as exc:
                    row[kind] = dict(ids=[], text="", finite=False, error=str(exc), max_abs_error=None)
                    continue
                ids, text = decode(scores, alphabet)
                row[kind] = dict(ids=ids, text=text, finite=True,
                                 max_abs_error=float(np.abs(scores.astype(float) - ref).max()))
            results[kind] = result(kind)
        if not results["f32"]["passed"]:
            fp = results["f32"]
            reason = (f"float32 check failed: {fp['edits']} ID edits, max_abs_error {fp['max_abs_error']} "
                      f"(limit 1.0), finite scores: {fp['finite']}")
    return dict(signatures=signatures, results=results, images=rows, extra=extra, passed=reason is None, reason=reason)


if __name__ == "__main__":
    mode, root, source, *names = sys.argv[1:]
    kit = Path(root)
    spec = json.loads((kit / "reader.json").read_text())
    alphabet = json.loads((kit / "alphabet.json").read_text())
    if mode == "select":
        path, result = kit / "selection.json", select(Path(source), names, spec, alphabet)
    else:
        path, result = kit / "check/compare.json", compare(Path(source), kit, spec, alphabet)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
