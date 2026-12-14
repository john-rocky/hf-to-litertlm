"""Check the serialized GPU operators and compare LiteRT CPU logits to the source."""
from collections import Counter
import hashlib
import json
from importlib.metadata import version
import mmap
from pathlib import Path
import argparse

from ai_edge_litert import _pywrap_analyzer_wrapper, schema_py_generated as fb
from ai_edge_litert.interpreter import Interpreter
import numpy as np


def inspect(path):
    names = {v: k for k, v in vars(fb.BuiltinOperator).items() if isinstance(v, int)}
    ops, weights = Counter(), Counter()
    float_filters = 0
    float_matrices = 0
    versions = {}
    high_rank, dynamic = [], []
    max_rank = 0
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = fb.Model.GetRootAsModel(buf, 0)
        for i in range(model.SubgraphsLength()):
            sg = model.Subgraphs(i)
            for j in range(sg.TensorsLength()):
                t = sg.Tensors(j)
                max_rank = max(max_rank, t.ShapeLength())
                if t.ShapeLength() > 4:
                    high_rank.append(t.Name().decode())
                if (not t.HasRank() or any(t.Shape(k) <= 0 for k in range(t.ShapeLength()))
                        or any(t.ShapeSignature(k) < 0 for k in range(t.ShapeSignatureLength()))):
                    dynamic.append(t.Name().decode())
            for j in range(sg.OperatorsLength()):
                op = sg.Operators(j)
                code = model.OperatorCodes(op.OpcodeIndex())
                name = names[max(code.DeprecatedBuiltinCode(), code.BuiltinCode())]
                ops[name] += 1
                versions.setdefault(name, set()).add(code.Version())
                if name in ("FULLY_CONNECTED", "CONV_2D"):
                    t = sg.Tensors(op.Inputs(1))
                    storage = model.Buffers(t.Buffer())
                    if name == "CONV_2D" and t.Type() == fb.TensorType.FLOAT32 and (storage.DataLength() or storage.Size()):
                        float_filters += 1
                    if name == "FULLY_CONNECTED" and t.Type() == fb.TensorType.FLOAT32 and (storage.DataLength() or storage.Size()):
                        float_matrices += 1
                    if t.Type() == fb.TensorType.INT8 and (storage.DataLength() or storage.Size()):
                        weights[name + "_direct_int8"] += 1
    analysis = _pywrap_analyzer_wrapper.ModelAnalyzer(str(path), True, True)
    warnings = [s.strip() for s in analysis.splitlines() if "WARNING" in s]
    gpu = ("looks compatible with GPU delegate" in analysis and not warnings and not high_rank
           and not dynamic and not {"GATHER_ND", "BROADCAST_TO", "CUSTOM"}.intersection(ops))
    return dict(runtime=version("ai-edge-litert"), ops=dict(sorted(ops.items())), max_rank=max_rank,
                high_rank=high_rank, dynamic=dynamic, float32_fc_weights=float_matrices,
                op_versions={k: sorted(v) for k, v in sorted(versions.items())}, analyzer_warnings=warnings, gpu_static_pass=gpu, direct_int8=dict(weights), float32_conv_filters=float_filters)


def agreement(source, actual):
    intersection = len(source & actual)
    union = len(source | actual)
    return dict(source_count=len(source), actual_count=len(actual), intersection=intersection,
                union=union, jaccard=intersection / union if union else 1.0)


def score(logits, ref, source_tags, cfg, limit):
    if logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("expected finite float32 logits")
    prob = np.exp(-np.logaddexp(0, -logits))
    if prob.shape != ref.shape or ref.dtype != np.float32 or not np.isfinite(ref).all():
        raise ValueError("invalid reference sigmoid vector")

    ref_top = set(np.argsort(-ref, kind="stable")[:20])
    overlap = len(ref_top.intersection(np.argsort(-prob, kind="stable")[:20]))
    source_pairs, actual_pairs = set(), set()
    categories = {}
    start = 0
    for category, count in cfg["tags_split"]:
        threshold = np.float32(cfg["category_best_threshold"][category])
        selected = np.flatnonzero(prob[start:start + count] > threshold)
        actual = {cfg["tags"][start + idx] for idx in selected}
        source = set(source_tags[category])
        result = categories[category] = agreement(source, actual)
        required = 1.0 if category == "rating" else 0.9
        result["passed"] = not source or result["jaccard"] >= required
        source_pairs.update((category, tag) for tag in source)
        actual_pairs.update((category, tag) for tag in actual)
        start += count

    overall = agreement(source_pairs, actual_pairs)
    difference = float(np.abs(prob - ref).max())
    passed = (overlap >= 18 and overall["jaccard"] >= 0.9 and difference <= limit
              and all(c["passed"] for c in categories.values()))
    return dict(**overall, top20_overlap=overlap, max_abs_sigmoid=difference,
                categories=categories, passed=passed)


def measure(path, cfg, check, threads, variant, lock):
    limit = {"f32": 1e-4, "int8": 0.05}[variant]
    expected = lock["artifacts"][f"tagger-{variant}.tflite"]["sha256"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name}: SHA-256 {digest} differs from the build's {expected} for {variant}")
    row = dict(bytes=path.stat().st_size, sha256=digest, max_abs_sigmoid_limit=limit, **inspect(path))
    if row["ops"].get("CONV_2D") != 200:
        raise ValueError("expected 200 convolution filters")
    if variant == "f32":
        if row["float32_conv_filters"] != 200 or row["direct_int8"]:
            raise ValueError("expected float32 convolution filters")
    else:
        if row["direct_int8"].get("CONV_2D_direct_int8") != 200:
            raise ValueError("expected direct int8 convolution filters")
        if row["op_versions"]["CONV_2D"] != [5]:
            raise ValueError("expected CONV_2D v5 for per-channel dynamic int8")
        if "DEQUANTIZE" in row["ops"]:
            raise ValueError("unexpected explicit weight dequantization")

    tag_sets = json.loads((check / "tags.json").read_text())
    fixtures = {p.stem for p in Path(__file__).with_name("fixtures").glob("*.png")}
    if not fixtures or set(tag_sets) != fixtures:
        raise ValueError("reference images must match the PixAI PNG fixtures")
    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    inp, = it.get_input_details()
    out, = it.get_output_details()
    if (tuple(inp["shape"]) != (1, 1008, 1008, 3) or tuple(out["shape"]) != (1, 30877)
            or inp["dtype"] != np.float32 or out["dtype"] != np.float32):
        raise ValueError("unexpected tagger interface")
    rows = row["images"] = {}
    for image, categories in tag_sets.items():
        ref = np.load(check / f"{image}.sigmoid.npy")
        with np.load(check / f"{image}.input.npz") as data:
            it.set_tensor(inp["index"], data["pixels"])
        it.invoke()
        rows[image] = score(it.get_tensor(out["index"])[0], ref, categories, cfg, limit)
        print(path.name, image, rows[image], flush=True)
    row["passed"] = row["gpu_static_pass"] and all(r["passed"] for r in rows.values())
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory containing config.json")
    parser.add_argument("check", type=Path, help="directory containing the source references")
    parser.add_argument("path", type=Path)
    parser.add_argument("threads", type=int)
    parser.add_argument("variant", choices=("f32", "int8"))
    parser.add_argument("lock", type=Path)
    args = parser.parse_args()
    row = measure(args.path, json.loads((args.model / "config.json").read_text()), args.check,
                  args.threads, args.variant, json.loads(args.lock.read_text()))
    args.path.with_suffix(".json").write_text(json.dumps(row, indent=2) + "\n")
    raise SystemExit(0 if row["passed"] else 1)
