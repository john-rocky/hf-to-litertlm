#!/usr/bin/env python3
"""Report shapes from the public edge-compat tables that match a LiteRT-LM bundle."""

import argparse
import json
import mmap
import os
import sys
import tarfile
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

TABLE_COMMIT = "719c67f031635996dfc368a6f47ca928d989d660"
ARCHIVE = f"https://codeload.github.com/john-rocky/edge-compat/tar.gz/{TABLE_COMMIT}"
LABELS = {
    "gpu_mldrift_android": "Android ML Drift GPU (OpenCL)",
    "gpu_mldrift": "ML Drift GPU (OpenCL)",
    "gpu_metal_mac": "Mac Metal GPU",
    "gpu_webgpu_mac": "Mac WebGPU on Metal (LiteRT-LM)",
    "cpu_xnnpack": "XNNPACK CPU",
    "npu_qnn_htp_android": "Qualcomm QNN HTP (Android NPU target)",
    "gpu_metal_ios": "iOS Metal GPU",
    "wasm_xnnpack": "Browser WebAssembly (XNNPACK)",
    "webgpu_mac": "Mac CompiledModel GPU (Metal)",
    "webgpu_mldrift": "Browser WebGPU (ML Drift)",
}
STATUSES = ("delegated", "partial", "fallback", "crash", "incorrect", "unknown")
PROBLEMS = {"fallback": "failed delegation", "crash": "crashed", "incorrect": "gave wrong results"}


def cached_tables():
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "edge-compat"
    target = cache / TABLE_COMMIT
    if target.is_dir():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    # Publish both directories together, only after the archive is fully read.
    with TemporaryDirectory(dir=cache) as tmp:
        data = Path(tmp) / "data"
        with urlopen(ARCHIVE, timeout=15) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                parts = Path(member.name).parts
                if (len(parts) == 4 and parts[:2] == (f"edge-compat-{TABLE_COMMIT}", "data")
                        and parts[2] in ("matrix", "transforms") and member.isfile()
                        and parts[3].endswith(".json")):
                    dest = data / parts[2] / parts[3]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tar.extractfile(member).read())
        for directory in ("matrix", "transforms"):
            if not any((data / directory).glob("*.json")):
                raise ValueError(f"missing {directory} in table archive")
        try:
            data.rename(target)
        except OSError:
            if not target.is_dir():  # Another process may have published the same pin.
                raise
    return target


def version_key(snapshot):
    from packaging.version import InvalidVersion, Version

    try:
        return (1, Version(snapshot["litert_version"]))
    except InvalidVersion:
        # Include unnumbered builds as a baseline. Numbered releases win collisions.
        return (0, snapshot["generated_at"], snapshot["litert_version"])


def merged_matrix(snapshots):
    from litert_compat.matrix.canonical import signature
    from litert_compat.matrix.query import Matrix

    snapshots = sorted(snapshots, key=version_key)
    rows = {signature(r): r for snap in snapshots for r in snap["entries"]}
    return Matrix({**snapshots[-1], "entries": [r for r in rows.values() if r["status"] not in PROBLEMS]})


def read_models(bundle):
    from litert_compat.parser.litertlm import TFLITE_MODEL, parse_litertlm
    from compat_graph import read_graphs

    models = []
    with bundle.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        for section in parse_litertlm(mapped).sections:
            if section.data_type == TFLITE_MODEL:
                with memoryview(mapped)[section.begin:section.end] as payload:
                    models.extend((section, *graph) for graph in read_graphs(payload))
    if not models:
        raise ValueError("bundle contains no TFLiteModel sections")
    return models


def android_int64_finding(models):
    """One bundle-level prediction, independent of measured per-node table counts."""
    for section, graph, signature, operations in models:
        for op in operations:
            if any(t.dtype == "int64" for t in (*op.inputs, *op.outputs)):
                runtime = "LiteRT-LM 0.19.0 Android OpenCL (full delegation)"
                source = "ERNIE-4.5-0.3B-PT, Granite-3.0-1B-A400M int4 and Olala int8"
                return {
                    "op": op.node.custom_code or op.node.op, "status": "fallback",
                    "condition": "INT64 input or output", "conditions": "phone GPU engine creation predicted to fail",
                    "provenance": "prediction", "source": source, "runtime": runtime,
                    "evidence": {"source_model": source, "litert_version": runtime},
                    "row_version": None, "constraints": {}, "row_dtypes": ["int64"],
                    "section": section.index, "model_type": section.model_type,
                    "subgraph": graph.index, "signature": signature, "node": op.node.index,
                    "inputs": [t.describe() for t in op.inputs], "outputs": [t.describe() for t in op.outputs],
                    "dtypes": sorted({t.dtype for t in op.outputs}), "transform_ids": [],
                }
    return None


def lint_backend(models, snapshots, transforms):
    from compat_evidence import measurement
    from compat_shapes import failure_rule
    from litert_compat.lint.classify import node_signature
    from litert_compat.matrix.query import MatrixLookupTieError

    matrix = merged_matrix(snapshots)
    counts = dict.fromkeys(STATUSES, 0)
    rules = defaultdict(list)
    unchecked, findings, other_runtime_matches = [], [], []
    groups, conflicts = defaultdict(set), Counter()
    unknown_ops, transform_ids = set(), set()
    versions = []
    for snapshot in sorted(snapshots, key=version_key):
        version = snapshot["litert_version"]
        versions.append(version)
        for row in snapshot["entries"]:
            if row["status"] not in PROBLEMS:
                continue
            match, condition = failure_rule(matrix.backend, version, row)
            record = {k: row.get(k) for k in ("op", "status", "conditions", "provenance", "evidence")}
            record.update(row_version=version, condition=condition, constraints=row.get("constraints", {}),
                          row_dtypes=row.get("dtypes", []))
            if match is None:
                unchecked.append(record)
            else:
                source, runtime, measured_in_lm = measurement(matrix.backend, row)
                record.update(source=source, runtime=runtime)
                matches = findings if measured_in_lm else other_runtime_matches
                rules[row["op"]].append((match, record, matches))

    for section, graph, _, operations in models:
        for operation in operations:
            node = operation.node
            statuses = set()
            if not node.custom_code:
                for predicate, row, matches in rules[node.op]:
                    if not predicate(operation):
                        continue
                    statuses.add(row["status"])
                    ids = transforms.get(node.op, [])
                    transform_ids.update(ids)
                    matches.append({**row, "section": section.index, "model_type": section.model_type,
                                     "subgraph": graph.index, "node": node.index,
                                     "inputs": [t.describe() for t in operation.inputs],
                                     "outputs": [t.describe() for t in operation.outputs],
                                     "dtypes": sorted({t.dtype for t in operation.outputs}), "transform_ids": ids})
                    group = (node.op, row["condition"], row["status"], row["source"], row["runtime"])
                    groups[group].add((section.index, graph.index, node.index))
            status = "unknown"
            if len(statuses) > 1:
                conflicts[node.op] += 1
            elif statuses:
                status, = statuses
            elif not node.custom_code:
                dtypes, meta = node_signature(graph, node)
                roles = {f"operand_{letter}": "constant" if t.constant else "activation"
                         for letter, t in zip("abcd", operation.inputs) if t.constant or t.runtime}
                try:
                    status = matrix.lookup(node.op, dtypes=dtypes, shape_meta=meta, operand_meta=roles).status
                except MatrixLookupTieError:
                    conflicts[node.op] += 1
            counts[status] += 1
            if status == "unknown":
                unknown_ops.add(node.custom_code or node.op)

    report = {
        "versions": versions, "counts": counts, "findings": findings, "unknown_ops": sorted(unknown_ops),
        "other_runtime_matches": other_runtime_matches, "measured on another shape: not checked": unchecked,
        "transform_ids": sorted(transform_ids), "conflicting_nodes_by_op": dict(conflicts),
    }
    label = LABELS.get(matrix.backend, matrix.backend)
    parts = []
    for (op, condition, status, source, runtime), hits in sorted(groups.items()):
        subject = "node has" if len(hits) == 1 else "nodes have"
        parts.append(f"{len(hits):,} {op} {subject} the shape ({condition}) that {PROBLEMS[status]} "
                     f"in {source} on {runtime}; this bundle was not run there by this check.")
    if not parts:
        parts.append(f"no node matches a known failure shape of the table (table up to {matrix.litert_version}).")
    return report, f"{label}: " + " ".join(parts)


def check(bundle, tables):
    from litert_compat.matrix.query import Matrix

    if version("edge-compat") != "0.1.0":
        raise ValueError("install the compat dependency group (edge-compat==0.1.0)")
    data = tables if tables is not None else cached_tables()
    families = defaultdict(list)
    for path in sorted((data / "matrix").glob("*.json")):
        snapshot = Matrix.load(path)
        families[snapshot.backend].append(snapshot.doc)
    if not families:
        raise ValueError(f"no matrix snapshots under {data / 'matrix'}")
    transforms = defaultdict(list)
    for path in sorted((data / "transforms").iterdir()):
        if path.suffix == ".json" and path.is_file():
            rule = json.loads(path.read_text())
            if op := rule["match"].get("op"):
                transforms[op].append(rule["id"])

    models = read_models(bundle)
    report = {"bundle": str(bundle), "table_source": str(tables) if tables else TABLE_COMMIT,
              "backends": {}, "lines": []}
    for backend, snapshots in families.items():
        result, line = lint_backend(models, snapshots, transforms)
        if backend == "gpu_mldrift_android":
            finding = android_int64_finding(models)
            if finding:
                result["findings"].append(finding)
                line += " INT64 rule predicts phone GPU engine creation will fail."
            else:
                line += " INT64 rule: expected to delegate (prediction only)."
        report["backends"][backend] = result
        report["lines"].append(line)
    return report


def main(argv=None):
    class AdvisoryParser(argparse.ArgumentParser):
        def error(self, message):
            self.exit(0, json.dumps({"skipped": message}) + "\n")

    parser = AdvisoryParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tables", type=Path, help="local data directory containing matrix/ and transforms/")
    args = parser.parse_args(argv)
    try:
        if args.out.exists() and args.bundle.exists() and args.out.samefile(args.bundle):
            raise ValueError("--out must be separate from the bundle")
        try:
            report = check(args.bundle, args.tables)
        except Exception as exc:  # Optional dependencies, unreadable data and parser errors are advisory.
            report = {"skipped": f"{type(exc).__name__}: {exc}"}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            pending = Path(tmp) / "report.json"
            pending.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            pending.replace(args.out)
    except (OSError, ValueError) as exc:
        print(json.dumps({"skipped": str(exc)}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
