"""Offline examples from edge-compat at 719c67f031635996dfc368a6f47ca928d989d660.

The JSON fixtures are from data/examples (Apache-2.0). The pinned wheel
provides the corresponding example models through its fixture builders.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compat_check

FIXTURES = Path(__file__).parent / "fixtures" / "edge_compat"


class CompatibilityCheck(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bundle = self.root / "example.litertlm"
        self.out = self.root / "report.json"
        self.tables = self.root / "data"
        (self.tables / "matrix").mkdir(parents=True)
        (self.tables / "transforms").mkdir()

    def cli(self, *args, no_packages=False):
        cmd = [sys.executable] + (["-I", "-S"] if no_packages else [])
        subprocess.run([*cmd, compat_check.__file__, self.bundle, "--out", self.out, *args],
                       check=True)
        return json.loads(self.out.read_text())

    def test_missing_linter_exits_zero(self):
        report = self.cli(no_packages=True)
        self.assertIn("litert_compat", report["skipped"])

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_unreachable_archive_exits_zero(self):
        with patch.dict(os.environ, XDG_CACHE_HOME=str(self.root / "cache")), \
                patch.object(compat_check, "urlopen", side_effect=URLError("offline")) as fetch:
            self.assertEqual(compat_check.main([str(self.bundle), "--out", str(self.out)]), 0)
        fetch.assert_called_once()
        self.assertIn("offline", json.loads(self.out.read_text())["skipped"])

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_unreadable_bundle_exits_zero(self):
        shutil.copy(FIXTURES / "matrix_example.json", self.tables / "matrix")
        self.bundle.write_bytes(b"broken")
        self.assertIn("LitertlmParseError", self.cli("--tables", self.tables)["skipped"])

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_all_model_sections_and_exit_code(self):
        from litert_compat.parser.fixtures import fixture_clean, fixture_mixed
        from litert_compat.parser.litertlm import TFLITE_MODEL, build_bundle

        shutil.copy(FIXTURES / "matrix_example.json", self.tables / "matrix")
        self.bundle.write_bytes(build_bundle([
            (1, {}, b"metadata"),
            (TFLITE_MODEL, {"model_type": "clean"}, fixture_clean()),
            (TFLITE_MODEL, {"model_type": "mixed"}, fixture_mixed()),
        ]))
        report = self.cli("--tables", self.tables)
        gpu = report["backends"]["gpu_mldrift"]
        self.assertEqual(gpu["counts"], dict(delegated=4, partial=0, fallback=0,
                                             crash=0, incorrect=0, unknown=4))
        self.assertIn("ExampleCustomOp", gpu["unknown_ops"])
        self.assertFalse(gpu["findings"])
        self.assertIn("no node matches a known failure shape", report["lines"][0])
        self.assertEqual(len(gpu["measured on another shape: not checked"]), 5)

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_android_int64_engine_prediction(self):
        from litert_compat.parser.builder import GraphSpec, OpSpec, SignatureDefSpec, TensorSpec, build_tflite
        from litert_compat.parser.litertlm import TFLITE_MODEL, build_bundle

        matrix = json.loads((FIXTURES / "matrix_example.json").read_text())
        matrix["backend"] = "gpu_mldrift_android"
        (self.tables / "matrix" / "android.json").write_text(json.dumps(matrix))
        for dtype, first_op in (("int32", None), ("int64", "BROADCAST_TO"), ("int64", "CAST")):
            with self.subTest(dtype=dtype, first_op=first_op):
                x = TensorSpec("x", "float32", (1,))
                shape = TensorSpec("shape", dtype, (1,), data=(1).to_bytes(8 if dtype == "int64" else 4, "little"))
                ids = TensorSpec("ids", dtype, (1,))
                middle = OpSpec("CAST", (2,), (3,)) if first_op == "CAST" else OpSpec("BROADCAST_TO", (2, 1), (4,))
                ops = (OpSpec("ABS", (0,), (2,)), middle, OpSpec("CAST", (2,), (5,)))
                graph = GraphSpec((x, shape, x, ids, x, ids), ops, (0,), (5,),
                                  name="internal", signature_defs=(SignatureDefSpec("prefill_4", (), ()),))
                model = build_tflite(graph)
                self.bundle.write_bytes(build_bundle([(TFLITE_MODEL, {}, model)] * 2))
                report = self.cli("--tables", self.tables)
                android = report["backends"]["gpu_mldrift_android"]
                self.assertEqual(sum(android["counts"].values()), 6)
                findings = [f for f in android["findings"] if f["provenance"] == "prediction"]
                if first_op is None:
                    self.assertEqual(findings, [])
                    self.assertIn("expected to delegate", report["lines"][0])
                else:
                    hit, = findings
                    self.assertEqual((hit["section"], hit["subgraph"], hit["signature"], hit["node"], hit["op"]),
                                     (0, 0, "prefill_4", 1, first_op))
                    operand = hit["inputs"][1] if first_op == "BROADCAST_TO" else hit["outputs"][0]
                    self.assertEqual(operand["dtype"], "int64")
                    self.assertIn("engine creation will fail", report["lines"][0])

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_unreviewed_local_failure_rows(self):
        from litert_compat.parser.fixtures import fixture_fix_square
        from litert_compat.parser.litertlm import TFLITE_MODEL, build_bundle

        doc = json.loads((FIXTURES / "matrix_fix_example.json").read_text())
        square = next(row for row in doc["entries"] if row["op"] == "SQUARE")
        square["constraints"] = {"rank": 3, "dynamic_shape": False}
        square["dtypes"].append("int8")
        doc["litert_version"] = "2.9.0"
        (self.tables / "matrix" / "old.json").write_text(json.dumps(doc))
        evidence = {"source_model": "test-square", "litert_version": "test build", "date": "2026-12-01"}
        new_row = {**square, "status": "crash", "conditions": "new condition", "evidence": evidence,
                   "constraints": {"dynamic_shape": False, "rank": 3}, "dtypes": ["int8", "float32"]}
        doc.update(litert_version="2.10.0", entries=[new_row, {**square, "constraints": {"rank": 2}}])
        (self.tables / "matrix" / "new.json").write_text(json.dumps(doc))
        # A later sparse snapshot has only a different rank of the same op.
        doc.update(litert_version="2.11.0", entries=[{**square, "constraints": {"rank": 4}}])
        (self.tables / "matrix" / "latest.json").write_text(json.dumps(doc))
        rule = "example-decompose-square-mul"
        shutil.copy(FIXTURES / f"{rule}.json", self.tables / "transforms")
        self.bundle.write_bytes(build_bundle([(TFLITE_MODEL, {}, fixture_fix_square())]))
        gpu = self.cli("--tables", self.tables)["backends"]["gpu_mldrift"]
        self.assertEqual(gpu["versions"], ["2.9.0", "2.10.0", "2.11.0"])
        self.assertEqual(gpu["counts"]["crash"], 0)
        self.assertFalse(gpu["transform_ids"])
        self.assertFalse(gpu["findings"])
        unchecked = gpu["measured on another shape: not checked"]
        entry, = (r for r in unchecked if r["status"] == "crash")
        self.assertEqual(entry["row_version"], "2.10.0")
        self.assertEqual(entry["evidence"], evidence)
        self.assertEqual(entry["conditions"], "new condition")

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_overlapping_signatures_are_unknown_only_for_affected_nodes(self):
        from litert_compat.parser.fixtures import fixture_clean
        from litert_compat.parser.litertlm import TFLITE_MODEL, build_bundle

        doc = json.loads((FIXTURES / "matrix_example.json").read_text())
        doc["entries"].append({"op": "CONV_2D", "dtypes": ["float32", "int8"],
                               "status": "partial", "provenance": "example"})
        (self.tables / "matrix" / "tie.json").write_text(json.dumps(doc))
        self.bundle.write_bytes(build_bundle([(TFLITE_MODEL, {}, fixture_clean())]))
        gpu = self.cli("--tables", self.tables)["backends"]["gpu_mldrift"]
        self.assertEqual(gpu["counts"]["delegated"], 1)
        self.assertEqual(gpu["counts"]["unknown"], 2)
        self.assertEqual(gpu["conflicting_nodes_by_op"], {"CONV_2D": 2})

    def test_alias_preserves_bundle_and_exits_zero(self):
        self.bundle.write_bytes(b"original")
        self.out.symlink_to(self.bundle)
        result = subprocess.run([sys.executable, compat_check.__file__, self.bundle, "--out", self.out],
                                check=True, capture_output=True)
        self.assertIn("skipped", json.loads(result.stderr))
        self.assertEqual(self.bundle.read_bytes(), b"original")

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_real_rows_on_serialized_graphs(self):
        from litert_compat.parser.builder import BuiltinOptionsSpec, GraphSpec, OpSpec, TensorSpec, build_tflite
        from litert_compat.parser.litertlm import TFLITE_MODEL, build_bundle

        snapshots = json.loads((FIXTURES / "failure_shapes.json").read_text())
        for i, doc in enumerate(snapshots):
            (self.tables / "matrix" / f"{i}.json").write_text(json.dumps(doc))
        rule = {"id": "lift-add", "match": {"op": "ADD"}}
        (self.tables / "transforms" / "lift.json").write_text(json.dumps(rule))
        # Each section holds one ADD. The float literal / runtime scalar
        # contrast is explicitly measured by the Android tensor-diff row.
        cases = [
            ("scalar", (), (4,), (4,), False, "float32"),
            ("literal", (4,), (), (4,), True, "float32"),
            ("keepdim", (1,), (4,), (4,), False, "float32"),
            ("mixed", (85, 16), (1, 85, 16), (1, 85, 16), True, "float32"),
            ("both-rank3", (1, 85, 16), (1, 85, 16), (1, 85, 16), True, "float32"),
            ("unequal", (85, 16), (1, 1, 16), (1, 85, 16), True, "float32"),
            ("both-runtime", (85, 16), (1, 85, 16), (1, 85, 16), False, "float32"),
            ("int64", (4,), (4,), (4,), False, "int64"),
            ("int32", (4,), (4,), (4,), False, "int32"),
            ("rank5", (1, 2, 2, 2, 2), (1, 2, 2, 2, 2), (1, 2, 2, 2, 2), False, "float32"),
            ("rank4", (2, 2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2), False, "float32"),
        ]
        sections = []
        for label, left, right, out, const, dtype in cases:
            data = bytes(math.prod(right) * 4) if const else None
            graph = GraphSpec((TensorSpec("a", dtype, left), TensorSpec("b", dtype, right, data=data),
                               TensorSpec("y", dtype, out)),
                              (OpSpec("ADD", (0, 1), (2,), builtin_options=BuiltinOptionsSpec(11)),),
                              (0,) if const else (0, 1), (2,))
            sections.append((TFLITE_MODEL, {"model_type": label}, build_tflite(graph)))
        self.bundle.write_bytes(build_bundle(sections))
        report = self.cli("--tables", self.tables)
        expected = {"gpu_metal_mac": {"mixed": "2.2.0", "rank5": "0.15.0"},
                    "gpu_mldrift_android": {"scalar": "0.16.0", "int64": "0.16.0"}}
        for backend, wanted in expected.items():
            actual = report["backends"][backend]
            matches = [f for f in actual["findings"] if f["provenance"] != "prediction"] + actual["other_runtime_matches"]
            self.assertEqual({f["model_type"]: f["row_version"] for f in matches}, wanted)
            self.assertEqual(sum(actual["counts"].values()), len(cases))
            for f in matches:
                self.assertTrue(f["evidence"]["source_model"])
                self.assertEqual(f["transform_ids"], ["lift-add"])
        phone = report["backends"]["gpu_mldrift_android"]
        self.assertEqual([r["op"] for r in phone["measured on another shape: not checked"]], ["TRANSPOSE"])

        metal = report["backends"]["gpu_metal_mac"]
        mixed, = metal["other_runtime_matches"]
        self.assertEqual(mixed["runtime"], mixed["evidence"]["litert_version"])
        metal_line = next(line for line in report["lines"] if line.startswith("Mac Metal GPU:"))
        self.assertIn("that gave wrong results in " + mixed["evidence"]["source_model"], metal_line)
        self.assertIn("on " + mixed["runtime"] + "; this bundle was not run there", metal_line)
        self.assertEqual([f["model_type"] for f in metal["findings"]], ["rank5"])
        self.assertEqual(phone["other_runtime_matches"], [])

    @unittest.skipUnless(find_spec("litert_compat"), "install the optional compat group")
    def test_fc_measurements_follow_the_run_instead_of_the_snapshot(self):
        from litert_compat.parser.builder import GraphSpec, OpSpec, QuantizationSpec, TensorSpec, build_tflite
        from litert_compat.parser.litertlm import TFLITE_MODEL, build_bundle

        opencl, qnn = json.loads((FIXTURES / "fc_measurements.json").read_text())
        for i, doc in enumerate([opencl, {**opencl, "litert_version": "2.1.5"}, qnn]):
            (self.tables / "matrix" / f"{i}.json").write_text(json.dumps(doc))
        sections = []
        for dtype in ("float32", "int16"):
            quant = QuantizationSpec(scale=(0.5,), zero_point=(0,)) if dtype == "int16" else None
            activation = TensorSpec("activation", dtype, (1, 2, 4), quantization=quant)
            weights = TensorSpec("weights", "int16" if quant else "int8", (4, 4),
                                 data=bytes(32 if quant else 16),
                                 quantization=QuantizationSpec(scale=(0.25,) * 4, zero_point=(0,) * 4))
            graph = GraphSpec((activation, weights, activation, activation),
                              (OpSpec("FULLY_CONNECTED", (0, 1), (2,)), OpSpec("ADD", (0, 2), (3,))),
                              (0,), (3,))
            sections.append((TFLITE_MODEL, {"model_type": dtype}, build_tflite(graph)))
        self.bundle.write_bytes(build_bundle(sections))
        report = self.cli("--tables", self.tables)

        gpu = report["backends"]["gpu_mldrift"]
        self.assertEqual(gpu["findings"], [])
        self.assertEqual([f["row_version"] for f in gpu["other_runtime_matches"]], ["2.1.3", "2.1.5"])
        gpu_line, npu_line = report["lines"]
        self.assertEqual(gpu_line, "ML Drift GPU (OpenCL): 1 FULLY_CONNECTED node has the shape "
                         "(per-channel dynamic-range int8 FC on [1,T,C] feeding ADD) that crashed in "
                         "parakeet-tdt_ctc-0.6b-ja i8 DRQ + minimal probe bisect_resadd1_i8 "
                         "on LiteRT 2.1.5 OpenCL; this bundle was not run there by this check.")
        npu = report["backends"]["npu_qnn_htp_android"]
        jit, = npu["findings"]
        aot, = npu["other_runtime_matches"]
        self.assertEqual(jit["model_type"], "float32")
        self.assertEqual(aot["model_type"], "int16")
        for f in (jit, aot):
            self.assertIn("that failed delegation in a converted build of ", npu_line)
            self.assertIn(f'in {f["source"]} on {f["runtime"]}; this bundle was not run there', npu_line)
        self.assertIn("self-built LiteRT-LM main", jit["runtime"])
        self.assertIn("LiteRT 2.2.0 Qualcomm compiler plugin", jit["runtime"])
        self.assertIn("ai-edge-litert 2.2.0", aot["runtime"])
