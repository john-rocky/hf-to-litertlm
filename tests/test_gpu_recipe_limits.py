"""Exercise the GPU recipe on tiny local bundles, including subgraphs without signatures."""
import sys
import tempfile
import unittest
from pathlib import Path

import flatbuffers
from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder import litertlm_builder as lm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gpu_recipe import check_graph_limits, export_checked


def model(op, shape, signature):
    graph = fb.SubGraphT()
    graph.name = "body"
    tensor = fb.TensorT()
    tensor.shape, tensor.shapeSignature = shape, signature
    graph.tensors = [tensor]
    graph.operators = [fb.OperatorT()]
    code, unused = fb.OperatorCodeT(), fb.OperatorCodeT()
    code.deprecatedBuiltinCode = min(op, 127)
    code.builtinCode = op if op > 127 else 0  # also exercise the legacy opcode field
    unused.builtinCode = fb.BuiltinOperator.BROADCAST_TO
    graph_model = fb.ModelT()
    graph_model.subgraphs = [fb.SubGraphT(), graph]
    graph_model.operatorCodes = [code, unused]
    buf = flatbuffers.Builder(512)
    buf.Finish(graph_model.Pack(buf), file_identifier=b"TFL3")
    return buf.Output()


def bundle(directory, op, shape, signature):
    builder = lm.LitertLmFileBuilder()
    for kind, data in ((lm.TfLiteModelType.PREFILL_DECODE, model(fb.BuiltinOperator.ADD, [1], [])),
                       (lm.TfLiteModelType.EMBEDDER, model(op, shape, signature))):
        path = directory / f"{kind.value}.tflite"
        path.write_bytes(data)
        builder.add_tflite_model(str(path), kind)
    result = directory / "model.litertlm"
    with result.open("wb") as f:
        builder.build(f)
    return result


class GpuRecipeLimits(unittest.TestCase):
    def test_second_section_and_subgraph_without_signature(self):
        for op, shape, signature, problem in (
            ("BROADCAST_TO", [1], [], "op 0 BROADCAST_TO"),
            ("GATHER_ND", [1], [], "op 0 GATHER_ND"),
            ("ADD", [1] * 5, [], "tensor 0 has rank 5"),
            ("ADD", [1], [-1] * 6, "tensor 0 has rank 6"),
        ):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                existing = out / "model.litertlm"
                existing.write_bytes(b"previous export")

                def export(model, output_dir, **kwargs):
                    bundle(Path(output_dir), getattr(fb.BuiltinOperator, op), shape, signature)

                def refuse(report, reason, detail, action):
                    self.assertEqual(reason, "gpu_form_incomplete")
                    self.assertIn(f"section 1 subgraph 1 (body): {problem}", detail)
                    raise SystemExit(2)

                with self.assertRaises(SystemExit):
                    export_checked(export,
                                   "fixture", out, dict(cache_length=8, prefill_lengths=[2]), {}, refuse)
                self.assertEqual(existing.read_bytes(), b"previous export")

    def test_rank_four_and_unused_opcode_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = bundle(Path(tmp), fb.BuiltinOperator.ADD, [1] * 4, [-1] * 4)
            check_graph_limits(path)
