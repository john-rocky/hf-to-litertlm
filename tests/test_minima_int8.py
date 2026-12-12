"""Exercise both family quantizers on two signatures with scalar and tied multi-row weights."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import litert_torch
import torch
from ai_edge_litert import schema_py_generated as fb

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "minspark_work"), str(ROOT / "klm_work")]
import convert_klm
import convert_minspark


class Projections(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scalar = torch.nn.Linear(8, 1, bias=False)
        self.table = torch.nn.Embedding(12, 8)

    def forward(self, x, ids):
        return self.scalar(x), torch.nn.functional.linear(x, self.table.weight), self.table(ids)


class MinimaInt8(unittest.TestCase):
    def test_weight_operands_in_each_signature(self):
        model = Projections().eval()
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            src = directory / "klm_fp32.tflite"
            exporter = litert_torch.signature("prefill_2", model, (torch.ones(2, 8), torch.arange(2, dtype=torch.int32)))
            exporter.add_signature("decode", model, (torch.ones(1, 8), torch.zeros(1, dtype=torch.int32)))
            exporter.convert().export(str(src))

            # Run KLM's default int8 dispatch with the tiny exported graph.
            (directory / "KLM-1.6-Chat_int8.litertlm").touch()
            args = ["convert_klm.py", d, d, "--cache", "8"]
            with patch.object(sys, "argv", args), patch.object(convert_klm, "author_template", return_value=None), \
                    patch.object(convert_klm, "build_model", return_value=({}, model)), \
                    patch.object(convert_klm, "export_tflite"), patch.object(convert_klm, "bundle", return_value={}):
                convert_klm.main()

            spark = directory / "spark.tflite"
            convert_minspark.quantize(src, spark)
            for path in [directory / "klm_fp32_quantized.tflite", spark]:
                result = fb.Model.GetRootAs(path.read_bytes(), 0)
                self.assertEqual(result.SubgraphsLength(), 2)
                for i in range(2):
                    graph = result.Subgraphs(i)
                    with self.subTest(file=path.name, graph=graph.Name()):
                        seen = []
                        for j in range(graph.OperatorsLength()):
                            op = graph.Operators(j)
                            code = result.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
                            if code not in (fb.BuiltinOperator.FULLY_CONNECTED, fb.BuiltinOperator.EMBEDDING_LOOKUP):
                                continue
                            weight = graph.Tensors(op.Inputs(1))
                            rows = weight.Shape(0)
                            seen.append(rows)
                            if rows == 1:
                                self.assertEqual(weight.Type(), fb.TensorType.FLOAT32)
                                self.assertFalse(weight.Quantization() and weight.Quantization().ScaleLength())
                            else:
                                self.assertEqual(weight.Type(), fb.TensorType.INT8)
                                q = weight.Quantization()
                                self.assertEqual((q.QuantizedDimension(), q.ScaleLength(), q.ZeroPointLength()),
                                                 (0, rows, rows))
                                self.assertFalse(q.ZeroPointAsNumpy().any())
                        self.assertCountEqual(seen, [1, 12, 12])
