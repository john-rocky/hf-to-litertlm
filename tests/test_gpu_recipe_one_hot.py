"""Exercise the dtype check on a packed decoder with a separate prefill graph."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import flatbuffers
from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder import LitertLmFileBuilder, TfLiteModelType

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gpu_recipe


def write_bundle(directory, dtype):
    model = fb.ModelT()
    code = fb.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = fb.BuiltinOperator.ONE_HOT
    model.operatorCodes = [code]
    model.subgraphs = [fb.SubGraphT(), fb.SubGraphT()]
    model.signatureDefs = []
    for index, name in enumerate(("decode", "prefill_4")):
        sig = fb.SignatureDefT()
        sig.signatureKey, sig.subgraphIndex = name, index
        model.signatureDefs.append(sig)

    graph = model.subgraphs[1]
    graph.tensors = [fb.TensorT() for _ in range(5)]
    for tensor, typ in zip(graph.tensors, (fb.TensorType.INT32, fb.TensorType.INT32, dtype, dtype, dtype)):
        tensor.type = typ
    op = fb.OperatorT()
    op.inputs, op.outputs = [0, 1, 2, 3], [4]
    graph.operators = [op]

    buf = flatbuffers.Builder(512)
    buf.Finish(model.Pack(buf), file_identifier=b"TFL3")
    graph_path = directory / "decoder.tflite"
    graph_path.write_bytes(buf.Output())
    bundle = directory / "model.litertlm"
    builder = LitertLmFileBuilder()
    builder.add_tflite_model(str(graph_path), TfLiteModelType.PREFILL_DECODE)
    with bundle.open("wb") as f:
        builder.build(f)
    return bundle


class GPURecipeOneHot(unittest.TestCase):
    def test_prefill_one_hot_checks_output_dtype(self):
        # Isolate the new rule from the existing attention and weight checks.
        form = dict(k_caches=1, cache_lengths=[16], cache_update=1, runtime_bmm=0,
                    sdpa=1, fc=1, fp16_dequantized_fc=1)
        with TemporaryDirectory() as tmp, patch.object(gpu_recipe, "decode_form", return_value=form):
            for dtype in (fb.TensorType.INT32, fb.TensorType.FLOAT32):
                with self.subTest(dtype=dtype):
                    path = write_bundle(Path(tmp), dtype)
                    self.assertEqual(gpu_recipe.inspect_bundle(path, 16, [4]), {"0/decode": form})
            path = write_bundle(Path(tmp), fb.TensorType.BOOL)
            with self.assertRaisesRegex(ValueError, "ONE_HOT.*BOOL"):
                gpu_recipe.inspect_bundle(path, 16, [4])
