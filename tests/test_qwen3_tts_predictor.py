"""Keep the predictor's book lookup and grouped attention within the GPU graph contract."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from ai_edge_litert import schema_py_generated as schema
from safetensors.torch import save_file

from tts.export_qwen3_tts import build_mtp, export_mtp


class PredictorExportTest(unittest.TestCase):
    def test_grouped_attention_and_book_lookup(self):
        cp = dict(num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                  head_dim=4, hidden_size=8, vocab_size=16, rms_norm_eps=1e-6, rope_theta=10000)
        tc = dict(num_code_groups=4, hidden_size=8)
        shapes = {
            "model.norm": (8,), "model.layers.0.input_layernorm": (8,),
            "model.layers.0.post_attention_layernorm": (8,),
            "model.layers.0.self_attn.q_proj": (8, 8), "model.layers.0.self_attn.k_proj": (4, 8),
            "model.layers.0.self_attn.v_proj": (4, 8), "model.layers.0.self_attn.o_proj": (8, 8),
            "model.layers.0.self_attn.q_norm": (4,), "model.layers.0.self_attn.k_norm": (4,),
            "model.layers.0.mlp.up_proj": (16, 8), "model.layers.0.mlp.gate_proj": (16, 8),
            "model.layers.0.mlp.down_proj": (8, 16),
        }
        for book in range(tc["num_code_groups"] - 1):
            shapes[f"lm_head.{book}"] = (16, 8)
            shapes[f"model.codec_embedding.{book}"] = (16, 8)
        rng = torch.Generator().manual_seed(23)
        weights = {f"talker.code_predictor.{key}.weight": torch.randn(shape, generator=rng)
                   for key, shape in shapes.items()}

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_file(weights, folder / "model.safetensors")
            predictor, _, dims = build_mtp(folder, {}, tc, cp)
            path = folder / "mtp.tflite"
            self.assertTrue(export_mtp(predictor, dims, path, {}))
            model = schema.Model.GetRootAs(path.read_bytes())

        graph = model.Subgraphs(0)
        tensors = [graph.Tensors(i) for i in range(graph.TensorsLength())]
        self.assertLessEqual(max(t.ShapeLength() for t in tensors), 4)
        self.assertTrue(all(t.Type() in (schema.TensorType.FLOAT32, schema.TensorType.INT32) for t in tensors))
        ops = [graph.Operators(i) for i in range(graph.OperatorsLength())]
        kinds = [model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() for op in ops]
        self.assertEqual(kinds.count(schema.BuiltinOperator.ARG_MAX), 3)
        self.assertEqual(kinds.count(schema.BuiltinOperator.GATHER), 2)
        self.assertNotIn(schema.BuiltinOperator.BROADCAST_TO, kinds)
        self.assertNotIn(schema.BuiltinOperator.GATHER_ND, kinds)
        for op, kind in zip(ops, kinds):
            if kind == schema.BuiltinOperator.DIV:
                self.assertNotEqual(op.Inputs(0), op.Inputs(1))
            if kind == schema.BuiltinOperator.GATHER:
                self.assertEqual(tensors[op.Inputs(1)].ShapeAsNumpy().tolist(), [1])
