"""Inspect the weights consumed by every signature of an offline Phi GPU export."""
import io
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert import schema_py_generated as fb
from tokenizers import Tokenizer, models
from transformers import PhiConfig, PhiForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_gpu_graph import inspect_graph
from convert import RECIPES, stock_gpu_options
from gpu_recipe import export_checked, model_sections


class PhiGpuWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from litert_torch.generative.export_hf.export import export

        config = PhiConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                           max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(716)
            model = PhiForCausalLM(config)
            # Default identity LayerNorms would hide the signature-dependent fold.
            with torch.no_grad():
                for param in model.parameters():
                    if param.ndim == 1:
                        param.add_(0.04 * torch.randn_like(param))
            cls.expected = Counter()
            cls.expected_scales = {}
            for name, param in model.named_parameters():
                values = param.detach().numpy()
                if param.ndim == 2:
                    # The padding row is all zero. The quantizer floors its bound before division.
                    bounds = np.abs(values).max(axis=1, keepdims=True)
                    scales = np.maximum(bounds, 1e-9) / 127
                    values = np.rint(values / scales).astype(np.int8)
                    cls.expected_scales[values.tobytes()] = scales.ravel()
                elif "layernorm" in name:
                    values = values.astype(np.float16)
                cls.expected[values.tobytes()] += 1

            source = Path(tmp) / "phi"
            model.save_pretrained(source)
            vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
            PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                                    pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                    unk_token="<unk>").save_pretrained(source)
            kwargs = dict(cache_length=64, prefill_lengths=[16, 4], quantization_recipe=RECIPES["gpu"])
            kwargs.update(stock_gpu_options("phi"))

            def refuse(report, reason, message, hint):
                raise AssertionError(message)

            export_checked(export, source, Path(tmp), kwargs, {"decisions": {}}, refuse, config=config.to_dict())
            cls.data = (Path(tmp) / "model.litertlm").read_bytes()

    def buffer_bytes(self, section, buf):
        if buf.Size():
            start = section.BeginOffset() + buf.Offset()
            return self.data[start:start + buf.Size()]
        if buf.DataLength():
            return buf.DataAsNumpy().tobytes()
        return b""

    def test_prefill_and_decode_store_each_parameter_once(self):
        actual = Counter()
        for _, section, model in model_sections(self.data):
            for index in range(1, model.BuffersLength()):
                buf = model.Buffers(index)
                actual[self.buffer_bytes(section, buf)] += 1
        # Other buffers hold shapes, scalar constants and RoPE tables.
        for payload, count in self.expected.items():
            self.assertEqual(actual[payload], count)

    def test_signatures_use_direct_rowwise_int8_weights(self):
        for _, section, model in model_sections(self.data):
            self.assertNotIn(b"prefer_activation_type", [section.Items(j).Key() for j in range(section.ItemsLength())])
            for i in range(model.SignatureDefsLength()):
                graph = model.Subgraphs(model.SignatureDefs(i).SubgraphIndex())
                seen = set()
                for j in range(graph.OperatorsLength()):
                    op = graph.Operators(j)
                    kind = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
                    if kind not in (fb.BuiltinOperator.FULLY_CONNECTED, fb.BuiltinOperator.EMBEDDING_LOOKUP):
                        continue
                    seen.add(kind)
                    weight = graph.Tensors(op.Inputs(1))
                    self.assertEqual(weight.Type(), fb.TensorType.INT8)
                    q = weight.Quantization()
                    self.assertEqual(q.QuantizedDimension(), 0)
                    self.assertEqual(q.ScaleLength(), weight.Shape(0))
                    buf = model.Buffers(weight.Buffer())
                    payload = self.buffer_bytes(section, buf)
                    np.testing.assert_array_equal(q.ScaleAsNumpy(), self.expected_scales[payload])
                    self.assertEqual(q.ZeroPointLength(), weight.Shape(0))
                    self.assertFalse(q.ZeroPointAsNumpy().any())
                    self.assertEqual(graph.Tensors(op.Outputs(0)).Type(), fb.TensorType.FLOAT32)
                    if kind == fb.BuiltinOperator.FULLY_CONNECTED:
                        self.assertEqual(graph.Tensors(op.Inputs(0)).Type(), fb.TensorType.FLOAT32)
                self.assertEqual(seen, {fb.BuiltinOperator.FULLY_CONNECTED, fb.BuiltinOperator.EMBEDDING_LOOKUP})
            with redirect_stdout(io.StringIO()) as log:
                errors = inspect_graph(model)
            self.assertEqual(errors, 0, log.getvalue())
