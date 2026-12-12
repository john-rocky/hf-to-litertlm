"""The ERNIE GPU rewrite must preserve the checkpoint's adjacent-pair RoPE."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers.models.ernie4_5 import modeling_ernie4_5 as ernie

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert import packed_llm_metadata, stock_gpu_options
from gpu_recipe import export_checked, gpu_rotary_embedding, is_decoder_section, model_sections


class ErnieGpuRoPE(unittest.TestCase):
    def test_decode_and_prefill_match_transformers(self):
        upstream = ernie.apply_rotary_pos_emb
        with gpu_rotary_embedding({"model_type": "qwen3"}):
            self.assertIs(ernie.apply_rotary_pos_emb, upstream)
        with gpu_rotary_embedding({"model_type": "ernie4_5"}):
            gen = torch.Generator().manual_seed(7)
            for length in (1, 5):
                cos, sin = torch.randn(2, 2, length, 8, generator=gen).unbind()
                for dtype in (torch.float32, torch.float16, torch.bfloat16):
                    q, k = [torch.randn(2, length, h, 8, generator=gen).transpose(1, 2).to(dtype)
                            for h in (4, 2)]
                    expected = upstream(q, k, cos, sin)
                    actual = ernie.apply_rotary_pos_emb(q, k, cos, sin)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertIs(ernie.apply_rotary_pos_emb, upstream)

    def test_partial_rotary_tables_are_refused(self):
        config = ernie.Ernie4_5Config(
            hidden_size=16, num_attention_heads=2, head_dim=8,
            rope_parameters={"rope_type": "linear", "factor": 2.0, "partial_rotary_factor": 0.25},
        )
        q = torch.zeros(1, 2, 1, 8)
        k = torch.zeros(1, 1, 1, 8)
        cos, sin = ernie.Ernie4_5RotaryEmbedding(config)(q, torch.tensor([[1]]))
        self.assertEqual(cos.shape[-1], 2)
        with self.assertRaises(RuntimeError):
            ernie.apply_rotary_pos_emb(q, k, cos, sin)
        with gpu_rotary_embedding(config.to_dict()):
            with self.assertRaisesRegex(ValueError, r"head_dim=8.*cos=2.*sin=2.*linear.*0\.25"):
                ernie.apply_rotary_pos_emb(q, k, cos, sin)

    def test_stock_gpu_export_of_tiny_ernie(self):
        from ai_edge_litert import schema_py_generated as fb
        from litert_torch.generative.export_hf.export import export
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        config = ernie.Ernie4_5Config(
            tie_word_embeddings=True, vocab_size=32, hidden_size=32, intermediate_size=64, head_dim=8,
            num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1,
            max_position_embeddings=32, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "ernie"
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                checkpoint = ernie.Ernie4_5ForCausalLM(config)
                table = checkpoint.get_input_embeddings().weight.detach().numpy()
                checkpoint.generation_config.suppress_tokens = [7, 9]
                checkpoint.save_pretrained(source)
            vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>",
            )
            tokenizer.save_pretrained(source)
            recipe = Path(__file__).resolve().parents[1] / "recipes" / "fp16_gpu.json"
            kwargs = dict(cache_length=16, prefill_lengths=[4], apply_gpu_composites=True,
                          quantization_recipe=str(recipe))
            kwargs.update(stock_gpu_options(config.model_type))
            report = {"decisions": {}}

            def refuse(report, reason, detail, action):
                self.fail(detail)

            export_checked(export, source, Path(tmp), kwargs, report, refuse, config=config.to_dict())
            bundle = Path(tmp) / "model.litertlm"
            self.assertFalse(packed_llm_metadata(bundle).HasField("suppress_tokens"))
            data = bundle.read_bytes()
            signatures = {True: set(), False: set()}
            table_scales = []
            for _, section, model in model_sections(data):
                decoder = is_decoder_section(section)
                for i in range(model.SignatureDefsLength()):
                    sig = model.SignatureDefs(i)
                    signatures[decoder].add(sig.SignatureKey())
                    graph = model.Subgraphs(sig.SubgraphIndex())
                    ops = []
                    for j in range(graph.OperatorsLength()):
                        code = model.OperatorCodes(graph.Operators(j).OpcodeIndex())
                        ops.append(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()))
                    self.assertNotIn(fb.BuiltinOperator.BROADCAST_TO, ops)
                    self.assertLessEqual(max(graph.Tensors(j).ShapeLength()
                                             for j in range(graph.TensorsLength())), 4)
                    if decoder:
                        self.assertNotIn(fb.BuiltinOperator.EMBEDDING_LOOKUP, ops)
                        self.assertNotIn(fb.BuiltinOperator.DEQUANTIZE, ops)
                        inputs = {sig.Inputs(j).Name() for j in range(sig.InputsLength())}
                        self.assertIn(b"embeddings", inputs)
                        if sig.SignatureKey() != b"decode":
                            continue
                        logits, = (sig.Outputs(j).TensorIndex() for j in range(sig.OutputsLength())
                                   if sig.Outputs(j).Name() == b"logits")
                        ceiling = graph.Operators(graph.OperatorsLength() - 1)
                        select = graph.Operators(graph.OperatorsLength() - 2)
                        self.assertEqual(ops[-2:], [fb.BuiltinOperator.SELECT_V2, fb.BuiltinOperator.MINIMUM])
                        self.assertEqual(ceiling.Outputs(0), logits)
                        self.assertEqual(ceiling.Inputs(0), select.Outputs(0))
                        caps = model.Buffers(graph.Tensors(ceiling.Inputs(1)).Buffer()).DataAsNumpy().view("<f4")
                        self.assertEqual(caps.tolist(), [0.] * 4 + [-65504.] * 28)
                        ordered, = (graph.Operators(j) for j, code in enumerate(ops)
                                    if code == fb.BuiltinOperator.BITCAST
                                    and graph.Tensors(graph.Operators(j).Outputs(0)).Name() == b"source_bits")
                        logits = ordered.Inputs(0)
                        node, = (graph.Operators(j) for j, code in enumerate(ops)
                                 if code == fb.BuiltinOperator.FULLY_CONNECTED
                                 and graph.Operators(j).Outputs(0) == logits)
                    else:
                        self.assertEqual(ops.count(fb.BuiltinOperator.EMBEDDING_LOOKUP), 1)
                        node = graph.Operators(ops.index(fb.BuiltinOperator.EMBEDDING_LOOKUP))
                    # Both the output head and each embedder use the saved tied matrix.
                    weight = graph.Tensors(node.Inputs(1))
                    self.assertEqual(weight.Type(), fb.TensorType.INT8)
                    quant = weight.Quantization()
                    self.assertEqual(quant.QuantizedDimension(), 0)
                    scales = quant.ScaleAsNumpy()
                    self.assertEqual(scales.shape, (len(table),))
                    self.assertTrue((scales > 0).all())
                    self.assertTrue((scales <= np.maximum(np.abs(table).max(axis=1), 1e-9) / 127).all())
                    table_scales.append(scales)
                    np.testing.assert_array_equal(quant.ZeroPointAsNumpy(), np.zeros(len(table)))
                    buffer = model.Buffers(weight.Buffer())
                    if buffer.Size():
                        start = section.BeginOffset() + buffer.Offset()
                        actual = data[start:start + buffer.Size()]
                    else:
                        actual = buffer.DataAsNumpy().tobytes()
                    rows = np.frombuffer(actual, dtype=np.int8).reshape(table.shape)
                    expected = np.rint(table / scales[:, None]).clip(-127, 127)
                    np.testing.assert_array_equal(rows, expected)
                    np.testing.assert_array_less(np.abs(rows * scales[:, None] - table).max(axis=1), scales)
            for scales in table_scales[1:]:
                np.testing.assert_array_equal(scales, table_scales[0])
            self.assertEqual(signatures[True], {b"prefill_4", b"decode"})
            self.assertEqual(signatures[False], {b"prefill_embedder_4", b"decode_embedder"})
