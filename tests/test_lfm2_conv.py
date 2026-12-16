"""LFM2 padded prefill and reused Session state agree with a clean, unpadded sequence."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from litert_torch.generative.export_hf.model_ext.lfm2.short_conv import Lfm2ShortConv
from transformers import Lfm2Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert import RECIPES, stock_lfm2_conv


class StockLfm2Conv(unittest.TestCase):
    @torch.no_grad()
    def test_new_sequence_then_padded_continuation_and_decode(self):
        config = Lfm2Config(hidden_size=8, num_hidden_layers=1, layer_types=["conv"], conv_L_cache=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            layer = Lfm2ShortConv(config, 0)
            tokens = torch.randn(1, 6, 8)
        state = torch.zeros(1, 2, 8)
        cache = SimpleNamespace(layers=[SimpleNamespace(conv_states=state)])
        expected = layer(tokens, cache, torch.arange(6))
        expected_state = cache.layers[0].conv_states

        # A previous session has left nonzero history; padded slots contain ordinary tokens.
        cache.layers[0].conv_states = torch.ones_like(state)
        with stock_lfm2_conv({"model_type": "lfm2"}):
            for start, end in ((0, 2), (2, 5), (5, 6)):
                x = tokens[:, start:end]
                positions = torch.arange(start, end)
                if end - start > 1:
                    x = torch.cat((x, torch.ones(1, 4, 8)), dim=1)
                    positions = torch.cat((positions, torch.zeros(4, dtype=torch.long)))
                actual = layer(x, cache, positions, valid_mask=torch.ones_like(positions, dtype=torch.bool))
                torch.testing.assert_close(actual[:, :end - start], expected[:, start:end])
        torch.testing.assert_close(cache.layers[0].conv_states, expected_state)

    @torch.no_grad()
    def test_cpu_padded_prefill_discards_nan_padding(self):
        config = Lfm2Config(hidden_size=8, num_hidden_layers=1, layer_types=["conv"], conv_L_cache=3)
        with torch.random.fork_rng(devices=[]):
            layer = Lfm2ShortConv(config, 0)
        state = torch.zeros(1, 8, 2)
        cache = SimpleNamespace(layers=[SimpleNamespace(conv_states=state)])
        tokens = torch.ones(1, 4, 8)
        tokens[:, 2:] = float("nan")
        positions = torch.tensor([0, 1, 0, 0])
        with stock_lfm2_conv({"model_type": "lfm2"}):
            layer(tokens, cache, positions, valid_mask=torch.ones_like(positions, dtype=torch.bool))
        b, _, x = layer.in_proj(tokens[:, :2]).transpose(1, 2).chunk(3, dim=1)
        torch.testing.assert_close(cache.layers[0].conv_states, b * x)

    @torch.no_grad()
    def test_exported_prefill_and_decode_padding(self):
        from ai_edge_litert import schema_py_generated as fb
        from litert_torch._convert.interface import Converter

        class ShortConv(torch.nn.Module):
            def __init__(self):
                super().__init__()
                config = Lfm2Config(hidden_size=8, num_hidden_layers=1, layer_types=["conv"], conv_L_cache=3)
                self.conv = Lfm2ShortConv(config, 0)

            def forward(self, hidden, state, positions):
                layer = SimpleNamespace(conv_states=state)
                output = self.conv(hidden, SimpleNamespace(layers=[layer]), positions)
                return output, layer.conv_states

        conv = Converter()
        module = ShortConv().eval()
        for length in (1, 4, 8):
            name = "decode" if length == 1 else f"prefill_{length}"
            conv.add_signature(name, module, (torch.ones(1, length, 8), torch.ones(1, 2, 8),
                                               torch.arange(length, dtype=torch.int32)))
        with stock_lfm2_conv({"model_type": "lfm2"}):
            model = fb.Model.GetRootAs(conv.convert(strict_export=False, lightweight_conversion=True).model_content())

        for i in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(i)
            graph = model.Subgraphs(sig.SubgraphIndex())
            with self.subTest(signature=sig.SignatureKey()):
                for j in range(graph.OperatorsLength()):
                    op = graph.Operators(j)
                    if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() in (fb.BuiltinOperator.PAD, fb.BuiltinOperator.PADV2):
                        shape = tuple(graph.Tensors(op.Inputs(1)).ShapeAsNumpy())
                        self.assertIn(shape, ((3, 2), (4, 2)))

    def test_quantized_decoder_operands(self):
        from litert_quantizer.utils import tfl_flatbuffer_utils as fb_utils
        from ai_edge_litert import schema_py_generated as fb
        from litert_torch.generative.export_hf.core import litert_lm_builder
        from litert_torch.generative.export_hf.export import export
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import Lfm2ForCausalLM, PreTrainedTokenizerFast

        # A conv layer exercises the mask SUM. Attention builds KV offsets.
        config = Lfm2Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                            num_hidden_layers=2, layer_types=["conv", "full_attention"],
                            num_attention_heads=2, num_key_value_heads=1, block_multiple_of=32)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Lfm2ForCausalLM(config).save_pretrained(tmp)
            tokenizer = Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>"))
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(tmp)

            def inspect_decoder(source, export_config, artifacts):
                model = fb_utils.read_model(Path(artifacts.prefill_decode_model_path))
                self.assertEqual({s.signatureKey for s in model.signatureDefs}, {b"prefill_4", b"decode"})
                for sig in model.signatureDefs:
                    graph = model.subgraphs[sig.subgraphIndex]
                    if recipe == "int8":
                        filters = [graph.tensors[op.inputs[1]] for op in graph.operators
                                   if model.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.DEPTHWISE_CONV_2D]
                        self.assertEqual([w.type for w in filters], [fb.TensorType.INT8])
                        self.assertEqual([list(graph.tensors[arg.tensorIndex].shape) for arg in sig.inputs
                                          if arg.name.startswith(b"kv_cache_c_")], [[1, 64, 2]])
                    reductions = []
                    for op in graph.operators:
                        for index in (*op.inputs, *op.outputs):
                            if index >= 0:
                                self.assertGreater(len(graph.tensors[index].shape), 0,
                                                   (sig.signatureKey, graph.tensors[index].name))
                        if model.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.SUM:
                            reductions.append(op)
                    if sig.signatureKey == b"prefill_4":
                        self.assertTrue(reductions)
                        for op in reductions:
                            self.assertTrue(op.builtinOptions.keepDims)
                            self.assertEqual(list(graph.tensors[op.outputs[0]].shape), [1])
                return artifacts

            for recipe in ("int4", "int8", "int8-wo"):
                with self.subTest(recipe=recipe), patch.object(
                    litert_lm_builder, "package_model", side_effect=inspect_decoder
                ) as package, stock_lfm2_conv({"model_type": "lfm2"}, int4=recipe == "int4") as lfm_export:
                    (lfm_export or export)(model=tmp, output_dir=tmp, prefill_lengths=[4], cache_length=16,
                                           quantization_recipe=RECIPES[recipe])
                    package.assert_called_once()

    def test_quantizer_reader_scope(self):
        from litert_quantizer.utils import tfl_flatbuffer_utils

        reader = tfl_flatbuffer_utils.read_model
        with stock_lfm2_conv({"model_type": "lfm2"}, int4=True):
            self.assertIs(tfl_flatbuffer_utils.read_model, reader)

    def test_other_families_keep_their_forward(self):
        original = Lfm2ShortConv.forward
        with stock_lfm2_conv({"model_type": "llama"}):
            self.assertIs(Lfm2ShortConv.forward, original)
