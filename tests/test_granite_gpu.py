"""Granite GPU export on a local checkpoint with the real router and exporter."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from ai_edge_litert import schema_py_generated as fb
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from transformers.models.granitemoe import modeling_granitemoe as granite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert import stock_gpu_options
from gpu_recipe import header, export_checked, is_decoder_section, model_sections


def tiny_granite():
    config = granite.GraniteMoeConfig(
        tie_word_embeddings=True, vocab_size=67, hidden_size=64, intermediate_size=32,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        num_local_experts=16, num_experts_per_tok=4, max_position_embeddings=32,
        bos_token_id=1, eos_token_id=2, pad_token_id=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        return granite.GraniteMoeForCausalLM(config).eval()


class GraniteGPU(unittest.TestCase):
    def test_expert_outputs_match_selected_experts(self):
        from granite_gpu import GraniteGPUExperts

        layer = tiny_granite().model.layers[0].block_sparse_moe
        experts = layer.experts
        fused = GraniteGPUExperts(experts)
        gen = torch.Generator().manual_seed(2)
        with torch.no_grad():
            for tied in (False, True):
                if tied:
                    layer.router.weight.zero_()
                for length in (1, 7):
                    x = torch.randn(length, layer.input_size, generator=gen)
                    ids, weights, _ = layer.router(x)
                    expected = torch.zeros_like(x)
                    for token in range(length):
                        for expert, weight in zip(ids[token], weights[token]):
                            gate, up = (experts.gate_up_proj[expert] @ x[token]).chunk(2)
                            expected[token] += weight * (experts.down_proj[expert] @ (experts.act_fn(gate) * up))
                    torch.testing.assert_close(fused(x, ids, weights), expected, atol=1e-7, rtol=1e-5)

    def test_exported_signatures_and_expert_form(self):
        from litert_torch.generative.export_hf.export import export

        checkpoint = tiny_granite()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            checkpoint.save_pretrained(source)
            vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>")
            tokenizer.save_pretrained(source)
            options = stock_gpu_options("granitemoe")
            report = {"decisions": {}}
            export_checked(export, source, Path(tmp), dict(cache_length=16, prefill_lengths=[4], **options),
                           report, lambda r, why, detail, action: self.fail(detail),
                           config=checkpoint.config.to_dict())
            signatures = {}
            for _, section, model in model_sections((Path(tmp) / "model.litertlm").read_bytes()):
                decoder = is_decoder_section(section)
                signatures[decoder] = set()
                if decoder:
                    preference, = (item.Value() for j in range(section.ItemsLength())
                                   if (item := section.Items(j)).Key() == b"prefer_activation_type")
                    value = header.StringValue()
                    value.Init(preference.Bytes, preference.Pos)
                    self.assertEqual(value.Value(), b"fp32")
                for i in range(model.SubgraphsLength()):
                    graph = model.Subgraphs(i)
                    if decoder:
                        self.assertFalse(any(graph.Tensors(j).Type() == fb.TensorType.INT64
                                             for j in range(graph.TensorsLength())))
                    for j in range(graph.OperatorsLength()):
                        node = graph.Operators(j)
                        code = model.OperatorCodes(node.OpcodeIndex())
                        kind = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
                        if decoder:
                            self.assertNotIn(kind, (fb.BuiltinOperator.EMBEDDING_LOOKUP, fb.BuiltinOperator.DEQUANTIZE,
                                                    fb.BuiltinOperator.EQUAL))
                            if kind == fb.BuiltinOperator.CAST:
                                for tid in (node.Inputs(0), node.Outputs(0)):
                                    self.assertNotEqual(graph.Tensors(tid).Type(), fb.TensorType.INT64)
                for i in range(model.SignatureDefsLength()):
                    sig = model.SignatureDefs(i)
                    signatures[decoder].add(sig.SignatureKey())
                    graph = model.Subgraphs(sig.SubgraphIndex())
                    kinds = [model.OperatorCodes(graph.Operators(j).OpcodeIndex()).BuiltinCode()
                             for j in range(graph.OperatorsLength())]
                    if sig.SignatureKey() == b"decode":
                        logits, = (sig.Outputs(j).TensorIndex() for j in range(sig.OutputsLength())
                                   if sig.Outputs(j).Name() == b"logits")
                        self.assertEqual(graph.Tensors(logits).ShapeAsNumpy()[-1], 68)
                        select = graph.Operators(graph.OperatorsLength() - 1)
                        self.assertEqual((kinds[-1], select.Outputs(0)), (fb.BuiltinOperator.SELECT_V2, logits))
                        allowed = model.Buffers(graph.Tensors(select.Inputs(0)).Buffer()).DataAsNumpy()
                        self.assertEqual(allowed.tolist(), [1] * 4 + [0] * 64)
                    if decoder:
                        self.assertIn(b"embeddings", [sig.Inputs(j).Name() for j in range(sig.InputsLength())])
                        self.assertIn(fb.BuiltinOperator.TOPK_V2, kinds)
                        producers = {graph.Operators(j).Outputs(0): graph.Operators(j)
                                     for j, kind in enumerate(kinds) if kind == fb.BuiltinOperator.FULLY_CONNECTED}
                        for j, kind in enumerate(kinds):
                            if kind == fb.BuiltinOperator.TOPK_V2:
                                router = producers.get(graph.Operators(j).Inputs(0))
                                if router is not None:
                                    self.assertEqual(graph.Tensors(router.Inputs(1)).Type(), fb.TensorType.FLOAT32)
                        # Four attention projections, router and two expert FCs per layer, plus the head.
                        self.assertLessEqual(kinds.count(fb.BuiltinOperator.FULLY_CONNECTED), 7 * 2 + 1)
                    else:
                        self.assertEqual(kinds.count(fb.BuiltinOperator.EMBEDDING_LOOKUP), 1)
            self.assertEqual(signatures, {True: {b"prefill_4", b"decode"},
                                          False: {b"prefill_embedder_4", b"decode_embedder"}})

    def pack_tied_router(self, **options):
        """Pack a tiny router + fused experts through the Granite pack hook.

        Returns (route output, source output, native TOPK_V2 ids, operator count).
        """
        import litert_torch
        import numpy as np
        from ai_edge_litert.interpreter import Interpreter
        from granite_gpu import GraniteGPUExperts
        from granite_gpu import granite_gpu_export
        from litert_lm_builder import litertlm_builder as lb

        class Route(torch.nn.Module):
            def __init__(self):
                super().__init__()
                cfg = granite.GraniteMoeConfig(hidden_size=16, intermediate_size=4,
                                               num_local_experts=16, num_experts_per_tok=4)
                self.router = granite.GraniteMoeTopKRouter(cfg)
                self.router.weight.data.copy_(torch.eye(16))
                experts = granite.GraniteMoeExperts(cfg)
                experts.gate_up_proj.data.fill_(0.25)
                for i in range(16):
                    experts.down_proj.data[i].fill_(i)
                self.experts = GraniteGPUExperts(experts)

            def forward(self, x):
                ids, weights, _ = self.router(x)
                return {"ids": ids.int(), "y": self.experts(x, ids, weights)}

        route = Route().eval()
        rows = torch.tensor([[1.] * 16, [1., 2., 0., 2.] * 4, [3., 0., 1., 1.] * 4,
                             [float(i) for i in range(16)]])
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            src, dst = Path(tmp) / "router.tflite", Path(tmp) / "routed.tflite"
            litert_torch.signature("decode", route, sample_kwargs={"x": rows}).convert().export(str(src))
            native = Interpreter(model_path=str(src), num_threads=1).get_signature_runner("decode")(x=rows.numpy())
            with granite_gpu_export(**options):
                builder = lb.LitertLmFileBuilder()
                builder.add_tflite_model(str(src), "prefill_decode")
                with dst.open("wb") as output:
                    builder.build(output, weights_in_model_graph=True)
            data = dst.read_bytes()
            section, = (s for _, s, _ in model_sections(data) if is_decoder_section(s))
            model = fb.Model.GetRootAsModel(data, section.BeginOffset())
            sig, = (model.SignatureDefs(i) for i in range(model.SignatureDefsLength()))
            operators = model.Subgraphs(sig.SubgraphIndex()).OperatorsLength()
            run = Interpreter(model_content=data[section.BeginOffset():section.EndOffset()],
                              num_threads=1).get_signature_runner("decode")
            return run(x=rows.numpy()), route(rows), native["ids"], operators

    def test_exact_router_selects_source_experts_on_ties(self):
        import numpy as np

        actual, expected, _, _ = self.pack_tied_router(exact_topk=True)
        np.testing.assert_array_equal(actual["ids"], expected["ids"].numpy())
        np.testing.assert_allclose(actual["y"], expected["y"].numpy(), rtol=2e-6)

    def test_default_router_keeps_native_topk_indices_and_stays_small(self):
        import numpy as np

        actual, expected, native_ids, operators = self.pack_tied_router()
        _, _, _, exact_operators = self.pack_tied_router(exact_topk=True)
        np.testing.assert_array_equal(actual["ids"], native_ids)
        # Without ties the native indices are the source's.
        np.testing.assert_array_equal(actual["ids"][3], expected["ids"].numpy()[3])
        self.assertLess(operators * 10, exact_operators)

    def test_depth_limit_router_ties_match_source(self):
        from granite_topk import SourceTopK

        # This partition sequence enters libstdc++'s depth-limit heap fallback.
        scores = torch.tensor([[1, 2, 2, 12, 10, 5, 13, 12, 13, 14, 12, 11, 12, 9,
                                12, 13, 15, 0, 4, 10, 12, 6, 9, 12, 9, 6, 7, 5, 8,
                                13, 15, 14]], dtype=torch.float32)
        expected = scores.topk(8).indices
        self.assertTrue(torch.equal(SourceTopK(32, 8, 1)(scores), expected))
