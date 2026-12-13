"""Aurora2 int4 route, expert layout and state on session restart."""
import datetime
import subprocess
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import remote_code


class Aurora2Int4(unittest.TestCase):
    def test_pinned_routes(self):
        for source in (remote_code.AURORA2_BASE, remote_code.AURORA2_QAT):
            self.assertIn("int4", remote_code.aurora2_recipe(source).recipes)
        for source in (remote_code.AURORA2_SFT, remote_code.AURORA2_QAT + "0"):
            self.assertNotIn("int4", remote_code.aurora2_recipe(source).recipes)
        self.assertNotIn("int4", remote_code.RECIPES["aurora2.5"].recipes)

    def test_family_writer_selects_embedding_by_checkpoint(self):
        from aurora2_5_work import convert_aurora

        class ReachedQuantizer(Exception):
            pass

        for source, expected in ((remote_code.AURORA2_BASE, False), (remote_code.AURORA2_QAT, True)):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                snapshot = Path(tmp)
                cfg = dict(remote_code.aurora2_recipe(source).requires, model_type="aurora2")
                (snapshot / "config.json").write_text(json.dumps(cfg))
                (snapshot / "generation_config.json").write_text('{"bos_token_id": 1}')
                argv = ["convert_aurora", tmp, tmp, "--recipe", "int4", "--source-id", source]
                with (patch.object(sys, "argv", argv), patch.object(convert_aurora, "verify_snapshot"),
                      patch("transformers.AutoTokenizer.from_pretrained", return_value=SimpleNamespace(bos_token_id=1)),
                      patch("aurora2_5_work.aurora_model.load"), patch("aurora2_work.int4.prepare_int4"),
                      patch("convert_nanbeige.export_graph"),
                      patch("aurora2_work.int4.quantize_experts", side_effect=ReachedQuantizer) as quantize,
                      self.assertRaises(ReachedQuantizer)):
                    convert_aurora.main()
                self.assertIs(quantize.call_args.kwargs["qat_embedding"], expected)

    def test_recipe_help_names_qat_embedding(self):
        output = subprocess.check_output([sys.executable, str(ROOT / "scripts/convert.py"), "--help"], text=True)
        help_text = " ".join(output.split())
        self.assertIn("blockwise-32 int4 token embedding", help_text)
        self.assertIn("Aurora2", help_text)

    def test_qat_int4_preflight_names_embedding(self):
        import convert

        model, revision = remote_code.AURORA2_QAT.split("@")
        rc = remote_code.aurora2_recipe(remote_code.AURORA2_QAT)
        cfg = dict(rc.requires, model_type="aurora2")
        info = SimpleNamespace(sha=revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename="model.safetensors")],
                               pipeline_tag=rc.pipeline_tag)
        tree = [SimpleNamespace(path=path, blob_id=blob) for path, blob in rc.code_blobs.items()]
        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", model, "--revision", revision, "--recipe", "int4", "--check", "--out", out]
            with (patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None),
                  patch("huggingface_hub.HfApi.model_info", return_value=info),
                  patch("huggingface_hub.HfApi.list_repo_tree", return_value=tree),
                  patch.object(convert, "hub_text", return_value=json.dumps(cfg)),
                  self.assertRaises(SystemExit) as stop):
                convert.main()
            self.assertEqual(stop.exception.code, 0)
            report = json.loads((Path(out) / "convert_report.json").read_text())
            self.assertIn("blockwise-32 int4 token embedding", report["decisions"]["quantization"])

    def test_littlebit_embedding_keeps_separate_group_scales(self):
        import numpy as np
        from ai_edge_litert import schema_py_generated as fb
        from ai_edge_litert.interpreter import Interpreter
        from litert_torch._convert.interface import Converter
        from aurora2_work.int4 import expert_quantizer

        # Each group is exactly representable in four bits. One scale per row
        # rounds the smaller group to zero, even with eight bits.
        codes = torch.arange(32) % 15 - 7
        row = torch.cat((codes.float(), codes / 1024))
        table = torch.nn.Embedding.from_pretrained(torch.stack((row, -row / 4)))
        ids = torch.tensor([1, 0], dtype=torch.int32)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            graph = Path(tmp) / "float.tflite"
            conv = Converter().add_signature("lookup", table, (ids,))
            conv.convert(strict_export=False, lightweight_conversion=True).export(str(graph))
            for qat, dtype in ((False, fb.TensorType.INT8), (True, fb.TensorType.INT4)):
                with self.subTest(qat=qat):
                    out = Path(tmp) / "lookup.tflite"
                    expert_quantizer(graph, qat_embedding=qat).quantize(serialize_to_path=str(out))
                    model = fb.Model.GetRootAs(out.read_bytes())
                    sub = model.Subgraphs(0)
                    op = sub.Operators(0)
                    self.assertEqual(model.OperatorCodes(op.OpcodeIndex()).BuiltinCode(),
                                     fb.BuiltinOperator.EMBEDDING_LOOKUP)
                    embedding = sub.Tensors(op.Inputs(1))
                    self.assertEqual(embedding.Type(), dtype)
                    interp = Interpreter(model_path=str(out), num_threads=1)
                    interp.allocate_tensors()
                    interp.set_tensor(sub.Inputs(0), ids.numpy())
                    interp.invoke()
                    actual = interp.get_tensor(sub.Outputs(0))
                    if qat:
                        np.testing.assert_array_equal(actual, table(ids).numpy())
                    else:
                        scales = embedding.Quantization()
                        self.assertEqual(scales.QuantizedDimension(), 0)
                        self.assertEqual(scales.ScaleLength(), table.num_embeddings)
                        self.assertAlmostEqual(scales.Scale(0) / scales.Scale(1), 4.)
                        np.testing.assert_array_equal(actual[:, 32:], 0)

    def test_fused_experts(self):
        from aurora2_work.int4 import FusedExperts

        rng = torch.Generator().manual_seed(37)
        gu = torch.randn(4, 64, 16, generator=rng)
        down = torch.randn(4, 16, 32, generator=rng)
        x = torch.randn(4, 16, generator=rng)
        ids = torch.tensor([[2], [0], [3], [2]], dtype=torch.int32)
        weights = torch.tensor([[.7], [.3], [.9], [.2]])
        expected = []
        for row, expert, score in zip(x, ids.flatten(), weights, strict=True):
            gate, up = F.linear(row, gu[expert]).chunk(2)
            expected.append(F.linear(F.silu(gate) * up, down[expert]) * score)
        torch.testing.assert_close(FusedExperts(gu, down)(x, weights, ids),
                                   torch.stack(expected), atol=3e-5, rtol=1e-5)

    def test_exported_expert_mask_has_no_bool_one_hot(self):
        from ai_edge_litert import schema_py_generated as fb
        from litert_torch._convert.interface import Converter
        from aurora2_work.int4 import FusedExperts

        experts = FusedExperts(torch.ones(8, 64, 32), torch.ones(8, 32, 32)).eval()
        conv = Converter()
        for name, length in (("decode", 1), ("prefill_4", 4)):
            inputs = (torch.ones(length, 32), torch.ones(length, 1),
                      torch.zeros(length, 1, dtype=torch.int32))
            conv.add_signature(name, experts, inputs)
        with torch.no_grad():
            data = conv.convert(strict_export=False, lightweight_conversion=True).model_content()
        model = fb.Model.GetRootAs(data)
        for i in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(i)
            graph = model.Subgraphs(sig.SubgraphIndex())
            with self.subTest(signature=sig.SignatureKey()):
                for j in range(graph.OperatorsLength()):
                    op = graph.Operators(j)
                    if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == fb.BuiltinOperator.ONE_HOT:
                        self.assertNotEqual(graph.Tensors(op.Outputs(0)).Type(), fb.TensorType.BOOL)

    def test_hash_history_restarts_only_at_position_zero(self):
        from aurora2_work.aurora2_model import Aurora2
        from aurora2_work.int4 import prepare_int4

        cfg = dict(d_model=4, n_layers=0, n_heads=1, n_kv_heads=1, ffn_dim=32,
                   ffn_shared_dim=32, rope_theta=10000, vocab_size=32,
                   ngram_sizes=[2, 3, 4], ngram_buckets=16384, ngram_dim=1, ngram_seed=1337)
        model = Aurora2(cfg, quantized=False, gpu=True)
        with torch.no_grad():
            model.ng_emb.copy_(torch.arange(16384)[:, None].expand_as(model.ng_emb))
            model.ng_proj.fill_(1)
            model.ng_gate.fill_(1)
        model.prepare_gpu()
        prepare_int4(model)
        clean = torch.zeros(1, 1, 16, 4)
        dirty = clean.clone()
        dirty.flatten()[:3] = torch.tensor([21, 5, 17])
        for tokens, positions in (([3], [0]), ([3, 4, 2, 2], [0, 1, 0, 0])):
            def embed(start, history):
                state = {}
                result = model.embedding(torch.tensor([tokens], dtype=torch.int32),
                                         torch.tensor(positions, dtype=torch.int32) + start,
                                         {"history": history}, state)
                return result, state["history"]

            with self.subTest(length=len(tokens)):
                torch.testing.assert_close(embed(0, dirty), embed(0, clean))
                self.assertFalse(torch.equal(embed(8, dirty)[0], embed(8, clean)[0]))
