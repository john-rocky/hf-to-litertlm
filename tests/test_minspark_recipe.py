"""The min-spark checkpoints share their graph but have distinct code and source rows."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from remote_code import MINSPARK_16, MINSPARK_17, Refused, minspark_recipe, vet
from verify_continuation import NEW_TOKENS, OPENINGS


class MinSparkRecipe(unittest.TestCase):
    def test_revision_bindings(self):
        for source, vocab in ((MINSPARK_16, 4096), (MINSPARK_17, 4160)):
            with self.subTest(source=source):
                rc = minspark_recipe(source)
                entry = vet("minspark", rc.requires, rc.code_blobs, "text-generation", None, source)
                self.assertEqual(entry.requires["vocab_size"], vocab)
                self.assertEqual(entry.recipes, ("int8",))
                ref = json.loads((ROOT / entry.reference[source]).read_text())
                self.assertEqual((ref["source"], ref["stop"], ref["new_tokens"]), (source, [2], NEW_TOKENS))
                self.assertEqual([r["prompt"] for r in ref["prompts"]], list(OPENINGS))
                self.assertTrue(all(r["source_prompt_ids"][0] == 2 for r in ref["prompts"]))

    def test_rejects_unreviewed_combinations(self):
        rc = minspark_recipe(MINSPARK_16)
        for name, other in minspark_recipe(MINSPARK_17).code_blobs.items():
            with self.subTest(name=name), self.assertRaises(Refused) as exc:
                vet("minspark", rc.requires, {**rc.code_blobs, name: other}, "text-generation", None, MINSPARK_16)
            self.assertEqual(exc.exception.reason, "remote_recipe_code_changed")
        for src, changes, template in ((MINSPARK_17, {}, None), (MINSPARK_16, {"effort": "high"}, None),
                                       (MINSPARK_16, {}, ""), (MINSPARK_16 + "0", {}, None)):
            with self.subTest(source=src, changes=changes, template=template), self.assertRaises(Refused):
                vet("minspark", {**rc.requires, **changes}, rc.code_blobs, "text-generation", template, src)

    def test_16_refuses_invalid_gpu_graph_before_install(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from ai_edge_litert import schema_py_generated as fb
        import convert
        from test_gpu_recipe_limits import bundle

        sys.path.insert(0, str(ROOT / "minspark_work"))
        import convert_minspark

        def invalid(stage):
            return bundle(stage, fb.BuiltinOperator.BROADCAST_TO, [1], [],
                          decoder_options=dict(shape=[4], expose_body=True))

        with TemporaryDirectory() as tmp:
            snap = Path(tmp)
            out = snap / "out"
            out.mkdir()
            installed = out / "min-spark_int8.litertlm"
            installed.write_bytes(b"previous")
            mid, rev = MINSPARK_16.split("@")
            rc = minspark_recipe(MINSPARK_16)
            with patch.object(convert, "run_remote_writer", side_effect=lambda r, rc, m, v, stage, *a: invalid(stage)):
                with self.assertRaises(SystemExit) as refused:
                    convert.convert_via_remote_recipe({"decisions": {}, "output_dir": str(out)},
                                                      rc, mid, rev, out, "min-spark", "int8")
                self.assertEqual(refused.exception.code, 2)
            (snap / "config.json").write_text(json.dumps(rc.requires))
            def pack(source, cfg, model, tflite, cache, template, dest, **kwargs):
                invalid(Path(dest).parent).replace(dest)
                return {"tflite": tflite}
            with patch.object(sys, "argv", ["min-spark", str(snap), str(out), "--source-id", MINSPARK_16]), \
                    patch.object(convert_minspark, "verify_snapshot"), patch.object(convert_minspark, "load"), \
                    patch.object(convert_minspark, "export_graph"), patch.object(convert_minspark, "quantize"), \
                    patch.object(convert_minspark, "verify_tokenizer"), patch.object(convert_minspark, "bundle", pack):
                with self.assertRaisesRegex(ValueError, "BROADCAST_TO"):
                    convert_minspark.main()
            self.assertEqual(installed.read_bytes(), b"previous")

    def test_rotary_interleaving(self):
        import torch
        sys.path.insert(0, str(ROOT / "minspark_work"))
        from minspark_model import rotate

        for heads in (2, 6):
            for tokens in (1, 16):
                x = torch.randn(1, heads, tokens, 48)
                angles = torch.randn(tokens, 24)
                cos, sin = angles.cos(), angles.sin()
                even, odd = x[..., ::2], x[..., 1::2]
                expected = torch.empty_like(x)
                expected[..., ::2] = even * cos - odd * sin
                expected[..., 1::2] = even * sin + odd * cos
                torch.testing.assert_close(rotate(x, cos, sin), expected, rtol=0, atol=0)

    def test_decoder_tensor_ranks_and_axis_zero_gathers(self):
        from tempfile import TemporaryDirectory
        from ai_edge_litert import schema_py_generated as fb

        sys.path.insert(0, str(ROOT / "minspark_work"))
        from convert_minspark import export_graph, quantize
        from minspark_model import MinSpark, RMSNorm
        import torch

        # Include each block type and a live document mask in prefill.
        cfg = dict(dim=16, ffn_hidden=32, n_heads=2, n_kv_heads=1, prelude_layers=1, coda_layers=1,
                   body_blocks=1, train_loops=1, max_loops=1, lora_rank=4, ddl_k_eps=0.01,
                   ddl_v_sigmoid_scale=1.0, vocab_size=16, doc_mask_eos=2,
                   max_seq_len=12, rope_base=10000.)
        with TemporaryDirectory() as directory:
            graph_path = Path(directory) / "float.tflite"
            decoder = MinSpark(cfg).eval()
            for module in decoder.modules():
                if isinstance(module, RMSNorm):
                    torch.nn.init.ones_(module.weight)
            export_graph(decoder, 4, cfg["max_seq_len"], graph_path)
            int8 = Path(directory) / "int8.tflite"
            quantize(graph_path, int8)
            model = fb.Model.GetRootAs(int8.read_bytes(), 0)
        self.assertEqual(model.SubgraphsLength(), 2)
        for i in range(2):
            graph = model.Subgraphs(i)
            with self.subTest(graph=graph.Name()):
                for j in range(graph.TensorsLength()):
                    tensor = graph.Tensors(j)
                    self.assertLessEqual(max(tensor.ShapeLength(), tensor.ShapeSignatureLength()), 4, tensor.Name())
                tables = []
                for j in range(graph.OperatorsLength()):
                    op = graph.Operators(j)
                    code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
                    self.assertNotEqual(code, fb.BuiltinOperator.GATHER_ND)
                    if code == fb.BuiltinOperator.GATHER:
                        options = fb.GatherOptions()
                        options.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
                        self.assertEqual(options.Axis(), 0)
                        tables.append(tuple(graph.Tensors(op.Inputs(0)).ShapeAsNumpy()))
                self.assertCountEqual(tables, [(12,), (12, 8)])

    def test_packed_suppression_by_revision(self):
        import shutil
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import litert_torch
        import numpy as np
        import torch
        from ai_edge_litert.interpreter import Interpreter
        from litert_lm_builder import litertlm_header_schema_py_generated as header
        from litert_lm_builder.litertlm_peek import read_litertlm_header

        sys.path.insert(0, str(ROOT / "minspark_work"))
        import convert_minspark
        from convert import packed_llm_metadata

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(4096, 8)

            def forward(self, tokens):
                return {"logits": torch.nn.functional.linear(self.embed(tokens), self.embed.weight)}

            def state_shapes(self, cache):
                return {}

        ids = [12, 15]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model = Decoder().eval()
            src = directory / "float.tflite"
            example = {"tokens": torch.zeros(1, dtype=torch.int32)}
            graph = litert_torch.signature("decode", model, sample_kwargs=example)
            graph.signature("prefill_16", model, sample_kwargs={"tokens": torch.zeros((1, 16), dtype=torch.int32)})
            graph.convert().export(str(src))
            (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": 2, "suppress_tokens": ids}))
            (directory / "tokenizer.json").write_text("{}")
            for source in (MINSPARK_16, MINSPARK_17):
                with self.subTest(source=source):
                    out = directory / source.split("@")[1]
                    (directory / "config.json").write_text(json.dumps(minspark_recipe(source).requires))
                    args = ["convert_minspark.py", str(directory), str(out), "--source-id", source]
                    with patch.object(sys, "argv", args), patch.object(convert_minspark, "verify_snapshot"), \
                            patch.object(convert_minspark, "load", return_value=model), \
                            patch.object(convert_minspark, "export_graph", side_effect=lambda *a: shutil.copy(src, a[-1])):
                        convert_minspark.main()
                    bundle, = out.glob("*.litertlm")
                    md = packed_llm_metadata(bundle)
                    self.assertEqual(md.HasField("suppress_tokens"), source == MINSPARK_16)
                    self.assertEqual(list(md.suppress_tokens.ids), ids if source == MINSPARK_16 else [])
                    self.assertEqual(list(md.start_token.token_ids.ids), [2])
                    secs = read_litertlm_header(str(bundle), sys.stdout).SectionMetadata()
                    graph, = (s for i in range(secs.ObjectsLength()) if
                              (s := secs.Objects(i)).DataType() == header.AnySectionDataType.TFLiteModel)
                    data = bundle.read_bytes()[graph.BeginOffset():graph.EndOffset()]
                    record = json.loads((out / "build.json").read_text())
                    self.assertEqual(Path(record["tflite"]).read_bytes(), data)
                    interpreter = Interpreter(model_content=data, num_threads=1)
                    decode = interpreter.get_signature_runner("decode")
                    logits = decode(tokens=np.array([1], dtype=np.int32))["logits"].flatten()
                    self.assertTrue(np.isfinite(np.delete(logits, ids if source == MINSPARK_17 else [])).all())
                    self.assertEqual(np.flatnonzero(np.isneginf(logits)).tolist(), ids if source == MINSPARK_17 else [])
