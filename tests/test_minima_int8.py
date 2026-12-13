"""Exercise both family quantizers on two signatures with scalar and tied multi-row weights."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import litert_torch
import torch
from ai_edge_litert import schema_py_generated as fb

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "minspark_work"), str(ROOT / "klm_work")]
import convert_klm
import convert_minspark


def pinned_tree(directory):
    entries = []
    for path in directory.iterdir():
        data = path.read_bytes()
        blob_id = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if path.suffix == ".safetensors" else None
        entries.append(SimpleNamespace(path=path.name, size=len(data), blob_id=blob_id, lfs=lfs))
    return entries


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
            # Exercise the min-spark CLI handoff, including authentication and
            # quantization. Keep the two-signature graph for inspection below.
            from remote_code import MINSPARK_16, minspark_recipe
            snap = directory / "snapshot"
            snap.mkdir()
            cfg = minspark_recipe(MINSPARK_16).requires
            (snap / "config.json").write_text(json.dumps(cfg))
            (snap / "tokenizer.json").write_text("{}")
            args = ["convert_minspark.py", str(snap), d, "--source-id", MINSPARK_16]

            def pack(snapshot, cfg, model, graph, cache, template, output, **kwargs):
                shutil.copyfile(graph, spark)
                Path(output).touch()
                return {"tflite": str(graph)}

            with patch.object(sys, "argv", args), \
                    patch("huggingface_hub.HfApi.list_repo_tree", return_value=pinned_tree(snap)) as tree, \
                    patch.object(convert_minspark, "load"), patch.object(convert_minspark, "bundle", side_effect=pack), \
                    patch.object(convert_minspark, "verify_tokenizer"), \
                    patch.object(convert_minspark, "export_graph", side_effect=lambda *args: shutil.copy(src, args[-1])):
                convert_minspark.main()
            repo, revision = MINSPARK_16.split("@")
            tree.assert_called_once_with(repo, revision=revision, recursive=True)
            spark_float_lookup = directory / "spark_float_lookup.tflite"
            convert_minspark.quantize(src, spark_float_lookup, float_lookup_tables=True)
            for path in [directory / "klm_fp32_quantized.tflite", spark, spark_float_lookup]:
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
                            if rows == 1 or (path == spark_float_lookup and code == fb.BuiltinOperator.EMBEDDING_LOOKUP):
                                self.assertEqual(weight.Type(), fb.TensorType.FLOAT32)
                                self.assertFalse(weight.Quantization() and weight.Quantization().ScaleLength())
                            else:
                                self.assertEqual(weight.Type(), fb.TensorType.INT8)
                                q = weight.Quantization()
                                self.assertEqual((q.QuantizedDimension(), q.ScaleLength(), q.ZeroPointLength()),
                                                 (0, rows, rows))
                                self.assertFalse(q.ZeroPointAsNumpy().any())
                        self.assertCountEqual(seen, [1, 12, 12])

    def test_standalone_klm_refuses_substituted_weights(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from remote_code import KLM_BASE

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / KLM_BASE.split("@")[1]
            snap.mkdir()
            (snap / "tokenizer_config.json").write_text("{}")
            weights = snap / "model.safetensors"
            weights.write_bytes(b"pinned")
            tree = pinned_tree(snap)
            weights.write_bytes(b"edited")
            out = Path(tmp) / "out"
            args = ["convert_klm.py", str(snap), str(out), "--gpu-compatible-int8"]
            for flags in (["--gpu-compatible-int8"], ["--recipe", "gpu"]):
                with patch.object(sys, "argv", args[:-1] + flags), patch("huggingface_hub.HfApi.list_repo_tree", return_value=tree), \
                        patch.object(convert_klm, "build_model", side_effect=AssertionError("loaded edited weights")) as load, redirect_stderr(StringIO()) as err:
                    with self.assertRaises(SystemExit):
                        convert_klm.main()
                self.assertIn("model.safetensors", err.getvalue())
                self.assertIn(KLM_BASE, err.getvalue())
                load.assert_not_called()
                self.assertFalse(out.exists())


    def test_klm_int8_revision_dispatch(self):
        import convert
        from remote_code import KLM_15, KLM_BASE, KLM_CHAT, klm_recipe

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            report = {"decisions": {"remote_recipe": {"model_type": "klm"}}}
            with patch("huggingface_hub.snapshot_download", return_value=tmp), \
                    patch.object(convert.subprocess, "run") as run:
                run.return_value.returncode = 0
                for source, recipe, expected in (
                        (KLM_15, "int8", True), (KLM_BASE, "int8", True),
                        (KLM_15 + "0", "int8", False), (KLM_15.replace("MinimaLabs/", "other/"), "int8", False),
                        (KLM_CHAT[:-1] + "0", "int8", False), (KLM_CHAT.replace("MinimaLabs/", "other/"), "int8", False),
                        (KLM_CHAT, "int4", False), (KLM_BASE, "gpu", False)):
                    with self.subTest(source=source, recipe=recipe):
                        model_id, rev = source.split("@")
                        (directory / f"model_{recipe}.litertlm").touch()
                        # Even an eligible family recipe needs the exact source ID.
                        convert.run_remote_writer(report, klm_recipe(KLM_15), model_id, rev,
                                                          directory, "model", recipe)
                        cmd = run.call_args.args[0]
                        self.assertEqual("--gpu-compatible-int8" in cmd, expected)
                        if expected:
                            self.assertEqual(cmd[cmd.index("--source-id") + 1], source)

    def test_klm_chat_int8_inputs(self):
        source = "MinimaLabs/KLM-1.6-Chat@8fb7672abf4334913d92627c1bd2b568e0c7e5c1"
        author = (ROOT / "tests/fixtures/klm/chat_template.jinja").read_text()
        self.check_klm_int8_inputs(source, author)

    def test_klm_base_int8_inputs(self):
        from remote_code import KLM_BASE
        self.check_klm_int8_inputs(KLM_BASE)

    def test_klm_15_int8_inputs(self):
        from remote_code import KLM_15
        self.check_klm_int8_inputs(KLM_15)

    def check_klm_int8_inputs(self, source, author_template=None):
        from subprocess import CompletedProcess
        import convert
        from litert_lm_builder.runtime.proto import llm_metadata_pb2
        from remote_code import klm_recipe

        # Exercise the pinned model dispatch, quantizer and packer with
        # two small blocks (one recurrent and one attention) and no Hub access.
        cfg = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, attention_every=2,
                   num_attention_heads=4, num_key_value_heads=2, rope_theta=10000., rms_norm_eps=1e-6,
                   gdn_heads=2, gdn_head_dim=8, decay_floor=-20., gdn_norm_eps=1e-5,
                   vocab_size=40, n_bigrams=12, n_trigrams=8, ngram_dim=8, eos_token_id=2)
        model = convert_klm.ke.KLMStatic(cfg, [16]).eval()
        with torch.no_grad():
            model.queries.normal_()
            model.blocks[0].mixer.conv_w.normal_()
        name, revision = source.split("@")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "tokenizer.json").write_text("{}")
            tokenizer_config = {"chat_template": author_template} if author_template else {}
            (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
            (directory / "generation_config.json").write_text(json.dumps({"suppress_tokens": [39]}))

            def run_writer(cmd, **kwargs):
                with patch.object(sys, "argv", [*cmd[1:], "--cache", "32", "--prefill", "16"]), \
                        patch.object(convert_klm, "build_model", return_value=(cfg, model)):
                    return CompletedProcess(cmd, convert_klm.main())

            report = {"decisions": {"remote_recipe": {"model_type": "klm"}}}
            with patch("huggingface_hub.snapshot_download", return_value=tmp), \
                    patch("huggingface_hub.HfApi.list_repo_tree", return_value=pinned_tree(directory)) as tree, \
                    patch.object(convert, "subprocess") as subprocess:
                subprocess.run.side_effect = run_writer
                bundle = convert.convert_via_remote_recipe(report, klm_recipe(source), name, revision,
                                                          directory, name.split("/")[-1], "int8")
            tree.assert_called_once_with(name, revision=revision, recursive=True)
            build = json.loads((directory / "build.json").read_text())
            graph = fb.Model.GetRootAs(Path(build["tflite"]).read_bytes(), 0)
            self.assertEqual(graph.SignatureDefsLength(), 2)
            for i in range(graph.SignatureDefsLength()):
                sig = graph.SignatureDefs(i)
                g = graph.Subgraphs(sig.SubgraphIndex())
                with self.subTest(signature=sig.SignatureKey()):
                    inputs = {s.Name().decode(): g.Tensors(s.TensorIndex()).Type()
                              for s in (sig.Inputs(j) for j in range(sig.InputsLength()))}
                    states = {f"kv_cache_{k}": fb.TensorType.FLOAT32 for k in model.state_shapes(32)}
                    self.assertEqual(inputs, {"tokens": fb.TensorType.INT32, "input_pos": fb.TensorType.INT32,
                                              "mask": fb.TensorType.FLOAT32, **states})
                    tables = []
                    for j in range(g.OperatorsLength()):
                        op = g.Operators(j)
                        if graph.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == fb.BuiltinOperator.EMBEDDING_LOOKUP:
                            tables.append(g.Tensors(op.Inputs(1)).Type())
                    self.assertEqual(tables, [fb.TensorType.FLOAT32] * 3)
                    if sig.SignatureKey() == b"decode":
                        logits, = (sig.Outputs(j).TensorIndex() for j in range(sig.OutputsLength())
                                   if sig.Outputs(j).Name() == b"logits")
                        op = g.Operators(g.OperatorsLength() - 1)
                        self.assertEqual(op.Outputs(0), logits)
                        self.assertEqual(graph.OperatorCodes(op.OpcodeIndex()).BuiltinCode(), fb.BuiltinOperator.MINIMUM)
                        greater, select = (g.Operators(g.OperatorsLength() - n) for n in (3, 2))
                        self.assertEqual([graph.OperatorCodes(node.OpcodeIndex()).BuiltinCode()
                                          for node in (greater, select)],
                                         [fb.BuiltinOperator.GREATER, fb.BuiltinOperator.SELECT_V2])
                        self.assertEqual(select.Inputs(0), greater.Outputs(0))
                        self.assertEqual(select.Outputs(0), op.Inputs(0))
                        floor = graph.Buffers(g.Tensors(greater.Inputs(1)).Buffer()).DataAsNumpy()
                        self.assertEqual(floor.view("<f4").item(), -32768.)
                        ceilings = graph.Buffers(g.Tensors(op.Inputs(1)).Buffer()).DataAsNumpy().view("<f4")
                        self.assertEqual(ceilings.tolist(), [65504.] * 39 + [-65504.])
            metadata = llm_metadata_pb2.LlmMetadata.FromString(bundle.with_suffix(".llm_metadata.pb").read_bytes())
            self.assertFalse(metadata.HasField("suppress_tokens"))
            if author_template:
                packed = convert.packed_llm_metadata(bundle)
                self.assertEqual(build["bundle_sha256"], hashlib.sha256(bundle.read_bytes()).hexdigest())
                channel, = packed.channels
                self.assertEqual((channel.channel_name, channel.start, channel.end), ("thought", "<think>", "</think>"))
                self.assertFalse(packed.HasField("suppress_tokens"))
                self.assertEqual(packed.jinja_prompt_template, (ROOT / "klm_work/chat_template.lite.jinja").read_text())
