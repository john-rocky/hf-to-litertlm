"""Granite Docling v2 family selection and the encoder/decoder shape contract."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from granite_docling_route import check_decoder_shapes, check_shapes, check_vision_shapes
    from vlm_route import PREFILL, supports


class GraniteDoclingRoute(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(ROOT / "scripts"), str(ROOT), *sys.path]))

    config = {
        "model_type": "granite_docling", "image_token_id": 100337,
        "vision_config": {"model_type": "granite_docling_vision", "hidden_size": 768,
                          "image_size": 512, "patch_size": 16, "num_channels": 3, "num_attention_heads": 12,
                          "num_hidden_layers": 12, "scale_factor": 4, "deepstack_visual_indexes": [3, 7, 10],
                          "out_hidden_size": 1024},
        "text_config": {"model_type": "granite_docling_text", "hidden_size": 1024, "num_attention_heads": 16,
                        "num_key_value_heads": 4, "intermediate_size": 2048, "num_hidden_layers": 28,
                        "vocab_size": 133800},
    }

    def test_family(self):
        self.assertTrue(supports(self.config))
        self.assertFalse(supports(dict(self.config, vision_config={})))
        self.assertFalse(supports(dict(self.config, model_type="idefics3")))

    def test_non_string_model_type(self):
        for value in (None, [], {}, 1):
            with self.subTest(value=value):
                self.assertFalse(supports(dict(self.config, model_type=value)))

    def test_pinned_vision_weight_dispatch(self):
        from convert import image_task

        api = Mock()
        args = SimpleNamespace(model="test/granite", task=None)
        report = {"revision": "a" * 40, "decisions": {}}
        for key, task in [("model.vision_model.embeddings.patch_embedding.weight", "vlm"),
                          ("model.text_model.embed_tokens.weight", "text")]:
            with self.subTest(key=key):
                api.parse_safetensors_file_metadata.return_value = SimpleNamespace(tensors={key: None})
                self.assertEqual(image_task(args, report, api, {"model.safetensors"}, "granite_docling"), task)
                api.parse_safetensors_file_metadata.assert_called_with(
                    args.model, "model.safetensors", revision=report["revision"])

    def test_500m_shapes(self):
        check_shapes(self.config)

    def config_2b(self):
        cfg = copy.deepcopy(self.config)
        cfg["density_router_hidden_size"] = None
        cfg["vision_config"].update(hidden_size=1152, intermediate_size=4304, num_attention_heads=16,
                                    num_hidden_layers=27, out_hidden_size=2048, scale_factor=2,
                                    deepstack_visual_indexes=[8, 16, 24], use_fine_route=False)
        cfg["text_config"].update(num_hidden_layers=24, intermediate_size=8192, hidden_size=2048)
        return cfg

    def test_2b_shapes(self):
        cfg = self.config_2b()
        check_shapes(cfg)
        taps = (1, 1024, 4608)
        check_vision_shapes((1, 512, 512, 3), taps, taps, (1, 256, 8192), cfg["vision_config"])

    def test_mixed_2b_decoder_and_500m_tower_refused(self):
        cfg = self.config_2b()
        cfg["vision_config"] = self.config["vision_config"]
        with self.assertRaisesRegex(ValueError, "text_config.hidden_size"):
            check_shapes(cfg)

    def test_2b_router_refused(self):
        cfg = self.config_2b()
        cfg["density_router_hidden_size"] = 128
        with self.assertRaisesRegex(ValueError, "density_router_hidden_size"):
            check_shapes(cfg)

    def test_connector_shapes(self):
        for key, value in [("patch_size", 14), ("scale_factor", 2), ("out_hidden_size", 960),
                           ("deepstack_visual_indexes", [3, 7])]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                cfg = copy.deepcopy(self.config)
                cfg["vision_config"][key] = value
                check_shapes(cfg)

    def test_decoder_shapes(self):
        for key, value in [("num_key_value_heads", 8), ("hidden_size", 2560), ("num_hidden_layers", 24)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                cfg = copy.deepcopy(self.config)
                cfg["text_config"][key] = value
                check_shapes(cfg)

    def test_exported_tensor_shapes(self):
        inputs = (1, 512, 512, 3)
        taps, wide = (1, 1024, 3072), (1, 64, 4096)
        check_vision_shapes(inputs, taps, taps, wide, self.config["vision_config"])
        with self.assertRaisesRegex(ValueError, "connector input"):
            check_vision_shapes(inputs, taps, (1, 1024, 768), wide, self.config["vision_config"])
        with self.assertRaisesRegex(ValueError, "connector output"):
            check_vision_shapes(inputs, taps, taps, (1, 64, 1024), self.config["vision_config"])

    def test_image_token_bounds(self):
        with self.assertRaisesRegex(ValueError, "image_token_id"):
            check_shapes(dict(self.config, image_token_id=133800))

    def test_exported_decoder_contract(self):
        text = self.config["text_config"]
        cache = {f"kv_cache_{kind}_{i}": shape for i in range(text["num_hidden_layers"])
                 for kind, shape in [("k", (1, 4, 4096, 64)), ("v", (1, 4, 64, 4096))]}
        lengths = {"decode": 1, **{f"prefill_{n}": int(n) for n in PREFILL.split(",")}}
        inputs = {name: dict(cache, embeddings=(1, n, 4096)) for name, n in lengths.items()}
        check_decoder_shapes((1, 1, 4096), inputs, text)
        with self.assertRaisesRegex(ValueError, "external embedder"):
            check_decoder_shapes((1, 1, 1024), inputs, text)
        inputs["decode"]["kv_cache_v_27"] = (1, 4, 64, 2048)
        with self.assertRaisesRegex(ValueError, "KV cache shape at layer 27"):
            check_decoder_shapes((1, 1, 4096), inputs, text)
        del inputs["prefill_256"]
        with self.assertRaisesRegex(ValueError, "decoder signatures"):
            check_decoder_shapes((1, 1, 4096), inputs, text)

    def test_size_selects_projection_groups_and_preserves_embedding_groups(self):
        import numpy as np
        import torch
        from docling_v2_work.grouped_graph import column_groups
        from docling_v2_work.quantization import GroupedEmbedding
        from granite_docling_route import decoder_group_width

        for config, group_width in ((self.config, 128), (self.config_2b(), 256)):
            hidden = config["text_config"]["hidden_size"]
            with self.subTest(hidden=hidden):
                width = decoder_group_width(hidden)
                self.assertEqual(width, group_width)
                weight = np.arange(2 * hidden, dtype=np.float32).reshape(2, hidden)
                order = np.arange(hidden)[::-1]
                blocks = column_groups(weight, order, width)
                self.assertEqual(len(blocks), hidden // group_width)
                np.testing.assert_array_equal(np.concatenate(blocks, axis=1), weight[:, order])
                embedding = GroupedEmbedding(torch.nn.Embedding(3, hidden))
                self.assertEqual([w.shape[1] for w in embedding.weights], [128] * (hidden // 128))

    def test_grouping_preserves_float_projection_and_embedding_layout(self):
        import torch
        from docling_v2_work.grouped_graph import column_groups
        from docling_v2_work.quantization import GroupedEmbedding

        generator = torch.Generator().manual_seed(4)
        width = 384
        x = torch.randn(1, 4, width, generator=generator)
        linear = torch.nn.Linear(width, 16, bias=False)
        order = torch.randperm(width, generator=generator).int()
        weights = column_groups(linear.weight.detach().numpy(), order.numpy())
        with self.assertRaisesRegex(ValueError, "permutation"):
            column_groups(linear.weight.detach().numpy(), torch.zeros_like(order).numpy())
        pieces = x.index_select(-1, order).split(128, dim=-1)
        actual = sum(part @ torch.from_numpy(weight).T for part, weight in zip(pieces, weights, strict=True))
        torch.testing.assert_close(actual, linear(x))
        embedding = torch.nn.Embedding(17, width)
        ids = torch.tensor([[13, 0, 16]])
        torch.testing.assert_close(GroupedEmbedding(embedding)(ids), embedding(ids), rtol=0, atol=0)

    def test_grouped_graph_preserves_both_signatures_and_shared_weights(self):
        import numpy as np
        import torch
        from ai_edge_litert.interpreter import Interpreter
        from ai_edge_litert.tools import flatbuffer_utils
        from docling_v2_work.grouped_graph import group_projections
        from tools.gpu_graph.test_fc_int8 import build, weights, write_inline

        weight = weights().astype(np.float32)
        model = build(weight)
        for graph in model.subgraphs:
            dequantize, fc = graph.operators
            graph.tensors[fc.inputs[1]].buffer = graph.tensors[dequantize.inputs[0]].buffer
            graph.tensors[dequantize.inputs[0]].buffer = 0
            graph.tensors[fc.outputs[0]].name += "/Linear_lm_head"
            graph.operators = [fc]
        x = np.random.default_rng(5).standard_normal((1, 3, weight.shape[1])).astype(np.float32)
        order = torch.from_numpy(np.random.default_rng(6).permutation(weight.shape[1]).astype(np.int32))
        with tempfile.TemporaryDirectory() as directory:
            original, grouped = (Path(directory) / name for name in ("original.tflite", "grouped.tflite"))
            write_inline(model, original)
            parsed = flatbuffer_utils.read_model(original)
            # Schema readers can expose these vectors as read-only NumPy views.
            sg = parsed.subgraphs[0]
            activation, weights = sg.operators[0].inputs[:2]
            input_sig = np.array([1, -1, weight.shape[1]], np.int32)
            weight_sig = np.array(weight.shape, np.int32)
            for index, signature in ((activation, input_sig), (weights, weight_sig)):
                signature.setflags(write=False)
                sg.tensors[index].shapeSignature = signature
            with patch.object(flatbuffer_utils, "read_model", return_value=parsed):
                group_projections(original, grouped, {"lm_head": order})
            np.testing.assert_array_equal(weight_sig, weight.shape)
            np.testing.assert_array_equal(sg.tensors[weights].shapeSignature, [weight.shape[0], 128])
            split_act = next(t for t in sg.tensors if t.name == sg.tensors[activation].name + b"/g0")
            np.testing.assert_array_equal(split_act.shapeSignature, [1, -1, 128])
            graph = Interpreter(model_path=str(grouped), num_threads=1)
            for signature in ("a", "b"):
                with self.subTest(signature=signature):
                    result = graph.get_signature_runner(signature)(x=x)["y"]
                    np.testing.assert_allclose(result, x @ weight.T, atol=1e-5)

    def test_fold_shared_projection_scale(self):
        import numpy as np
        from ai_edge_litert import schema_py_generated as fb
        from docling_v2_work.grouped_graph import fold_projection_scales
        from tools.gpu_graph.test_fc_int8 import build, weights

        w = weights().astype(np.float32)
        model = build(w)
        model.operatorCodes[0].builtinCode = fb.BuiltinOperator.MUL
        scalar = fb.BufferT()
        scalar.data = np.array([0.22], np.float32).view(np.uint8)
        model.buffers.append(scalar)
        for graph in model.subgraphs:
            mul, fc = graph.operators
            graph.tensors[mul.inputs[0]].type = fb.TensorType.FLOAT32
            scale = fb.TensorT()
            scale.type, scale.shape, scale.buffer = fb.TensorType.FLOAT32, [1, 1], 2
            mul.inputs.append(len(graph.tensors))
            mul.builtinOptions = fb.MulOptionsT()
            graph.tensors.append(scale)
        fold_projection_scales(model)
        buffers = []
        for graph in model.subgraphs:
            fc, = graph.operators
            buffers.append(graph.tensors[fc.inputs[1]].buffer)
        self.assertEqual(*buffers)
        self.assertIsNone(model.buffers[1].data)
        actual = np.frombuffer(model.buffers[buffers[0]].data, np.float32).reshape(w.shape)
        np.testing.assert_array_equal(actual, w * np.float32(0.22))

    def test_vision_norm_and_gelu_at_large_magnitudes(self):
        import torch
        from docling_v2_work.vision import BoundedTanhGELU, ScaledLayerNorm

        x = torch.tensor([[-21258., -398., -16., 0., 0.5, 16., 398., 21258.]])
        norm = torch.nn.LayerNorm(x.shape[-1], eps=1e-6)
        self.assertFalse(torch.isfinite(x.half().square()).all())
        self.assertTrue(torch.isfinite((x / 256).half().square()).all())
        torch.testing.assert_close(ScaledLayerNorm(norm, 256)(x), norm(x), rtol=0, atol=0)
        torch.testing.assert_close(BoundedTanhGELU()(x), torch.nn.functional.gelu(x, approximate="tanh"),
                                   rtol=0, atol=0)

    def test_fp16_constants_and_gelu_tail(self):
        import torch
        from docling_v2_work.vision import BoundedTanhGELU, ScaledLayerNorm

        norm = torch.nn.LayerNorm(768, eps=1e-6, dtype=torch.float16)
        with torch.no_grad():
            norm.bias.fill_(0.25)
        rows = torch.tensor([0., -2., 32800., 65504.], dtype=torch.float16)[:, None].expand(-1, 768)
        for scale in (4, 8, 16, 64, 256):
            with self.subTest(scale=scale):
                result = ScaledLayerNorm(norm, scale)(rows)
                self.assertEqual(result.dtype, torch.float16)
                torch.testing.assert_close(result, norm.bias.expand_as(rows), rtol=0, atol=0)
        tail = torch.tensor([16., 16.015625, 32800., 65504.], dtype=torch.float16)
        torch.testing.assert_close(BoundedTanhGELU()(tail), tail, rtol=0, atol=0)

    @unittest.skipUnless(os.environ.get("DOCLING_ACTIVATIONS_DIR"), "requires saved encoder replay activations")
    def test_fp16_norm_on_fixture_activations(self):
        import numpy as np
        import torch
        from docling_v2_work.vision import ScaledLayerNorm

        recorded = Path(os.environ["DOCLING_ACTIVATIONS_DIR"])
        norm = ScaledLayerNorm(torch.nn.LayerNorm(768, eps=1e-6, dtype=torch.float16), 8)
        for name in ("formula", "list", "paragraph", "table"):
            with self.subTest(name=name):
                packed = torch.from_numpy(np.load(recorded / f"{name}-enc16.npy")).half()
                # The last two taps are the residual inputs to blocks 8 and 11.
                for residual in packed.split(768, dim=-1)[2:]:
                    self.assertTrue(torch.isfinite(norm(residual)).all())

    def test_empty_phone_reference(self):
        from docling_v2_work.phone_score import score

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            reference = path / "source.json"
            reference.write_text(json.dumps({"images": {}}))
            with self.assertRaisesRegex(ValueError, "no images"):
                score(path / "model.litertlm", "gpu", path, reference)

    def test_phone_prefix_location_tolerance(self):
        from docling_v2_work.phone_score import prefix_within_tolerance

        pieces = {1: "<text>", 2: "A", 3: "B", 10: '<location value="181"/>', 11: '<location value="180"/>',
                  12: '<location value="183"/>', 13: '<location value="184"/>'}
        piece = pieces.__getitem__
        self.assertEqual(prefix_within_tolerance([1, 11, 2], [1, 10, 2], 3, piece),
                         (True, [{"token": 1, "source": 181, "phone": 180}]))
        self.assertTrue(prefix_within_tolerance([1, 12, 2], [1, 10, 2], 3, piece)[0])
        self.assertFalse(prefix_within_tolerance([1, 13, 2], [1, 10, 2], 3, piece)[0])
        self.assertFalse(prefix_within_tolerance([1, 10, 3], [1, 10, 2], 3, piece)[0])
        self.assertFalse(prefix_within_tolerance([1, 2, 10], [1, 10, 2], 3, piece)[0])
        self.assertFalse(prefix_within_tolerance([1, 10], [1, 10, 2], 3, piece)[0])

    def test_multiline_phone_answer(self):
        from docling_v2_work.phone_score import read_answer

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            log = path / "table.log"
            stream = path / "table.stream"
            log.write_bytes(b"I0000 00:00:01.0 12 litert_lm_lib.cc:211] Captured model output: line one\n"
                            b"INFO: [image:1] line two\nI0000 00:00:01.1 12 litert_lm_lib.cc:461] BenchmarkInfo:\n"
                            b"    Decode Turn 1: Processed 2 tokens in 0.1s\n")
            stream.write_bytes(b"\x1b[33mline one\x1b[0m\n")
            with self.assertRaisesRegex(ValueError, "differs from the stream"):
                read_answer(path, "table")
            stream.write_bytes(b"\x1b[33mline one\nINFO: [image:1] line two\x1b[0m\n")
            self.assertEqual(read_answer(path, "table"), ("line one\nINFO: [image:1] line two",
                                                             ["line one\nINFO: [image:1] line two"]))

    def test_phone_memory_dry_run(self):
        work = ROOT / "docling_v2_work"
        fixtures = work / "fixtures"
        prompts = json.loads((fixtures / "prompts.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            check = path / "check"
            check.mkdir()
            remote = "/data/local/tmp/docling with spaces"
            for tokens, backend in ((256, "cpu"), (256, "gpu"), (64, "cpu")):
                with self.subTest(tokens=tokens, backend=backend):
                    cases = {name: {"prompt": prompt, "image_tokens": tokens,
                                    "sha256": hashlib.sha256((fixtures / name).read_bytes()).hexdigest()}
                             for name, prompt in prompts.items()}
                    (check / "source.json").write_text(json.dumps({"images": cases}))
                    plan = subprocess.check_output(
                        [work / "phone_check.sh", "--dry-run", "DEVICE", path / "model", backend, "cpu"],
                        env=dict(os.environ, DOCLING_REMOTE_DIR=remote), text=True)
                    commands = [shlex.split(line) for line in plan.splitlines()]
                    launches = [i for i, cmd in enumerate(commands) if cmd[3:5] == ["shell", "-tt"]]
                    self.assertEqual(len(launches), 4)
                    for i in launches:
                        args = shlex.split(commands[i][5])
                        if tokens == 256 and backend == "cpu":
                            self.assertIn(f"--cache_dir={remote}", args)
                            self.assertNotIn("--disable_cache=true", args)
                        else:
                            self.assertIn("--disable_cache=true", args)
                    if tokens == 64:
                        self.assertNotIn("/proc/meminfo", plan)
                        continue
                    self.assertIn("/proc/meminfo", commands[0][-1])
                    for i in launches:
                        self.assertIn("/proc/meminfo", commands[i - 1][-1])
                    guard = commands[launches[0] - 1][-1]
                    for meminfo, allowed in (("MemAvailable:  1280000 kB", False),
                                              ("MemAvailable: 7340031 kB", False),
                                              ("MemAvailable: 7340032 kB", True),
                                              ("MemTotal: 16000000 kB", False)):
                        (path / "meminfo").write_text(meminfo + "\n")
                        local_guard = guard.replace("/proc/meminfo", shlex.quote(str(path / "meminfo")))
                        result = subprocess.run(["sh", "-c", local_guard], capture_output=True, text=True)
                        self.assertEqual(result.returncode == 0, allowed)
                        if not allowed:
                            self.assertIn("MemAvailable", result.stderr)

    def test_pixel_gpu_pty_captures(self):
        from docling_v2_work.phone_score import read_answer

        # Original streams and the capture/count lines from the independent phone logs.
        captures = json.loads((ROOT / "tests/fixtures/docling-pixel-gpu.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for stem, capture in captures.items():
                (path / f"{stem}.stream").write_bytes(capture["stream"].encode())
                for newline in ("\n", "\r\n"):
                    with self.subTest(stem=stem, log_newline=repr(newline)):
                        log = capture["log"].replace("\n", newline)
                        (path / f"{stem}.log").write_bytes(log.encode())
                        text, pieces = read_answer(path, stem)
                        self.assertEqual(pieces[0], "<doclang>")
                        self.assertEqual(pieces[-1], "</doclang>")
                        self.assertIn(f"Captured model output: {text}{newline}", log)

    def test_phone_stream_with_opencl_startup(self):
        from docling_v2_work.phone_score import read_answer

        info = b"INFO: Loaded OpenCL library with dlopen.\n"
        first = b"\x1b[33m<doclang>\x1b[0m"
        second = b"\x1b[33m<text>\x1b[0m\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "paragraph.log").write_bytes(
                b"Captured model output: <doclang><text>\nDecode Turn 1: Processed 3 tokens in 0.1s\n")
            stream = path / "paragraph.stream"
            for prefix in (b"", info, info + b"INFO: Ready.\n"):
                with self.subTest(prefix=prefix):
                    stream.write_bytes(prefix + first + second)
                    self.assertEqual(read_answer(path, "paragraph"), ("<doclang><text>", ["<doclang>", "<text>"]))
            for raw in (b"warning\n" + first + second, info + b"\n" + first + second,
                        info.rstrip() + first + second, first + info + second, first + second + info):
                with self.subTest(raw=raw):
                    stream.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, "stream framing"):
                        read_answer(path, "paragraph")
