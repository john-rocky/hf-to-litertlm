"""Offline checks for the standalone Qwen3.5 image scripts."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image
from tokenizers import pre_tokenizers, processors
from transformers import (AutoModelForImageTextToText, AutoProcessor, Qwen2Tokenizer,
                          Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor)
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

import convert_qwen35_vision as vision
import export_qwen35vl_decoder as decoder
import vision_quant_ab as ab
from build_qwen35vl_bundle import JINJA
from hf_oracle_gen import image_inputs


class Standalone(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("QWEN35_MROPE", None)
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(7)

    def test_sequential_recipes_ignore_inherited_position_switch(self):
        scripts = self.out / "scripts"
        scripts.mkdir()
        (self.out / "qwen35_work/litert-torch-qwen35").mkdir(parents=True)
        (self.out / "config.json").touch()
        # Substitute local commands for the Hub and model tools. Record the mode
        # at each shared entry point and let the recipes list their output files.
        for name, body in (("hf", "pwd"), ("ls", "exit 0"),
                           ("tool", 'echo "$1 ${QWEN35_MROPE:-0}" >> "$LOG"')):
            command = self.out / name
            command.write_text("#!/bin/bash\n" + body + "\n")
            command.chmod(0o755)
        log = self.out / "calls"
        env = dict(os.environ, PATH=f"{self.out}:{os.environ['PATH']}", LOG=str(log),
                   QWEN35_MROPE="1", FIXTURE_SRC=str(self.out))
        for key in ("PY_EXPORT", "PY_VISION", "PY_HF", "LITERT_LM", "PY_SWAP", "SWAP_CLI"):
            env[key] = str(self.out / "tool")
        for family in ("minicpm_ocr_1_0", "minicpmv47_1b", "xiaomi_ocr_0"):
            with self.subTest(family=family):
                script = scripts / f"ship_{family}.sh"
                shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / script.name, script)
                log.write_text("")
                subprocess.run(["bash", script], env=env, check=True, stdout=subprocess.DEVNULL)
                modes = dict(line.split() for line in log.read_text().splitlines())
                self.assertEqual(modes["qwen35vl_work/export_qwen35vl_decoder.py"], "0")
                if family == "xiaomi_ocr_0":
                    self.assertEqual(modes["qwen35vl_work/convert_qwen35_vision.py"], "0")
                    self.assertEqual(modes["qwen35vl_work/vision_quant_ab.py"], "0")

    def test_decoder_defaults_to_original_export(self):
        self.check_decoder(16)

    def test_decoder_with_position_channels(self):
        os.environ["QWEN35_MROPE"] = "1"
        self.check_decoder(20)

    def check_decoder(self, width):
        from litert_torch.generative.export_hf.core.external_emb import exportable_module as ext
        from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
        from types import SimpleNamespace

        def export(**kwargs):
            table = torch.nn.Embedding(2, 16)
            embed = ext.LiteRTExportableModuleForEmbedder(table)
            token = torch.tensor([[1]], dtype=torch.int32)
            embeddings = embed(token)["embeddings"]
            self.assertEqual(embeddings.shape, (1, 1, width))
            self.assertTrue(torch.equal(embeddings[..., :16], table(token)))
            self.assertEqual(embeddings[..., 16:].count_nonzero().item(), 0)
            factory = ext.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder
            module = factory(torch.nn.Identity(), ExportableModuleConfig(model="test"))
            if width == 16:
                self.assertFalse(hasattr(module, "channels"))
            inputs, _ = module._get_input(1, 4, None, SimpleNamespace(hidden_size=16))
            self.assertEqual(inputs["embeddings"].shape, (1, 4, width))

        with patch.object(sys, "argv", ["decoder", "model", str(self.out)]), \
                patch("quantizer_compat.checkout_export", return_value=Mock(side_effect=export)) as checkout, \
                patch.object(decoder, "find_tflites", return_value=("emb", "dec")), \
                patch.object(decoder, "quant_decoder", return_value=0):
            decoder.main()
            checkout.return_value.assert_called_once()

    def test_adapter_defaults_to_hidden_size(self):
        adapter, embeddings, options = self.run_adapter()
        self.assertFalse(hasattr(adapter, "channels"))
        self.assertNotIn("do_resize", options)
        self.assertEqual(embeddings.shape, (1, 6, 24))

    def test_adapter_rectangular_positions(self):
        os.environ["QWEN35_MROPE"] = "1"
        _, embeddings, options = self.run_adapter()
        self.assertIs(options["do_resize"], False)
        self.assertEqual(embeddings.shape, (1, 6, 28))
        self.assertEqual(embeddings[0, :, -4:].tolist(), [
            [0, 0, 0, 0], [1, 0, 1, 0], [2, 0, 2, 0],
            [3, 1, 0, 1], [3, 1, 1, 1], [3, 1, 2, 1]])

    def run_adapter(self):
        cfg = qwen.Qwen3_5VisionConfig(depth=1, hidden_size=16, num_heads=2, intermediate_size=32,
                                       out_hidden_size=24, patch_size=16, spatial_merge_size=2)
        model = Mock()
        model.model.visual = qwen.Qwen3_5VisionModel(cfg).eval()
        processor = Mock()
        processor.image_processor = Mock(wraps=Qwen2VLImageProcessor(patch_size=16, merge_size=2))
        with patch.multiple(vision, OUT=str(self.out), FIXTURES=str(self.out), IMG_H=64, IMG_W=96,
                            GRID_H=4, GRID_W=6, N_PATCH=24, N_TOK=6), \
                patch.object(AutoModelForImageTextToText, "from_pretrained",
                             return_value=(model, {"missing_keys": []})), \
                patch.object(AutoProcessor, "from_pretrained", return_value=processor), \
                patch.object(vision.litert_torch, "convert") as convert, \
                patch.object(vision, "op_hist", return_value={}), \
                patch.object(vision, "quantize_int8", return_value=0), \
                patch.object(vision, "tfl_run") as run:
            # Feed the eager modules back through the float and int8 parity checks.
            convert.return_value.export.side_effect = lambda path: Path(path).touch()
            def eager(path, x):
                module, _ = convert.call_args_list[int("adapter" in Path(path).name)].args
                return module(x).detach().numpy()
            run.side_effect = eager
            vision.main()
            result = json.loads((self.out / "result.json").read_text())
            self.assertTrue(result["ok"], result)
            adapter, sample = convert.call_args.args
            return adapter, adapter(*sample), processor.image_processor.call_args.kwargs

    def test_quant_ab_keeps_all_columns(self):
        model = Mock()
        reference = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        model.eval.return_value.model.visual.return_value.pooler_output = reference
        processor = Mock()
        processor.image_processor.return_value = {"pixel_values": None, "image_grid_thw": None}
        for part in ("vision_adapter", "vision_encoder"):
            for suffix in ("", "_fp16", "_int8"):
                (self.out / f"{part}{suffix}.tflite").touch()
        with patch.multiple(ab, VIS=str(self.out), FIXTURE_FILES=[], IMG_W=64, IMG_H=64), \
                patch.object(AutoModelForImageTextToText, "from_pretrained", return_value=model), \
                patch.object(AutoProcessor, "from_pretrained", return_value=processor), \
                patch.object(ab, "tfl_run", return_value=reference.numpy()[None]):
            ab.main()
            self.assertNotIn("do_resize", processor.image_processor.call_args.kwargs)
        result = json.loads((self.out / "quant_ab.json").read_text())
        self.assertEqual(result["max_abs_diff"]["fp16/int8"]["noise"], 0)

    def processor(self):
        vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        tok = Qwen2Tokenizer(vocab=vocab, merges=[])
        tok.add_special_tokens({"additional_special_tokens": [
            "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>"]})
        proc = Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2),
                                tokenizer=tok, video_processor=Qwen3VLVideoProcessor())
        proc.chat_template = JINJA.replace("<image_soft_token>", "<|image_pad|>")
        return proc

    def test_template_bos_is_added_once(self):
        proc = self.processor()
        tok = proc.tokenizer
        tok.bos_token = "<|im_start|>"
        tok.backend_tokenizer.post_processor = processors.TemplateProcessing(
            single="<|im_start|> $A", special_tokens=[(tok.bos_token, tok.bos_token_id)])
        im = Image.new("RGB", (32, 32))
        template = proc.chat_template
        for prefix in ("", "prefix"):
            with self.subTest(prefix=prefix):
                proc.chat_template = prefix + template
                ids = image_inputs(proc, im, "x")["input_ids"][0]
                self.assertEqual(ids[0].item(), tok.bos_token_id)
                self.assertNotEqual(ids[1].item(), tok.bos_token_id)

    def test_fixed_png_matches_oracle_processor_pixels(self):
        import numpy as np
        import hf_oracle_gen as oracle
        from fixtures import IMAGES, comparison_fixtures

        size = (96, 64)
        source = Image.fromarray(np.arange(37 * 41 * 4, dtype=np.uint8).reshape(37, 41, 4))
        for name in IMAGES:
            source.save(self.out / name)
        expected = np.asarray(source.convert("RGB").resize(size, Image.Resampling.BICUBIC))
        fixed = comparison_fixtures(self.out, self.out / "fixed", size)
        processor = self.processor()
        captured = Mock(side_effect=processor)
        captured.apply_chat_template = processor.apply_chat_template
        captured.tokenizer = processor.tokenizer
        with patch.object(Image.Image, "resize", side_effect=AssertionError("second resize")), \
                patch.object(oracle, "FIXTURES", str(fixed)), patch.object(oracle, "SIZE", size), \
                patch.object(oracle, "OUT", str(self.out / "full.json")), patch.object(oracle, "PROMPTS", ["Hi"]), \
                patch.object(oracle, "POS1D", False), patch.object(AutoProcessor, "from_pretrained", return_value=captured), \
                patch.object(AutoModelForImageTextToText, "from_pretrained") as load:
            os.environ.pop("TEXT_REFERENCE", None)
            model = load.return_value.eval.return_value.to.return_value
            model.generate.return_value = torch.zeros((1, 100), dtype=torch.long)
            captured.decode.return_value = "ok"
            oracle.main()
        self.assertEqual(captured.call_count, len(IMAGES))
        for name, call, generation in zip(IMAGES, captured.call_args_list, model.generate.call_args_list):
            self.assertIs(call.kwargs["do_resize"], False)
            self.assertEqual(generation.kwargs["image_grid_thw"].tolist(), [[1, 4, 6]])
            with Image.open(fixed / name) as png:
                self.assertEqual((png.format, png.mode, png.size), ("PNG", "RGB", size))
                np.testing.assert_array_equal(expected, np.asarray(png))
                np.testing.assert_array_equal(np.asarray(call.kwargs["images"][0]), np.asarray(png))

    def test_changed_pixel_is_rejected(self):
        from fixtures import IMAGES, comparison_fixtures

        for name in IMAGES:
            Image.new("RGB", (32, 32)).save(self.out / name)
        save = Image.Image.save
        def corrupt(image, *args, **kwargs):
            changed = image.copy()
            changed.putpixel((0, 0), (1, 0, 0))
            save(changed, *args, **kwargs)
        with patch.object(Image.Image, "save", corrupt), self.assertRaisesRegex(ValueError, "RGB pixels"):
            comparison_fixtures(self.out, self.out / "fixed", (64, 32))

    def test_grid_without_thinking_variable(self):
        proc = self.processor()
        self.assertNotIn("enable_thinking", proc.chat_template)
        for size, grid in [((32, 32), [1, 2, 2]), ((544, 1216), [1, 76, 34])]:
            with self.subTest(size=size):
                inputs = image_inputs(proc, Image.new("RGB", size), "Hi")
                self.assertEqual(inputs["image_grid_thw"].tolist(), [grid])
                self.assertEqual((inputs["input_ids"] == proc.image_token_id).sum().item(), grid[1] * grid[2] // 4)
