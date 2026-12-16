#!/usr/bin/env python3
"""scripts/convert.py install_tokenizer_null_guard and runtime_error_line.

The guard: a tokenizer.json with "pre_tokenizer": null (microsoft/Phi-tiny-MoE-instruct) passes litert-torch's
export_tokenizer as the HF tokenizer.json instead of raising inside _maybe_patch_tokenizer and falling back to a
sentencepiece file the runtime refuses. A BPE tokenizer.json with a Metaspace pre-tokenizer and byte-level pieces
still gets litert-torch's ByteLevel patch. The error line: the absl error line of a failed engine creation wins over
the INFO line printed after it. Needs the conversion environment (litert_torch).

    python3 scripts/test_tokenizer_null_guard.py
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("convert", HERE / "convert.py")
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)

# the last stderr lines of chat_template_dual.py --runtime-render on the Phi-tiny-MoE bundle (98.86, 2026-12-09)
PHI_STDERR = """INFO: [compiled_model.cc:829] Flatbuffer model initialized directly from incoming litert model.
E0000 00:00:1796757029.367495  842185 engine.cc:854] Failed to create engine: INTERNAL: piece must not be empty.
=== Source Location Trace: ===
third_party/sentencepiece/src/model_interface.cc:108
RuntimeError: Failed to create LiteRT-LM engine for /x/Phi-tiny-MoE-instruct_int8.litertlm
INFO: [accelerator_registry.cc:43] DestroyAccelerator: ptr=0x37702400, name=GPU WebGPU""".splitlines()


class ErrorLine(unittest.TestCase):
    def test_absl_error_line_wins(self):
        self.assertEqual(cv.runtime_error_line(PHI_STDERR, 1),
                         "Failed to create engine: INTERNAL: piece must not be empty.")

    def test_error_word_line_next(self):
        err = ["INFO: loading", "RuntimeError: Failed to create LiteRT-LM engine for x", "INFO: [a.cc:1] Destroy"]
        self.assertEqual(cv.runtime_error_line(err, 1), "RuntimeError: Failed to create LiteRT-LM engine for x")

    def test_last_line_or_exit(self):
        self.assertEqual(cv.runtime_error_line(["something odd"], 1), "something odd")
        self.assertEqual(cv.runtime_error_line([], 3), "exit 3")


class NullGuard(unittest.TestCase):
    def setUp(self):
        from litert_torch.generative.export_hf.core import export_lib
        self.export_lib = export_lib
        self.orig = export_lib._maybe_patch_tokenizer
        self.report = {"decisions": {}}
        cv.install_tokenizer_null_guard(self.report)

    def tearDown(self):
        self.export_lib._maybe_patch_tokenizer = self.orig

    def write(self, d, data):
        p = Path(d) / "tokenizer.json"
        p.write_text(json.dumps(data))
        return str(p)

    def test_null_pre_tokenizer_passes_unchanged(self):
        data = {"model": {"type": "BPE", "vocab": {"▁a": 0, "b": 1}}, "pre_tokenizer": None,
                "normalizer": {"type": "Sequence", "normalizers": []}, "decoder": None}
        with tempfile.TemporaryDirectory() as d:
            p = self.write(d, data)
            original = Path(p).read_bytes()
            self.orig(p)  # 0.11.1 handles a null pre-tokenizer itself.
            self.assertEqual(Path(p).read_bytes(), original)
            self.export_lib._maybe_patch_tokenizer(p)
            self.assertEqual(json.loads(Path(p).read_text()), data)
        self.assertIn("tokenizer_patch", self.report["decisions"])

    def test_bundle_tokenizer_encodes_unpadded_and_untruncated_prompts(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        tk = Tokenizer(models.WordLevel({"</s>": 0, "text": 1}))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tk.enable_padding(direction="left", pad_id=0, pad_token="</s>", length=4)
        tk.enable_truncation(max_length=4)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "tokenizer.json")
            tk.save(path)
            ref = PreTrainedTokenizerFast(tokenizer_file=path, pad_token="</s>")
            self.assertEqual(tk.encode("text").ids, [0, 0, 0, 1])
            self.export_lib._maybe_patch_tokenizer(path)
            bundled = Tokenizer.from_file(path)
            for text in ("text", "text text text text text"):
                self.assertEqual(bundled.encode(text).ids, ref.encode(text, add_special_tokens=False))
            self.assertEqual(self.report["decisions"]["tokenizer_batch_options_cleared"], ["padding", "truncation"])

    def test_metaspace_bytelevel_still_patched(self):
        data = {"model": {"type": "BPE", "vocab": {"Ġa": 0, "b": 1}},
                "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"}, "decoder": {"type": "Metaspace"}}
        with tempfile.TemporaryDirectory() as d:
            p = self.write(d, data)
            self.export_lib._maybe_patch_tokenizer(p)
            self.assertEqual(json.loads(Path(p).read_text())["pre_tokenizer"]["type"], "ByteLevel")
        self.assertNotIn("tokenizer_patch", self.report["decisions"])

    def test_sentencepiece_vocab_keeps_metaspace(self):
        """a Llama / Mistral vocab with a stray 'Ġ' piece among many '▁' pieces is not rewritten to ByteLevel"""
        data = {"model": {"type": "BPE", "vocab": {"▁a": 0, "▁b": 1, "▁c": 2, "Ġx": 3}},
                "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"}, "decoder": {"type": "Metaspace"}}
        with tempfile.TemporaryDirectory() as d:
            p = self.write(d, data)
            self.export_lib._maybe_patch_tokenizer(p)
            self.assertEqual(json.loads(Path(p).read_text()), data)
        self.assertIn("SentencePiece-style", self.report["decisions"]["tokenizer_patch"])

    def test_ordinary_bytelevel_untouched(self):
        data = {"model": {"type": "BPE", "vocab": {"Ġa": 0}}, "pre_tokenizer": {"type": "ByteLevel"}}
        with tempfile.TemporaryDirectory() as d:
            p = self.write(d, data)
            self.export_lib._maybe_patch_tokenizer(p)
            self.assertEqual(json.loads(Path(p).read_text()), data)

    def test_export_tokenizer_keeps_tokenizer_json(self):
        """export_tokenizer end to end on a tokenizer whose saved tokenizer.json has pre_tokenizer null: the bundle
        gets tokenizer.json, not the sentencepiece fallback."""
        import dataclasses
        from tokenizers import Tokenizer, models, normalizers, decoders
        from transformers import PreTrainedTokenizerFast
        vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁hello": 3, "▁world": 4, "▁": 5, "h": 6, "e": 7, "l": 8, "o": 9}
        tk = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
        tk.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
        tk.decoder = decoders.Sequence([decoders.Replace("▁", " ")])
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
        with tempfile.TemporaryDirectory() as w:
            src = type("S", (), {"tokenizer": tok})()
            cfg = type("C", (), {"work_dir": w})()

            @dataclasses.dataclass
            class Out:
                tokenizer_model_path: str = None
            out = self.export_lib.export_tokenizer.__wrapped__(src, cfg, Out()) \
                if hasattr(self.export_lib.export_tokenizer, "__wrapped__") else \
                self.export_lib.export_tokenizer(src, cfg, Out())
            self.assertTrue(out.tokenizer_model_path.endswith("tokenizer.json"), out.tokenizer_model_path)
            saved = json.loads(Path(out.tokenizer_model_path).read_text())
            self.assertIsNone(saved.get("pre_tokenizer"))


if __name__ == "__main__":
    unittest.main()
