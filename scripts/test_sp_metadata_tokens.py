"""Offline regression tests for SentencePiece special-token metadata."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert
from test_sp_added_bundle import CHATML, llama_tokenizer


class SentencePieceMetadata(unittest.TestCase):
    def setUp(self):
        from litert_torch.generative.export_hf.core import export_lib, litert_lm_builder
        from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
        from transformers import LlamaConfig

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        checkout = self.root / "source"
        checkout.mkdir()
        self.tok = llama_tokenizer(checkout)
        self.report = {"decisions": {}}
        self.export_lib = export_lib
        self.builder = litert_lm_builder
        self.config = ExportableModuleConfig(model=str(checkout), work_dir=str(self.root))
        cfg = LlamaConfig()
        self.source = export_lib.SourceModelArtifacts(SimpleNamespace(config=cfg), cfg, cfg, self.tok)
        self.stock_metadata = self.builder.build_llm_metadata
        self.enterContext(patch.object(self.builder, "build_llm_metadata", self.stock_metadata))
        self.enterContext(patch.object(export_lib, "export_tokenizer", export_lib.export_tokenizer))
        convert.install_tokenizer_json_for_added(self.report)
        convert.install_sentencepiece_metadata_token_ids(self.report)

    def export_tokenizer(self):
        return self.export_lib.export_tokenizer(
            self.source, self.config, self.export_lib.ExportedModelArtifacts())

    def metadata(self, chat=None):
        artifacts = self.export_tokenizer()
        return (self.stock_metadata(self.source, self.config, chat, artifacts),
                self.builder.build_llm_metadata(self.source, self.config, chat, artifacts))

    def assert_unchanged(self, before, after):
        self.assertEqual(before.SerializeToString(), after.SerializeToString())
        self.assertNotIn("sentencepiece_metadata_token_ids", self.report["decisions"])

    def test_unk_pad(self):
        self.tok.pad_token = "<unk>"
        before, after = self.metadata()
        self.assertEqual(before.pad_token.token_str, "<unk>")
        self.assertEqual(list(after.pad_token.token_ids.ids), [0])
        self.assertFalse(after.pad_token.HasField("token_str"))
        self.assertEqual(self.report["decisions"]["sentencepiece_metadata_token_ids"],
                         [{"field": "pad_token", "text": "<unk>", "id": 0}])

    def test_added_pad(self):
        self.tok.add_special_tokens({"pad_token": "[PAD]"})
        self.assertEqual(self.tok.pad_token_id, 300)
        before, after = self.metadata()
        self.assertEqual(before.pad_token.token_str, "[PAD]")
        self.assertEqual(list(after.pad_token.token_ids.ids), [300])

    def test_present_pad(self):
        self.tok.pad_token = "</s>"
        before, after = self.metadata()
        self.assertEqual(before.pad_token.token_str, "</s>")
        self.assert_unchanged(before, after)

    def test_present_spelling_with_different_pad_id(self):
        self.source.tokenizer = SimpleNamespace(vocab_file=self.tok.vocab_file, chat_template=None,
                                               pad_token="</s>", pad_token_id=300)
        before, after = self.metadata()
        self.assertEqual(before.pad_token.token_str, "</s>")
        self.assertEqual(list(after.pad_token.token_ids.ids), [300])

    def test_pad_text_already_encodes_to_correct_id(self):
        import sentencepiece as spm

        processor = spm.SentencePieceProcessor(model_file=self.tok.vocab_file)
        text = " a"
        self.assertEqual(processor.piece_to_id(text), processor.unk_id())
        ids = processor.encode(text, out_type=int)
        self.assertEqual(len(ids), 1)
        self.source.tokenizer = SimpleNamespace(vocab_file=self.tok.vocab_file, chat_template=None,
                                               pad_token=text, pad_token_id=ids[0])
        before, after = self.metadata()
        self.assert_unchanged(before, after)

    def test_json_selected_by_added_token_guard(self):
        self.tok.pad_token = "<unk>"
        self.tok.add_tokens(["<|im_start|>", "<|im_end|>"], special_tokens=True)
        self.tok.chat_template = CHATML
        before, after = self.metadata()
        self.assertEqual(self.report["decisions"]["tokenizer_bundle"]["file"], "tokenizer.json")
        self.assertTrue(self.tok.vocab_file.endswith("tokenizer.model"))
        self.assert_unchanged(before, after)

    def test_json_override(self):
        self.tok.pad_token = "<unk>"
        self.config.tokenizer_path_override = str(self.root / "override.json")
        self.tok.backend_tokenizer.save(self.config.tokenizer_path_override)
        before, after = self.metadata()
        self.assertEqual(before.pad_token.token_str, "<unk>")
        self.assert_unchanged(before, after)

    def test_absent_pad(self):
        before, after = self.metadata()
        self.assertFalse(before.HasField("pad_token"))
        self.assert_unchanged(before, after)

    def test_pad_without_integer_id(self):
        self.source.tokenizer = SimpleNamespace(vocab_file=self.tok.vocab_file, chat_template=None,
                                               pad_token="<unk>", pad_token_id="0")
        before, after = self.metadata()
        self.assertEqual(before.pad_token.token_str, "<unk>")
        self.assert_unchanged(before, after)

    def test_bos_and_eos_fix_preserves_text_stops(self):
        self.tok.bos_token = self.tok.eos_token = "<unk>"
        with patch.object(self.builder, "_tokenizer_prepends_bos", return_value=True):
            before, after = self.metadata((("", ""), ("", ""), ("", "stop here")))
        self.assertEqual(before.start_token.token_str, "<unk>")
        self.assertEqual(list(after.start_token.token_ids.ids), [0])
        self.assertIn("stop here", [entry.token_str for entry in before.stop_tokens])
        self.assertIn("<unk>", [entry.token_str for entry in before.stop_tokens])
        self.assertEqual(
            [entry.token_str for entry in after.stop_tokens if entry.HasField("token_str")],
            [entry.token_str for entry in before.stop_tokens if entry.token_str != "<unk>"],
        )
        self.assertEqual([list(entry.token_ids.ids) for entry in after.stop_tokens
                          if entry.HasField("token_ids")], [[0]])

    def test_special_assistant_suffix_can_be_an_id_stop(self):
        self.tok.add_special_tokens({"additional_special_tokens": ["<turn>"]})
        before, after = self.metadata((("", ""), ("", ""), ("", "<turn>")))
        self.assertIn("<turn>", self.tok.all_special_tokens)
        self.assertIn("<turn>", [entry.token_str for entry in before.stop_tokens])
        self.assertNotIn("<turn>", [entry.token_str for entry in after.stop_tokens])
        self.assertIn([300], [list(entry.token_ids.ids) for entry in after.stop_tokens])

    def test_a_prefixed_variant_of_a_text_stop_keeps_its_text(self):
        self.tok.add_special_tokens({"additional_special_tokens": [" END"]})
        before, after = self.metadata((("", ""), ("", ""), ("", "END")))
        self.assertIn(" END", [entry.token_str for entry in before.stop_tokens])
        self.assertEqual([entry.token_str for entry in after.stop_tokens],
                         [entry.token_str for entry in before.stop_tokens])

    def test_the_bundle_says_which_tokenizer_it_packs(self):
        from verify_continuation import packs_sentencepiece
        from bundle_types import export_bundle
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        checkout = self.root / "source"
        cfg = LlamaConfig(vocab_size=len(self.tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
        with torch.random.fork_rng(devices=[]):
            LlamaForCausalLM(cfg).save_pretrained(checkout)
        options = dict(model=str(checkout), cache_length=64, prefill_lengths=[8], quantization_recipe="none")
        override = self.root / "override.json"
        self.tok.backend_tokenizer.save(str(override))
        for name, extra, expected in (("sp", {}, True), ("json", {"tokenizer_path_override": str(override)}, False)):
            with self.subTest(name=name):
                export_bundle(output_dir=str(self.root / name), **options, **extra)
                self.assertEqual(packs_sentencepiece(self.root / name / "model.litertlm"), expected)

    def test_cpu_engine_rejects_string_pad_and_accepts_id(self):
        try:
            import litert_lm
        except ImportError as exc:
            self.skipTest(f"LiteRT-LM Python runtime unavailable: {exc}")
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        from bundle_types import export_bundle

        self.tok.pad_token = "<unk>"
        # Keep just the SentencePiece source, like Wukong.
        checkout = self.root / "source"
        tokenizer_config = checkout / "tokenizer_config.json"
        config = json.loads(tokenizer_config.read_text())
        config["pad_token"] = self.tok.pad_token
        tokenizer_config.write_text(json.dumps(config))
        cfg = LlamaConfig(vocab_size=len(self.tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=2, pad_token_id=0, max_position_embeddings=64)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            LlamaForCausalLM(cfg).save_pretrained(checkout)
        options = dict(model=str(checkout), cache_length=64, prefill_lengths=[8], quantization_recipe="none")
        bad_dir = self.root / "before"
        good_dir = self.root / "after"
        with patch.object(self.builder, "build_llm_metadata", self.stock_metadata):
            export_bundle(output_dir=str(bad_dir), **options)
        export_bundle(output_dir=str(good_dir), **options)
        with self.assertRaisesRegex(RuntimeError, "Pad token should only contain a single token ID"):
            litert_lm.Engine(str(bad_dir / "model.litertlm")).close()
        with litert_lm.Engine(str(good_dir / "model.litertlm")) as engine:
            with engine.create_session():
                pass


if __name__ == "__main__":
    unittest.main()
