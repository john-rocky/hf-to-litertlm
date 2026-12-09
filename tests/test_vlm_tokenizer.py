"""The tokenizer passed to the VLM packer must encode the oracle's generation prompt."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, pre_tokenizers
from transformers import AutoProcessor, Qwen2Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vlm_route import bundle_tokenizer


class VlmTokenizer(unittest.TestCase):
    def test_thought_tokens_from_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            snapshot = work / "snapshot"
            snapshot.mkdir()
            vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
            tok = Qwen2Tokenizer(vocab=vocab, merges=[])
            tok.add_special_tokens({"additional_special_tokens": [
                "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
            ]})
            tok.save_pretrained(snapshot)
            # The raw file lacks both tokens. The checkpoint config adds them when HF loads it.
            think_tags = ["<think>", "</think>"]
            config_path = snapshot / "tokenizer_config.json"
            config = json.loads(config_path.read_text())
            config["added_tokens_decoder"] = {
                str(len(tok) + i): {"content": tag, "special": False}
                for i, tag in enumerate(think_tags)
            }
            config_path.write_text(json.dumps(config))
            (snapshot / "config.json").write_text('{"model_type":"qwen3_5"}')
            (snapshot / "preprocessor_config.json").write_text('{"image_processor_type":"Qwen2VLImageProcessor"}')
            (snapshot / "video_preprocessor_config.json").write_text('{"video_processor_type":"Qwen3VLVideoProcessor"}')

            oracle = AutoProcessor.from_pretrained(snapshot, local_files_only=True).tokenizer
            packed = Tokenizer.from_file(str(bundle_tokenizer(snapshot, work)))
            for tag in think_tags:
                expected = oracle.encode(tag, add_special_tokens=False)
                self.assertEqual(len(expected), 1)
                self.assertEqual(packed.encode(tag, add_special_tokens=False).ids, expected, tag)
            for image in ("", "<|vision_start|><|image_pad|><|vision_end|>"):
                prompt = f"<|im_start|>user\n{image}Describe it.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                self.assertEqual(packed.encode(prompt, add_special_tokens=False).ids,
                                 oracle.encode(prompt, add_special_tokens=False))
