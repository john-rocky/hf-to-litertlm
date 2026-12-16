"""Exercise the export guard with a local tokenizer and a metadata-only LiteRT-LM bundle."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from google.protobuf import text_format
from litert_lm_builder import LitertLmFileBuilder, unpack
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundle_types import build_bundle
from convert import ensure_turn_end_stop


class TurnEndStop(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bundle = self.root / "model.litertlm"
        vocab = {"<unk>": 0, "<eos>": 1, "<turn>": 2, "<other>": 3, "<end>": 4}
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
            unk_token="<unk>", eos_token="<eos>",
        )
        self.tokenizer.add_special_tokens({"additional_special_tokens": ["<turn>"]})
        self.tokenizer.save_pretrained(self.root)

    def pack(self, proto):
        path = self.root / "metadata.pbtext"
        path.write_text(proto)
        with self.bundle.open("wb") as stream:
            build_bundle(LitertLmFileBuilder().add_llm_metadata(str(path)), stream)

    def guard(self):
        report = {"decisions": {}}
        ensure_turn_end_stop(self.bundle, self.root, report)
        return report["decisions"].get("stop_tokens_added", [])

    def metadata(self):
        dest = self.root / "read"
        unpack(str(self.bundle), str(dest))
        return text_format.Parse((dest / "LlmMetadataProto.pbtext").read_text(), LlmMetadata())

    def test_model_and_generation_stops_are_independent(self):
        (self.root / "config.json").write_text(json.dumps({"eos_token_id": 2, "text_config": {"eos_token_id": 4}}))
        (self.root / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 3]}))
        self.pack("""
            start_token { token_ids { ids: 2 } }
            stop_tokens { token_ids { ids: 1 } }
            stop_tokens { token_ids { ids: 3 ids: 4 } }
            stop_tokens { token_str: "custom stop" }
        """)
        self.assertEqual(self.guard(), [2, 3, 4])
        meta = self.metadata()
        self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens], [[1], [3, 4], [], [2], [3], [4]])
        self.assertEqual(meta.stop_tokens[2].token_str, "custom stop")
        self.assertEqual(list(meta.start_token.token_ids.ids), [2])
        before = self.bundle.read_bytes()
        self.assertEqual(self.guard(), [])
        self.assertEqual(self.bundle.read_bytes(), before)

    def test_template_turn_end_with_no_configured_stops(self):
        self.tokenizer.chat_template = "{% for m in messages %}{{ m.content }}<turn>{% endfor %}"
        self.tokenizer.save_pretrained(self.root)
        (self.root / "config.json").write_text("{}")
        self.pack("max_num_tokens: 32")
        self.assertEqual(self.guard(), [1, 2])
        self.assertEqual([list(s.token_ids.ids) for s in self.metadata().stop_tokens], [[1], [2]])

    def test_config_stop_without_tokenizer_eos(self):
        self.tokenizer.eos_token = None
        self.tokenizer.save_pretrained(self.root)
        (self.root / "config.json").write_text('{"eos_token_id": [2, 4]}')
        self.pack("stop_tokens { token_ids { ids: 4 } }")
        self.assertEqual(self.guard(), [2])

    def test_existing_token_string_is_already_a_stop(self):
        (self.root / "config.json").write_text('{"eos_token_id": 2}')
        self.pack('stop_tokens { token_str: "<eos>" } stop_tokens { token_ids { ids: 2 } }')
        before = self.bundle.read_bytes()
        self.assertEqual(self.guard(), [])
        self.assertEqual(self.bundle.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
