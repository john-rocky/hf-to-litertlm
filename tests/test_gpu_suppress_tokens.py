"""Read the field back from a local bundle built by each suppression-aware GPU writer."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "coatl_work")]
from aurora2_5_work.convert_aurora import pack as pack_aurora
from coatl_work.convert_coatl import pack as pack_coatl
from convert import packed_llm_metadata
from klm_work.convert_klm import bundle as pack_klm


class GpuSuppressTokens(unittest.TestCase):
    def test_gpu_omits_only_suppression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root / "model.tflite"
            graph.write_bytes(b"graph")
            tokenizer = root / "tokenizer.json"
            tokenizer.write_text("{}")
            config = {"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
            gen = {**config, "suppress_tokens": [7, 9]}
            (root / "config.json").write_text(json.dumps(config))
            (root / "generation_config.json").write_text(json.dumps(gen))
            out = root / "model.litertlm"
            state = SimpleNamespace(state_shapes=lambda cache: {})
            for pack, args in (
                (pack_klm, (root, config, state, str(graph), 16, None, str(out))),
                (pack_aurora, (root, graph, {}, 16, gen, "", root, out, True)),
                (pack_coatl, (root, {}, graph, 16, "{{ messages }}", tokenizer, root, out)),
            ):
                with self.subTest(writer=pack.__module__):
                    pack(*args)
                    expected = packed_llm_metadata(out)
                    self.assertEqual(list(expected.suppress_tokens.ids), [7, 9])
                    expected.ClearField("suppress_tokens")
                    pack(*args, gpu=True)
                    actual = packed_llm_metadata(out)
                    self.assertFalse(actual.HasField("suppress_tokens"))
                    self.assertEqual(actual, expected)
