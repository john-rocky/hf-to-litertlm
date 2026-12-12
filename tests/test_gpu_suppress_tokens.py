"""Read the field back from a local bundle built by each suppression-aware GPU writer."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.interpreter import Interpreter
from ai_edge_litert.tools import flatbuffer_utils as flat

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "coatl_work")]
from aurora2_5_work.convert_aurora import pack as pack_aurora
from coatl_work.convert_coatl import pack as pack_coatl
from convert import packed_llm_metadata
from gpu_recipe import is_decoder_section, model_sections
from klm_work.convert_klm import bundle as pack_klm


def write_logits_graph(path, dtype=fb.TensorType.FLOAT32, output_name=b"logits"):
    model = fb.ModelT()
    model.version = 3
    model.buffers = [fb.BufferT()]
    model.subgraphs, model.signatureDefs = [], []
    for key, positions in [(b"decode", 1), (b"prefill_3", 3)]:
        graph = fb.SubGraphT()
        tensor = fb.TensorT()
        tensor.type, tensor.name, tensor.shape = dtype, b"scores", [1, positions, 12]
        graph.tensors, graph.inputs, graph.outputs = [tensor], [0], [0]
        signature = fb.SignatureDefT()
        signature.signatureKey, signature.subgraphIndex = key, len(model.subgraphs)
        arg, out = fb.TensorMapT(), fb.TensorMapT()
        arg.name, out.name = b"scores", output_name
        signature.inputs, signature.outputs = [arg], [out]
        model.subgraphs.append(graph)
        model.signatureDefs.append(signature)
    path.write_bytes(flat.convert_object_to_bytearray(model))


class GpuSuppressTokens(unittest.TestCase):
    def test_gpu_masks_all_positions_and_omits_only_suppression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root / "model.tflite"
            write_logits_graph(graph)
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
                    data = out.read_bytes()
                    section, = (s for _, s, _ in model_sections(data) if is_decoder_section(s))
                    runtime = Interpreter(model_content=data[section.BeginOffset():section.EndOffset()])
                    for key, n in [("decode", 1), ("prefill_3", 3)]:
                        scores = np.arange(n * 12, dtype=np.float32).reshape(1, n, 12)
                        got = runtime.get_signature_runner(key)(scores=scores)["logits"]
                        scores[..., [7, 9]] = -65504
                        np.testing.assert_array_equal(got, scores)

    def test_refuse_unrepresentable_list_or_logits(self):
        from suppress_logits import suppress_logits

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src.tflite", Path(tmp) / "dst.tflite"
            write_logits_graph(src)
            for ids in ([12], [-1], [True], [1.5], list(range(12))):
                with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "suppress_tokens"):
                    suppress_logits(src, dst, ids)
            write_logits_graph(src, fb.TensorType.INT32)
            with self.assertRaisesRegex(ValueError, "floating-point logits"):
                suppress_logits(src, dst, [1])
            self.assertEqual(suppress_logits(src, dst, []), src)
            self.assertFalse(dst.exists())

    def test_granite_alignment_lanes_and_source_vocabulary(self):
        from unittest.mock import patch
        from gpu_recipe import export_checked
        from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
        from litert_torch.generative.export_hf.core import litert_lm_builder

        with tempfile.TemporaryDirectory() as tmp:
            graph = Path(tmp) / "granite.tflite"
            artifacts = SimpleNamespace(prefill_decode_model_path=graph)
            for ids in ([], list(range(8)), list(range(9)), [9]):
                with self.subTest(ids=ids):
                    write_logits_graph(graph)
                    metadata = LlmMetadata()
                    metadata.suppress_tokens.ids.extend(ids)
                    class Exported(Exception):
                        pass

                    def export(**kwargs):
                        litert_lm_builder.build_llm_metadata(None, None, None, artifacts)
                        raise Exported

                    with patch.object(litert_lm_builder, "build_llm_metadata", return_value=metadata):
                        cfg = {"model_type": "granitemoe", "vocab_size": 9}
                        if ids == list(range(9)) or ids == [9]:
                            with self.assertRaisesRegex(ValueError, "suppress_tokens"):
                                export_checked(export, tmp, tmp, {}, {}, self.fail, config=cfg)
                            continue
                        with self.assertRaises(Exported):
                            export_checked(export, tmp, tmp, {}, {}, self.fail, config=cfg)
                    self.assertFalse(metadata.HasField("suppress_tokens"))
                    scores = np.full((1, 1, 12), -65504, dtype=np.float32)
                    scores[..., 9:] = -10000
                    got = Interpreter(model_path=str(graph)).get_signature_runner("decode")(scores=scores)["logits"]
                    self.assertEqual(int(got.argmax()), len(ids))
                    self.assertTrue((got[..., 9:] < got[..., len(ids):9].min()).all())

    def test_refuse_missing_decode_logits(self):
        from suppress_logits import suppress_logits

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src.tflite", Path(tmp) / "dst.tflite"
            write_logits_graph(src, output_name=b"state")
            with self.assertRaisesRegex(ValueError, "suppress_tokens.*logits.*decode"):
                suppress_logits(src, dst, [1])
            self.assertFalse(dst.exists())

    def test_mask_is_finite_and_strict_in_the_sampler_dtype(self):
        from suppress_logits import suppress_logits

        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src.tflite", Path(tmp) / "dst.tflite"
            for fmt, dtype in [(fb.TensorType.FLOAT16, np.float16), (fb.TensorType.FLOAT32, np.float32)]:
                with self.subTest(dtype=dtype):
                    write_logits_graph(src, fmt)
                    suppress_logits(src, dst, [1, 1, 11])
                    runtime = Interpreter(model_path=str(dst))
                    scores = np.array([np.nan, np.inf, -np.inf, -65504, -1, 0, 1, 65504,
                                       np.inf, np.finfo(dtype).min, 2, 65504], dtype=dtype)
                    scores = np.tile(scores, (1, 3, 1))
                    scores[0, 1, 1] = -np.inf
                    scores[0, 2, 11] = np.nan
                    got = runtime.get_signature_runner("prefill_3")(scores=scores)["logits"]
                    self.assertEqual(got.dtype, dtype)
                    for sampler in (np.float16, np.float32):
                        sampled = got.astype(sampler)
                        self.assertTrue(np.isfinite(sampled).all())
                        banned = sampled[..., [1, 11]]
                        self.assertTrue((banned.max() < np.delete(sampled, [1, 11], axis=-1).min()))
                        np.testing.assert_array_equal(sampled[..., 4:8], scores[..., 4:8])
                        self.assertTrue(np.isfinite(sampled * 0 + sampler(-65504)).all())
