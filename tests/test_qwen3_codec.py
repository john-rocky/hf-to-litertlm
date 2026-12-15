"""Regression checks for the tensor shapes and mask consumed by LiteRT GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tts"))
from export_qwen3_tts import prepare_codec_for_gpu


class Qwen3CodecTest(unittest.TestCase):
    def test_sliding_mask(self):
        import litert_torch
        import torch
        from ai_edge_litert import schema_py_generated as fb
        from ai_edge_litert.interpreter import Interpreter

        class SlidingAttention(torch.nn.Module):
            def forward(self, scores, visible):
                return (scores + torch.where(visible, 0.0, -torch.inf)).softmax(-1)

        scores = torch.linspace(-1, 1, 288).reshape(1, 2, 12, 12)
        pos = torch.arange(12)
        age = pos[:, None] - pos[None, :]
        visible = ((age >= 0) & (age < 4))[None, None]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "attention.tflite"
            litert_torch.convert(SlidingAttention().eval(), (scores, visible)).export(str(path))

            def run():
                runner = Interpreter(model_path=str(path), num_threads=1).get_signature_runner()
                return runner(args_0=scores.numpy(), args_1=visible.numpy())["output_0"]

            before = run()
            prepare_codec_for_gpu(path, "A")
            np.testing.assert_array_equal(before, run())
            model = fb.ModelT.InitFromPackedBuf(path.read_bytes())
            graph = model.subgraphs[0]
            mask, = [op for op in graph.operators
                     if model.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.SELECT_V2]
            blocked = model.buffers[graph.tensors[mask.inputs[2]].buffer].data.view("<f4")
            self.assertTrue(np.isfinite(blocked.astype(np.float16)).all())
            self.assertEqual(np.exp(blocked).item(), 0)

    def test_channel_scale_preserves_frame_axis(self):
        import litert_torch
        import torch
        from ai_edge_litert import schema_py_generated as fb
        from ai_edge_litert.interpreter import Interpreter

        sys.path.insert(0, str(ROOT / "qwen3tts_work"))
        from qtok12.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2ConvNeXtBlock

        torch.manual_seed(1)
        block = Qwen3TTSTokenizerV2ConvNeXtBlock(8).eval()
        with torch.no_grad():
            block.gamma.copy_(torch.randn_like(block.gamma))
        x = torch.randn(1, 8, 12)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "block.tflite"
            litert_torch.convert(block, (x,)).export(str(path))

            def run():
                return Interpreter(model_path=str(path), num_threads=1).get_signature_runner()(args_0=x.numpy())["output_0"]

            before = run()
            prepare_codec_for_gpu(path, "B")
            np.testing.assert_array_equal(before, run())
            model = fb.ModelT.InitFromPackedBuf(path.read_bytes())
            graph, = model.subgraphs
            projection, = [op for op in graph.operators
                           if isinstance(op.builtinOptions, fb.FullyConnectedOptionsT)
                           and graph.tensors[op.inputs[1]].shape[0] == 8]
            self.assertTrue(projection.builtinOptions.keepNumDims)
            self.assertEqual(tuple(graph.tensors[projection.outputs[0]].shape), (1, 12, 8))
