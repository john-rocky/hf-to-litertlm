"""Download-free checks for the Kokoro CLI, host boundary and synthesis kernels."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import convert
import kokoro_route
from kokoro_work.speak import inputs


class KokoroRoute(unittest.TestCase):
    def test_dispatch(self):
        for task in (None, "tts", "kokoro-tts"):
            self.assertTrue(kokoro_route.selected(kokoro_route.MODEL, task))
        self.assertFalse(kokoro_route.selected("Qwen/Qwen3-TTS", "tts"))
        self.assertFalse(kokoro_route.selected(kokoro_route.MODEL, "text"))

    def test_enrollment_dispatch(self):
        self.assertTrue(kokoro_route.selected(kokoro_route.INNO, None))
        self.assertTrue(kokoro_route.selected(kokoro_route.INNO, "kokoro-enroll"))
        self.assertFalse(kokoro_route.selected(kokoro_route.INNO, "tts"))

    def test_temporal_pooling_resizes_and_uses_sample_variance(self):
        from kokoro_work.inno_export import SpeakerGraph
        from kokoro_work.speak import Stage

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pool.tflite"
            graph = SpeakerGraph({}, "stats", "float32")
            x = graph.input("features", (1, 3, 8, 2), 2)
            graph.output("stats", graph.temporal_stats(x))
            path.write_bytes(graph.writer.header())
            stage = Stage(path, 1)
            for length in (4, 17, 8):
                values = np.random.default_rng(length).normal(size=(1, 3, length, 2)).astype(np.float32)
                mean = values.mean(axis=2)
                sd = np.sqrt(values.var(axis=2, ddof=1) + 1e-7)
                gold = np.concatenate([v.transpose(0, 2, 1).reshape(1, 6) for v in (mean, sd)], axis=1)
                (actual,) = stage(values)
                np.testing.assert_allclose(actual, gold, atol=2e-6)

    def test_invalid_source_or_voice_stops_before_fetch(self):
        for flags in (["--voice", "../other"], ["--revision", "main"], ["--recipe", "int4"]):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as out:
                argv = ["convert.py", kokoro_route.MODEL, "--out", out, "--check", *flags]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(convert, "_REPORT", None),
                    patch("huggingface_hub.snapshot_download") as download,
                    self.assertRaises(SystemExit) as stopped,
                ):
                    convert.main()
                self.assertEqual(stopped.exception.code, 2)
                download.assert_not_called()

    def test_voice_row_uses_phoneme_length_before_vocab_filter(self):
        pack = np.arange(510 * 256, dtype=np.float32).reshape(510, 1, 256)
        ids, voice = inputs("a?b", {"a": 2, "b": 3}, pack)
        np.testing.assert_array_equal(ids, [0, 2, 3, 0])
        np.testing.assert_array_equal(voice, pack[2])
        for bad in ("", "a" * 511):
            with self.assertRaises(ValueError):
                inputs(bad, {}, pack)

    def test_inverse_stft_resizes_and_preserves_boundaries(self):
        from kokoro_work.export import KokoroGraph
        from kokoro_work.speak import Stage
        import torch

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "istft.tflite"
            graph = KokoroGraph({}, "istft", "float32")
            x = graph.input("spectrum", (8, 22), 0)
            graph.output("waveform", graph.inverse_stft(x))
            path.write_bytes(graph.writer.header())
            stage = Stage(path, 1)
            for length in (8, 17, 4):
                bins = np.random.default_rng(length).normal(size=(length, 22)).astype(np.float32)
                mag, phase = torch.from_numpy(bins.T).chunk(2)
                gold = torch.istft(torch.polar(mag.exp(), phase.sin()), 20, 5, window=torch.hann_window(20))
                (got,) = stage(bins)
                np.testing.assert_allclose(got, gold.numpy(), atol=1e-6, rtol=2e-5)

    def test_polyphase_matches_transpose_convolutions(self):
        from kokoro_work.export import KokoroGraph
        from kokoro_work.speak import Stage
        import torch

        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            for stride, k, pad, groups in ((2, 3, 1, 4), (6, 12, 3, 1), (10, 20, 5, 1)):
                cout = 1 if groups == 4 else 3
                w = torch.from_numpy(rng.normal(size=(4, cout, k)).astype(np.float32))
                b = torch.from_numpy(rng.normal(size=cout * groups).astype(np.float32))
                graph = KokoroGraph({"up.weight": w, "up.bias": b}, "up", "float32")
                x = graph.input("x", (8, 4), 0)
                graph.output("y", graph.upconv(x, "up", stride, pad, groups == 4))
                path = Path(directory) / f"{stride}.tflite"
                path.write_bytes(graph.writer.header())
                stage = Stage(path, 1)
                for length in (3, 8, 11):
                    values = rng.normal(size=(length, 4)).astype(np.float32)
                    y = torch.nn.functional.conv_transpose1d(
                        torch.from_numpy(values.T[None]),
                        w,
                        b,
                        stride=stride,
                        padding=pad,
                        output_padding=int(groups == 4),
                        groups=groups,
                    )
                    (got,) = stage(values)
                    np.testing.assert_allclose(got, y[0].T.numpy(), atol=2e-6, rtol=2e-5)
