"""Download-free Phonon entry, cache, EOS and source-lock checks."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "phonon_tts_work")]
import phonon_tts_route as route
from speak import Phonon, codec_mask


class PhononTest(unittest.TestCase):
    def test_pins_and_task(self):
        pins = json.loads((route.WORK / "sources.json").read_text())
        self.assertEqual(pins["phonon"]["revision"], route.REVISION)
        self.assertEqual(pins["whisper"]["revision"], "e8727524f962ee844a7319d92be39ac1bd25655a")
        for src in pins.values():
            self.assertRegex(src["revision"], r"^[a-f0-9]{40}$")
            for digest in src["files"].values():
                self.assertRegex(digest, r"^[a-f0-9]{64}$")
        self.assertTrue(route.selected(route.MODEL, None))
        self.assertTrue(route.selected(route.MODEL, "tts"))
        self.assertFalse(route.selected(route.MODEL, "asr"))
        self.assertFalse(route.selected("gradium/phonon-40m-en", "tts"))

    def test_cli_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            cmd = [sys.executable, str(ROOT / "scripts/convert.py"), route.MODEL, "--check", "--out", temp]
            env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=temp)
            for args, status in [
                ([], 0),
                (["--task", "tts", "--recipe", "int8"], 0),
                (["--revision", "main"], 2),
                (["--int4"], 2),
                (["--voice", "Other"], 2),
            ]:
                result = subprocess.run(cmd + args, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stderr)
                if not status:
                    record = json.loads((Path(temp) / "convert_report.json").read_text())
                    self.assertEqual(record["revision"], route.REVISION)
                    self.assertEqual(record["status"], "accepted")

    def test_mimi_sliding_window(self):
        for offset in (0, 16, 240, 256, 1024):
            mask = codec_mask(offset)
            for i in (0, 1, 15):
                keys = np.where(mask[i] == 0)[0] + offset - 250
                np.testing.assert_array_equal(keys, np.arange(max(0, offset + i - 250), offset + i + 1))

    def test_tail_and_state_reset(self):
        host = Phonon.__new__(Phonon)
        host.prefix_len = 1
        host.prefix = np.zeros((12, 8, 32, 64), np.float32)
        host.bos = np.zeros(512, np.float32)
        host.tokens = host.bos[None]
        host.tokenizer = Mock()
        host.tokenizer.encode.return_value.ids = [0]
        host._lm = Mock(return_value={"condition": host.bos[None], "eos": np.array([[5.0]])})
        host.flow = Mock(return_value={"latent": np.zeros((1, 32)), "embedding": host.bos[None]})

        def decode(state, **kwargs):
            return {
                "next_state": state + 1,
                "delta": np.zeros((4, 8, 16, 64)),
                "pcm": np.full(1920, state.item()),
            }

        host.mimi = Mock(side_effect=decode)
        host.mimi.get_input_details.return_value = {
            "kv": {"shape": (4, 8, 250, 64)},
            "state": {"shape": (1,)},
        }
        for text, expected in [("Hello.", 4), ("One two three four five.", 2)]:
            host.tokenizer.decode.return_value = text
            np.testing.assert_array_equal([frame[0] for frame in host.stream(text)], np.arange(expected))
        host.tokenizer.encode.return_value.ids = [0] * 25
        with self.assertRaisesRegex(ValueError, "context"):
            list(host.stream("long"))

    def test_gate(self):
        comparison = {
            "rows": [
                dict(
                    text="Hello",
                    samples=1920,
                    ref_samples=1920,
                    snr_db=40,
                    boundary_snr_db=40,
                    codec_snr_db=100,
                    codec_boundary_snr_db=100,
                )
            ]
        }
        asr = {"rows": [dict(text="Hello", words=1, litert_errors=0, reference_errors=0)]}
        self.assertTrue(route.passed("float32", comparison, asr))
        comparison["rows"][0]["samples"] += 1920
        self.assertFalse(route.passed("float32", comparison, asr))
        self.assertTrue(route.passed("int8", comparison, asr))
        asr["rows"][0]["litert_errors"] = 1
        self.assertFalse(route.passed("int8", comparison, asr))
