"""One large input to a gated unit. Its other inputs disappear on the CPU's byte grid."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_expert_checks import byte_tokenizer
from test_original import Folder, HIDDEN, run_model, tensors, write_original

from fast.check_agreement import compare_agreement
from fast.check_file import File
from fast.check_model import Numbers
from fast.container import Container
from fast.model_rounding import sensitive_layers
from fast.read_hf import read_model
from fast.read_lm import read
from fast.reference import decoder


def checkpoint(folder):
    weights = tensors("llama")
    for w in weights.values():
        if w.ndim == 2:
            w *= .02
    rng = np.random.default_rng(16)
    table = rng.normal(0., .1, (259, HIDDEN)).astype("f4")
    table[:, 0], table[:, 1:31], table[:, 31] = 84, 1.5, 0
    weights["model.embed_tokens.weight"] = table
    head = weights["lm_head.weight"] = rng.normal(0., .01, table.shape).astype("f4")
    head[10, 0], head[11, 0] = 1, -1

    # RMS norm gives about 8 in coordinate 0 and .014 in the next 30.
    # Their contribution to the gate is about -.32. On the byte grid they
    # become zero. With .25 rounded up to .375 too, the unit subtracts
    # more than 84 from coordinate 0, reversing the winning token.
    norm = weights["model.layers.2.post_attention_layernorm.weight"]
    norm[:] = .1
    norm[0] = 1
    gate = weights["model.layers.2.mlp.gate_proj.weight"]
    gate[0, 0], gate[0, 1:31], gate[0, 31] = .25, -.75, 2.625
    weights["model.layers.2.mlp.up_proj.weight"][0, 0] = -1
    weights["model.layers.2.mlp.down_proj.weight"][0, 0] = 4
    write_original(folder, "llama", weights, vocab_size=len(table))
    byte_tokenizer(folder / "tokenizer.json")


class Sensitive(Folder):
    def write(self, name, *options):
        path = self.folder / name
        code, said = run_model(self.folder, path, "--bits", 4, "--context", 256, "--threads", 1, *options)
        self.assertEqual(code, 0, said)
        return path, said

    def test_cpu_agreement(self):
        checkpoint(self.folder)
        original = read_model(self.folder, 256)
        self.assertEqual(list(sensitive_layers(original)), [2])
        with patch("fast.model_rounding.sensitive_layers", return_value=()):
            old, _ = self.write("old.litertlm")
        new, said = self.write("new.litertlm")
        self.assertIn("8-bit gate and up in layer 2", Container(new).system["made_with"])
        self.assertIn("gate and up in layer 2", said)
        before, after = read(old).matrices, read(new).matrices
        self.assertEqual({n: (before[n].bits, m.bits) for n, m in after.items() if m.bits != before[n].bits},
                         {"2.gate": (4, 8), "2.up": (4, 8)})
        reused, _ = self.write("reused.litertlm", "--layers-from", old)
        self.assertEqual(reused.read_bytes(), new.read_bytes())
        # With floating inputs even the old file picks the right token.
        with ThreadPoolExecutor(1) as pool:
            for path, cpu, token in ((old, False, 10), (old, True, 11), (new, True, 10)):
                pos = np.arange(1)
                numbers = Numbers(File(path), original, pool, pos, cpu=cpu)
                steps = decoder(original.config, numbers, numbers.vectors(pos), pos, pos, np.tri(1, dtype="?"), None, None)
                self.assertEqual(list(steps)[-1].argmax(), token)
        for path, want in ((old, False), (new, True)):
            line = compare_agreement(path, original, 1)
            self.assertGreaterEqual(line.details.get("places", 0), 30, line)
            self.assertEqual(line.passed, want, line)

    def test_ordinary_model(self):
        write_original(self.folder, "llama")
        path, said = self.write("plain.litertlm")
        self.assertNotIn("gate and up", said)
        self.assertNotIn("8-bit gate", Container(path).system["made_with"])

    def test_large_gain_and_return_must_coincide(self):
        weights = tensors("llama")
        gain = weights["model.layers.0.post_attention_layernorm.weight"]
        gain[:] = 1
        gain[0] = -3
        down = weights["model.layers.0.mlp.down_proj.weight"]
        down[0, 0], down[1, 0] = 1.33, 8
        write_original(self.folder, "llama", weights)
        self.assertEqual(list(sensitive_layers(read_model(self.folder))), [])
        down[0, 0] = -1.34
        write_original(self.folder, "llama", weights)
        self.assertEqual(list(sensitive_layers(read_model(self.folder))), [0])
