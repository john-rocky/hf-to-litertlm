"""The matrices that write a much longer vector than a later layer finds in the hidden state keep 8 bits in a file with --bits 4."""
import json
import struct
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import numpy as np
from test_nemotron import checkpoint
from test_nemotron_experts import make
from test_original import FFN, Folder, run_model, tensors, write_original

from fast import long_outputs, read_hf
from fast.container import Container
from fast.errors import Refused, Unusable
from fast.read_lm import read
from fast.reference import before_a_text, decoder

BASE = "--bits", "4", "--context", "256", "--threads", "1"
LONG = "--long-outputs", "8"
MLP = "model.layers.{}.mlp.{}_proj.weight"


def state_of_the_start(folder, layer):
    """The hidden state of a conversation's first token behind a layer. No other token has a part in it."""
    seen, size = [], long_outputs.size
    original = read_hf.read_model(folder, 256)
    with mock.patch.object(long_outputs, "size", lambda x: (seen.append(np.array(x, "f8")), size(x))[1]), ThreadPoolExecutor(1) as pool:
        long_outputs.find(original, [[1, 5, 9]], pool, lambda text: None)
    each = len(seen) // original.config.layers  # what the matrices of a layer write, and the state behind it
    return seen[each * (layer + 1) - 1][0]


def one_unit(state, norm):
    """The weights of one hidden unit that has the value 4 before its activation when a layer reads this state."""
    direction = state / np.linalg.norm(state)
    return 4 * direction / (direction * norm * direction * len(state) ** 0.5).sum()


def long_model(folder, kind="llama"):
    """At the first token of a conversation `down` of layer 1 writes a very long vector, and `down` of layer 2 takes most of it away."""
    weights = tensors(kind)
    weights["model.embed_tokens.weight"][:, -1] = 0
    weights["model.embed_tokens.weight"][1] = 0
    weights["model.embed_tokens.weight"][1, -1] = 1  # only this token uses the last place of the hidden state
    for i in (0, 1):
        weights[f"model.layers.{i}.self_attn.o_proj.weight"][-1] = 0
    weights[MLP.format(0, "down")][-1] = 0
    for part in ("gate", "up"):
        weights[MLP.format(1, part)][:, -1] = np.linspace(0.5, 6, FFN)
    write_original(folder, kind, weights)
    state = state_of_the_start(folder, 1)
    for part in ("gate", "up"):
        weights[MLP.format(2, part)][0] = one_unit(state, weights["model.layers.2.post_attention_layernorm.weight"])
    weights[MLP.format(2, "down")][:, 0] = -0.95 * state / (16 / (1 + np.exp(-4)))
    write_original(folder, kind, weights)
    path = folder / "tokenizer.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"pre_tokenizer": {"type": "WhitespaceSplit"}}))


def change(folder, **edits):
    """Other numbers in tensors of a small checkpoint."""
    path = folder / "model.safetensors"
    data = bytearray(path.read_bytes())
    at = 8 + struct.unpack("<Q", data[:8])[0]
    head = json.loads(data[8:at])
    for name, edit in edits.items():
        first, last = head[name]["data_offsets"]
        x = np.frombuffer(bytes(data[at + first : at + last]), "<f4").reshape(head[name]["shape"]).copy()
        edit(x)
        data[at + first : at + last] = x.tobytes()
    path.write_bytes(data)


def place(index, value):
    def edit(x):
        x[index] = value

    return edit


def long_mixture(folder):
    """The same with Mamba layers and experts: the shared branch of layer 1 writes the vector, and that of layer 4 takes most of it away."""
    make(folder)
    layer = "backbone.layers.{}.{}.weight".format

    def only_the_start(x):
        x[:, -1] = 0
        x[1] = 0
        x[1, -1] = 1

    change(folder, **{"backbone.embeddings.weight": only_the_start, layer(0, "mixer.out_proj"): place(-1, 0),
                      layer(1, "mixer.shared_experts.up_proj"): place((..., -1), np.linspace(0.5, 3, 128))})
    state, norm = state_of_the_start(folder, 3), []
    change(folder, **{layer(4, "norm"): lambda x: norm.append(x.copy())})
    change(folder, **{layer(4, "mixer.shared_experts.up_proj"): place(0, one_unit(state, norm[0])),
                      layer(4, "mixer.shared_experts.down_proj"): place((..., 0), -0.95 * state / 16)})


class LongOutputs(Folder):
    def look(self, path):
        return subprocess.run([sys.executable, HERE.parent / "fast.py", "look", path], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout

    def write(self, name, *words):
        path = self.folder / name
        code, said = run_model(self.folder, path, *BASE, *words)
        self.assertEqual(code, 0, said)
        return path, said

    def matrices(self, path):
        return {name: (m.bits, bytes(m.codes(0, m.shape[0])), bytes(m.scales(0, m.shape[0])) if m.scale_bits else b"") for name, m in read(path).matrices.items()}

    def differences(self, first, second):
        a, b = map(self.matrices, (first, second))
        self.assertEqual(a.keys(), b.keys())
        return {name: (a[name][0], b[name][0]) for name in a if a[name] != b[name]}

    def text(self):
        path, rng = self.folder / "text.json", np.random.default_rng(4)
        said = lambda n: " ".join(f"word{i}" for i in rng.integers(0, 120, n))
        path.write_text(json.dumps([[said(20), said(600)] for _ in range(32)]))
        return "--rounding", "text", "--text", str(path)

    def test_two_matrices(self):
        long_model(self.folder)
        for words in ((), self.text()):
            with self.subTest(words=words):
                n = len(words)
                path, said = self.write(f"eight{n}.litertlm", *LONG, *words)
                self.assertRegex(said, r"(?m)^8 bits    for 2 matrices, whose output is much longer than the hidden state that a later layer reads: "
                                       r"the last matrix of the feed-forward part of layer [12] \(\d+ times\), the last matrix of the feed-forward part of layer [12] \(\d+ times\)\. "
                                       r"--long-outputs 4 gives them 4 bits too\. Layers count from zero\.$")
                self.assertIn("--long-outputs 8", Container(path).system["made_with"])
                small, said = self.write(f"four{n}.litertlm", *words)
                self.assertNotIn("8 bits  ", said)
                self.assertNotIn("--long-outputs", Container(small).system["made_with"])
                self.assertEqual(self.differences(path, small), {"1.down": (8, 4), "2.down": (8, 4)})
                self.assertRegex(self.look(path), r"(?m)^weights   4 bits, .* \(.*, 1\.down, 2\.down\)$|^weights   .*8 bits, [^(]*\([^)]*1\.down, 2\.down\)")
                self.assertNotIn("1.down", self.look(small))
                named, _ = self.write(f"named{n}.litertlm", "--long-outputs", "4", *words)
                self.assertIn("--long-outputs 4", Container(named).system["made_with"])
                self.assertEqual(self.differences(named, small), {})

    def test_layers_of_a_finished_file(self):
        long_model(self.folder)
        words = self.text()
        old, _ = self.write("old.litertlm", *words)
        alone, _ = self.write("alone.litertlm", *words, *LONG)
        new, said = self.write("new.litertlm", *words, *LONG, "--layers-from", str(old))
        self.assertIn(", 2 rounded anew to 8 bits", said)
        self.assertEqual(new.read_bytes(), alone.read_bytes())
        with self.assertRaisesRegex(Refused, r"1\.down has 8 bits in the file for --layers-from\. Give --long-outputs 8 here too"):  # 4 bits need the text again
            self.write("back.litertlm", *words, "--layers-from", str(alone))

    def test_no_such_matrix(self):
        write_original(self.folder, "llama")
        path, said = self.write("eight.litertlm", *LONG)
        self.assertRegex(said, r"(?m)^8 bits    for no matrix: no output is 4 times as long as the hidden state that a later layer reads\.$")
        small, _ = self.write("four.litertlm")
        self.assertEqual(self.differences(path, small), {})

    def test_norms_behind(self):
        write_original(self.folder, "olmo3")
        _, said = self.write("eight.litertlm", *LONG)
        self.assertRegex(said, r"(?m)^8 bits    not looked for: a norm behind the attention ")

    def test_layers_that_run_twice(self):
        long_model(self.folder, "nanbeige")
        path, said = self.write("eight.litertlm", *LONG)
        small, _ = self.write("four.litertlm")
        found = set(self.differences(path, small))
        self.assertIn(f"8 bits    for {len(found) // 2} matrices", said)
        self.assertNotRegex(said, r"of layer [4-7] \(")  # the second run of the layers 0 to 3
        self.assertLessEqual({"1.down", "2.down", "5.down", "6.down"}, found)
        self.assertEqual(found, {f"{(int(n.split('.')[0]) + 4) % 8}.{n.split('.')[1]}" for n in found})

    def test_a_norm_between_two_passes(self):
        """It gives the hidden state another length, and no matrix has a part in that."""
        weights = tensors("nanbeige")
        for name, x in weights.items():
            if name.endswith(("embed_tokens.weight", "o_proj.weight", "down_proj.weight")):
                x *= 30
        write_original(self.folder, "nanbeige", weights)
        _, said = self.write("eight.litertlm", *LONG)
        self.assertIn("8 bits    for no matrix", said)

    def test_whole_command(self):
        """A model with Mamba layers gets the search without a word."""
        long_mixture(self.folder)
        for words in ((), ("--rounding", "text", "--text", str(self.folder / "text.json"))):
            with self.subTest(words=words):
                path = self.folder / f"new{len(words)}.litertlm"
                done = subprocess.run([sys.executable, HERE.parent / "fast.py", "model", self.folder, path, *BASE, "--no-gpu", *words],
                                      text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(done.returncode, 0, done.stdout)
                self.assertRegex(done.stdout, r"(?m)^8 bits    for 2 matrices, .*: the last matrix of the feed-forward part of layer [14] .*, the last matrix of the feed-forward part of layer [14] "
                                              r".* The experts were not looked at\.$")
                self.assertRegex(self.look(path), r"(?m)^weights   4 bits, [^;]*, down\).*8 bits, [^(]*\([^)]*1\.down, 4\.down\)")
                self.assertIn("--long-outputs 8", Container(path).system["made_with"])
                for line in ("weights", "logits", "agreement", "answers", *(["products", "texts"] if words else [])):
                    self.assertRegex(done.stdout, rf"(?m)^{line} +ok")
                small, _ = self.write(f"small{len(words)}.litertlm", "--long-outputs", "4", *words)
                self.assertEqual(self.differences(path, small), {"1.down": (8, 4), "4.down": (8, 4)})
                self.assertNotIn("down", self.look(small).partition("weights")[2].partition("\n")[0])

    def test_refusals(self):
        write_original(self.folder, "llama")
        for bits in "48":
            with self.subTest(bits=bits), self.assertRaisesRegex(Unusable, "--long-outputs requires --bits 4"):
                run_model(self.folder, self.folder / "x.litertlm", "--bits", "8", "--long-outputs", bits, "--context", "256")

    def test_no_tokenizer(self):
        """A file with plain rounding does without the search."""
        long_model(self.folder)
        with mock.patch.object(long_outputs, "tokens_of", side_effect=Unusable("no runtime here")):
            _, said = self.write("new.litertlm", *LONG)
            self.assertRegex(said, "look at   .* so all get 4 bits: no runtime here")
            with self.assertRaisesRegex(Unusable, "no runtime here"):
                self.write("text.litertlm", *LONG, *self.text())


class Search(Folder):
    """The search beside the steps of the plain decoder: what a layer adds to the hidden state is the output of its matrix."""

    def found(self, pieces):
        original = read_hf.read_model(self.folder, 256)
        with mock.patch.object(long_outputs, "TIMES", 0), ThreadPoolExecutor(2) as pool:
            return original, long_outputs.find(original, pieces, pool, lambda text: None)

    def states(self, original, tokens):
        c, states = original.config, []
        weight = lambda name: (np.frombuffer(original.vectors[name].codes(0, 1), "<f4") if name in original.vectors
                               else mock.Mock(times=lambda x: x @ original.weights[name].rows(0, original.weights[name].shape[0]).T))
        h = np.concatenate([original.weights["embed"].rows(t, 1) for t in tokens])
        n, empty = len(tokens), np.zeros((c.kv_heads, len(tokens), c.head_dim), "f4")
        for _ in decoder(c, weight, h, np.arange(n), np.arange(n), np.tri(n, dtype="?"), lambda layer, q: empty.copy(), lambda layer: empty.copy(),
                         history=before_a_text(c), behind=lambda layer, h: states.append(np.array(h))):
            pass
        return [h, *states]

    def test_mamba_and_attention(self):
        checkpoint(self.folder, "MM*-M-")
        rng = np.random.default_rng(3)
        pieces = [[1, *rng.integers(3, 120, n).tolist()] for n in (30, 41, 17)]
        original, found = self.found(pieces)
        self.assertEqual(set(found), {"0.o", "1.o", "2.o", "3.down", "4.o", "5.down"})
        states = [self.states(original, tokens) for tokens in pieces]
        for name, times in found.items():
            layer = int(name.split(".")[0])
            read = slice(layer + 1, max(layer + 2, original.config.layers))  # the states behind this layer and the later ones, without the last
            most = max((long_outputs.size(s[layer + 1] - s[layer]) / np.min([long_outputs.size(h) for h in s[read]], axis=0)).max() for s in states)
            self.assertAlmostEqual(times, most, delta=1e-3 * times)

    def test_experts(self):
        make(self.folder)
        rng = np.random.default_rng(3)
        original, found = self.found([[1, *rng.integers(3, 120, 30).tolist()] for _ in range(3)])
        c = original.config
        self.assertEqual({int(name.split(".")[0]) for name in found}, set(range(c.layers)))
        self.assertTrue(all(np.isfinite(times) and times > 0 for times in found.values()))

    def test_norms_behind(self):
        write_original(self.folder, "olmo3")
        self.assertEqual(self.found([[1, 5, 9]])[1], {})


if __name__ == "__main__":
    unittest.main()
