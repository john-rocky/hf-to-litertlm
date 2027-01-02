"""A hidden state that is spread by a fixed rotation: the rotation itself, the same scores for every type that takes it, a sentence for the others, and
the file of a small random original, right and wrong. No download.

    python -m unittest tests.test_spread        or        python tests/test_spread.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import wrong_files  # noqa: E402
from test_original import run_model, tensors, write_original  # noqa: E402

from fast import check_original, spread, text_inputs  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_products import Products  # noqa: E402
from fast.check_rounding import compare_with_original  # noqa: E402
from fast.product_places import stored_by_place  # noqa: E402
from fast.check_spread import rotation, same_model, same_scores, wrong_matrices  # noqa: E402
from fast.check_weights import compare_weights  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from tests.corrected_model import CLASSES as CORRECTED
from fast.hf_config import TYPES  # noqa: E402
from fast.quantize import LEAST_BLOCK_SCALE  # noqa: E402
from fast.read_hf import read_model  # noqa: E402
from fast.read_lm import read  # noqa: E402

NOT = {kind: "reads or writes the hidden state" for kind in ("minicpm5_moe", "lfm2_moe", "qwen3_5_moe_text", "qwen3_next", "qwen3_moe", "mixtral", "olmoe", "qwen2_moe", "laguna", "glm4_moe_lite", "deepseek_v2", "deepseek_v3", "mistral4", "flint", "bailing_hybrid", "ernie4_5_moe", "qwen3_vl_moe_text", *CORRECTED)}
NOT |= {kind: "a norm behind" for kind in ("olmo2", "olmo3", "lfm3", "muse_glimmer_text", "olmicro")} | {"dory2": "pass"}


def gain_of_a_prompt_graph(file, one_number, skip=0, ones=False):
    """In the longest prompt graph the gain of a norm, one number for all channels, is a millionth too large. `one_number`: it is stored once.
    `skip`: so many norms stand in front of it. `ones`: it is gone."""
    graph = file.graphs[max((n for n in file.graphs if n != "decode"), key=lambda n: wrong_files.graph_length(file, n))]
    for op in graph.operators:
        for at, i in enumerate(op.inputs):
            x = file.values(graph, i) if i >= 0 else None
            if x is not None and x.dtype == np.float32 and x.size == 64 and np.all(x == x[0]):
                if skip:
                    skip -= 1
                    continue
                op.inputs = np.array(op.inputs)
                x = np.ones_like(x) if ones else x * np.float32(1.000001)
                op.inputs[at] = file.constant(graph, x[:1] if one_number else x, [1] if one_number else graph.tensors[i].shape, wrong_files.TYPE.FLOAT32)
                return
    raise wrong_files.NotHere("such a gain")


def other_groups(file, signature, numbers=None):
    """The first norm over groups of channels runs over two groups, or beside other `numbers` than ones."""
    graph = file.graphs[signature]
    op = file.operators(graph, "odml.rms_norm")[0]
    at, row = next((at, i) for at, i in enumerate(op.inputs) if file.values(graph, i) is not None)
    if numbers is None:
        size = len(np.ones(2 * file.values(graph, row).size))
        numbers = np.ones(size, "f4")
    op.inputs = np.array(op.inputs)
    op.inputs[at] = file.constant(graph, numbers, [numbers.size], wrong_files.TYPE.FLOAT32)


class Rotation(unittest.TestCase):
    def test_it_is_a_rotation(self):
        for width in (8, 96, 1000, 2560):
            r = spread.spread(np.eye(width, dtype="f4")).astype("f8")
            self.assertLess(np.abs(r @ r.T - np.eye(width)).max(), 2e-6, width)
            self.assertLess(np.abs(r).max(), 1.5 / np.sqrt(width) if width > 8 else 1, width)  # no channel stands out behind it

    def test_the_signs_stay(self):
        """The header of a file names the rotation, so the same name has to mean the same one for ever."""
        signs, _ = spread._wave(64, 1)
        self.assertEqual(np.packbits(signs < 0).tobytes().hex(), "86c8c5fbb8dce5e5")
        for width in (6, 96, 2560):
            self.assertLess(np.abs(spread.spread(np.eye(width, dtype="f4")) - rotation(width)).max(), 2e-6, width)
        r = spread.spread(np.eye(96, dtype="f4"), 4)
        self.assertLess(np.abs(r - rotation(96, 4)).max(), 2e-6)
        self.assertEqual({(a // 24, b // 24) for a, b in np.argwhere(r)}, {(n, n) for n in range(4)})  # every group of channels stays by itself
        first = [-0.408248, -0.557678, -0.5, -0.408248, -0.288675, -0.149429]  # of six channels
        self.assertLess(np.abs(spread.spread(np.eye(6, dtype="f4"))[0] - first).max(), 1e-5)

    def test_sums_and_matrices(self):
        random = np.random.default_rng(0)
        x, w = random.normal(size=(200, 96)).astype("f4"), random.normal(size=(40, 96)).astype("f4")
        r = spread.spread(np.eye(96, dtype="f4"))
        self.assertLess(np.abs(spread.spread(x) - x @ r).max(), 1e-5)
        self.assertLess(np.abs(spread.spread_sums(x.T @ x) - r.T @ x.T @ x @ r).max(), 1e-2)
        self.assertLess(np.abs(spread.spread(x) @ spread.spread(w).T - x @ w.T).max(), 1e-4)  # a matrix that reads the state gives what it gave


class Model(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.place = Path(place.name)

    def original(self, kind, tied=False):
        folder = self.place / f"{kind}-{tied}"
        folder.mkdir(exist_ok=True)
        weights = tensors(kind)
        if tied:
            del weights["output.weight" if kind == "internlm2" else "lm_head.weight"]
        return write_original(folder, kind, weights, tie_word_embeddings=tied)

    def write(self, kind, tied, *words):
        folder = self.original(kind, tied)
        new = folder / "new.litertlm"
        with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
            code, told = run_model(folder, new, "--bits", "4", "--rounding", "text", "--spread", "--context", "256", *words)
        self.assertEqual(code, 0, told)
        return folder, new

    def test_the_scores_stay(self):
        for kind in TYPES:
            for tied in (False, True)[:1 if kind in ("dory2", "laguna") else 2]:  # these two always have an output matrix of their own
                with self.subTest(kind=kind, tied=tied):
                    if kind == "muse_glimmer_text" and tied:
                        self.assertRaisesRegex(Refused, "tie_word_embeddings", read_model, self.original(kind, tied), 256)
                        continue
                    author = read_model(self.original(kind, tied), 256)
                    if kind in NOT:
                        self.assertRaisesRegex(Refused, f"--spread is not for this model: .*{NOT[kind]}", spread.turned, author)
                        continue
                    turned, reader = spread.turned(author)
                    expected = ("both" if tied else "between") if kind == "nanbeige" else tied
                    self.assertEqual(turned.config.back, expected)
                    for line in same_model(author, turned, 2), same_scores(author, reader, 2):
                        self.assertTrue(line.passed, line.sentence)

    def test_a_wrong_rotation_is_seen(self):
        """One matrix that is turned another way than the state that it reads."""
        author = read_model(self.original("llama"), 256)
        turned, _ = spread.turned(author)
        turned.weights["2.down"] = author.weights["2.down"]
        line = same_model(author, turned, 2)
        self.assertFalse(line.passed, line.sentence)
        self.assertIn("first of all 2.down", line.sentence)
        self.assertIn("gives other scores", same_scores(author, turned, 2).sentence)

    def test_every_matrix_alone(self):
        """What the scores hardly show: one channel without its gain, a gain that is a little too large, and another rotation in every place at once."""
        author = read_model(self.original("llama", tied=True), 256)
        turned, _ = spread.turned(author)
        self.assertEqual(wrong_matrices(author, turned), [])
        own = turned.weights["2.q"]
        turned.weights["2.q"] = spread.Reads(own.weight, 1, np.concatenate([[1], own.gain[1:]]).astype("f4"))
        self.assertTrue(same_scores(author, turned, 2).passed)
        self.assertEqual(wrong_matrices(author, turned), ["2.q"])
        turned.weights["2.q"] = own
        turned.vectors["1.post_norm"] = spread.Row(64, turned.vectors["1.post_norm"].number * np.float32(1.000001))
        self.assertEqual(wrong_matrices(author, turned), ["1.post_norm"])
        with mock.patch.object(spread, "spread", lambda x, groups=1: np.array(x, "f4")):
            other, _ = spread.turned(author)
            self.assertTrue(same_scores(author, other, 2).passed)
            self.assertEqual(len(wrong_matrices(author, other)), len(author.weights) + 1)  # and the small matrix

    def test_a_row_that_the_rotation_empties(self):
        """The numbers of a column can cancel out in one place of the new coordinates. What is left there is noise, and no fault."""
        weights = tensors("llama")
        whole = np.random.default_rng(0).integers(-10000, 10000, size=(63, 96)).astype("f4")
        whole = np.concatenate([whole, -whole.sum(0, keepdims=True)]) * np.sign(rotation(64)[:, :1]) / (1 << 16)
        name = next(name for name in weights if name.endswith("layers.0.mlp.down_proj.weight"))
        weights[name] = whole.astype(weights[name].dtype)
        author = read_model(write_original(self.place, "llama", weights), 256)
        turned, _ = spread.turned(author)
        self.assertLess(np.abs(turned.weights["0.down"].rows(0, 1)).max(), 1e-6)
        self.assertEqual(wrong_matrices(author, turned), [])

    def test_rows_of_a_matrix_that_writes(self):
        """The whole matrix is turned once, however few rows are asked for at a time, and let go when a part of the work ends."""
        author = read_model(self.original("llama"), 256)
        w = spread.turned(author)[0].weights["1.down"]
        with mock.patch.object(spread.Writes, "whole", autospec=True, side_effect=spread.Writes.whole) as made:
            rows = np.concatenate([w.rows(at, 8) for at in range(0, 64, 8)])
        self.assertEqual(made.call_count, 1)
        self.assertLess(np.abs(rows - rotation(64).T @ author.weights["1.down"].rows(0, 64)).max(), 1e-6)
        with self.assertRaises(KeyboardInterrupt), spread.Writes.in_use():
            raise KeyboardInterrupt
        self.assertFalse(spread.Writes.kept)

    def test_even_gains_but_for_one(self):
        """What is left for the small matrix is then the last digit of a number of 32 bits. The check has to count with the same digits."""
        weights = tensors("llama")
        weights["model.norm.weight"] = np.full(64, 1.5, "f4")
        weights["model.norm.weight"][0] = np.nextafter(np.float32(1.5), np.float32(2))
        del weights["lm_head.weight"]
        author = read_model(write_original(self.place, "llama", weights, tie_word_embeddings=True), 256)
        self.assertEqual(wrong_matrices(author, spread.turned(author)[0]), [])

    def test_nearly_even_gains(self):
        """The small matrix of a tied model is then nearly empty. Its scales stay as large as a GPU needs them."""
        weights = tensors("llama")
        weights["model.norm.weight"] = np.float32(1 + 1e-3 * np.random.default_rng(0).normal(size=64))
        with mock.patch(f"{__name__}.tensors", return_value=weights):
            folder, new = self.write("llama", True)
        small = stored_by_place(File(new).decoder, "decode")[4, 4][0]
        self.assertEqual((small.bits, small.scales.min()), (8, LEAST_BLOCK_SCALE))
        with mock.patch("fast.check_original.same_model", return_value=mock.Mock(passed=False)):  # nothing stays behind a line that ends the test
            lines = check_original.checks(new, None, *(spread.turned(read_model(folder, 256))[0],) * 1, 2, author=True)
            next(lines)
            lines.close()
        self.assertFalse(spread.Writes.kept)
        products = Products(File(new), spread.turned(read_model(folder, 256))[0])
        products.read(2)
        for line in compare_with_original(File(new), folder, 2), products.line():
            self.assertTrue(line.passed, line.sentence)

    def test_the_second_round(self):
        """A file whose scores are too low is written once more with another attention. Nothing is rounded again, and no closed pool is asked."""
        with (mock.patch("fast.model.test", side_effect=[False, True]), mock.patch("fast.model.low_scores", return_value={"faults": [{"part": "decode"}]})):
            folder, new = self.write("llama", True, "--output-scales", "64")
        line = compare_with_original(File(new), folder, 2)
        self.assertTrue(line.passed, line.sentence)

    def test_a_file(self):
        """The whole way, with the weights read by the code of the check. Wrong files are refused, and one without its note, or with another."""
        for kind in ("qwen3", "hunyuan_v1_dense", "k2_horizon"):  # norms of their own for queries and keys, which stay as they are; norms over groups of channels
            folder, new = self.write(kind, True, "--no-test")
            line = compare_with_original(File(new), folder, 2)
            self.assertTrue(line.passed, line.sentence)
        for ones in False, True:  # the gain stands behind the norms of the groups there
            gain_of_a_prompt_graph(file := wrong_files.File(new), False, 0, ones)
            file.write(other := folder / "other.litertlm")
            line = compare_with_original(File(other), folder, 2)
            self.assertFalse(line.passed, line.sentence)
            self.assertIn("the gain first norm of layer 0 is not the original's", line.sentence)
        longest = max((n for n in file.graphs if n != "decode"), key=lambda n: wrong_files.graph_length(file, n))
        for signature, numbers in ("decode", np.float32([1.000001] + [1] * 15)), (longest, None):
            other_groups(file := wrong_files.File(new), signature, numbers)
            file.write(other)
            line = compare_with_original(File(other), folder, 2)
            self.assertIn("a norm of layer 0 does not run over 4 groups of channels with nothing but ones beside it", line.sentence)
        folder = write_original(folder, "k2_horizon", {k: v for k, v in tensors("k2_horizon").items() if k != "lm_head.weight"}, tie_word_embeddings=True, layernorm_num_groups=8)
        with mock.patch.object(self, "original", return_value=folder):  # eight channels a group
            (folder / "new.litertlm").unlink()
            self.assertTrue(compare_with_original(File(self.write("k2_horizon", True, "--no-test")[1]), folder, 2).passed)
        for tied in (False, True):
            folder, new = self.write("llama", tied)
            line = compare_with_original(File(new), folder, 2)
            self.assertTrue(line.passed, line.sentence)
            blocks = {place: {m.block for m in stack} for place, stack in stored_by_place(File(new).decoder, "decode").items()}
            self.assertEqual({n for place, found in blocks.items() for n in found if place[1] in (2, 4) and place[0] < 4 or place == (0, 1)}, {0})
            for name in ("swapped_layers", "q_and_k_exchanged", "swapped_heads"):
                with self.subTest(tied=tied, wrong=name):
                    wrong = folder / f"{name}.litertlm"
                    wrong_files.make(new, name, wrong)
                    self.assertFalse(compare_with_original(File(wrong), folder, 2).passed)
            data = new.read_bytes()
            self.assertEqual(data.count(spread.KIND.encode()), 1)
            other = folder / "other.litertlm"
            other.write_bytes(data.replace(spread.KIND.encode(), b"cosines 2"))
            self.assertRaisesRegex(Refused, "spread in a way that this tool does not know", File, other)
            self.assertRaisesRegex(Refused, "spread in a way that this tool does not know", read, other)
            other.write_bytes(data.replace(b"model_spread", b"model_sprea_"))
            self.assertFalse(compare_with_original(File(other), folder, 2).passed)
            self.assertIn("the note model_spread is not the old file's", compare_weights(File(new), File(other), 2).details["faults"])
            for which, name in (0, "first norm of layer 0"), (5, "second norm of layer 2"), (6, "first norm of layer 3"):  # the last one that a prompt needs
                for one_number, ones in (False, False), (True, False), (False, True):
                    gain_of_a_prompt_graph(file := wrong_files.File(new), one_number, which, ones)
                    file.write(other)
                    line = compare_with_original(File(other), folder, 2)
                    self.assertFalse(line.passed, line.sentence)
                    self.assertIn(f"the gain {name} is not the original's", line.sentence)

    def test_the_command(self):
        """The words in the header are words that the command takes, and one scale a row can be asked for in every matrix of the layers."""
        _, new = self.write("llama", False, "--no-test")
        self.assertIn(b"model --bits 4 --rounding text --spread --output-bits 4 --table 4 ", new.read_bytes()[:16384])
        _, new = self.write("qwen3", True, "--scales", "row", "--no-test")
        self.assertIn(b"model --bits 4 --rounding text --spread --scales row --output-bits 4 --table 4 ", new.read_bytes()[:16384])
        stored = stored_by_place(File(new).decoder, "decode")
        self.assertEqual({(place == max(stored), m.bits, m.block) for place, stack in stored.items() for m in stack}, {(False, 4, 0), (False, 8, 0), (True, 4, 32)})
        with self.assertRaisesRegex(Unusable, "--spread requires --bits 4 and --rounding text"):
            run_model(self.original("llama"), self.place / "no.litertlm", "--bits", "4", "--spread")
        with self.assertRaisesRegex(Refused, "--spread is not for this model: it has a norm behind its attention"):
            run_model(self.original("olmo2"), self.place / "no.litertlm", "--bits", "4", "--rounding", "text", "--spread")


if __name__ == "__main__":
    unittest.main()
