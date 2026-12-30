"""A spread Nanbeige keeps its shared projections and corrects the state at every pass boundary."""
import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_dflash2 import SMALL
from test_drafter import write_drafter
from test_original import HIDDEN, LAYERS, VOCAB, run_model, tensors, write_original

from fast import by_inputs, metadata, pack, quantize, spread, text_inputs
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_products import Products
from fast.check_rounding import compare_with_original
from fast.product_places import stored_by_place
from fast.check_spread import wrong_matrices
from fast.decoder import write_graph
from fast.errors import Differs, Refused
from fast.prove import Weights
from fast.prove_new import prove_graph
from fast.read_hf import read_model
from fast.read_lm import read
from fast.reference import decoder

CONTEXT = 192
TAPS = [1, LAYERS - 1, LAYERS + 1]


class Passes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        place = tempfile.TemporaryDirectory()
        cls.addClassCleanup(place.cleanup)
        cls.root = Path(place.name)

    def original(self, loops, tied):
        folder = self.root / f"{loops}-{tied}"
        if not folder.exists():
            folder.mkdir()
            weights = tensors("nanbeige")
            # Make the effect of dropping the mean easy to distinguish from rounding.
            weights["model.norm.weight"] *= 1.5
            if tied:
                del weights["lm_head.weight"]
            write_original(folder, "nanbeige", weights, num_loops=loops, tie_word_embeddings=tied)
        return folder

    def with_text(self, loops, tied):
        folder = self.original(loops, tied)
        new = folder / "text.litertlm"
        if not new.exists():
            with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
                code, said = run_model(folder, new, "--bits", "4", "--rounding", "text", "--spread", "--scales", "row",
                                       "--context", CONTEXT, "--form", "attention.rows", "--threads", "1")
            self.assertEqual(code, 0, said)
        return new

    def test_before_rounding(self):
        tokens = list(range(24))
        for loops in (1, 2, 3, 4):
            for tied in (False, True):
                with self.subTest(loops=loops, tied=tied):
                    author = read_model(self.original(loops, tied), CONTEXT)
                    turned, reader = spread.turned(author)
                    self.assertEqual(turned.config.back_at_head, tied)
                    self.assertEqual(turned.config.back_between, loops > 1)
                    self.assertEqual("back" in turned.weights, tied or loops > 1)
                    self.assertNotIn("back", reader.weights)
                    self.assertEqual(wrong_matrices(author, turned), [])
                    expected = next_scores(author, tokens, 1)
                    for model in (turned, reader):
                        for name, w in model.weights.items():
                            layer, _, role = name.rpartition(".")
                            if layer:
                                self.assertIs(w, model.weights[f"{int(layer) % LAYERS}.{role}"])
                        scores = next_scores(model, tokens, 1)
                        self.assertLess(np.abs(scores - expected).max(), 1e-5 * np.abs(expected).max())

    def test_handed_states(self):
        author = read_model(self.original(2, False), CONTEXT)
        turned, _ = spread.turned(author)

        def handed(model):
            states = {}
            with mock.patch("fast.check_agreement.decoder", partial(decoder, behind=states.__setitem__)):
                next_scores(model, list(range(24)), 1)
            return states

        plain, rotated = handed(author), handed(turned)
        for layer in TAPS:
            expected = spread.spread(plain[layer])
            self.assertLess(np.abs(rotated[layer] - expected).max(), 1e-5 * np.abs(expected).max())

    def test_inputs_of_all_passes(self):
        author = read_model(self.original(3, False), CONTEXT)
        turned, reader = spread.turned(author)
        pieces = [[0, *range(i, i + 16)] for i in (1, 7)]
        sums = []
        with ThreadPoolExecutor(1) as pool:
            for layer, group, total in text_inputs.Reading(reader, pieces, pool, lambda _: None):
                if group == "qkv" and layer % LAYERS == 0:
                    sums.append(total.whole())
            self.assertEqual(len(sums), 3)
            self.assertFalse(np.allclose(sums[0], sums[1]))
            # Observe what reaches the factorization, after the sums from disk have been added.
            with mock.patch.object(spread, "spread_sums", wraps=spread.spread_sums) as rotate:
                made = by_inputs.rounded_by_inputs(turned, pieces, pool, self.root, lambda _: None, "row", reader=reader)
            np.testing.assert_allclose(rotate.call_args_list[0].args[0], sum(sums), rtol=1e-5, atol=1e-4)
            for i in (LAYERS, 2 * LAYERS):
                self.assertIs(made["0.q"], made[f"{i}.q"])

    def test_every_group_twice(self):
        author = read_model(self.original(2, False), CONTEXT)
        turned, reader = spread.turned(author)
        pieces = [[0, *range(i, i + 16)] for i in (1, 7)]
        passes, actual = {}, []
        inputs = by_inputs.Inputs

        def capture(total, *args):
            actual.append(total.whole() if isinstance(total, text_inputs.Sum) else total.copy())
            return inputs(total, *args)

        with ThreadPoolExecutor(1) as pool:
            for layer, group, total in text_inputs.Reading(reader, pieces, pool, lambda _: None):
                if layer is not None:
                    passes.setdefault((layer % LAYERS, group), []).append(total.whole())
            with mock.patch.object(by_inputs, "Inputs", capture):
                by_inputs.rounded_by_inputs(turned, pieces, pool, self.root, lambda _: None, "row", reader=reader)
        self.assertEqual(set(passes), {(i, g) for i in range(LAYERS) for g in ("qkv", "o", "gate up", "down")})
        self.assertEqual(len(actual), len(passes) + 1)  # The head runs once.
        for ((layer, group), sums), found in zip(passes.items(), actual):
            with self.subTest(layer=layer, group=group):
                self.assertEqual(len(sums), 2)
                expected = sums[0] + sums[1]
                if group not in spread.BEHIND:
                    expected = spread.spread_sums(expected, turned.config.norm_groups)
                np.testing.assert_allclose(found, expected, rtol=1e-5, atol=1e-4)

    def check_file(self, new, loops, tied):
        old = read(new)
        self.assertEqual(old.config.norms_between, tuple(range(LAYERS - 1, loops * LAYERS - 1, LAYERS)))
        self.assertEqual(old.config.back, "both" if tied else "between")
        self.assertLess(old.prove(), 1e-10)
        file = File(new)
        line = compare_with_original(file, new.parent, 1)
        self.assertTrue(line.passed, line.sentence)
        self.assertEqual(line.details["table_shared"], tied)
        places = stored_by_place(file.decoder, "decode")
        uses = [places[i * LAYERS, 4][0] for i in range(1, loops + int(tied))]
        self.assertEqual({m.bits for m in uses}, {8})
        self.assertEqual(len({m.identity for m in uses}), 1)
        self.assertEqual(max(places), (loops * LAYERS, 4 + tied))
        for i in range(1, loops):
            self.assertEqual([m.identity for m in places[i * LAYERS, 5]], [m.identity for m in places[0, 1]])
        self.assertEqual({(m.bits, m.block) for p, stack in places.items() for m in stack if p != max(places) and m not in uses}, {(4, 0)})

    def test_text_files(self):
        for loops in (2, 3):
            for tied in (False, True):
                with self.subTest(loops=loops, tied=tied):
                    new = self.with_text(loops, tied)
                    self.check_file(new, loops, tied)
                    products = Products(File(new), spread.turned(read_model(new.parent, CONTEXT))[0])
                    products.read(1)
                    line = products.line()
                    self.assertTrue(line.passed, line.sentence)

    def test_without_text(self):
        # Exercise plain row rounding directly. The command requires text for --spread.
        for loops in (2, 3):
            for tied in (False, True):
                with self.subTest(loops=loops, tied=tied), ThreadPoolExecutor(1) as pool:
                    folder = self.original(loops, tied)
                    model, _ = spread.turned(read_model(folder, CONTEXT))
                    c = replace(model.config, prefill_input="tokens")
                    graph = write_graph(c, "plain" if loops == 2 else "rows", (16,))
                    matrices = dict(quantize.rounded(model.weights, 4, pool, "bounded", "row", table=4))
                    items = dict(model_type="tf_lite_prefill_decode", model_spread=spread.KIND)
                    new = folder / "plain.litertlm"
                    pack.write_file(new, graph, matrices | model.vectors, metadata.describe(folder, c)[0], items)
                    self.check_file(new, loops, tied)

    def test_wrong_placement(self):
        model, _ = spread.turned(read_model(self.original(2, False), CONTEXT))
        weights = Weights({name: w.shape for name, w in (model.weights | model.vectors).items()})
        # Omit the correction, then apply it again before a head that already has the gain.
        for wrong, symptom in ((False, "keys of layer"), ("both", "scores of the next token")):
            graph = write_graph(replace(model.config, back=wrong), "max", (8,))
            with self.subTest(back=wrong), self.assertRaisesRegex(Differs, symptom):
                prove_graph(graph, model.config, weights)

    def test_shared_projection_needs_the_same_gain(self):
        author = read_model(self.original(2, False), CONTEXT)
        author.vectors[f"{LAYERS}.in_norm"] = author.vectors["norm"]
        with self.assertRaisesRegex(Refused, "different gain"):
            spread.turned(author)

    def test_wrong_gains(self):
        author = read_model(self.original(2, False), CONTEXT)
        model, _ = spread.turned(author)
        model.vectors["norm"] = spread.Row(HIDDEN, 1)
        self.assertEqual(wrong_matrices(author, model), ["norm"])
        model, _ = spread.turned(author)
        for role in "qkv":
            name = f"{LAYERS}.{role}"
            model.weights[name] = spread.Reads(author.weights[name], 1, spread.gains(author)["norm"][0])
        self.assertEqual(set(wrong_matrices(author, model)), {f"{LAYERS}.{role}" for role in "qkv"})

    def test_wrong_row(self):
        new = self.with_text(3, True)
        file = File(new)
        back = stored_by_place(file.decoder, "decode")[LAYERS, 4][0]
        at = back.codes[HIDDEN // 2].ctypes.data - file.bytes.ctypes.data
        data = file.bytes.copy()
        data[at : at + HIDDEN] = 0
        wrong = new.with_name("wrong.litertlm")
        data.tofile(wrong)
        line = compare_with_original(File(wrong), new.parent, 1)
        self.assertFalse(line.passed)
        self.assertIn("correction of the last norm", line.sentence)

    def test_dflash2(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                new = self.with_text(2, tied)
                d = write_drafter(new.parent / "draft", SMALL | dict(vocab_size=VOCAB, target_layer_ids=TAPS), read(new).config)
                report = new.with_suffix(".json")
                args = [] if tied else ["--original", new.parent]
                done = subprocess.run([sys.executable, HERE.parent / "fast.py", "draft", new, d, new.with_name("draft.litertlm"),
                                       "--json", report, "--threads", "1", "--no-test", *args], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                result = json.loads(report.read_text())
                self.assertTrue(result["test"]["passed"])
                self.assertTrue(result["drafts"]["spread"])
                self.assertEqual(result["drafts"]["reads_layers"], TAPS)


if __name__ == "__main__":
    unittest.main()
