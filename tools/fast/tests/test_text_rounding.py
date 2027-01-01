"""The rounding by the inputs of a text, on small random numbers: the sums are those of x * x^T, the error that the inputs see gets smaller, and
the file of a small random original passes its check. No download.

    python -m unittest tests.test_text_rounding        or        python tests/test_text_rounding.py"""
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import wrong_files  # noqa: E402
from test_original import run_model, tensors, write_original  # noqa: E402

from fast import by_inputs, check_agreement, check_products, check_rounding, check_texts, spread, text_inputs  # noqa: E402
from fast.check_file import File, tables  # noqa: E402
from fast.check_rounding import compare_with_original  # noqa: E402
from fast.product_places import stored_by_place  # noqa: E402
from fast.cores import Cores, Ended  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.hf_config import TYPES  # noqa: E402
from fast.quantize import LEAST, LEAST_BLOCK_SCALE, block_scales, check_width  # noqa: E402
from fast.read_hf import read_model  # noqa: E402

COLUMNS, ROWS = 128, 70


class Given:
    """A matrix with the methods of read_hf's weights."""

    name = "a matrix"

    def __init__(self, numbers):
        self.numbers, self.shape = numbers, numbers.shape

    def rows(self, start, count):
        return self.numbers[start : start + count]


def inputs_that_move_together(random, count):
    return (random.standard_normal((count, COLUMNS)) @ (0.2 * random.standard_normal((COLUMNS, COLUMNS)) + np.diag(random.uniform(0.2, 3, COLUMNS)))).astype("f4")


def multiplied_out(codes, scales):
    both = codes.view("i1")
    numbers = np.stack([np.left_shift(both, 4) >> 4, both >> 4], 2).reshape(len(codes), -1, 32)
    return (numbers * scales.astype("f4")[:, :, None]).reshape(len(codes), -1)


class Rounding(unittest.TestCase):
    def setUp(self):
        self.random = np.random.default_rng(3)
        self.pool = ThreadPoolExecutor(2)
        self.addCleanup(self.pool.shutdown)

    def test_the_products_come_closer_on_another_text(self):
        """Fitted on one part of the inputs and judged on another one, against the search that sees the numbers alone."""
        w = (0.1 * self.random.standard_normal((ROWS, COLUMNS))).astype("f4")
        x = inputs_that_move_together(self.random, 3000)
        total = text_inputs.Sum(COLUMNS)
        total.add(x[:2000])
        codes, scales = by_inputs.round_matrix(Given(w), by_inputs.Inputs(total.whole(), 32, 0.05), self.pool)
        plain = block_scales(w, 32, "error")
        plain = (np.clip(np.rint(w.reshape(ROWS, -1, 32) / plain[:, :, None]), -8, 7) * plain[:, :, None]).reshape(w.shape)

        def off(stored):
            return np.square(x[2000:] @ (stored - w).T).sum()

        self.assertLess(off(multiplied_out(codes, scales)), 0.6 * off(plain))

    def test_a_row_does_not_depend_on_its_neighbours(self):
        w = (0.1 * self.random.standard_normal((by_inputs.ROWS + 5, COLUMNS))).astype("f4")
        total = text_inputs.Sum(COLUMNS)
        total.add(inputs_that_move_together(self.random, 500))
        ready = by_inputs.Inputs(total.whole(), 32, 0.05)
        codes, scales = by_inputs.round_matrix(Given(w), ready, self.pool)
        one, scale = by_inputs.round_matrix(Given(w[-5:]), ready, self.pool)
        self.assertTrue(np.array_equal(codes[-5:], one) and np.array_equal(scales[-5:], scale))

    def test_a_wide_matrix_and_a_short_text_mean_more_doubt(self):
        self.assertEqual(by_inputs.doubt(2048, 49152), 0.1)
        self.assertEqual(by_inputs.doubt(6144, 49152), 0.25)
        self.assertEqual(by_inputs.doubt(14336, 36864), 1.0)

    def test_threads_and_batch_do_not_change_scales_or_codes(self):
        x = inputs_that_move_together(self.random, 100)
        w = (0.1 * self.random.standard_normal((67, COLUMNS))).astype("f4")
        for block in (32, 64, 128, 0):
            with self.subTest(block=block), ThreadPoolExecutor(1) as one:
                ready = by_inputs.Inputs(x.T @ x, block, 0.1)
                a = by_inputs.round_matrix(Given(w), ready, one, batch=17)
                b = by_inputs.round_matrix(Given(w), ready, self.pool, batch=33)
                for left, right in zip(a, b):
                    np.testing.assert_array_equal(left, right)

    def test_row_scale_with_inputs_that_never_come(self):
        w = (0.1 * self.random.standard_normal((ROWS, COLUMNS))).astype("f4")
        w[0] = 0
        h = np.zeros((COLUMNS, COLUMNS), "f4")
        codes, scales = by_inputs.round_rows(w, by_inputs.Inputs(h, 0, 0.1))
        self.assertEqual(scales.shape, (ROWS, 1))
        self.assertTrue((scales > 0).all() and np.isfinite(scales).all())
        self.assertFalse(codes[0].any())
        self.assertLess(np.abs(codes * scales - w).mean(), 0.012)

    def test_inputs_that_never_come(self):
        """Columns without an input, and a row of zeros: the scales stay finite, and the numbers of such a column stay near."""
        w = (0.1 * self.random.standard_normal((ROWS, COLUMNS))).astype("f4")
        w[3] = 0
        x = inputs_that_move_together(self.random, 500)
        x[:, 40:70] = 0
        total = text_inputs.Sum(COLUMNS)
        total.add(x)
        codes, scales = by_inputs.round_matrix(Given(w), by_inputs.Inputs(total.whole(), 32, 0.05), self.pool)
        stored = multiplied_out(codes, scales)
        self.assertTrue(np.isfinite(scales).all() and (scales > 0).all())
        self.assertFalse(stored[3].any())
        self.assertLess(np.abs(stored - w)[:, 40:70].mean(), 0.02)


class Factor(unittest.TestCase):
    def test_from_the_upper_half(self):
        random = np.random.default_rng(42)
        for n, block in ((64, 32), (2 * by_inputs.TILE + 13, 0), (by_inputs.TILE + 96, 32)):
            x = random.standard_normal((130, n), dtype="f4")
            x[:, :3] = 0
            total = text_inputs.Sum(n)
            total.add(x)
            half = total.half
            half[np.tril_indices(n, -1)] = np.nan
            h = total.whole()
            width = block or 1
            blocks = np.argsort(-h.diagonal().reshape(-1, width).sum(1), kind="stable")
            order = (blocks[:, None] * width + np.arange(width)).ravel()
            h = h[np.ix_(order, order)]
            size = h.diagonal().copy()
            size[size <= 0] = 1
            np.fill_diagonal(h, size + np.float32(0.1) * size.mean())
            expected = np.linalg.cholesky(h[::-1, ::-1])[::-1, ::-1]
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "root"
                for count in (1, 2, 3, 5):
                    with self.subTest(n=n, threads=count), ThreadPoolExecutor(count) as pool:
                        total.half = half
                        inputs = by_inputs.Inputs(total, block, 0.1, Cores(count).of(pool), path if count == 3 else None)
                        self.assertIsNone(total.half)
                        np.testing.assert_array_equal(inputs.order, order)
                        np.testing.assert_array_equal(inputs.size, size)
                        root = inputs.root
                        if count == 3:
                            self.assertIsNone(root)
                            root = np.fromfile(path, "f4").reshape(n, n)
                        self.assertEqual(root.dtype, np.dtype("f4"))
                        self.assertTrue(root.flags.c_contiguous)
                        self.assertFalse(np.tril(root, -1).any())
                        if count == 1:
                            np.testing.assert_allclose(root, expected, rtol=2e-6, atol=1e-7)
                            first = root.tobytes()
                        self.assertEqual(root.tobytes(), first)

    def test_no_factor(self):
        total = text_inputs.Sum(by_inputs.TILE + 2)
        np.fill_diagonal(total.half, 1)
        total.half[0, 1] = 2
        with ThreadPoolExecutor(1) as pool, self.assertRaisesRegex(Unusable, "Could not factor .* Retry with --rounding plain"):
            by_inputs.Inputs(total, 0, 0.1, Cores(1).of(pool))

    def test_stopped_between_tiles(self):
        cores, factor = Cores(2), np.linalg.cholesky

        def stop(tile):
            made = factor(tile)
            cores.unwanted.set()
            return made

        with ThreadPoolExecutor(2) as pool, mock.patch.object(np.linalg, "cholesky", side_effect=stop) as seen:
            with self.assertRaises(Ended):
                by_inputs.Inputs(text_inputs.Sum(2 * by_inputs.TILE), 0, 0.1, cores.of(pool))
            seen.assert_called_once()


class Sums(unittest.TestCase):
    def test_silent_tokens(self):
        x = np.zeros((5, 32), "f4")
        total = text_inputs.Sum(32)
        total.add(x)
        self.assertTrue(np.array_equal(total.whole(), x.T @ x))
        x[1] = 1
        total.add(x)
        self.assertTrue(np.array_equal(total.whole(), x.T @ x))

    def test_the_sum_of_a_usual_text(self):
        x = np.random.default_rng(4).standard_normal((300, 1500)).astype("f4")
        total = text_inputs.Sum(1500)
        pieces = x[:100], np.concatenate((x[:1], x[100:]))
        for piece in pieces:
            total.add(piece)
        size = np.sqrt(np.square(x[0]).mean())
        weight = sum(float(np.median(np.sqrt(np.square(piece).mean(1)))) ** 2 for piece in pieces)
        wanted = x[1:].T @ x[1:] + np.float32(text_inputs.FIRST * weight) * np.outer(x[0] / size, x[0] / size)
        np.testing.assert_allclose(total.whole(), wanted, rtol=0, atol=1e-3)

    def test_one_token_that_is_a_thousand_times_larger(self):
        x = np.ones((5, 64), "f4")
        x[0, ::2] = -1
        x[0] *= 1000
        total = text_inputs.Sum(64)
        total.add(x)
        total.add(2 * x)
        unit = x[0] / 1000
        np.testing.assert_array_equal(total.whole(), 5 * (x[1:].T @ x[1:] + 32 * np.outer(unit, unit)))
        x[0, 0] *= -1
        with self.assertRaisesRegex(RuntimeError, "first token has different input directions"):
            total.add(x)


class Reading(unittest.TestCase):
    def test_sums_do_not_depend_on_worker_order(self):
        class Reverse(ThreadPoolExecutor):
            def map(self, function, jobs):
                return reversed(list(super().map(function, reversed(list(jobs)))))

        with tempfile.TemporaryDirectory() as d:
            original = read_model(write_original(Path(d), "llama"), 256)
            pieces = np.random.default_rng(21).integers(0, 100, (8, 32))
            pieces[:, 0] = 3

            def sums(kind):
                with kind(1) as pool:
                    return {(i, g): total.whole().tobytes() for i, g, total in text_inputs.Reading(original, pieces, pool, lambda _: None)}

            self.assertTrue(sums(ThreadPoolExecutor) == sums(Reverse))

    def test_every_matrix_gets_its_inputs_once(self):
        """With a small random original: one sum for every group of matrices, and the first one is that of the embeddings behind the norm."""
        for kind in TYPES:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as place, ThreadPoolExecutor(2) as pool:
                original = read_model(write_original(Path(place), kind), 256)
                found = [(layer, group) for layer, group, _ in text_inputs.Reading(original, [[3, 4, 5, 6]], pool, lambda text: None)]
                self.assertEqual(found.count((None, "head")), 1)
                # A low-rank query adds the normalized inputs of the second projection.
                groups = 5 if kind in ("glm4_moe_lite", "mistral4") else 4
                self.assertEqual(len(set(found)), len(original.weights) - 1 - 2 * len(original.config.conv_layers) if kind == "dory2" else groups * original.config.layers + 1 + (1 if kind == "bailing_hybrid" else 0))
                self.assertEqual(len(found), len(set(found)))
        with tempfile.TemporaryDirectory() as place, ThreadPoolExecutor(2) as pool:
            original = read_model(write_original(Path(place), "llama"), 256)
            pieces = [[3, 4, 5, 6, 7, 8], [3, 10, 11, 12, 13, 14]]
            found = list(text_inputs.Reading(original, pieces, pool, lambda text: None))
            c = original.config
            groups = [(layer, group) for layer in range(c.layers) for group in ("qkv", "o", "gate up", "down")] + [(None, "head")]
            self.assertEqual(sorted((str(layer), group) for layer, group, _ in found), sorted((str(layer), group) for layer, group in groups))
            first = next(total for layer, group, total in found if (layer, group) == (0, "qkv")).whole()
            gain = np.frombuffer(original.vectors["0.in_norm"].codes(0, 1), "<f4")
            wanted = np.zeros_like(first)
            for piece in pieces:
                x = np.concatenate([original.weights["embed"].rows(t, 1) for t in piece]) * c.embed_scale
                x = x / np.sqrt(np.square(x).mean(1, keepdims=True) + c.norm_eps) * gain
                size = np.sqrt(np.square(x).mean(1))
                wanted += x[1:].T @ x[1:] + np.float32(32 * float(np.median(size)) ** 2) * np.outer(x[0] / size[0], x[0] / size[0])
            self.assertLess(np.abs(first - wanted).max(), 1e-3 * np.abs(wanted).max())


class Matrices(unittest.TestCase):
    def test_resource_errors(self):
        from fast.model import Rounding

        with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(2) as pool:
            original = read_model(write_original(Path(d), "llama"), 256)
            a = SimpleNamespace(new=Path(d) / "out.litertlm", no_test=True, scales="32", table=8, output_bits=4, threads=2)
            for target, error, word in (("fast.text_inputs.Sum", MemoryError(), "memory"),
                                        ("fast.by_inputs.tempfile.TemporaryFile", OSError(28, "No space"), "No space")):
                with mock.patch(target, side_effect=error), self.assertRaisesRegex(Unusable, word):
                    Rounding(a, [[3, 4, 5, 6]]).matrices(original, pool)
            self.assertFalse(a.new.exists())

    def test_second_write_uses_the_current_pool(self):
        from fast.model import Rounding

        with tempfile.TemporaryDirectory() as d:
            original = read_model(write_original(Path(d), "llama"), 256)
            weights = tensors("llama")
            del weights["lm_head.weight"]
            (folder := Path(d) / "tied").mkdir()
            tied, reader = spread.turned(read_model(write_original(folder, "llama", weights, tie_word_embeddings=True), 256))
            for original, reader, table, names in ((original, None, 8, ["embed"]), (tied, reader, 8, ["embed", "back"]), (tied, reader, 4, ["embed", "back"])):
                rounding = Rounding(SimpleNamespace(new=Path(d) / "out.litertlm", no_test=False, scales="32", table=table, output_bits=4, threads=2), [[1, 2, 3, 4]])
                with ThreadPoolExecutor(2) as pool:
                    made = rounding.matrices(original, pool, reader)
                    first = [made[name].codes(0, 1) for name in names]
                with ThreadPoolExecutor(2) as pool:
                    again = rounding.matrices(original, pool, reader)
                    self.assertIs(again["head"], made["head"])
                    self.assertEqual([again[name].codes(0, 1) for name in names], first)

    def test_a_model_that_runs_its_layers_twice(self):
        """One matrix for both passes, rounded by the inputs of both."""
        with tempfile.TemporaryDirectory() as place, ThreadPoolExecutor(2) as pool:
            original = read_model(write_original(Path(place), "nanbeige"), 256)
            pieces, tell = [[3, 4, 5, 6, 7, 8], [3, 10, 11, 12, 13, 14]], lambda text: None
            made = by_inputs.rounded_by_inputs(original, pieces, pool, place, tell)
            layers = original.config.layers
            self.assertIs(made["0.down"], made[f"{layers // 2}.down"])
            sums = {(layer, group): total for layer, group, total in text_inputs.Reading(original, pieces, pool, tell)}
            total = sums[0, "down"].whole() + sums[layers // 2, "down"].whole()
            codes, scales = by_inputs.round_matrix(original.weights["0.down"], by_inputs.Inputs(total, 32, by_inputs.doubt(total.shape[1], 2 * sum(map(len, pieces)))), pool)
            stored = np.frombuffer(made["0.down"].codes(0, len(codes)), "u1").reshape(codes.shape)
            self.assertLess((stored != codes).mean(), 0.01)  # the sums were added in another order
            self.assertEqual({m.shape for m in made.values()}, {w.shape for w in original.weights.values()})


class Talks(unittest.TestCase):
    def test_the_source_names_every_message_of_the_text(self):
        source = json.loads(Path(text_inputs.__file__).with_name("sample_text_source.json").read_text(encoding="utf-8"))
        self.assertEqual({len(pair) for pair in source["messages"]}, {2})
        self.assertEqual(len({name for pair in source["messages"] for name in pair}), 2 * len(text_inputs.read_talks(None)))

    def test_the_second_text_is_the_first_with_named_talks_between(self):
        fast = Path(text_inputs.__file__).parent
        source = json.loads((fast / "sample_text_ko_ar_source.json").read_text(encoding="utf-8"))
        talks, added = text_inputs.read_talks(fast / source["file"]), {row[0]: row[1:] for row in source["messages"]}
        self.assertEqual([talk for place, talk in enumerate(talks) if place not in added], text_inputs.read_talks(None))
        letters = {"ko": "[\uac00-\ud7a3]", "ar": "[\u0600-\u06ff]"}
        for place, (language, data_set, *names) in added.items():
            self.assertRegex(talks[place][1], letters[language])
            self.assertEqual(len(names), {"oasst2": 2, "aya_dataset": 1}[data_set])
        self.assertEqual(len({str(names) for _, *names in added.values()}), len(source["messages"]))

    def test_every_piece_begins_with_the_conversation_opener(self):
        with mock.patch.multiple(text_inputs, LONG=4, PIECES=3, FEWEST=2):
            self.assertEqual(text_inputs.in_pieces([[11, 5], [6, 7, 8], [9, 10], [12, 13, 14, 15]]),
                             [[11, 5, 6, 7], [11, 8, 9, 10], [11, 12, 13, 14]])
            with self.assertRaisesRegex(Unusable, "only 4 tokens"):
                text_inputs.in_pieces([[11, 5, 6, 7]])

    def test_a_long_text_of_the_template_comes_once(self):
        class Chat:
            def __init__(self, text):
                self.text = text

            def prompt(self, talk, add_generation_prompt, strftime_now):
                own = "" if talk[0]["role"] == "system" else self.text
                return own + "".join(m["content"] for m in talk)

        for text, times in (("Long. " * 200, 1), ("Short.", len(text_inputs.sample_talks(Chat(""))))):
            self.assertEqual(sum(talk.startswith(text) for talk in text_inputs.sample_talks(Chat(text))), times)


class Command(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.place = Path(place.name)
        self.original = self.place / "original"
        self.original.mkdir()
        write_original(self.original, "llama")

    def test_a_file_by_text(self):
        """The whole way. The check of the weights takes the right file and refuses others. The tokenizer of this original knows no real
        word, so the text has few tokens here."""
        new = self.place / "new.litertlm"
        with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
            code, told = run_model(self.original, new, "--bits", "4", "--rounding", "text", "--scales", "32", "--table", "8", "--context", "256")
        self.assertEqual(code, 0, told)
        self.assertRegex(told, "on a GPU .* test .* --gpu")
        self.assertRegex(told, r"rounding projection weights using [4-8] pieces of 32 tokens; the widest matrix has \d+ inputs")
        self.assertRegex(told, r"warning   \d+ tokens are few for a matrix with \d+ inputs")
        line = compare_with_original(File(new), self.original, 2, by_text=True)
        self.assertTrue(line.passed, line.sentence)
        for name in ("swapped_layers", "q_and_k_exchanged", "swapped_heads"):
            with self.subTest(wrong=name):
                wrong = self.place / f"{name}.litertlm"
                wrong_files.make(new, name, wrong)
                line = compare_with_original(File(wrong), self.original, 2, by_text=True)
                self.assertFalse(line.passed, line.sentence)
                self.assertIn("is not the original's: ", line.sentence)

    def test_a_file_with_one_scale_a_row(self):
        """Its rows may lie further off, but each must be the original's row. Wrong rows, one row twice as long and a file whose rows are
        all too short have to be found."""
        for scales, output in ("row", "row"), ("mixed", "32"):
            new = self.place / f"{scales}.litertlm"
            with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
                code, told = run_model(self.original, new, "--bits", "4", "--rounding", "text", "--scales", scales, "--output-scales", output, "--context", "256")
            self.assertEqual(code, 0, told)
            blocks = {m.block for stack in stored_by_place(File(new).decoder, "decode").values() for m in stack}
            self.assertEqual(blocks, {0} if scales == "row" else {0, 32})
            for name in ("swapped_layers", "q_and_k_exchanged", "swapped_heads"):
                with self.subTest(scales=scales, wrong=name):
                    wrong = self.place / f"{scales}-{name}.litertlm"
                    wrong_files.make(new, name, wrong)
                    self.assertFalse(compare_with_original(File(wrong), self.original, 2, by_text=True).passed)

    def test_what_text_takes_without_more_words(self):
        """The most weights a scale that each layer's widths allow, 32 in the output matrix, and the token table in 4 bits."""
        new = self.place / "new.litertlm"
        with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
            with mock.patch.object(text_inputs, "decoder", side_effect=text_inputs.decoder) as read:
                code, told = run_model(self.original, new, "--bits", "4", "--rounding", "text", "--context", "256", "--no-test")
            self.assertEqual({call.kwargs["stored"] for call in read.call_args_list}, {False})
        self.assertEqual(code, 0, told)
        file = File(new)
        blocks = {place: {m.block for m in stack} for place, stack in stored_by_place(file.decoder, "decode").items()}
        self.assertEqual(blocks.pop((4, 4)), {32})
        # One scale for 64 weights is one for each row where a row holds 64, and is stored as such. The matrix down has 96 columns.
        self.assertEqual({(place[1] == 3, *found) for place, found in blocks.items()}, {(False, 0), (True, 32)})
        self.assertIn("with one 16-bit scale for 64 weights (down, output matrix, token table: 32) and a 4-bit token table", told)
        self.assertEqual((tables(file)[0].bits, tables(file)[0].block), (4, 32))

    def test_the_row_rule(self):
        x = np.random.default_rng(3).normal(0, 0.1, (64, 128)).astype("f4")
        x[:, [3, 90]] *= 0.3
        scale = (np.abs(x).max(1, keepdims=True) / 7).astype("f4")
        y = np.clip(np.rint(x / scale), -8, 7) * scale
        original, original_row = SimpleNamespace(data=x, floats=lambda a, z: x[a:z]), x[6].copy()

        def verdict(y, scale=scale):
            m = SimpleNamespace(rows=64, columns=128, bits=4, block=0, bias=None, scales=scale, raw_scales=scale, floats=lambda a, z: y[a:z])
            return check_rounding._compare("decode", [("q", original, None)], [m], SimpleNamespace(map=map), True)[0]

        self.assertIsNone(verdict(y))
        noise = np.random.default_rng(4).normal(0, 1, x.shape)
        self.assertIsNone(verdict(y + 0.9 * scale / 12**0.5 * noise))  # further off than plain rounding, as a text leaves it
        self.assertIn("64 of 64 rows are more than 8 times as far off", verdict(y + 3.5 * scale / 12**0.5 * noise))
        for change in ("other row", "twice as long", "turned round", "moved by one"):
            with self.subTest(change):
                wrong = y.copy()
                wrong[5] = {"other row": y[6], "twice as long": 2 * y[5], "turned round": -y[5], "moved by one": np.roll(y[5], 1)}[change]
                self.assertIn("1 of 64 rows are more than 8 times as far off", verdict(wrong))
        self.assertIn("64 of 64 rows are more than 8 times as far off", verdict(1.6 * y, 1.6 * scale))
        for wrong in (0, 1e-9):  # an empty row, whatever its scale says
            self.assertIn("2 of 64 rows are more than 8 times as far off", verdict(np.where(np.arange(64)[:, None] < 2, wrong * y, y), np.where(np.arange(64)[:, None] < 2, np.float32(1e-9), 1) * scale))
        near = x.copy()
        near[6] = near[7] + 2.2 * scale[7] / 12**0.5 * noise[7]  # so near that the size of the error does not tell them apart
        x[:] = near
        self.assertIsNone(verdict(y_of := np.clip(np.rint(x / scale), -8, 7) * scale))
        y_of[[6, 7]] = y_of[[7, 6]]
        self.assertRegex(verdict(y_of), "row [67] is nearer to row [67] of the original than to its own")
        x[6] = original_row
        self.assertIn("its rows are 2.", verdict(y + 1.25 * scale / 12**0.5 * noise))
        self.assertIsNone(verdict(y + 0.6 * scale / 12**0.5 * noise))
        for wrong in (np.zeros_like(y), y):  # a scale without measure excuses nothing
            self.assertIn("1 of 64 rows are more than 8 times as far off", verdict(np.where(np.arange(64)[:, None] == 7, wrong * np.float32(1e30), y), np.where(np.arange(64)[:, None] == 7, np.float32(1e30), 1) * scale))

    def test_the_products(self):
        """What weighs is what comes into a matrix: the same error passes in a column without inputs, and is refused in one that is used."""
        random = np.random.default_rng(3)
        x = random.normal(0, 0.1, (64, 128)).astype("f4")
        inputs = random.normal(0, 1, (200, 128)).astype("f4")
        inputs[:, 5] *= 0.01
        inputs[:, 6] *= 5

        def line(y):
            found = check_products.Products.__new__(check_products.Products)
            found.stacks, found.sums = {"0.q": ([SimpleNamespace(rows=40, block=32, bits=4, floats=lambda a, z: y[a:z]), SimpleNamespace(rows=24, block=32, bits=4, floats=lambda a, z: y[40:][a:z])], 0)}, {"0.q": np.zeros((2, 64))}
            for start in (0, 32):
                found.add("0.q", start, x[start : start + 32], inputs, inputs @ x[start : start + 32].T)
            return found.line()

        self.assertEqual(check_rounding.plain(np.full((1, 32), 3e-5, "f4"), 32)[1].item(), 2.0**-14)  # no file can hold a smaller one
        good, _ = check_rounding.plain(x, 32)
        self.assertLess(line(good).details["times_plain"], 1.001)
        self.assertGreater(line(good).details["times_plain"], 0.8)
        self.assertRegex(line(good).sentence, r"the text helped the matrices 'q' least: at least half of them are 0\.\d\d times as far off or more, which is hardly any help")
        for name, change, passed in (("unused", lambda y: y[:, 5].fill(0), True), ("used", lambda y: y[:, 6].fill(0), False), ("too small", lambda y: np.multiply(y, 0.8, out=y), False),
                                     ("exchanged", lambda y: y.__setitem__(slice(None), y[::-1].copy()), False)):
            with self.subTest(name):
                wrong = good.copy()
                change(wrong)
                self.assertEqual(line(wrong).passed, passed)
        self.assertFalse(line(np.full_like(good, np.nan)).passed)
        grid = good.copy()  # an original that lies on the grid already: plain rounding costs nothing, and a small error is still right
        x[:] = grid
        self.assertTrue(line(grid * 1.004).passed)
        self.assertFalse(line(np.zeros_like(grid)).passed)
        inputs[:] = 0
        self.assertEqual(line(grid).details, {"shown": False})

    def test_when_a_text_is_broken(self):
        """Ten lost tokens, and a fifth of what stands behind the first of them; a chance that is no number is lost."""
        other = np.zeros(100)

        def broken(places, low=-3.1):
            mine = other.copy()
            mine[list(places)] = low
            return check_texts.broken(mine, other)

        self.assertEqual(broken(range(50, 60)), (True, 10, 50))
        self.assertEqual(broken(range(50, 60), -3.0), (False, 0, None))
        self.assertEqual(broken(range(50, 60), np.nan), (True, 10, 50))
        self.assertFalse(broken(range(91, 100))[0])
        self.assertFalse(broken(range(0, 100, 10))[0])
        self.assertTrue(broken(range(0, 100, 5))[0])
        # one early loss does not hide a break at the end
        self.assertEqual(broken([2, *range(85, 95)]), (True, 10, 85))
        texts = ["one text", "another text"]
        line = check_texts.judge(["English", "Chinese"], texts, [other, other], [other - 0.25, other - 4], ", or take --scales 32")
        self.assertFalse(line.passed)
        self.assertIn("in 1 of 2 texts, first in one in Chinese that begins 'another text': from token 24 on, 100 of 100", line.sentence)
        self.assertIn("with --text, or take --scales 32", line.sentence)
        self.assertEqual(line.details["less_likely_a_token"], {"English": -0.25, "Chinese": -4})
        self.assertNotIn("--scales", check_texts.judge(["Chinese"], texts[1:], [other], [other - 4]).sentence)
        line = check_texts.judge(["English", "Chinese"], texts, [other, other], [other - 0.25, other - 0.75])
        self.assertTrue(line.passed)
        self.assertIn("a token is 0.50 less likely than with the original in the mean (logarithm), and the lowest are Chinese -0.75, English -0.25", line.sentence)
        self.assertIn("a token is 0.42 more likely", check_texts.judge(["English"], texts[:1], [other], [other + 0.42]).sentence)

    def test_texts_without_tokens(self):
        with mock.patch("fast.check_original.in_own_process", return_value=([[3, 4]] * len(json.loads(check_texts.TEXTS.read_text(encoding="utf-8"))), None)):
            line = check_texts.compare_texts("file", None, None, 2)
        self.assertTrue(line.passed)
        self.assertEqual(line.details, {"shown": False})

    def test_the_chances_of_a_text(self):
        """All texts pass a layer together, in 32 bits; the plain decoder reads one alone, in 64."""
        original, random = read_model(self.original, 256), np.random.default_rng(5)
        texts = [random.integers(0, 100, n).tolist() for n in (40, 30, 57)]
        rows = lambda name: original.weights[name].rows(0, original.weights[name].shape[0])
        look_up = lambda tokens: np.concatenate([original.weights["embed"].rows(t, 1) for t in tokens])
        with ThreadPoolExecutor(2) as pool:
            found = check_texts.chances(original, rows, look_up, texts, pool, lambda text: None)
        for tokens, mine in zip(texts, found, strict=True):
            scores = check_agreement.next_scores(original, tokens, 2)[:-1].astype("f8")
            wanted = scores[np.arange(len(scores)), tokens[1:]] - np.log(np.exp(scores).sum(1))
            self.assertLess(np.abs(wanted - mine).max(), 1e-4)

    def test_a_row_of_zeros_and_a_very_long_weight(self):
        """A row that is zero in the original stays zero. A few weights far longer than the others are no fault of the file."""
        x = np.random.default_rng(3).normal(0, 0.1, (64, 128)).astype("f4")
        x[2], x[9, 4] = 0, 8
        scale = np.maximum(np.abs(x).max(1, keepdims=True), LEAST) / np.float32(7)
        scale[9] *= 0.3
        y, original = np.clip(np.rint(x / scale), -8, 7) * scale, SimpleNamespace(data=x, floats=lambda a, z: x[a:z])

        def verdict(y):
            m = SimpleNamespace(rows=64, columns=128, bits=4, block=0, bias=None, scales=scale, raw_scales=scale, floats=lambda a, z: y[a:z])
            return check_rounding._compare("decode", [("q", original, None)], [m], SimpleNamespace(map=map), True)[0]

        self.assertIsNone(verdict(y))
        y[2] = 0.5
        self.assertIn("1 of 64 rows are more than 8 times as far off", verdict(y))

    def test_a_row_of_small_numbers(self):
        """A GPU raises a scale below 2^-14, so no row gets one, and the codes of a row fit the scale that it has."""
        random = np.random.default_rng(5)
        x, w = random.normal(0, 1, (400, 64)).astype("f4"), random.normal(0, 0.05, (8, 64)).astype("f4")
        w[2] *= 1e-6
        w[5] *= 2e-3
        codes, scales = by_inputs.round_rows(w, by_inputs.Inputs(x.T @ x, 0, 0.1))
        self.assertEqual((scales[2, 0], scales[5, 0]), (LEAST_BLOCK_SCALE, LEAST_BLOCK_SCALE))
        self.assertFalse(codes[2].any())
        lost = np.square((codes * scales - w) @ x.T).sum(1) / np.square(w @ x.T).sum(1)
        self.assertLess(lost[5], 0.05)
        self.assertGreater(np.delete(scales, [2, 5]).min(), 10 * LEAST_BLOCK_SCALE)

    def test_8_bits_need_no_text(self):
        with self.assertRaisesRegex(Unusable, "requires --bits 4"):
            run_model(self.original, self.place / "new.litertlm", "--bits", "8", "--rounding", "text")

    def test_incompatible_options_and_block_width(self):
        new = self.place / "new.litertlm"
        with self.assertRaisesRegex(Unusable, "--table 4 requires --bits 4"):
            run_model(self.original, new, "--bits", "8", "--table", "4")
        with self.assertRaisesRegex(Unusable, "--scales row requires --bits 4"):
            run_model(self.original, new, "--bits", "8", "--scales", "row")
        for scales in ("row", "mixed"):
            with self.assertRaisesRegex(Unusable, f"--scales {scales} requires --rounding text"):
                run_model(self.original, new, "--bits", "4", "--scales", scales)
        with self.assertRaisesRegex(Unusable, "--text requires --rounding text"):
            run_model(self.original, new, "--bits", "4", "--text", "talks.json")
        with self.assertRaisesRegex(Refused, "32 weights cannot share.*--rounding text without --scales"):
            check_width(48, 32)
        for words, said in (("8", "128"), "--output-scales requires --bits 4"), (("4", "row"), "--output-scales row requires --rounding text"):
            with self.assertRaisesRegex(Unusable, said):
                run_model(self.original, new, "--bits", words[0], "--output-scales", words[1])
        self.assertFalse(new.exists())

    def test_talks_of_the_user(self):
        path, new = self.place / "talks.json", self.place / "new.litertlm"
        for text, said in (("no JSON", "cannot be read as JSON"), ('[["a", "b"], ["c", " "]]', "talk 2 has no question or no answer"), ("[]", "a JSON list of talks"), ('[["a question"]]', "a JSON list of talks"), ('[["a question", 3]]', "a JSON list of talks")):
            path.write_text(text)
            with self.subTest(text), self.assertRaisesRegex(Unusable, said):
                text_inputs.read_talks(path)
        with self.assertRaisesRegex(Unusable, "cannot be read"):
            text_inputs.read_talks(self.place / "nothing.json")
        self.assertGreater(len(text_inputs.read_talks(None)), 100)
        path.write_text(json.dumps([["one two", "three four"]]))
        with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4), self.assertRaisesRegex(Unusable, "has only .* Give more talks with --text"):
            run_model(self.original, new, "--bits", "4", "--rounding", "text", "--text", str(path))
        self.assertEqual(len(text_inputs.in_pieces([list(range(20 * 511 + 1))] * 10, 30)), 30)
        self.assertFalse(new.exists())


class OptionGrid(unittest.TestCase):
    def write(self, folder, tied):
        folder.mkdir()
        random = np.random.default_rng(42)
        weights = {
            name: random.normal(1 if x.ndim == 1 else 0, 0.1, (128,) * x.ndim).astype("f4")
            for name, x in tensors("llama").items()
            if not name.startswith(("model.layers.2.", "model.layers.3.")) and (not tied or name != "lm_head.weight")
        }
        write_original(folder, "llama", weights, num_hidden_layers=2, hidden_size=128, intermediate_size=128,
                       num_attention_heads=1, num_key_value_heads=1, tie_word_embeddings=tied)
        path = folder / "tokenizer.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"pre_tokenizer": {"type": "WhitespaceSplit"}}))

    def command(self, *args):
        return subprocess.run([sys.executable, "-B", str(HERE.parent / "fast.py"), *map(str, args)],
                              capture_output=True, text=True)

    def exercise(self, option):
        _, folder, rounding, scales, table = option
        out = folder / f"{rounding}-{scales}-{table}.litertlm"
        report = out.with_suffix(".json")
        made = self.command("model", folder, out, "--bits", 4, "--rounding", rounding,
                            "--scales", scales, "--table", table, "--context", 80,
                            "--threads", 1, "--no-gpu", "--json", report)
        tested = None
        if made.returncode == 0 and scales in ("row", "mixed") and table == 4:
            tested = self.command("test", folder, out, "--threads", 1, "--no-gpu", "--json")
        return out, report, made, tested

    def test_models_with_one_and_two_tables(self):
        with tempfile.TemporaryDirectory() as place, ThreadPoolExecutor(2) as pool:
            place = Path(place)
            options = []
            for tied in (False, True):
                folder = place / f"tied-{tied}"
                self.write(folder, tied)
                options += [(tied, folder, *choice) for choice in itertools.product(("plain", "text"), ("32", "64", "128", "row", "mixed"), (8, 4)) if choice[0] == "text" or choice[1].isdigit()]
            for (tied, _, rounding, scales, table), (out, report, made, tested) in zip(options, pool.map(self.exercise, options)):
                with self.subTest(tied=tied, rounding=rounding, scales=scales, table=table):
                    self.assertEqual(made.returncode, 0, made.stdout + made.stderr)
                    found = json.loads(report.read_text())
                    shared = tied and table == 4
                    self.assertEqual(found["table_shared"], shared)
                    self.assertEqual(found["table"], table)
                    file = File(out)
                    lookup, = tables(file)
                    head, = stored_by_place(file.decoder, "decode")[2, 4]
                    self.assertEqual(head.identity == lookup.identity, shared)
                    self.assertEqual(head.block, 32)  # whatever --scales says
                    layers = {m.block for place, stack in stored_by_place(file.decoder, "decode").items() if place != (2, 4) for m in stack}
                    # Every matrix has 128 columns, so one scale for 128 weights is one for each row.
                    self.assertEqual(layers, {0} if scales in ("row", "128") else {int(scales)} if scales.isdigit() else {0, 32})
                    self.assertEqual(lookup.bits, table)
                    self.assertEqual(head.raw_scales.dtype, np.dtype("<f2"))
                    check = found["test"]["checks"][0]
                    self.assertEqual(check["name"], "weights")
                    self.assertEqual(check["table_shared"], shared)
                    if tested is not None:
                        self.assertEqual(tested.returncode, 0, tested.stdout + tested.stderr)
                        self.assertEqual(json.loads(tested.stdout)["checks"][0]["table_shared"], shared)

if __name__ == "__main__":
    unittest.main()
