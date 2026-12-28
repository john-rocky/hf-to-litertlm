"""Small cases for the checks of a file rounded with a text."""
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import write_original  # noqa: E402

from fast import check_products, check_rounding, check_texts, model, text_inputs  # noqa: E402
from fast.chat_template import Chat, TemplateError  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.read_hf import read_model  # noqa: E402


class Weights(unittest.TestCase):
    def test_the_outer_setting_ties_the_table(self):
        table = np.ones((2, 4), "f4")
        weights = {"language_model.model.embed_tokens.weight": table, "language_model.lm_head.weight": table}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_original(path, "ministral3", weights)
            inner = {"model_type": "ministral3", "tie_word_embeddings": None}
            outer = {"model_type": "mistral3", "tie_word_embeddings": True, "text_config": inner}
            settings = path / "config.json"
            settings.write_text(json.dumps(outer))
            self.assertTrue(check_rounding._original(path)[-1])
            outer["tie_word_embeddings"], inner["tie_word_embeddings"] = None, False
            settings.write_text(json.dumps(outer))
            self.assertFalse(check_rounding._original(path)[-1])
            outer["tie_word_embeddings"] = True
            settings.write_text(json.dumps(outer))
            with self.assertRaisesRegex(Refused, "both true and false"):
                check_rounding._original(path)

    def test_a_tie_setting_of_null_is_a_no(self):
        """As the writer reads it. Without the key the type of the model says it, and SmolLM3 ties."""
        table = np.ones((2, 4), "f4")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_original(path, "smollm3", {"model.embed_tokens.weight": table, "lm_head.weight": table})
            settings = path / "config.json"
            config = json.loads(settings.read_text()) | {"model_type": "smollm3", "tie_word_embeddings": None}
            settings.write_text(json.dumps(config))
            self.assertIs(check_rounding._original(path)[-1], False)
            del config["tie_word_embeddings"]
            settings.write_text(json.dumps(config))
            self.assertIs(check_rounding._original(path)[-1], True)

    def verdict(self, original, stored, scales, block=0, by_text=True):
        m = SimpleNamespace(rows=len(stored), columns=stored.shape[1], bits=4, block=block, bias=None,
                            raw_scales=scales, scales=scales.astype("f4"), floats=lambda a, z: stored[a:z].copy())
        tensor = check_rounding.Tensor(original, "F32", original.shape, 1)
        return check_rounding._compare("decode", [("q", tensor, None)], [m], SimpleNamespace(map=map), by_text)[0]

    def test_a_swap_after_other_distant_rows(self):
        original = np.full((256, 32), 7, "f4")
        original[33, :8] = 6
        stored, scales = original.copy(), np.ones((256, 1), "f4")
        stored[:32], scales[:32] = 7.5, 7.5 / 7
        self.assertIsNone(self.verdict(original, stored, scales))
        stored[[32, 33]] = stored[[33, 32]]
        self.assertRegex(self.verdict(original, stored, scales) or "", r"row 3[23] is nearer to row 3[23]")

    def test_the_gpu_raises_small_block_scales(self):
        scales = np.full((1, 1), 2.0**-24, "<f2")
        original = np.full((1, 32), scales.item(), "f4")
        self.assertIsNone(self.verdict(original, original, scales, 32, by_text=False))
        self.assertIn("a scale below 2^-14", self.verdict(original, original, scales, 32) or "")
        # A block of the usual size beside it does not hide it.
        original, scales = np.concatenate([original, np.full((1, 32), 7, "f4")], 1), np.array([[2.0**-24, 1]], "<f2")
        self.assertIn("a scale below 2^-14", self.verdict(original, original, scales, 32) or "")

    def test_a_row_is_not_nearer_to_itself(self):
        original = np.random.default_rng(3).integers(-7, 8, (64, 32)).astype("f4")
        original[:, 0] = 7
        original[9] = original[8]  # nor to a twin
        for wrong in 1.1, 1.12, 1.14:
            stored, scales = original.copy(), np.ones((64, 1), "f4")
            stored[6:12] *= np.float32(wrong)
            scales[6:12] = wrong
            self.assertIsNone(self.verdict(original, stored, scales))


class Products(unittest.TestCase):
    def test_a_silent_matrix_does_not_hide_an_error(self):
        check = check_products.Products.__new__(check_products.Products)
        silent = np.zeros((2, 1))
        check.sums = {"0.down": silent, "1.up": silent}
        self.assertEqual(check.line().details, {"shown": False})
        for allowance in (1.0, 0.0):
            with self.subTest(allowance=allowance):
                check.sums["0.q"] = np.array([[25.0], [allowance]])
                line = check.line()
                self.assertFalse(line.passed)
                self.assertEqual(line.details["matrices"], 1)
                self.assertIn("; 2 more got no input, first of all down of layer 0", line.sentence)
                self.assertIn("1 are beyond it, first of all q of layer 0", line.sentence)
                json.dumps(line.details, allow_nan=False)


class Talks(unittest.TestCase):
    def test_a_template_that_refuses_the_system_message(self):
        def prompt(talk, add_generation_prompt, strftime_now):
            if talk[0]["role"] == "system":
                raise TemplateError("no system role")
            return "user: " + talk[0]["content"] + "\nassistant: " + talk[1]["content"] + " " * text_inputs.FRONT

        talks = [["one", "1"], ["two", "2"], ["three", "3"]]
        chat = SimpleNamespace(prompt=mock.Mock(side_effect=prompt))
        with mock.patch.object(text_inputs, "read_talks", return_value=talks):
            self.assertEqual([t.rstrip() for t in text_inputs.sample_talks(chat)],
                             ["user: one\nassistant: 1", "user: two\nassistant: 2", "user: three\nassistant: 3"])
            self.assertEqual([len(call.args[0]) for call in chat.prompt.call_args_list], [2, 3, 2, 2])
            chat.prompt = mock.Mock(side_effect=TemplateError("no roles"))
            with self.assertRaisesRegex(Unusable, "question and an answer.*--rounding plain"):
                text_inputs.sample_talks(chat)

    def test_a_template_that_writes_the_date_gets_the_same_day_every_day(self):
        template = "{{ strftime_now('%d %B %Y') }}{% for m in messages %} {{ m['role'] }}: {{ m['content'] }}{% endfor %}"
        chat = Chat(template, {})
        self.assertIn(datetime.now().strftime("%Y"), chat.prompt([{"role": "user", "content": "one"}]))
        with mock.patch.object(text_inputs, "read_talks", return_value=[["one", "1"]]):
            self.assertEqual(text_inputs.sample_talks(chat), ["26 December 2026 user: one assistant: 1"])


class Room(unittest.TestCase):
    def test_saved_sums_and_the_factors_need_room_together(self):
        with tempfile.TemporaryDirectory() as folder:
            original = read_model(write_original(Path(folder), "nanbeige"), 256)
            weights = dict(original.weights)
            weights["head"] = SimpleNamespace(shape=(2048, weights["head"].shape[1]))
            down = SimpleNamespace(shape=(weights["0.down"].shape[0], 2 * text_inputs.RUN))
            weights = {name: down if w is weights["0.down"] else w for name, w in weights.items()}
            original = SimpleNamespace(weights=weights)
            a = SimpleNamespace(new=Path(folder) / "out.litertlm", no_test=False, scales="32", table=8, output_bits=4, threads=2)
            first = [name for name in weights if name.split(".")[-1] in ("q", "o", "gate", "down")]
            first = first[:len(first) // 2]
            sums = 4 * (sum(weights[name].shape[1] ** 2 for name in first) - text_inputs.RUN ** 2)
            root = model.AT_ONCE * 4 * max(w.shape[1] for w in weights.values()) ** 2
            kept = sum(w.shape[0] * w.shape[1] // 2 for w in {id(w): w for name, w in weights.items() if name != "embed"}.values())
            with mock.patch.object(model.pack, "need_room") as room, mock.patch.object(model, "rounded_by_inputs"):
                model.Rounding(a, [[1, 2, 3, 4]]).matrices(original, None)
            size = kept + weights["embed"].shape[0] * weights["embed"].shape[1] // 2
            (_, while_rounding), written = (call.args for call in room.call_args_list)
            self.assertEqual(written[1:], (2 * size, size))
            self.assertGreaterEqual(while_rounding, kept + sums + root)
            self.assertLess(while_rounding, 1.5 * (size + sums + root))


class Texts(unittest.TestCase):
    def test_a_text_with_just_enough_tokens(self):
        source = mock.Mock()
        source.read_text.return_value = json.dumps([["English", "one text"]])
        tokens = [1] * (check_texts.GIVEN + check_texts.LEAST)
        with (mock.patch.object(check_texts, "TEXTS", source),
              mock.patch("fast.check_original.in_own_process", return_value=([tokens], None)),
              mock.patch("fast.check_file.File"), mock.patch.object(check_texts, "tables", return_value=[None]),
              mock.patch("fast.check_rounding.finer", return_value=""),
              mock.patch.object(check_texts, "chances", side_effect=[[[-1] * (len(tokens) - 1)], [[-7] * (len(tokens) - 1)]])):
            line = check_texts.compare_texts("file", None, None, 1)
        self.assertFalse(line.passed)
        self.assertEqual(line.details["broken"][0]["lost"], check_texts.LEAST)


if __name__ == "__main__":
    unittest.main()
