"""The place holder for a length that the app chooses, in models where the runtime's swap would change or leave something wrong."""
import json
import random
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, open_length, pick, plans, precision, rewrite
from fast.check_file import File
from fast.container import Container
from fast.inplace import find_decoder
from fast.decoder import write_graph
from fast.errors import Refused, Unusable
from fast.given import Open, opened
from fast.hf_config import to_config
from fast.rewrite import kinds
from tiny_file import write_tiny_file
from tests.ocr_model import checkpoint as ocr_checkpoint
from tests.test_command_forms import cli
from tests.test_default_context import settings
from tests.test_draft_lift import tiny_scales
from tests.inkling_fixture import checkpoint as inkling
from tests.test_precision import changed
from tests.test_original import BASE, Folder, run_model, tensors, write_original

TWO = "prompt:attention.two_products"
SHARED = dict(num_attention_heads=8, num_key_value_heads=1)  # two products are only for many query heads on a key head


def written(kind, most, lengths=(16, 1), **changes):
    c = replace(to_config(settings(kind) | changes, most), cache=open_length.place_holders(most)[0])
    return open_length.written(c, lambda c: write_graph(c, "published", lengths))[0].cache


class TheSwap(unittest.TestCase):
    def test_a_fixed_length_is_written_once(self):
        calls = []
        c = to_config(settings("llama"), 256)
        self.assertEqual(open_length.written(c, lambda c: calls.append(c.cache)), (c, None))
        self.assertEqual(calls, [256])

    def test_a_side_of_the_model(self):
        """257 is the first place holder for 256, and the runtime would also cut a matrix with 257 or 514 rows."""
        self.assertEqual(written("llama", 256), 257)
        for changes in (dict(intermediate_size=257), dict(intermediate_size=514), dict(vocab_size=257)):
            with self.subTest(**changes):
                self.assertEqual(written("llama", 256, **changes), 263)

    def test_a_sum_in_the_graph(self):
        """A convolution over three tokens puts two old rows in front of 255 new ones, and that makes 257 as well."""
        self.assertEqual(written("lfm2", 256, (255, 1)), 263)
        self.assertEqual(written("lfm2", 256, (256, 1)), 257)

    def test_a_number_that_follows_from_the_length(self):
        for kind in ("flint", "dory2"):  # one score more than the cache, and room behind the cache
            with self.subTest(kind), self.assertRaisesRegex(Refused, "--context open cannot be used with this model.*needs .* for 25[26] tokens.*Name a length instead, such as --context 256"):
                written(kind, 256)


class Files(Folder):
    def model(self, name, *options, kind="llama", code=0, weights=None, split=False, **changes):
        write_original(self.folder, kind, weights, **changes)
        if split:  # else the small tokenizer takes a whole message for one unknown word
            words = self.folder / "tokenizer.json"
            words.write_text(json.dumps(json.loads(words.read_text()) | {"pre_tokenizer": {"type": "WhitespaceSplit"}}))
        new = self.folder / f"{name}.litertlm"
        status, told = run_model(self.folder, new, "--bits", 8, "--threads", 1, *options)
        self.assertEqual(status, code, told)
        return new, told

    def test_the_model_command(self):
        wide = {k: np.resize(x, [257 if n == BASE["intermediate_size"] else n for n in x.shape]) if ".mlp." in k else x for k, x in tensors("llama").items()}
        new, _ = self.model("wide", "--context", "open:256", weights=wide, intermediate_size=257)
        self.assertEqual(File(new).decoder.slots(), 263)
        with self.assertRaisesRegex(Refused, "--context open cannot be used with this model"):
            self.model("sinks", "--context", "open:256", kind="flint")
        self.assertEqual(list(self.folder.glob("sinks*")), [])

    def test_other_writers(self):
        """One more score than the cache (Inkling), and a page reader that moves its cache by one place (Unlimited-OCR)."""
        for name, make, options in (("inkling", lambda f: inkling(f, separated=True), ()), ("ocr", lambda f: ocr_checkpoint(f, name="UnlimitedOCR"), ("--pictures",))):
            with self.subTest(name):
                folder = self.folder / name
                folder.mkdir()
                make(folder)
                with self.assertRaisesRegex(Refused, "--context open cannot be used with this model"):
                    run_model(folder, folder / "new.litertlm", "--bits", 8, "--threads", 1, "--context", "open:256", "--prompt-lengths", 8, *options)
                self.assertEqual(list(folder.glob("new*")), [])

    def test_small_scales_are_raised_in_the_open_graph(self):
        base, _ = self.model("base", "--context", 256)
        full, half = self.folder / "full.litertlm", self.folder / "half.litertlm"
        tiny_scales(base, full, 19)
        told = cli("file", full, half, "--form", precision.FORM, "--context", "open", "--threads", 1, "--no-test", code=1)  # only a GPU can test 16 bits
        new = next(self.folder.glob("half*.litertlm"))
        self.assertEqual(opened(File(new).decoder.slots()), 256, told)
        self.assertNotEqual(File(new).decoder.slots(), 256)

    def test_an_old_length_that_no_place_holder_stands_for(self):
        """The runtime opens multiples of 256 by itself. More room than OLD had would need a window that OLD no longer names."""
        old, _ = self.model("old", "--context", 500, kind="olmo3", sliding_window=500)
        new = self.folder / "new.litertlm"
        self.assertIn("multiple of 256, and this file has room for 500 tokens", cli("file", old, new, "--context", "open", "--threads", 1, code=3))
        self.assertFalse(new.exists())

    def test_a_place_holder_behind_the_line_for_16_bits(self):
        """An app can ask for 4,100 tokens where 4,111 holds the place, and there a GPU needs wide sums, also if the file opens with 4,096 by itself."""
        with patch.object(open_length, "place_holders", lambda longest: [4111]):
            old, _ = self.model("old", "--context", "open:4096", "--prompt-lengths", 8, "--no-test")
        self.assertEqual(File(old).decoder.slots(), 4111)
        full, new = self.folder / "full.litertlm", self.folder / "new.litertlm"
        changed(old, full, lambda *_: False, "fp32")
        self.assertIn(f"use {precision.ACCUM}", cli("file", full, new, "--form", precision.FORM, "--threads", 1, "--no-test", code=3))
        self.assertFalse(new.exists())

    def test_a_form_of_old_stays(self):
        """OLD was written with two products in its prompt graphs, which a model with very low scores needs on a GPU. The open file keeps them."""
        weights = {k: np.resize(x, (x.shape[1] // 8, x.shape[1])) if "k_proj" in k or "v_proj" in k else x for k, x in tensors("llama").items()}
        base, _ = self.model("base", "--context", 256, "--prompt-lengths", 8, "--no-test", weights=weights, **SHARED)
        two, new = self.folder / "two.litertlm", self.folder / "new.litertlm"
        cli("file", base, two, "--form", TWO, "--threads", 1, "--no-test", "--no-gpu")
        cli("file", two, new, "--context", "open", "--threads", 1, "--no-test", "--no-gpu")
        counts = [[kinds(plans.Whole(f, for_check=True).old.model, name) for name in ("prefill_8", "decode")] for f in (base, two, new)]
        self.assertNotEqual(counts[0], counts[1])
        self.assertEqual(counts[1], counts[2])
        self.assertEqual(opened(File(new).decoder.slots()), 256)

    def test_other_prompts_for_a_file_that_is_open(self):
        """257 holds the place for 256. Two old rows and a prompt of 255 make 257 as well, and there the runtime would cut a row that belongs to the prompt."""
        old, _ = self.model("old", "--context", "open:256", "--prompt-lengths", 16, "--no-test", kind="lfm2")
        self.assertEqual(File(old).decoder.slots(), 257)
        new = self.folder / "new.litertlm"
        told = cli("file", old, new, "--prompt-lengths", 255, "--threads", 1, "--no-test", "--no-gpu", code=3)
        self.assertRegex(told, "OLD lets the app choose the room.*needs .* for 25[26] tokens.*Name other prompt lengths")
        self.assertFalse(new.exists())
        self.assertIn("OLD lets the app choose the room", cli("look", old, "--prompt-lengths", 255, code=3))
        cli("file", old, new, "--prompt-lengths", "128,16", "--threads", 1, "--no-test", "--no-gpu")
        self.assertEqual(File(new).decoder.slots(), 257)

    def test_trials_of_an_open_file(self):
        """`pick` asks for each form once, and compares only the one that it takes with the graphs for real lengths."""
        old, _ = self.model("old", "--context", "open:256", "--prompt-lengths", 16, "--no-test")
        file, options, seen = rewrite.opened(old), SimpleNamespace(path=None, runtime=None), set()
        self.assertEqual(pick.Trial(file, [], options, seen, None).old.config.cache, 257)
        with self.assertRaises(pick.Duplicate):
            pick.Trial(file, [], options, seen, None)

    def test_hidden_window(self):
        """521 leaves room for 520, and a file with room for 512 cannot say that its model has a window of 512: no more than 512 is offered."""
        old, _ = self.model("old", "--context", 512, "--no-test", kind="spark2_5", sliding_window=512)
        new = self.folder / "new.litertlm"
        self.assertRegex(cli("file", old, new, "--context", "open", "--threads", 1, "--no-test", "--no-gpu"), "up to 512 tokens.*up to 520")
        self.assertEqual(File(new).decoder.slots(), 521)

    def test_default_alignment(self):
        old, new = self.folder / "old.litertlm", self.folder / "new.litertlm"
        for cache, args in ((256, ("--context", "open")), (257, ())):
            write_tiny_file(old, cache=cache, asked=255)
            for command in (("look", old), ("file", old, new, "--no-test")):
                with self.subTest(cache=cache, command=command):
                    self.assertRegex(cli(*command, *args, code=3), "255 slots.*multiple of 4")
                    self.assertFalse(new.exists())

    def test_unaligned_room_with_two_products(self):
        old, new = self.folder / "old.litertlm", self.folder / "new.litertlm"
        write_tiny_file(old, cache=257, asked=130)
        cli("file", old, new, "--form", "attention.two_products", "--no-test", "--no-gpu")
        self.assertEqual(File(new).decoder.slots(), 257)

    def test_changed_minimum(self):
        old = self.folder / "old.litertlm"
        write_tiny_file(old, cache=263, asked=260, prompts=(260, 8))
        self.assertEqual(plans.plan_for(old, lengths=[260]).report()["adjustable_room"], [260, 260])

    def test_prompt_above_default(self):
        old = self.folder / "old.litertlm"
        for asked, shortest in ((8, 16), (256, 260)):
            with self.subTest(asked=asked):
                write_tiny_file(old, cache=263, asked=asked, prompts=(shortest,))
                plan = plans.plan_for(old, lengths=[shortest])
                self.assertEqual(plan.default_room, asked)
                self.assertEqual(plan.report()["adjustable_room"], [shortest, 260])
        write_tiny_file(old, cache=263, asked=256, prompts=(260, 8))
        self.assertEqual(plans.plan_for(old, lengths=[260, 8]).default_room, 256)

    def test_shortest_prompt(self):
        _, told = self.model("one", "--context", "open:512", "--prompt-lengths", 256)
        self.assertRegex(told, "at least 256 .*prompt")
        old, _ = self.model("two", "--context", 256, "--prompt-lengths", "64,15")
        told = cli("file", old, self.folder / "new.litertlm", "--context", "open", "--threads", 1, "--no-test")
        self.assertRegex(told, "at least 16 .*prompt.*15")

    def test_original_command(self):
        old, _ = self.model("old", "--context", 4032)
        new = self.folder / "new.litertlm"
        for name in ("MODEL", "owner/model@1234"):
            with patch("fast.rewrite.named_model", return_value=None if name == "MODEL" else ("owner/model", "1234")):
                told = cli("file", old, new, "--context", "open", "--no-test", code=3)
                self.assertIn(f"fast.py model {name} NEW.litertlm --bits 8 --context open", told)
        self.assertFalse(new.exists())

    def test_new_prime(self):
        wide = {k: np.resize(x, [4099 if n == BASE["intermediate_size"] else n for n in x.shape]) if ".mlp." in k else x
                for k, x in tensors("spark2_5").items()}
        options = dict(kind="spark2_5", weights=wide, sliding_window=4096, intermediate_size=4099)
        old, _ = self.model("wide", "--context", "open:4096", "--prompt-lengths", 8, **options)
        c = rewrite.opened(old).config
        self.assertEqual((c.cache, c.window_layers), (4111, (0, 1, 2)))
        self.assertEqual(find_decoder(Container(old)).items[precision.NOTE], precision.NOTES[precision.ACCUM])
        with self.assertRaisesRegex(Unusable, "open:3840"):
            self.model("limit", "--context", "open:4096", "--prompt-lengths", 8, max_position_embeddings=4096, **options)

    def test_a_place_holder_that_is_refused(self):
        """The next one is tried where the model has the first as a side of its own."""
        from fast import hf_config

        real = hf_config.to_config

        def refusing(settings, context):
            if getattr(context, "prime", None) == 263:
                raise Refused("263 is a side of the model.")
            return real(settings, context)

        with patch("fast.hf_config.to_config", refusing), patch("fast.open_length.difference", side_effect=["a side", None, None, None, None]):
            new, _ = self.model("new", "--context", "open:256", "--no-test")
        self.assertEqual(File(new).decoder.slots(), 269)

    def test_a_window_as_long_as_the_room(self):
        """521 holds the place for 512, and an app that asks for 516 or 520 needs the window of 512 tokens."""
        c = settings("mixtral") | dict(sliding_window=512)
        self.assertEqual([to_config(c, n).window for n in (512, Open(512), 516)], [0, 512, 512])
        for n in (512, 521, 516):  # the second reader of the settings says the same
            self.assertEqual(bool(check_checkpoint.dimensions(c, n).window_layers), n != 512)

    def test_the_runtime_in_a_shorter_room(self):
        """The released runtime opens one file with 256 places, fewer than its longest prompt graph takes, and answers as the file that was written with 256."""
        import litert_lm as lm

        words, said = random.Random(7), []
        texts = [" ".join(f"word{words.randrange(100)}" for _ in range(n)) for n in (5, 60, 129, 200, 240)]
        for name, context, lengths, room in (("fixed", 256, "128,16", None), ("open", "open:1024", "512,128,16", 256), ("long", "open:1024", "512,128,16", 1024)):
            path, _ = self.model(name, "--context", context, "--prompt-lengths", lengths, "--no-test", split=True)
            with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=room, cache_dir=str(self.folder)) as engine:
                answers = []
                for text in texts:
                    with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                        answers.append(talk.send_message(text, max_output_tokens=8)["content"][0]["text"])
            said.append(answers)
        self.assertGreater(len(set(said[0])), 3)
        self.assertEqual(said[0], said[1])
        self.assertEqual(said[0], said[2])


if __name__ == "__main__":
    unittest.main()
