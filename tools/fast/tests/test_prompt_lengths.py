"""The form prompt.lengths: which prompt graphs a file gets, that they compute what the old ones do, and that nothing else changes. Small random
models, no download; about two minutes.

    python -m unittest tests.test_prompt_lengths        or        python tests/test_prompt_lengths.py"""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from same_graph import Reader  # noqa: E402
from test_file import Folder, fast  # noqa: E402
from test_front import WIDE, with_picture  # noqa: E402
from test_inplace import OddDecoder  # noqa: E402
from test_original import run_model, write_original  # noqa: E402
from tiny_file import behind_the_header, write_tiny_file  # noqa: E402

from fast import decoder, forms  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.plans import plan_for  # noqa: E402
from fast.prompt_lengths import FORM, LENGTHS, LONGEST_ADDED, PICTURES, lacking, lengths_for, of_a_new_file  # noqa: E402
from fast.rewrite import Rewrite  # noqa: E402

ALL = list(LENGTHS)  # with another default only the class Lengths has other numbers
ENDS_AT_128 = [LONGEST_ADDED, *ALL[1:]]  # what such a file has when it is written anew


def kept():
    """While this holds the ledger has no such form, and a file keeps the lengths that it has."""
    ledger = forms.load()
    ledger["forms"] = [e for e in ledger["forms"] if e["id"] != FORM]
    return mock.patch.object(forms, "load", lambda: ledger)


class Lengths(unittest.TestCase):
    def test_what_is_added(self):
        for old, cache, more in (
            ([128, 1024], 4096, []),
            ([1024, 128, 64, 32], 4096, []),
            ([128], 4096, [512]),
            ([64], 4096, [512, 128]),
            ([128], 1024, []),  # a prompt of 1,024 tokens has no room there
            ([128], 1031, []),  # a prime: the runtime opens this cache with 1,024 places
            ([256], 4099, [128]),  # its own calls are long enough
            ([128, 16], 4096, [512]),
            ([256, 16], 1280, [128]),
            ([1024], 4096, [128]),
            ([512, 128], 4096, []),
            ([1280, 512, 128, 32], 4096, []),
            ([1024, 8], 4096, [128]),
            ([1024, 256, 64, 16, 4, 1], 4096, [128]),
            ([1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1], 4096, []),
            ([1031, 131, 37], 32771, []),  # primes: the runtime opens them as 1,024, 128 and 32
            ([131], 4099, [512]),
        ):
            with self.subTest(old=old, cache=cache):
                new = lengths_for(old, cache)
                self.assertEqual((sorted(new), new), (sorted(old + more), sorted(new, reverse=True) if more else old))
                self.assertEqual((lacking(old, cache), lacking(new, cache), lengths_for(new, cache)), (more, [], new))

    def test_a_new_file(self):
        """One more length for a file whose prompts bring pictures, as long as its cache has room for it."""
        for given, more in ("tokens", []), ("embeddings", [PICTURES]):
            for cache in 4096, 1024, 512, 100:
                with self.subTest(given, cache=cache):
                    found = of_a_new_file(SimpleNamespace(prefill_input=given, cache=cache, conv_layers=(), blocks=(), parts=(), heads=4))
                    self.assertEqual(found, sorted((n for n in ALL + more if n < cache), reverse=True) or [64, 16])

    def test_the_ranges(self):
        """They lie side by side from 65 tokens on, and each has its own length in it. A shorter graph stands for none of them."""
        self.assertEqual([[n for n, near in LENGTHS.items() if m in near] for m in range(1, 2050)], [[]] * 64 + [[128]] * 64 + [[1024]] * 1921)
        self.assertEqual((ALL, [n for n, near in LENGTHS.items() if n not in near]), ([1024, 128], []))


class Written(Folder):
    def graphs(self, path):
        """(the graphs of a file as same_graph.py reads them, the bytes of all other sections by their kind)"""
        c = Container(path)
        model = next(s for s in c.sections if s.kind == "TFLiteModel")
        (graph := self.folder / "graph.tflite").write_bytes(bytes(c.data(model)))
        try:
            return Reader(graph).signatures(), [(s.kind, bytes(c.data(s))) for s in c.sections if s is not model]
        finally:
            graph.unlink()

    def test_new_file(self):
        """The added graphs are there, the test runs them, and everything else is what the file without them has."""
        plain = self.folder / "plain.litertlm"
        for sizes in (dict(prompts=(128,), cache=2048), dict(prompts=(128, 16), cache=2048, bits=4, vectors=True)):
            with self.subTest(**sizes):
                more = [n for n in ENDS_AT_128 if n not in sizes["prompts"]]
                lengths = sorted({*ENDS_AT_128, *sizes["prompts"]}, reverse=True)
                write_tiny_file(self.old, **sizes)
                code, text, report = self.write()
                self.assertEqual((code, report["exit"], report["rewrite"], report["test"]["passed"]), (0, 0, "whole", True), text)
                self.assertEqual((report["prompt_lengths"], report["new_prompt_lengths"]), ([*sizes["prompts"]], lengths))
                self.assertIn(f"for {', '.join(f'{n:,}' for n in more)} too", text)
                self.assertNotIn("a short question computes all places", text)  # the new file has no shorter graph by itself
                ran = next(line for line in report["test"]["checks"] if line["name"] == "logits")
                self.assertEqual({q["tokens"] for q in ran["questions"]}, {1, *sizes["prompts"], *more})
                self.assertEqual(next(line for line in report["test"]["checks"] if line["name"] == "answers")["graphs_not_called"], [])
                with kept():
                    Rewrite(self.old).write(plain)
                (one, others), (two, same) = self.graphs(plain), self.graphs(self.new)
                self.assertEqual(others, same)
                self.assertEqual(set(two) - set(one), {f"prefill_{n}" for n in more})
                for name, (ports, listing, results) in one.items():
                    self.assertEqual((ports, listing.key, listing.order, results), (two[name][0], two[name][1].key, two[name][1].order, two[name][2]), name)
                for switch in ((), ("--form", FORM)):  # nothing is left to do, and the added graphs stay
                    code, text = fast("file", self.new, self.folder / "again.litertlm", "--no-test", *switch)
                    self.assertEqual((code, "fast form already" in text, len(self.left())), (0, True, 4), text)
                    self.assertEqual(f"so {FORM} adds none" in fast("look", self.new, *switch)[1], bool(switch))
                self.new.unlink(), self.report.unlink(), plain.unlink()

    def test_a_file_that_has_a_graph_for_32(self):
        """It keeps its lengths. Once it is in the fast form, there is nothing left to do."""
        write_tiny_file(self.old, prompts=(1024, 128, 64, 32), cache=2048)
        code, text, report = self.write("--no-test")
        self.assertEqual((code, report["changed"], report["prompt_lengths"], report["new_prompt_lengths"]), (0, True, [1024, 128, 64, 32], [1024, 128, 64, 32]), text)
        self.assertNotIn("prompt graphs for", text)
        look = json.loads(fast("look", self.new, "--json")[1])
        self.assertEqual((look["changed"], look["form_before"]), (False, look["form"]))

    def test_a_file_that_ends_at_128_or_256(self):
        for ends, new in ((128, ENDS_AT_128), (256, [256, *ALL[1:]])):
            with self.subTest(ends=ends):
                write_tiny_file(self.old, prompts=(ends,), cache=2048)
                look = json.loads(fast("look", self.old, "--json")[1])
                self.assertEqual((look["prompt_lengths"], look["new_prompt_lengths"]), ([ends], new))
                self.assertEqual("a long prompt takes many calls" in look["slow"], ends == 128)
                self.assertEqual("a short question computes all places of a longer prompt graph" in look["slow"], ends == 256)  # it gets one for 128
                self.assertEqual("so it gets one for 512 and none for 1,024" in fast("look", self.old, "--why")[1], ends == 128)

    def test_a_fast_file_gets_them(self):
        """From a file that is in the fast form but for these graphs, with the content that its old file gives."""
        write_tiny_file(self.old, prompts=(128,), cache=2048)
        fast_one, other = self.folder / "fast.litertlm", self.folder / "other.litertlm"
        with kept():
            Rewrite(self.old).write(fast_one)
            self.assertTrue(Rewrite(fast_one).stays)
        look = json.loads(fast("look", fast_one, "--json")[1])
        self.assertEqual((look["changed"], look["new_prompt_lengths"], look["slow"]), (True, ENDS_AT_128, ["a long prompt takes many calls"]))
        self.assertEqual((look["form_before"]["prompt"].pop("prompt"), look["form"]["prompt"].pop("prompt"), look["form_before"]), (None, "lengths", look["form"]))
        for old, new in ((self.old, self.new), (fast_one, other)):
            self.assertEqual(fast("file", old, new, "--no-test")[0], 0)
        self.assertTrue(behind_the_header(self.new) == behind_the_header(other))

    def test_with_another_attention(self):
        """The second round of a model with very low scores has them too, and a file of that round that lacks them keeps its attention without a test."""
        write_tiny_file(self.old, 8, far=-12000, prompts=(256,), cache=1024)
        code, text, report = self.write()
        self.assertEqual((code, report["test"]["passed"], report["new_prompt_lengths"]), (0, True, [256, *ALL[1:]]), text)
        self.assertEqual(report["form"]["prompt"]["attention"], "two_products")
        earlier, later = self.folder / "earlier.litertlm", self.folder / "later.litertlm"
        with kept():
            Rewrite(self.old, ["prompt:attention.two_products"]).write(earlier)
        self.assertEqual(plan_for(earlier).lengths, [256, *ALL[1:]])
        self.assertEqual(fast("file", earlier, later, "--no-test")[0], 0)
        self.assertTrue(behind_the_header(self.new) == behind_the_header(later))

    def test_a_fault_in_an_added_graph(self):
        """Only one of the added graphs is written wrongly. The proof runs it and says so."""
        right = decoder.Call.feed_forward
        for ends, tokens in (256, 128), (128, LONGEST_ADDED):
            self.old.unlink(missing_ok=True)
            write_tiny_file(self.old, prompts=(ends,), cache=2048)
            wrong = lambda call, x, name: call.scaled(right(call, x, name), 1.001 if call.t == tokens else 1)
            with self.subTest(tokens=tokens), mock.patch.object(decoder.Call, "feed_forward", wrong):
                self.assertRaisesRegex(Refused, f"does not pass its own proof.*prefill_{tokens}", Rewrite, self.old)
                with kept():
                    Rewrite(self.old)  # without them nothing is wrong


class NotWritten(Folder):
    def test_a_model_with_operators_in_front_of_its_layers(self):
        """Its prompt graphs can not get other lengths. Nobody asked for them, so the rest of the file is written; who asks by name gets the reason."""
        with mock.patch.object(tiny_file, "_Decoder", with_picture()):
            write_tiny_file(self.old, prompts=ALL[1:], **WIDE)
            for switches in ([], [FORM]):  # it lacks none
                self.assertFalse([text for text in Rewrite(self.old, switches).reasons if f"{FORM} is left out" in text])
            write_tiny_file(self.old, prompts=(256,), **WIDE)
        plan = Rewrite(self.old)
        self.assertEqual((plan.lengths, "prompt" in plan.form["prompt"]), ([256], False))
        self.assertEqual([text.partition(":")[0] for text in plan.reasons if FORM in text], [f"{FORM} is left out"])
        self.assertRaisesRegex(Refused, "copied from each prompt graph", Rewrite, self.old, [FORM])

    def test_a_model_with_other_layers(self):
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            write_tiny_file(self.old, prompts=(128,))
        code, text = fast("look", self.old, "--form", FORM)
        self.assertEqual((code, "Traceback" in text), (3, False), text)
        self.assertEqual(fast("look", self.old)[0], 0)  # its scores can be cut away all the same


class FromAnOriginal(Folder):
    def test_all_lengths(self):
        """No old file says which lengths it has, so it gets all that its cache has room for, and nothing is left to do for the new file."""
        write_original(self.folder, "llama")
        for switches, lengths in ((), ALL), (("--context", "1024"), ALL[1:]):
            with self.subTest(switches=switches):
                self.assertEqual(run_model(self.folder, self.new, "--bits", "8", *switches)[0], 0)
                plan = Rewrite(self.new)
                self.assertEqual((plan.old.lengths, plan.stays), (lengths, True))
                self.new.unlink()


if __name__ == "__main__":
    unittest.main()
