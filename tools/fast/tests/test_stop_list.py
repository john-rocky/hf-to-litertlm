"""Stop sequences read with the tokenizer of a small finished file."""
import contextlib
import importlib.util
import io
import sys
import unittest
from itertools import permutations
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_file import Folder, fast
from test_inplace import OddDecoder
from test_line_ends import packed, section, tokenizer, with_tokenizer

from fast import line_ends, order_check, order_file, pack, run_inplace, stop_list
from fast.check_file import File
from fast.check_inplace import compare_files
from fast.check_weights import compare_weights
from fast.container import Container, KIND
from fast.errors import Refused
from fast.inplace import find_decoder, plan_of_pair
from fast.oldest import LlmMetadata
from fast.plans import plan_for

FORM = "--form", "metadata.stop_list"
END = "</s>"
MARKS = """ .,?!:;"')]}*"""
UNKNOWN = b"\x80\x7d\x15"  # field 2000, a varint


def settings(path):
    return LlmMetadata.FromString(section(path, stop_list.KIND))


def entries(path):
    return [s.token_str or tuple(s.token_ids.ids) for s in settings(path).stop_tokens]


def with_notes(source, path, data):
    c = Container(source)
    parts = [(s.number, s.items, lambda s=s: [data if s.kind == stop_list.KIND else c.data(s)]) for s in c.sections]
    pack.write_sections(path, parts, c.system, c.version)


def with_stops(source, path, words):
    notes = settings(source)
    del notes.stop_tokens[:]
    for word in words:
        if isinstance(word, str):
            notes.stop_tokens.add(token_str=word)
        else:
            notes.stop_tokens.add().token_ids.ids.extend(word)
    with_notes(source, path, notes.SerializeToString() + UNKNOWN)


class Detector(Folder):
    def test_first_copy_last_match(self):
        for stops, cut in ((((9,), (5, 9), (9,)), 2), (((5, 9), (9,), (5, 9)), 1), (((9,), (5, 9, 7)), 1)):
            self.assertEqual(stop_list.cut(stops, (-1, 5, 9, 7)), (3, cut))
        self.assertEqual(stop_list.cut([(1, 2, 1)], (1, 1, 2, 1)), (4, 3))

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "needs sentencepiece")
    def test_sentence_piece(self):
        from sentencepiece import sentencepiece_model_pb2

        model = sentencepiece_model_pb2.ModelProto()
        model.trainer_spec.model_type = 2
        model.normalizer_spec.add_dummy_prefix = False
        for word, kind in (("<unk>", 2), ("<end>", 4), ("?", 1), ("!", 1), ("!<end>", 1)):
            model.pieces.add(piece=word, type=kind, score=-1)
        notes = LlmMetadata()
        for word in ("<end>", "?<end>", "!<end>"):
            notes.stop_tokens.add(token_str=word)
        data = model.SerializeToString()
        pack.write_sections(self.old, [(KIND.LlmMetadataProto, {}, lambda: [notes.SerializeToString()]),
                                       (KIND.SP_Tokenizer, {}, lambda: [data])])
        code, text, report = self.write(*FORM)
        self.assertEqual(code, 0, text)
        self.assertEqual(report["stop_list"]["lost"], "?")
        self.assertEqual(entries(self.new), ["?<end>", "!<end>", "<end>"])
        self.assertEqual(section(self.new, "SP_Tokenizer"), data)


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "needs tokenizers")
class Finished(Folder):
    def setUp(self):
        super().setUp()
        self.base = self.folder / "base.litertlm"
        tiny_file.write_tiny_file(self.base)

    def test_only_the_stop_list(self):
        marked = [m + END for m in MARKS]
        with_stops(self.base, self.old, [END, *marked])
        original = self.old.read_bytes()
        code, text = fast("look", self.old, *FORM)
        self.assertEqual(code, 0, text)
        self.assertIn("--form metadata.stop_list", text)
        code, text, report = self.write(*FORM)
        self.assertEqual((code, report["rewrite"]), (0, "metadata"), text)
        self.assertEqual(report["stop_list"]["lost"], MARKS)
        self.assertEqual(text.count(report["stop_list"]["what"]), 1)
        self.assertEqual(entries(self.new), [*marked, END])
        self.assertEqual(self.old.read_bytes(), original)
        self.assertEqual(len(section(self.old, stop_list.KIND)), len(section(self.new, stop_list.KIND)))
        before, after = settings(self.old), settings(self.new)
        del before.stop_tokens[:], after.stop_tokens[:]
        self.assertEqual(before, after)
        self.assertIn(UNKNOWN, after.SerializeToString())
        for kind in (line_ends.KIND, "TFLiteModel"):
            self.assertEqual(section(self.old, kind), section(self.new, kind))
        new = Container(self.new)
        self.assertEqual(new.check_hashes(), len(new.sections))
        self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)

    def test_nested_stops(self):
        words = ["!?" + END, "?" + END, END]
        read = stop_list.reader(line_ends.KIND, section(self.base))
        for i, stops in enumerate(permutations(words)):
            old, new = self.folder / f"old{i}.litertlm", self.folder / f"new{i}.litertlm"
            with_stops(self.base, old, stops)
            plan = plan_for(old, [FORM[1]])
            if plan.report()["changed"]:
                plan.write(new)
                self.assertEqual(entries(new), words)
            else:
                new = old
            same = stop_list.returned(old, new)
            before, after = ([read(w) for w in order] for order in (stops, entries(new)))
            for reply in words:
                tokens = read("Yes" + reply)
                was, now = (stop_list.cut(order, tokens) for order in (before, after))
                self.assertEqual(now, (len(tokens), 1))
                self.assertLessEqual(now[1], was[1])
                self.assertTrue(same(read.decode(list(tokens[:-was[1]])), read.decode(list(tokens[:-now[1]]))))
            self.assertFalse(same("Yes", "Yes?!"))

    def test_kept(self):
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            tiny_file.write_tiny_file(odd := self.folder / "odd.litertlm", cache=64, prompts=(16, 4))
        for i, words in enumerate((["?" + END, END], [(257,), END + "\n", "?" + END + "\n"],
                                   ["?" + END, "!" + END], [END, ":", "?" + END, "\n\nUser:"],
                                   [END, "?" + END, "#" + END], ["?" + END, END, "?" + END])):
            with self.subTest(words=words):
                old = self.folder / f"{i}.litertlm"
                with_stops(odd, old, words)
                self.assertFalse(plan_for(old, [FORM[1]]).report()["changed"])
                new = self.folder / f"new{i}.litertlm"
                plan_for(old, in_place=True).write(new)
                self.assertEqual(section(old, stop_list.KIND), section(new, stop_list.KIND))

    def test_unreadable_tokenizer(self):
        with_tokenizer(self.base, broken := self.folder / "broken.litertlm", packed({"model": {}}))
        with_stops(broken, self.old, [END, "?" + END])
        code, text, report = self.write(*FORM)
        self.assertEqual((code, report["changed"], self.new.exists()), (0, False, False), text)

    def test_duplicate_and_number(self):
        for i, words in enumerate(([(257,), "?" + END, END], [END, "?" + END, "?" + END, END], [(257,), "?" + END],
                                   [END, (63, 257), "?" + END], [END, "?" + END, (63, 257)])):
            with self.subTest(words=words):
                old = self.folder / f"{i}.litertlm"
                new = self.folder / f"new{i}.litertlm"
                with_stops(self.base, old, words)
                plan_for(old, [FORM[1]]).write(new)
                self.assertEqual(entries(new), sorted(words, key=lambda w: w in (END, (257,))))
                self.assertFalse(plan_for(new, [FORM[1]]).report()["changed"])

    def test_normalized_or_unknown_mark(self):
        for unknown in (False, True):
            doc = tiny_file._tokenizer()
            if unknown:
                doc["model"]["unk_token"] = "?"
            else:
                doc["normalizer"] = dict(type="Replace", pattern={"String": "?"}, content="abc")
            notes = LlmMetadata()
            for word in (END, "?" + END):
                notes.stop_tokens.add(token_str=word)
            with self.subTest(unknown=unknown):
                fixed, _, why = stop_list.change(notes.SerializeToString(), line_ends.KIND, lambda: packed(doc))
                self.assertIsNone(fixed)
                self.assertTrue(why)

    def test_only_the_lost_marks(self):
        with_stops(self.base, self.old, ["!" + END, END, "?" + END, "\n\nUser:"])
        plan = plan_for(self.old, [FORM[1]])
        self.assertEqual(plan.report()["stop_list"]["lost"], "?")
        plan.write(self.new)
        self.assertEqual(entries(self.new), ["!" + END, "?" + END, "\n\nUser:", END])

    def test_order(self):
        with_stops(self.base, self.old, [END, "?" + END])
        code, text, report = self.write("--form", "order", "--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "order"), text)
        self.assertEqual(report["stop_list"]["lost"], "?")
        self.assertEqual(entries(self.new), ["?" + END, END])
        bad = self.folder / "bad.litertlm"
        with_notes(self.new, bad, section(self.old, stop_list.KIND))
        with self.assertRaises(Refused):
            order_check.files(Container(self.old), Container(bad))

    def test_graph_and_both_mends(self):
        doc = tokenizer()
        doc["model"]["vocab"] = {f"<0x{i:02X}>": i for i in range(256)} | {"<s>": 256, END: 257}
        with_tokenizer(self.base, path := self.folder / "lines.litertlm", packed(doc))
        read = stop_list.reader(line_ends.KIND, section(path))
        self.assertEqual(read("?" + END), (63, 257))
        with_stops(path, self.old, [END, "?" + END])
        code, text, report = self.write("--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "whole"), text)
        self.assertEqual(report["stop_list"]["lost"], "?")
        self.assertEqual(entries(self.new), ["?" + END, END])
        self.assertIsNone(line_ends.changed(section(self.new)))
        self.assertNotEqual(section(self.old), section(self.new))
        self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)
        alone = self.folder / "alone.litertlm"
        plan_for(self.old, [FORM[1]]).write(alone)
        self.assertEqual(section(alone), section(self.old))

    def test_form_alone(self):
        code, text = fast("file", "--help")
        self.assertEqual(code, 0, text)
        self.assertIn(FORM[1], text)
        code, text = fast("look", self.base, *FORM, "--form", "attention.rows")
        self.assertEqual(code, 2, text)
        self.assertIn("alone", text)

    def test_already_fast(self):
        plan_for(self.base).write(ready := self.folder / "ready.litertlm")
        with_stops(ready, self.old, [END, "?" + END])
        code, text, report = self.write("--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "metadata"), text)
        self.assertEqual(entries(self.new), ["?" + END, END])
        self.assertFalse(plan_for(self.new).report()["changed"])

    def test_in_place(self):
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            tiny_file.write_tiny_file(odd := self.folder / "odd.litertlm", cache=64, prompts=(16, 4))
        with_stops(odd, self.old, [END, "?" + END])
        code, text, report = self.write("--in-place", "--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "in_place"), text)
        self.assertEqual(entries(self.new), ["?" + END, END])
        self.assertTrue(plan_of_pair(self.old, self.new).check(self.new)["passed"])
        bad = self.folder / "bad.litertlm"
        with_notes(self.new, bad, section(self.old, stop_list.KIND))
        with self.assertRaisesRegex(Refused, "LlmMetadata"):
            plan_of_pair(self.old, self.new).check(bad)

    def test_nothing_left_to_edit_in_place(self):
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            tiny_file.write_tiny_file(odd := self.folder / "odd.litertlm", cache=64, prompts=(16, 4))
        plan_for(odd, in_place=True).write(ready := self.folder / "ready.litertlm")
        with_stops(ready, self.old, [END, "?" + END])
        plan = plan_for(self.old)
        self.assertEqual(plan.report()["rewrite"], "metadata")
        plan.write(self.new)
        self.assertEqual(entries(self.new), ["?" + END, END])
        self.assertEqual(section(self.old, "TFLiteModel"), section(self.new, "TFLiteModel"))

    def mended(self):
        """OLD loses "?" and ":"; NEW has only its stop list in the other order."""
        with_stops(self.base, self.old, [END, "?" + END, ":" + END])
        plan_for(self.old, [FORM[1]]).write(self.new)

    def test_the_mark_that_comes_back(self):
        self.mended()
        same = stop_list.returned(self.old, self.new)
        for old, new in (("How are you", "How are you?"), ("So", "So:"), ("Fine.", "Fine.")):
            self.assertTrue(same(old, new), new)
        self.assertFalse(same("So", "So :"))
        self.assertFalse(same("So", "So    ?"))
        for old, new in (("How are you", "How are you!"), ("How are you", "How are you??"), ("How are you?", "How are you"), ("How are you", "Who are you?")):
            self.assertFalse(same(old, new), new)
        self.assertFalse(stop_list.returned(self.old, self.old)("How are you", "How are you?"))

    def test_replies_of_a_graph_edited_in_place(self):
        self.mended()
        line = {"question": "Ask.", "tokens": 3, "prompt": "prefill_16"}
        for mark, passes in (("?", True), ("!", False)):
            replies = [[line | {"answer": "How are you"}], [line | {"answer": "How are you" + mark}]]
            with mock.patch.object(run_inplace, "lines_of", side_effect=replies * 2):
                if passes:
                    self.assertIn("but for the last mark", run_inplace.same_answers(self.old, self.new)["what"])
                else:
                    with self.assertRaisesRegex(Refused, "another answer"):
                        run_inplace.same_answers(self.old, self.new)

    def test_replies_of_a_graph_put_in_order(self):
        spec = importlib.util.spec_from_file_location("command", HERE.parent / "fast.py")
        spec.loader.exec_module(command := importlib.util.module_from_spec(spec))
        with_stops(self.base, self.old, [END, "?" + END])
        for mark, passes in (("?", True), ("!", False)):
            found = [([("Ask.", text, True)], [], [], ([], []), "") for text in ("How are you", "How are you" + mark)]
            a, report = command.arguments().parse_args(["file", str(self.old), str(self.folder / f"{passes}.litertlm"), "--form", "order", "--no-gpu"]), {}
            with mock.patch("fast.check_answers.answers", side_effect=found), contextlib.redirect_stdout(io.StringIO()):
                if passes:
                    order_file.write(a, report)
                else:
                    with self.assertRaisesRegex(Refused, "answers changed"):
                        order_file.write(a, report)
            self.assertEqual(Path(a.new).exists(), passes)

    def test_fast_already_keeps_its_words(self):
        plan_for(self.base).write(ready := self.folder / "ready.litertlm")
        with_stops(ready, self.old, [END, "?" + END])
        before, after = ([x for x in fast("look", path)[1].splitlines() if x.startswith(("what", "weights", "operators"))] for path in (ready, self.old))
        self.assertTrue(before)
        self.assertEqual(before, after[:len(before)])
        code, text, report = self.write("--no-test", "--form", "order", "--form", "decode:attention.one_operator")
        self.assertEqual(code, 0, text)
        self.assertEqual(entries(self.new), ["?" + END, END])

    def test_only_numbers(self):
        with_stops(self.base, self.old, [(5,), (7, 5)])
        code, text, report = self.write(*FORM)
        self.assertEqual(code, 0, text)
        self.assertIn("names no mark", text)
        self.assertFalse(self.new.exists())

    def refused(self, change):
        with_stops(self.base, self.old, [END, "?" + END, "!" + END])
        plan_for(self.old, [FORM[1]]).write(self.new)
        notes = settings(self.new)
        change(notes)
        bad = self.folder / "bad.litertlm"
        with_notes(self.new, bad, notes.SerializeToString())
        with self.assertRaisesRegex(Refused, "LlmMetadata"):
            compare_files(Container(self.old), Container(bad), find_decoder, {})
        result = compare_weights(File(self.old), File(bad), 1)
        self.assertFalse(result.passed)
        self.assertIn("settings", result.sentence)

    def test_dropped(self):
        self.refused(lambda notes: notes.stop_tokens.pop())

    def test_added(self):
        self.refused(lambda notes: notes.stop_tokens.add(token_str=END))

    def test_changed(self):
        self.refused(lambda notes: setattr(notes.stop_tokens[0], "token_str", "." + END))

    def test_other_field(self):
        self.refused(lambda notes: setattr(notes, "max_num_tokens", 128))

    def test_unknown_field(self):
        self.refused(lambda notes: notes.DiscardUnknownFields())

    def test_new_runtime_and_unknown_field(self):
        with_stops(self.base, self.old, [END])
        notes = settings(self.old)
        notes.min_runtime_version = "0.99.0"
        with_notes(self.old, self.new, notes.SerializeToString())
        self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)
        notes.DiscardUnknownFields()
        bad = self.folder / "bad.litertlm"
        with_notes(self.old, bad, notes.SerializeToString())
        self.assertFalse(compare_weights(File(self.old), File(bad), 1).passed)

    def test_other_order(self):
        self.refused(lambda notes: notes.stop_tokens.sort(key=lambda s: s.token_str != "!" + END))


if __name__ == "__main__":
    unittest.main()
