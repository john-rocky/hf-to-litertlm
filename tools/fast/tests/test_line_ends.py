"""Line ends in finished files, with a graph change and on their own."""
import json
import struct
import sys
import unittest
import zlib
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_file import Folder, fast
from test_inplace import OddDecoder
from test_replace import read_download

from fast import check_line_ends, line_ends, pack
from fast.container import Container, KIND
from fast.errors import Refused
from fast.inplace import plan_of_pair
from fast.plans import plan_for

FORM = "--form", "tokenizer.line_ends"
JOIN = {"type": "ByteFallback"}
LINE = {"type": "Replace", "pattern": {"String": "<0x0A>"}, "content": "\n"}
SPACE = {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}
STEPS = [SPACE, JOIN, {"type": "Fuse"}]


def tokenizer(steps=STEPS):
    model = tiny_file._tokenizer()
    fallback = set(b"\n\xff\xfe" + "\u00e9\u5b57\U0001f600".encode())
    letters = [chr(i) if 32 <= i < 127 else chr(0x400 + i) for i in range(256)]
    words = {f"<0x{i:02X}>" if i in fallback else letter: i for i, letter in enumerate(letters)}
    model["model"].update(byte_fallback=True, vocab=words | {"<s>": 256, "</s>": 257})
    return model | {"pre_tokenizer": None, "decoder": {"type": "Sequence", "decoders": steps}}


def packed(doc, level=6):
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    return struct.pack("<Q", len(text)) + zlib.compress(text, level)


def section(path, kind=line_ends.KIND):
    c = Container(path)
    return bytes(c.data(next(s for s in c.sections if s.kind == kind)))


def with_tokenizer(source, path, data, kind=KIND.HF_Tokenizer_Zlib, last=False):
    c = Container(source)
    parts = [(s.number, s.items, lambda s=s: [c.data(s)]) for s in c.sections if s.kind != line_ends.KIND]
    parts.insert(len(parts) if last else 1, (kind, {"note": "keep me"}, lambda: [data]))
    pack.write_sections(path, parts, c.system, c.version)


def without_sum(path):
    c = Container(path)
    table = [(s.number, {"note": "keep me"} if s.kind == line_ends.KIND else s.items, s.begin, s.end) for s in c.sections]
    with path.open("r+b") as stream:
        stream.seek(32)
        stream.write(pack.head(c.system, table).ljust(pack.PAGE - 32, b"\0"))


class Finished(Folder):
    def setUp(self):
        super().setUp()
        self.base = self.folder / "plain.litertlm"
        tiny_file.write_tiny_file(self.base)

    def assert_fixed(self):
        data = section(self.new)
        text = zlib.decompress(data[8:])
        self.assertEqual(struct.unpack("<Q", data[:8])[0], len(text))
        old = json.loads(zlib.decompress(section(self.old)[8:]))
        old["decoder"]["decoders"].insert(1, LINE)
        self.assertEqual(json.loads(text), old)
        c = Container(self.new)
        self.assertEqual(c.check_hashes(), len(c.sections))

    def test_graph_and_tokenizer(self):
        tiny_file.write_tiny_file(self.base, cache=2048)  # with two prompt graphs the new file is large beside a page
        with_tokenizer(self.base, self.old, packed(tokenizer()))
        before = self.old.read_bytes()
        code, text = fast("look", self.old)
        self.assertEqual(code, 0, text)
        self.assertIn("--form tokenizer.line_ends", text)
        self.assertIn("Stable text shrunk", text)
        code, text, report = self.write()
        self.assertEqual((code, report["rewrite"]), (0, "whole"), text)
        self.assertTrue(report["tokenizer"]["checked"]["runtime"])
        self.assertEqual(text.count("Stable text shrunk compared to released."), 1)
        self.assertIn("finished reply stays the same", text)
        self.assertNotEqual(section(self.old, "TFLiteModel"), section(self.new, "TFLiteModel"))
        self.assertEqual(self.old.read_bytes(), before)
        self.assert_fixed()

        # The published file already has this graph, but was written with the old tokenizer.
        published, out = self.folder / "published.litertlm", self.folder / "out.litertlm"
        with_tokenizer(self.new, published, section(self.old))
        code, text = fast("replace", published, self.new, out)
        self.assertEqual(code, 0, text)
        self.assertEqual(section(out), section(self.new))
        code, text = fast("replace", self.old, self.new, self.folder / "wrong.litertlm")
        self.assertEqual(code, 3, text)
        self.assertIn("main graph changed", text)

    def test_path_and_runtime_leave_the_graph_alone(self):
        with_tokenizer(self.base, self.old, packed(tokenizer()))
        for i, options in enumerate((("--path", "cpu"), ("--runtime", "0.21.0"), ("--path", "webgpu", "--runtime", "0.21.0"))):
            with self.subTest(options=options):
                self.new = self.folder / f"made{i}.litertlm"
                code, text = fast("file", self.old, self.new, *FORM, *options, "--no-test")
                self.assertEqual(code, 0, text)
                self.assertEqual(section(self.old, "TFLiteModel"), section(self.new, "TFLiteModel"))
                self.assert_fixed()
        self.assertEqual(fast("look", self.old, *FORM, "--path", "cpu", "--form", "attention.rows")[0], 2)

    def test_already_fast(self):
        plan_for(self.base).write(ready := self.folder / "ready.litertlm")
        with_tokenizer(ready, self.old, packed(tokenizer()))
        code, text, report = self.write("--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "tokenizer"), text)
        self.assertNotIn("speed", text)
        self.assertEqual(section(self.old, "TFLiteModel"), section(self.new, "TFLiteModel"))
        self.assert_fixed()
        again = self.folder / "other.litertlm"
        code, text = fast("file", self.new, again, "--no-test")
        self.assertEqual((code, again.exists()), (0, False), text)

    def test_in_place_outgrows_the_last_slot(self):
        with mock.patch.object(tiny_file, "_Decoder", OddDecoder):
            tiny_file.write_tiny_file(self.base, cache=64, prompts=(16, 4))
        with_tokenizer(self.base, self.old, packed(tokenizer()), last=True)
        without_sum(self.old)
        code, text, report = self.write("--in-place", "--no-test")
        self.assertEqual((code, report["rewrite"]), (0, "in_place"), text)
        self.assertGreater(len(section(self.new)), len(section(self.old)))
        self.assertEqual(report["input"]["sections_checked_by_sha256"], len(Container(self.old).sections) - 1)
        self.assertTrue(plan_of_pair(self.old, self.new).check(self.new)["passed"])
        self.assert_fixed()
        other = self.folder / "other.litertlm"
        different = tokenizer([SPACE, LINE, JOIN])
        with_tokenizer(self.new, other, packed(different), last=True)
        with self.assertRaisesRegex(Refused, "HF_Tokenizer"):
            plan_of_pair(self.old, other).check(other)

    def test_unsupported_graph_and_replacement(self):
        token = packed(tokenizer())
        parts = [(KIND.HF_Tokenizer_Zlib, {}, lambda: [token]),
                 (KIND.TFLiteModel, {"model_type": "other"}, lambda: [section(self.base, "TFLiteModel")]),
                 (KIND.GenericBinaryData, {}, lambda: [bytes(24 * pack.PAGE)])]
        pack.write_sections(self.old, parts)
        code, text = fast("look", self.old)
        self.assertEqual(code, 3, text)
        self.assertIn("--form tokenizer.line_ends", text)
        code, text, report = self.write(*FORM)
        self.assertEqual((code, report["rewrite"]), (0, "tokenizer"), text)
        self.assert_fixed()
        out = self.folder / "out.litertlm"
        code, text = fast("replace", self.old, self.new, out)
        self.assertEqual(code, 0, text)
        self.assertEqual(section(self.new), section(out))
        old, new, written = (p.read_bytes() for p in (self.old, self.new, out))
        for cut in (0, 25, 33, 34, pack.PAGE, len(old)):
            want = new if cut <= 33 else old
            self.assertEqual(read_download(old, written, cut), read_download(want, want, 0))

    def test_unchanged_bytes(self):
        own = tokenizer()
        own["model"]["vocab"]["\n"] = 258
        added = tokenizer()
        added["added_tokens"].append({"content": "\n", "id": 258})
        missing = tokenizer()
        del missing["model"]["vocab"]["<0x0A>"]
        for doc in (own, added, missing, tokenizer([SPACE, LINE, JOIN]), tokenizer([SPACE])):
            data = packed(doc, 1)
            with_tokenizer(self.base, self.old, data)
            plan = plan_for(self.old)
            self.assertNotIn("tokenizer", plan.report())
            plan.write(self.new)
            self.assertEqual(section(self.new), data)
            self.old.unlink()
            self.new.unlink()
        piece = b"\x0a\x03\x0a\x01a"
        with_tokenizer(self.base, self.old, piece, KIND.SP_Tokenizer)
        code, text, report = self.write("--no-test")
        self.assertEqual(code, 0, text)
        self.assertNotIn("tokenizer", report)
        self.assertEqual(section(self.new, "SP_Tokenizer"), piece)

    def test_unchanged_form_writes_nothing(self):
        with_tokenizer(self.base, self.old, packed(tokenizer([SPACE, LINE, JOIN])))
        code, text, report = self.write(*FORM)
        self.assertEqual((code, report["changed"], self.new.exists()), (0, False, False), text)

    def test_wrong_length_or_sum(self):
        data = packed(tokenizer())
        with_tokenizer(self.base, self.old, bytes(8) + data[8:])
        code, text = fast("file", self.old, self.new, *FORM, "--no-test")
        self.assertEqual((code, self.new.exists()), (2, False), text)
        self.old.unlink()
        with_tokenizer(self.base, self.old, data)
        plan = plan_for(self.old, [FORM[1]])
        plan.write(self.new)
        for path in (self.old, self.new):
            c = Container(path)
            digest = next(s.items["sha256"] for s in c.sections if s.kind == line_ends.KIND)
            with path.open("r+b") as stream:
                stream.seek(path.read_bytes().index(digest.encode()))
                stream.write(b"!")
            if path == self.old:
                code, text = fast("file", path, self.folder / "copy.litertlm", *FORM, "--no-test")
                self.assertEqual(code, 2, text)
                self.assertIn("sha256", text)
            else:
                with self.assertRaisesRegex(Refused, "sha256"):
                    check_line_ends.check(plan.lines, path, False)

    def test_stopped_tokenizer(self):
        import runpy
        from fast.check_stopped import NotFinished

        with_tokenizer(self.base, self.old, packed(tokenizer()))
        command = runpy.run_path(str(HERE.parent / "fast.py"))
        with (mock.patch.object(sys, "argv", ["fast.py", "file", str(self.old), str(self.new), *FORM, "--json", str(self.report)]),
              mock.patch.object(check_line_ends, "runtime_texts", side_effect=NotFinished("worker stopped"))):
            args = command["arguments"]().parse_args()
            self.assertEqual(args.run(args), 1)
        report = json.loads(self.report.read_text())
        waiting = self.new.with_suffix(".unchecked.litertlm")
        self.assertEqual(report["output"]["path"], str(waiting))
        self.assertFalse(report["test"]["finished"])
        self.assertTrue(waiting.exists())

    def test_only_the_tokenizer_by_request(self):
        with_tokenizer(self.base, self.old, packed(tokenizer()))
        code, text = fast("look", self.old, *FORM, "--json")
        self.assertEqual(code, 0, text)
        self.assertEqual(json.loads(text)["rewrite"], "tokenizer")
        code, text, report = self.write(*FORM, "--no-test")
        self.assertEqual(code, 0, text)
        self.assertFalse(report["tokenizer"]["checked"]["runtime"])
        self.assertEqual(section(self.old, "TFLiteModel"), section(self.new, "TFLiteModel"))
        self.assert_fixed()
        code, text = fast("file", self.old, self.new, *FORM)
        self.assertEqual(code, 2, text)
        self.assertIn("already", text)

    def test_list_of_words_and_added_tokens(self):
        doc = tokenizer()
        words = doc["model"]["vocab"]
        doc["model"]["vocab"] = [[word, -0.5] for word in words]
        self.assertIsNotNone(line_ends.changed(packed(doc)))
        doc["model"]["vocab"].append(["\n", -0.5])
        self.assertIsNone(line_ends.changed(packed(doc)))
        doc = tokenizer()
        del doc["model"]["vocab"]["<0x0A>"]
        doc["added_tokens"].append({"content": "<0x0A>", "id": 10})
        self.assertIsNotNone(line_ends.changed(packed(doc)))

    def test_runtime_numbers_after_adding_tokens(self):
        from fast import metadata

        path = self.folder / "tokenizer.json"
        settings = self.folder / "tokenizer_config.json"
        doc = {"model": {"vocab": {"a": 0, "b": 1}}}
        stop = {"content": "<stop>", "special": True}
        settings.write_text(json.dumps({"added_tokens_decoder": {"2": stop}}))
        for extra in ({}, {"added_tokens": None}):
            with self.subTest(extra=extra):
                path.write_text(json.dumps(doc | extra))
                written, ids = line_ends.unpack(metadata.Tokenizer(self.folder, 4).section())
                self.assertEqual(ids["<stop>"], 2)
                self.assertIsNone(line_ends.renumbered(written))
        path.write_text(json.dumps(doc | {"added_tokens": {}}))
        with self.assertRaisesRegex(Refused, "list"):
            metadata.Tokenizer(self.folder, 4)
        path.write_text(json.dumps(doc | {"added_tokens": []}))
        settings.write_text(json.dumps({"added_tokens_decoder": {"2": {"content": ""}, "3": stop}}))
        with self.assertRaisesRegex(Refused, "<stop>.*3.*runtime.*2"):
            metadata.Tokenizer(self.folder, 4)
        settings.write_text(json.dumps({"added_tokens_decoder": {"2": {"content": ""}}}))
        with self.assertRaisesRegex(Refused, "empty"):
            metadata.Tokenizer(self.folder, 4)

    def test_join_locations(self):
        sequence = lambda *steps: {"type": "Sequence", "decoders": list(steps)}
        identity = LINE | {"content": "<0x0A>"}
        for before, after in ((JOIN, sequence(LINE, JOIN)),
                              (sequence(SPACE, sequence(JOIN)), sequence(SPACE, sequence(LINE, JOIN))),
                              (sequence(identity, JOIN), sequence(identity, LINE, JOIN))):
            with self.subTest(before=before):
                data = packed(tokenizer() | {"decoder": before})
                text = line_ends.changed(data)
                self.assertEqual(json.loads(text)["decoder"], after)
                fixed = packed(json.loads(text))
                self.assertIsNone(line_ends.changed(fixed))
                check_line_ends.check_rows(data, fixed, False)
                check_line_ends.check_rows(data, fixed, True)

    def test_a_plain_word_replaced_before_fuse(self):
        """The decoder of llm-jp-4.2-8b-thinking. The step between the two others cannot tell where a line end stands."""
        step = lambda word, text="": {"type": "Replace", "pattern": {"Regex": word}, "content": text}
        steps = [JOIN, step("\u2581", " "), {"type": "Fuse"}, step("(?<!\\n)^ ")]
        data = packed(tokenizer(steps))
        text = line_ends.changed(data)
        self.assertEqual(json.loads(text)["decoder"]["decoders"], [LINE, *steps])
        check_line_ends.check_rows(data, packed(json.loads(text)), False)
        for word in ("^a", "a|b", "\n", "\r\n", "a.b"):
            self.assertIsNone(line_ends.changed(packed(tokenizer([JOIN, step(word), {"type": "Fuse"}]))), word)

    def test_existing_conversion_with_replace_before_fuse(self):
        middle = {"type": "Replace", "pattern": {"String": "x"}, "content": "x"}
        steps = [JOIN, middle, {"type": "Fuse"}]
        with_tokenizer(self.base, self.old, packed(tokenizer(steps)))
        graph = self.folder / "graph.litertlm"
        plan_for(self.base).write(graph)
        with_tokenizer(graph, self.new, packed(tokenizer([LINE, *steps])))
        code, text = fast("test", self.old, self.new, "--threads", 1)
        self.assertEqual(code, 0, text)

    def test_boundary_notice_when_graph_is_refused(self):
        data = packed(tokenizer([JOIN, {"type": "Strip", "content": "\n", "start": 1, "stop": 0}]))
        pack.write_sections(self.old, [(KIND.HF_Tokenizer_Zlib, {}, lambda: [data]),
                                       (KIND.TFLiteModel, {"model_type": "other"}, lambda: [section(self.base, "TFLiteModel")])])
        code, text = fast("look", self.old)
        self.assertEqual(code, 3, text)
        self.assertIn("other", text)
        self.assertIn(line_ends.BOUNDARIES, text)
        self.assertEqual(section(self.old), data)
        rows = [("A", "<0x0A>", "B")]
        self.assertEqual(check_line_ends.runtime_texts(data, line_ends.unpack(data)[1], rows), ["AB"])

    def test_draft_keeps_decoder_and_explains_why(self):
        from tests.draft_fixture import draft, drafter_at, model, original_at

        source = original_at(self.folder, "language")
        done = model(self.folder, source, self.old, "--bits", 8, "--no-gpu")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        doc = json.loads((source / "tokenizer.json").read_text())
        words = doc["model"]["vocab"]
        words["<0x0A>"] = words.pop("word124")
        doc["decoder"] = {"type": "Sequence", "decoders": [JOIN, {"type": "Strip", "content": "\n", "start": 1, "stop": 0}]}
        data = packed(doc)
        old = self.folder / "strip.litertlm"
        with_tokenizer(self.old, old, data)
        done = draft(self.folder, old, drafter_at(self.folder, "drafter"), self.new, "--no-test", "--no-gpu", "--json", self.report)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(section(self.new), data)
        self.assertEqual(json.loads(self.report.read_text())["tokenizer_notice"], line_ends.BOUNDARIES)
        self.assertIn(line_ends.BOUNDARIES, done.stdout)

    def test_decoder_sees_the_pieces_before_fuse(self):
        from fast import metadata
        from fast.check_template import small_config
        from tests.test_original import TEMPLATE

        crlf = {"type": "Replace", "pattern": {"String": "\r\n"}, "content": "\n"}
        fuse = {"type": "Fuse"}
        doc = tokenizer([{"type": "Sequence", "decoders": [JOIN]}, crlf, fuse])
        words = doc["model"]["vocab"]
        words["<0x0D>"] = words.pop(chr(0x40D))
        data = packed(doc)
        rows = [("<0x0D>", "<0x0A>"), ("A", "<0x0A>", "B"), ("A", "<0x0D>", "<0x0A>", "B")]
        self.assertEqual(list(check_line_ends.texts(metadata.with_line_ends(data), rows, False).values()), ["\n", "A\nB", "A\nB"])
        with_tokenizer(self.base, self.old, data)
        code, text, report = self.write("--no-test")
        self.assertEqual(code, 0, text)
        self.assertEqual(section(self.new), data)
        self.assertEqual(check_line_ends.runtime_texts(section(self.new), words, rows), ["\n", "A\nB", "A\nB"])
        self.assertIn("before they are joined", report["tokenizer_notice"])
        self.assertIn("before they are joined", fast("look", self.old, *FORM)[1])
        (self.folder / "tokenizer.json").write_bytes(line_ends.text_of(data))
        sections, notes, _ = metadata.describe(self.folder, small_config(258, 256), TEMPLATE.replace("<|end|>", "</s>"))
        self.assertEqual(line_ends.text_of(sections[-1][2]), line_ends.text_of(data))
        self.assertIn(report["tokenizer_notice"], notes)
        self.assertIsNone(line_ends.changed(packed(tokenizer([JOIN, {"type": "Strip"}]))))
        self.assertIsNotNone(line_ends.changed(packed(tokenizer([JOIN, fuse, crlf]))))

    def test_unknown_kept_for_graph(self):
        compound = tokenizer()
        vocab = compound["model"]["vocab"]
        vocab["A<0x0A>B"] = vocab.pop("X")
        added = tokenizer()
        added["added_tokens"].append({"content": "prefix<0x0A>", "id": 258})
        for doc in (compound, added, tokenizer([{}, JOIN]), tokenizer({}), tokenizer([JOIN, {}])):
            data = packed(doc)
            with_tokenizer(self.base, self.old, data)
            for command in (("look", self.old), ("file", self.old, self.new, "--no-test")):
                code, text = fast(*command, *FORM)
                self.assertEqual((code, self.new.exists()), (2, False), text)
                self.assertIn("does not know", text)
                code, text = fast(*command)
                self.assertEqual(code, 0, text)
                self.assertEqual(text.count("Copying it unchanged"), 1)
            self.assertEqual(section(self.new), data)
            self.old.unlink()
            self.new.unlink()

    def test_no_edit_reasons(self):
        own = tokenizer()
        own["added_tokens"].append({"content": "\n", "id": 258})
        for doc, reason in ((tokenizer([LINE, JOIN]), "already keeps"), (tokenizer([SPACE]), "no line-end bytes"), (own, "token of its own")):
            with_tokenizer(self.base, self.old, packed(doc))
            code, text = fast("look", self.old, *FORM)
            self.assertEqual(code, 0, text)
            self.assertIn(reason, text)
            code, text = fast("look", self.old)
            self.assertEqual(code, 0, text)
            self.assertNotIn("does not know", text)
            self.old.unlink()
        self.assertIn("broken letters beside a line end", line_ends.WHAT)

    def test_rows_notice_the_old_decoder(self):
        data = packed(tokenizer())
        with self.assertRaisesRegex(Refused, "lost text"):
            check_line_ends.check_rows(data, data, False)
        check_line_ends.check_rows(data, packed(tokenizer([SPACE, LINE, JOIN])), False)


if __name__ == "__main__":
    unittest.main()
