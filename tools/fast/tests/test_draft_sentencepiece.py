"""Draft models for a file whose tokenizer is a SentencePiece model, as in older files."""
import hashlib
import json
import struct
import unittest
from types import SimpleNamespace

from fast import draft_parent, pack
from fast.check_text import _pieces
from fast.container import Container
from tests.draft_fixture import DraftCase, command, drafter_at, original_at
from tests.test_text_original import KIND, TOKENS

SP = "SP_Tokenizer"


def field(number, wire, data):
    return bytes([number << 3 | wire]) + (bytes([len(data)]) if wire == 2 else b"") + data


def pieces(words):
    """The words of tokenizer.json at the same numbers: the first stands for unknown text, and the next two are control words."""
    out = b""
    for i, word in enumerate(words):
        kind = {0: 2, 1: 3, 2: 3}.get(i, 1)
        out += field(1, 2, field(1, 2, word.encode()) + field(2, 5, struct.pack("<f", -float(i))) + field(3, 0, bytes([kind])))
    return out


class SentencePiece(DraftCase):
    def setUp(self):
        super().setUp()
        original = original_at(self.work, "original")
        base = self.build(original, "base.litertlm", "--bits", 8)
        self.table = original / "tokenizer.json"
        vocab = json.loads(self.table.read_text())["model"]["vocab"]
        self.data = pieces(sorted(vocab, key=vocab.get))
        self.old = self.work / "old.litertlm"
        box = Container(base)
        parts = [(KIND.SP_Tokenizer, s.items, lambda: [self.data]) if s.kind == TOKENS else (s.number, s.items, lambda s=s: [box.data(s)]) for s in box.sections]
        pack.write_sections(self.old, parts, box.system, box.version)
        self.drafter = drafter_at(self.work, "drafter")

    def test_written(self):
        (self.drafter / "tokenizer.json").write_bytes(self.table.read_bytes())
        new, report, done = self.write(self.old, self.drafter, "--no-test")
        self.assertIn("token mapping match", done.stdout)
        kept = {s.kind: bytes(Container(new).data(s)) for s in Container(new).sections}
        self.assertEqual(kept[SP], self.data)
        self.assertNotIn(TOKENS, kept)

    def test_other_tokens(self):
        box = Container(self.old)
        old, section = SimpleNamespace(container=box), next(s for s in box.sections if s.kind == SP)
        doc = json.loads(self.table.read_text())
        words = doc["model"]["vocab"]
        words["word5"], words["word6"] = words["word6"], words["word5"]
        (self.drafter / "tokenizer.json").write_text(json.dumps(doc))
        found = draft_parent.tokens(self.drafter, old, section)
        self.assertEqual((found["status"], found["moved"]), ("different", 2))
        said = draft_parent.compare(dict(target_tokenizer_sha256=hashlib.sha256(self.data).hexdigest()), SimpleNamespace(folder=self.work), old, section, None, False)
        self.assertEqual(said["digests"], {"target_tokenizer_sha256": "match"})

    def test_two_tokenizers(self):
        box, two = Container(self.old), self.work / "two.litertlm"
        parts = [(s.number, s.items, lambda s=s: [box.data(s)]) for s in box.sections]
        parts.append((KIND.SP_Tokenizer, {}, lambda: [self.data]))
        pack.write_sections(two, parts, box.system, box.version)
        for drafter in ("copy", self.drafter):
            done = command(self.work, "draft", two, drafter, self.work / "none.litertlm", "--no-test")
            self.ended(done, 3)
            self.assertIn("more than one tokenizer", done.stdout + done.stderr)
            self.assertFalse((self.work / "none.litertlm").exists())

    def test_another_field_between_the_words(self):
        words = [x.decode() for x in (b"<unk>", b"<s>", b"</s>", b"one", b"two")]
        first, rest = pieces(words[:3]), pieces(words)[len(pieces(words[:3])):]
        for between in (b"", field(2, 2, b""), field(3, 2, b"abc"), field(9, 0, b"\x05")):
            self.assertEqual(list(_pieces(first + between + rest)), list(zip(words, (False, True, True, False, False))))

    def test_another_kind_of_field(self):
        for data in (b"\x0a\x02\x08\x01", b"\x0a\x05\x0d\x74\x65\x73\x74", b"\x08\x01", b"\x0d\x74\x65\x73\x74", field(1, 2, field(1, 2, b"one") + field(3, 2, b"\x03"))):
            with self.subTest(data=data.hex()), self.assertRaisesRegex(ValueError, "damaged entry"):
                list(_pieces(data))

    def test_damaged(self):
        for data in (b"", self.data[:-3], b"\x0a\xff", self.data + b"\0", self.data + b"\x12\x05a", self.data + b"\x0b"):
            with self.subTest(data=len(data)):
                old = SimpleNamespace(container=SimpleNamespace(data=lambda s, data=data: data))
                (self.drafter / "tokenizer.json").write_bytes(self.table.read_bytes())
                self.assertEqual(draft_parent.tokens(self.drafter, old, SimpleNamespace(kind=SP))["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
