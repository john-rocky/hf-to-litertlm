"""Read the tokenizer back from a small file with the released CPU runtime."""
import importlib.util
import io
import json
import os
import random
import re
import shutil
import unittest
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import check_template, find_model, line_ends, metadata, read_hf
from fast.check_original import in_own_process
from fast.errors import Refused
from tests.test_draft_sentencepiece import field, pieces
from tests.test_original import Folder

AUTHORS = Path(os.environ.get("FAST_TOKENIZERS", "no folder"))  # one folder for each model, OWNER__NAME, with the files of its page
PLAIN = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{{ eos_token }}{% endfor %}"
WORDS = ["<unk>", "<s>", "</s>", "▁", "a", "b", "ab", "▁a", "▁ab"]


class Small(Folder):
    def make(self, kind=1, **settings):
        data = pieces(WORDS) + field(2, 2, field(3, 0, bytes([kind]))) + field(3, 2, field(4, 0, b"\0"))
        (self.folder / "tokenizer.model").write_bytes(data)
        config = dict(tokenizer_class="LlamaTokenizer") | settings
        (self.folder / "tokenizer_config.json").write_text(json.dumps(config))
        return metadata.Tokenizer(self.folder, 12)

    def test_legacy_and_added(self):
        (self.folder / "added_tokens.json").write_text('{"<x>": 9}')
        tok = self.make(2, added_tokens_decoder={"10": dict(content="<y>", lstrip=True, special=True)})
        doc, ids = line_ends.unpack(tok.section())
        self.assertEqual(ids, dict(zip(WORDS + ["<x>", "<y>"], range(11))))
        self.assertTrue(doc["added_tokens"][-1]["lstrip"])
        self.assertIsNone(doc["pre_tokenizer"])
        self.assertEqual(doc["normalizer"]["normalizers"][0]["type"], "Prepend")
        self.assertEqual(doc["model"]["merges"], [["a", "b"], ["▁", "a"], ["▁", "ab"], ["▁a", "b"]])
        self.assertEqual(doc["post_processor"]["special_tokens"]["<s>"]["ids"], [1])

    def test_spiece(self):
        from fast.choosing import Choice

        self.make(tokenizer_class="T5Tokenizer", extra_ids=0)
        path = (self.folder / "tokenizer.model").rename(self.folder / "spiece.model")
        self.assertEqual(len(metadata.Tokenizer(self.folder, 9).ids), 9)
        choice = SimpleNamespace(source=find_model.Source(self.folder, "local"), a=SimpleNamespace(kv_cache=False),
                                 work=SimpleNamespace(sums=lambda paths: None))
        self.assertIn(path, Choice.inputs(choice, "careful"))

    def test_t5(self):
        tok = self.make(tokenizer_class="T5Tokenizer", extra_ids=2, legacy=False)
        doc, ids = line_ends.unpack(tok.section())
        self.assertEqual(doc["model"]["vocab"][7], ["▁a", -7.])
        self.assertEqual(doc["pre_tokenizer"]["prepend_scheme"], "first")
        self.assertEqual(ids["<extra_id_0>"], 10)
        self.assertEqual(ids["<extra_id_1>"], 9)
        self.assertEqual(doc["post_processor"]["special_tokens"]["</s>"]["ids"], [2])

    def example(self, words, kinds=None, scores=None, bpe=True, prefix=None, **options):
        if not importlib.util.find_spec("sentencepiece"):
            self.skipTest("needs sentencepiece")
        from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2

        model = sentencepiece_model_pb2.ModelProto()
        model.trainer_spec.model_type = 2 if bpe else 1
        model.trainer_spec.split_by_whitespace = bpe
        model.normalizer_spec.add_dummy_prefix = not bpe if prefix is None else prefix
        model.normalizer_spec.remove_extra_whitespaces = False
        for i, word in enumerate(WORDS[:3] + words):
            kind = (kinds or {}).get(word, (2, 3, 3)[i] if i < 3 else 1)
            model.pieces.add(piece=word, type=kind, score=(scores or {}).get(word, -i))
        data = model.SerializeToString()
        (self.folder / "tokenizer.model").write_bytes(data)
        settings = dict(tokenizer_class="LlamaTokenizer" if bpe else "T5Tokenizer", extra_ids=0, add_bos_token=False, **options)
        (self.folder / "tokenizer_config.json").write_text(json.dumps(settings))
        (self.folder / "config.json").write_text('{"eos_token_id": 2}')
        return SentencePieceProcessor(model_proto=data)

    def compare_ids(self, original, texts):
        if not importlib.util.find_spec("litert_lm"):
            self.skipTest("needs the released runtime")
        small = check_template.small_config(max(32, len(original)), 512)
        with check_template.small_model(self.folder, small, PLAIN) as path:
            numbers, error = in_own_process("fast.check_template", path, "tokens", data=json.dumps(texts))
        self.assertIsNone(error)
        self.assertEqual(numbers, original.encode(texts))

    def test_spaces(self):
        self.example(["▁", "x", "\t", "\n", "\u00a0"])
        import sentencepiece as sp

        texts = ["\tx", "x\t", "\nx\n", "\u00a0x\u00a0", "  x  ", "x  x", "  ", " x", "x ", " x \n", " \t "]
        path = self.folder / "tokenizer.model"
        model = sp.sentencepiece_model_pb2.ModelProto.FromString(path.read_bytes())
        for rule in ("identity", "nmt_nfkc"):
            data = io.BytesIO()
            sp.SentencePieceTrainer.train(sentence_iterator=iter(["x x"]), model_writer=data, vocab_size=8,
                                          hard_vocab_limit=False, normalization_rule_name=rule, minloglevel=2)
            model.normalizer_spec.CopyFrom(sp.sentencepiece_model_pb2.ModelProto.FromString(data.getvalue()).normalizer_spec)
            for trim in (True, False):
                for prefix in (True, False):
                    with self.subTest(rule=rule, trim=trim, prefix=prefix):
                        model.normalizer_spec.remove_extra_whitespaces = trim
                        model.normalizer_spec.add_dummy_prefix = prefix
                        path.write_bytes(model.SerializeToString())
                        self.compare_ids(sp.SentencePieceProcessor(model_proto=path.read_bytes()), texts)

    def train(self, fallback=False, rule="nmt_nfkc", bpe=False, sample="a b a", **settings):
        import sentencepiece as sp
        from sentencepiece import sentencepiece_model_pb2

        data = io.BytesIO()
        sp.SentencePieceTrainer.train(sentence_iterator=iter([sample, "ガ カ パ ハ", "日本語 hello"]), model_writer=data,
                                      model_type="bpe" if bpe else "unigram", vocab_size=280 if fallback else 24,
                                      hard_vocab_limit=False, byte_fallback=fallback, normalization_rule_name=rule, minloglevel=2)
        (self.folder / "tokenizer_config.json").write_text(json.dumps(dict(tokenizer_class="LlamaTokenizer", **settings)))
        return sentencepiece_model_pb2.ModelProto.FromString(data.getvalue())

    def converted(self, model, texts, prefix=None):
        from sentencepiece import SentencePieceProcessor
        from tokenizers import Tokenizer

        data = model.SerializeToString()
        (self.folder / "tokenizer.model").write_bytes(data)
        reference = type(model).FromString(data)
        reference.trainer_spec.unk_surface = reference.pieces[reference.trainer_spec.unk_id].piece
        if prefix is not None:
            reference.normalizer_spec.add_dummy_prefix = prefix
        sp = SentencePieceProcessor(model_proto=reference.SerializeToString())
        tok = Tokenizer.from_str(metadata.Tokenizer(self.folder, len(sp)).data.decode()).compile()
        for text in texts:
            ids = tok.encode(text, add_special_tokens=False).ids
            self.assertEqual(ids, sp.encode(text), text)
            self.assertEqual(tok.decode(ids, skip_special_tokens=False), sp.decode(ids), text)

    def test_japanese(self):
        for fallback in (False, True):
            model = self.train(fallback)
            for prefix in (True, False):
                for trim in (True, False):
                    with self.subTest(fallback=fallback, prefix=prefix, trim=trim):
                        model.normalizer_spec.add_dummy_prefix = prefix
                        model.normalizer_spec.remove_extra_whitespaces = trim
                        self.converted(model, ["ｶﾞ", "ガ", "ガ", "ﾊﾟ", "パ", " x  x ", "ＡＢＣ", "👩‍💻", "a<0x41>b", "a\u0344b", "\r\n", "\x01"])

    def test_trimmed_prefix(self):
        from sentencepiece import SentencePieceProcessor

        for bpe in (False, True):
            model = self.train(bpe=bpe, sample="x b x", legacy=False, add_prefix_space=True)
            texts = [" x", "\tx", "\nx", "  x  ", "x  x"]
            self.converted(model, texts)
            (self.folder / "config.json").write_text('{"eos_token_id": 2}')
            self.compare_ids(SentencePieceProcessor(model_proto=model.SerializeToString()), texts)

    def test_interacting_marks(self):
        """Two marks of their own on one letter can join in another order than in SentencePiece. README says so, and the model is converted all the same."""
        model = self.train(fallback=True)
        self.converted(model, ["a\u0301", "カ\u3099"])

    def test_prefix_override(self):
        for prefix in (False, True):
            for setting in ("add_prefix_space", "add_dummy_prefix_space"):
                with self.subTest(prefix=prefix, setting=setting):
                    model = self.train(rule="identity", legacy=False, **{setting: prefix})
                    model.normalizer_spec.add_dummy_prefix = not prefix
                    self.converted(model, ["a", " a", "a  b"], prefix=prefix)

    def test_unknown_surface(self):
        for surface in ("a", ""):
            with self.subTest(surface=surface):
                model = self.train(rule="identity")
                model.trainer_spec.unk_surface = surface
                self.converted(model, ["a🙂a"])

    def test_byte_names(self):
        from sentencepiece import SentencePieceProcessor

        model = self.train(True, "identity")
        texts = ["<0x41>", "<0x0A>", "a<0xFF>b", "😀"]
        self.converted(model, texts)
        (self.folder / "config.json").write_text('{"eos_token_id": 2}')
        self.compare_ids(SentencePieceProcessor(model_proto=model.SerializeToString()), texts)

    def test_piece_crossing_a_byte_name(self):
        model = self.train(True, "identity")
        model.pieces.add(piece="z<0xG", type=1, score=0)
        self.converted(model, ["z<0xG>", "z<0x42>z"])
        model.pieces.add(piece="z<0x", type=1, score=0)
        with self.assertRaisesRegex(Refused, "z<0x"):
            self.converted(model, [])

    def test_marker(self):
        self.converted(self.train(False, "identity", True), ["▁", "a▁", "▁a", "a▁▁b", "a ▁ "])

    def test_check_uses_the_table(self):
        import sentencepiece as sp

        model = self.train(True, "identity")
        spec = sp.SentencePieceNormalizer(norm_map=[("xyzzy", "a")]).serialized_normalizer_spec()
        model.normalizer_spec.ParseFromString(spec)
        with self.assertRaisesRegex(Refused, "xyzzy"):
            self.converted(model, [])

    def test_control(self):
        sp = self.example(list("CTRL<>▁") + ["<CTRL>"], {"<CTRL>": 3})
        self.compare_ids(sp, ["<CTRL>"])

    def test_user_piece_with_leading_space(self):
        path = self.folder / "tokenizer.model"
        normal = field(3, 0, b"\0") + field(4, 0, b"\0")
        for word, legacy, why in (("▁a", False, "disagrees with SentencePiece"), (" a", False, "cannot be converted exactly"),
                                  (" a", True, "cannot be converted exactly")):
            row = field(1, 2, word.encode()) + field(3, 0, b"\x04")
            data = pieces(WORDS[:5]) + field(1, 2, row)
            path.write_bytes(data + field(2, 2, field(3, 0, b"\x02")) + field(3, 2, normal))
            settings = dict(tokenizer_class="LlamaTokenizer", legacy=legacy)
            (self.folder / "tokenizer_config.json").write_text(json.dumps(settings))
            with self.subTest(word=word, legacy=legacy), self.assertRaisesRegex(Refused, why):
                metadata.Tokenizer(self.folder, 32)

    def test_user_pieces(self):
        for bpe, words, piece in ((True, ["a", "b", "c", "d", "bc", "ab", "cd", "abcd"], "<x>"),
                                  (False, ["x", "+"], "x+"),
                                  (True, ["▁", "a"], "a ")):
            with self.subTest(piece=piece):
                self.example(words + [piece, "<other>"], {piece: 4, "<other>": 4}, {piece: -10}, bpe, prefix=piece == "<x>")
                with self.assertRaisesRegex(Refused, "tokenizer.model.*exactly") as why:
                    metadata.Tokenizer(self.folder, 32)
                self.assertIn(repr(piece), str(why.exception))

    def test_unnamed_piece_first(self):
        for piece, words, scores in (("</s>", ["a"], {}), ("<x>", ["a", "b", "c", "ab", "bc", "<x>"], {"ab": -1, "bc": -2}), ("Ａ", ["A", "Ａ"], {}),
                                     ("ab", ["a", "b", "c", "ab", "bc"], {"bc": -1})):
            with self.subTest(piece=piece):
                sp = self.example(words, {piece: 4}, scores)
                self.compare_ids(sp, [piece, "a" + piece + "a", piece * 3 + "c", "abc" + piece + "bc", "A" + piece])
        self.example(["a", "b", "c", "ab", "bc"], {}, {"ab": -1, "bc": -1})
        with self.assertRaisesRegex(Refused, "the same score"):
            metadata.Tokenizer(self.folder, 32)

    def test_named_pieces(self):
        self.example(["▁", "<end>", "<x>", "<y>"], {"<end>": 4, "<x>": 4, "<y>": 4}, prefix=True,
                     eos_token="<end>", added_tokens_decoder={"5": dict(content="<x>", lstrip=True)})
        (self.folder / "added_tokens.json").write_text('{"<y>": 6}')
        tok = metadata.Tokenizer(self.folder, 32)
        chat = SimpleNamespace(answer_end="<end>", text_content=None)
        self.assertIn("<end>", tok.markers)
        self.assertEqual(metadata.stop_tokens(self.folder, {}, tok, chat, []), [2, 4])
        self.assertEqual((tok.added["<x>"], tok.added["<y>"]), (5, 6))
        self.assertTrue(tok.read["added_tokens"][-2]["lstrip"])
        self.assertFalse(tok.read["model"]["ignore_merges"])

    def test_named_piece_between_letters(self):
        model = self.train(rule="identity", legacy=False, additional_special_tokens=["<X>"])
        model.pieces.add(piece="<X>", type=4, score=0)
        with self.assertRaisesRegex(Refused, "a<X>b"):
            self.converted(model, [])
        model.normalizer_spec.remove_extra_whitespaces = False
        self.converted(model, ["a<X>b"])

    def test_leading_blank(self):
        for bpe in (True, False):
            sp = self.example(["▁", "a"], bpe=bpe, prefix=True, legacy=False)
            self.compare_ids(sp, [" a", "a ", "  ", "a", ""])

    def test_tied_merges(self):
        sp = self.example(["b", "c", "a", "ab", "bc"], scores={"ab": -1, "bc": -1})
        self.assertEqual(sp.encode("abc"), [6, 4])
        with self.assertRaisesRegex(Refused, "BPE.*score"):
            metadata.Tokenizer(self.folder, 32)

    def test_competing_children(self):
        words = ["d", "e", "c", "a", "b", "ab", "de", "abc", "cde"]
        sp = self.example(words, scores=dict(ab=-3, de=-3, abc=-2, cde=-1))
        self.assertEqual(sp.encode("abcde", out_type=str), ["abc", "de"])
        with self.assertRaisesRegex(Refused, "BPE.*score"):
            metadata.Tokenizer(self.folder, 32)

    def test_across_spaces(self):
        sp = self.example(["▁", "a", "b", "▁a", "▁b", "▁a▁b"], bpe=False)
        self.assertEqual(sp.encode("a b"), [8])
        self.compare_ids(sp, ["a b"])

    def test_unused(self):
        sp = self.example(["C", "T", "CT", "X"], {"CT": 5})
        self.assertEqual(metadata.Tokenizer(self.folder, 32).ids["CT"], 5)
        self.compare_ids(sp, ["CT", "X"])
        self.example(["C", "T", "CT", "TC"], {"CT": 5})
        with self.assertRaisesRegex(Refused, "unused"):
            metadata.Tokenizer(self.folder, 32)

    def test_t5_normalizer(self):
        if not all(importlib.util.find_spec(name) for name in ("litert_lm", "sentencepiece")):
            self.skipTest("the proof needs sentencepiece and the released runtime")
        import sentencepiece as sp

        data = io.BytesIO()
        sp.SentencePieceTrainer.train(sentence_iterator=iter(["this is the test", "日本語 hello world"]), model_writer=data,
                                      vocab_size=32, hard_vocab_limit=False, bos_id=-1, pad_id=0, eos_id=1, unk_id=2, minloglevel=2)
        (self.folder / "tokenizer.model").write_bytes(data.getvalue())
        (self.folder / "tokenizer_config.json").write_text(json.dumps(dict(tokenizer_class="T5Tokenizer", extra_ids=2)))
        (self.folder / "config.json").write_text('{"eos_token_id": 1}')
        original = sp.SentencePieceProcessor(model_proto=data.getvalue())
        texts = ["this   is the test", "  日本語    ", "ｈｅｌｌｏ world"]
        small = check_template.small_config(len(original) + 2, 512)
        with check_template.small_model(self.folder, small, PLAIN.replace("{{ bos_token }}", "")) as path:
            numbers, error = in_own_process("fast.check_template", path, "tokens", data=json.dumps(texts + ["<extra_id_0>"]))
            self.assertIsNone(error)
            self.assertEqual(numbers, original.encode(texts) + [[len(original) + 1]])

    def test_small_files(self):
        info = SimpleNamespace(sha="1234", last_modified=None, card_data=None, siblings=[])
        with patch("huggingface_hub.HfApi") as hub, patch.object(find_model, "download") as download:
            hub.return_value.model_info.return_value = info
            for names in (["tokenizer.model"], ["spiece.model"], ["tokenizer.json", "tokenizer.model"]):
                info.siblings = [SimpleNamespace(rfilename=name, size=1) for name in names]
                for files in (find_model.SMALL, find_model.TEXT_FILES):
                    find_model.ask_server("owner/model", small=files)
                    self.assertEqual(names[-1] in download.call_args.args[2], "tokenizer.json" not in names)

    def test_refusals(self):
        for changes in (dict(kind=3), dict(tokenizer_class="TikTokenTokenizer"), dict(auto_map={"AutoTokenizer": ["custom", None]}),
                        dict(added_tokens_decoder={"2": dict(content="wrong")}), dict(added_tokens_decoder={"10": dict(content="gap")}),
                        dict(added_tokens_decoder={"2": "bad"}), dict(additional_special_tokens="bad"),
                        dict(add_prefix_space=False, add_dummy_prefix_space=True), dict(unk_token="bad"),
                        dict(sp_model_kwargs={"enable_sampling": True}), dict(legacy=1), dict(extra_ids=4)):
            with self.subTest(changes=changes), self.assertRaises(Refused):
                self.make(**changes)
        self.make()
        (self.folder / "tokenizer.model").write_bytes(b"\x0a\x7f")
        self.assertRaises(Refused, metadata.Tokenizer, self.folder, 12)

    def test_json_wins(self):
        self.make()
        raw = b'{"model": {"vocab": {"text": 0}}}'
        (self.folder / "tokenizer.json").write_bytes(raw)
        self.assertEqual(metadata.Tokenizer(self.folder, 12).section(), metadata.as_section(raw))


def natural(markers):
    rng = random.Random(529)
    words = ["みなさん、こんにちは！", "東京 🗼", "カタカナ", "京都", "雨の日", "👩‍💻🙂", "café", "𠮷", "ＡＢＣ", "🐍"]
    for i in range(2000):
        name, value = rng.sample(words, 2)
        marker = rng.choice(markers) if i % 2 else ""
        space = rng.choice([" ", "  ", "   ", "    ", "        "])
        yield rng.choice([f'{marker}def test_{i}():{space}return "{name}"', f'{name}{space}{value}({i}){marker}',
                          f'if x[{i}] == "{value}":\n{space}print("{name}{marker}")', f'{name}{marker}{value}\t// {i} 🐍'])


def stress(markers):
    rng = random.Random(217)
    parts = ["日本語を話しますか？", "ひらがなカタカナ", "東京 🗼", "👩‍💻🙂", "café", "é", "print('x')", "def f(x):",
             "return a[i] << 2", "\t", "\n🦊", "123.45", "  ", "       ", "hello world", "こんにちは", "𠮷", "ＡＢＣ"]
    for i in range(2000):
        words = rng.choices(parts, k=6)
        words.insert(i % 7, str(i))
        if i % 2:
            words.insert(i % 8, rng.choice(markers))
        if i % 5 == 0:
            words.append(rng.choice(markers))
        yield (" " * (i % 6)).join(words)


def reference(folder, texts):
    """SentencePiece on the plain spans. The added tokens and the first space belong to the tokenizer beside it."""
    from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2

    config = json.loads((folder / "tokenizer_config.json").read_text())
    model = sentencepiece_model_pb2.ModelProto.FromString((folder / "tokenizer.model").read_bytes())
    original = SentencePieceProcessor(model_proto=model.SerializeToString())
    model.normalizer_spec.add_dummy_prefix = False
    inside = SentencePieceProcessor(model_proto=model.SerializeToString())
    ids = {x["content"]: int(i) for i, x in config["added_tokens_decoder"].items()}
    marks = re.compile("(" + "|".join(map(re.escape, sorted(ids, key=len, reverse=True))) + ")")
    for text in texts:
        numbers, decoded = [], []
        for pos, part in enumerate(marks.split(text)):
            if part in ids:
                numbers.append(ids[part])
                decoded.append(part)
            elif part:
                first = not pos and config["add_prefix_space"]
                sp = original if first else inside
                tokens = sp.encode(part)
                numbers.extend(tokens)
                decoded.append(sp.decode(tokens))
        yield numbers, "".join(decoded)


@unittest.skipUnless(AUTHORS.is_dir(), "FAST_TOKENIZERS names no folder with published tokenizers")
class Published(Folder):
    def copy(self, owner):
        source = next(AUTHORS.glob(owner + "__*"), None)
        if source is None:
            self.skipTest(f"The published tokenizer for {owner} is not here.")
        for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.model"):
            if (source / name).is_file():
                shutil.copyfile(source / name, self.folder / name)

    def test_short_table(self):
        self.copy("KBlueLeaf")
        with self.assertRaisesRegex(Refused, r"<\|empty\|>.*32000.*tokenizer\.model.*tokenizer_config\.json"):
            metadata.Tokenizer(self.folder, 32000)

    def test_moonlight(self):
        self.copy("moonshotai")
        self.assertRaisesRegex(Refused, "no tokenizer.json", metadata.Tokenizer, self.folder, 163840)

    def compare(self, owner, template=None):
        if not all(importlib.util.find_spec(name) for name in ("litert_lm", "sentencepiece")):
            self.skipTest("the proof needs sentencepiece and the released runtime")
        self.copy(owner)
        vocab = read_hf.read_settings(self.folder, 512)[2].vocab
        small = check_template.small_config(vocab, 512)
        sections, notes, chat = metadata.describe(self.folder, small, template)
        check_template.check_template(self.folder, small, template, chat, sections=sections)
        settings = json.loads((self.folder / "tokenizer_config.json").read_text())
        markers = [x["content"] for x in settings["added_tokens_decoder"].values()]
        texts = ["  hello", " ", " <s>  hello", "<s>  hello"] + list(natural(markers)) + markers + [case[-1] for case in chat.cases()]
        ordinary = len(texts)
        texts.extend(stress(markers))
        texts.append("A     東")
        expected = list(reference(self.folder, texts))
        with check_template.small_model(None, small, None, sections=sections) as path:
            numbers, error = in_own_process("fast.check_template", path, "tokens", data=json.dumps(texts))
            self.assertIsNone(error)
            decoded, error = in_own_process("fast.check_template", path, "detokenize", data=json.dumps(numbers))
            self.assertIsNone(error)
        differences = []
        for i, (text, ids, back, (wanted, original)) in enumerate(zip(texts, numbers, decoded, expected, strict=True)):
            self.assertEqual(back, original, text)
            if i < ordinary or owner == "KBlueLeaf":
                self.assertEqual(ids, wanted, text)
            elif ids != wanted:
                differences.append(text)
                self.assertEqual(ids, self.unigram_order(wanted), text)
        if owner == "sbintuitions":
            self.assertIn("A     東", differences)
            self.assertEqual(sum("spaces" in line and "order" in line for line in notes), 1)

    def unigram_order(self, ids):
        # With double scores the permutations tie. The first path to a position takes the longest last piece.
        if not hasattr(self, "spaces"):
            from sentencepiece import SentencePieceProcessor

            sp = SentencePieceProcessor(model_file=str(self.folder / "tokenizer.model"))
            self.spaces = {i: len(word) for i in range(len(sp)) if not (word := sp.id_to_piece(i)).strip("▁")}
        return [i for blank, run in groupby(ids, self.spaces.__contains__)
                for i in (sorted(run, key=self.spaces.get) if blank else run)]

    def test_tipo(self):
        self.compare("KBlueLeaf", PLAIN)

    def test_sarashina(self):
        self.compare("sbintuitions")
