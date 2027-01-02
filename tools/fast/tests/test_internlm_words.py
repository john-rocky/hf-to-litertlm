"""Use the released tokenizer on ordinary spans and the exact markers saved beside the makers' templates."""
import json

from fast import chat_template, check_template, internlm_words, metadata, sentence_piece
from fast.check_original import in_own_process
from fast.errors import Refused
from fast.template_render import plain_template
from tests import makers
from tests.test_draft_sentencepiece import field, pieces
from tests.internlm_model import read, tokenizer, write
from tests.test_original import Folder
from tests.test_sentence_piece import PLAIN


class Tokens(Folder):
    def test_first_byte(self):
        words = ["<unk>", "<s>", "</s>", "a", "▁a", "▁▁a", "▁"]
        trainer = field(3, 0, b"\x02") + b"\x98\x02\x01"  # byte_fallback is field 35
        normal = field(3, 0, b"\0") + field(4, 0, b"\0")
        data = pieces(words) + field(2, 2, trainer) + field(3, 2, normal)
        for i in range(256):
            data += field(1, 2, field(1, 2, f"<0x{i:02X}>".encode()) + field(3, 0, b"\x06"))
        (self.folder / "tokenizer.model").write_bytes(data)
        write(self.folder, "tokenizer_config", dict(tokenizer_class="InternLM3Tokenizer"))
        write(self.folder, "config", dict(model_type="internlm3", eos_token_id=2))
        blank = len(words) + 32
        samples = [[blank, 3], [4], [5], [3, 4], [blank, 4]]
        config = check_template.small_config(320, 512)
        with check_template.small_model(self.folder, config, PLAIN) as path:
            decoded, error = in_own_process("fast.check_template", path, "detokenize", data=json.dumps(samples))
        self.assertIsNone(error)
        self.assertEqual(decoded, [" a", "a", " a", "a a", "  a"])

    def test_runtime(self):
        for name, prefix in (("intern-2", True), ("intern-3", False), ("intern-vl2", False)):
            with self.subTest(name=name):
                source = makers.folders()[name]
                words = tokenizer(self.folder, source, prefix)
                write(self.folder, "config", read(source, "config"))
                config = check_template.small_config(128, 512)
                sections, _, chat = metadata.describe(self.folder, config)
                meta = metadata.LlmMetadata.FromString(sections[0][2])
                self.assertEqual(meta.start_token.token_str, "<s>")
                self.assertEqual(chat.prompt([chat.user]), "<s><|im_start|>user\n" + chat.user["content"]
                                 + "<|im_end|>\n<|im_start|>assistant\n")
                stops = {words[t.token_ids.ids[0]] for t in meta.stop_tokens}
                self.assertEqual(stops, {"</s>", "<|im_end|>", "<|im_start|>"} if name == "intern-vl2"
                                 else {"</s>", "<|im_end|>"})
                settings = read(source, "tokenizer_config")
                markers = settings["additional_special_tokens"]
                blank, joined, plain = map(words.index, ("▁", "▁ab", "ab"))
                end = words.index("<|im_end|>")
                texts = ["ab", " ab", "  ab", "ab<|im_end|>ab", "".join(markers)]
                first = joined if prefix else plain
                expected = [[first], [blank]*prefix + [joined], [blank]*(1+prefix) + [joined],
                            [first, end, first], list(map(words.index, markers))]
                with check_template.small_model(None, config, None, sections=sections) as path:
                    ids, error = in_own_process("fast.check_template", path, "tokens", data=json.dumps(texts))
                    self.assertIsNone(error)
                    self.assertEqual(ids, expected)
                    samples = [[joined], [blank, joined], [plain], [plain, blank, words.index("!")]]
                    decoded, error = in_own_process("fast.check_template", path, "detokenize", data=json.dumps(samples))
                    self.assertIsNone(error)
                    self.assertEqual(decoded, [" ab", "  ab", "ab", "ab!"] if name == "intern-vl2"
                                     else ["ab", " ab", "ab", "ab !"])

    def test_conversations(self):
        source = makers.folders()["intern-vl2"]
        tokenizer(self.folder, source, template=False)
        tok = metadata.Tokenizer(self.folder, 128)
        self.assertTrue(tok.starts_plain_text())
        self.assertTrue(plain_template(self.folder).startswith("{{ bos_token }}"))
        for name, system, newline in (
                ("internlm2-chat", "你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。", ""),
                ("internvl2_5", "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。", "\n")):
            write(self.folder, "config", read(source, "config") | dict(template=name))
            chat = chat_template.Chat(chat_template.read(self.folder), tok.special)
            end = "<|im_end|>" + newline
            user = dict(role="user", content="Hello")
            for messages, intro in (([user], system), ([dict(role="system", content="S"), user], "S")):
                self.assertEqual(chat.prompt(messages), f"<s><|im_start|>system\n{intro}{end}<|im_start|>user\nHello{end}"
                                 "<|im_start|>assistant\n")
        options = read(self.folder, "tokenizer_config")
        write(self.folder, "tokenizer_config", options | dict(add_bos_token=False))
        self.assertFalse(metadata.Tokenizer(self.folder, 128).starts_plain_text())
        self.assertFalse(chat_template.read(self.folder).startswith("{{ bos_token }}"))
        self.assertFalse(plain_template(self.folder).startswith("{{ bos_token }}"))

    def test_settings(self):
        tokenizer(self.folder, makers.folders()["intern-2"])
        settings = read(self.folder, "tokenizer_config")
        for key, value in dict(sp_model_kwargs={"enable_sampling": True}, auto_map={"AutoTokenizer": ["other", None]},
                               add_bos_token=1, add_eos_token=True, add_prefix_space=True, decode_with_prefix_space=True,
                               spaces_for_interleaved_special_tokens=True, other_setting=True).items():
            write(self.folder, "tokenizer_config", settings | {key: value})
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                metadata.Tokenizer(self.folder, 128)

    def test_reserved_rows(self):
        for name in ("intern-2", "intern-3", "intern-vl2"):
            words = tokenizer(self.folder, makers.folders()[name])
            path = self.folder / "tokenizer.model"
            row = field(1, 2, b"<reserved>") + field(3, 0, b"\x03")
            path.write_bytes(path.read_bytes() + field(1, 2, row))
            tok = metadata.Tokenizer(self.folder, 128)
            self.assertNotIn("<reserved>", tok.ids)
            self.assertEqual(tok.ids, {word: i for i, word in enumerate(words)})

    def test_equal_scores(self):
        """Two words of one score are fine where they can never want the same piece, now or after growing."""
        letters = [(c, -50. - i, 1) for i, c in enumerate("abcdxy")]
        far = [("ab", -1., 1), ("cd", -1., 1), *letters]
        meet = [("ab", -1., 1), ("bc", -1., 1), *letters]
        grown = [("ab", -2., 1), ("cd", -2., 1), ("abc", -1., 1), *letters]
        for pieces, right in ((far, True), (meet, False), (grown, False)):
            with self.subTest(pieces=pieces[:3]):
                ids = {word: i for i, (word, _, _) in enumerate(pieces)}
                if right:
                    self.assertEqual({a + b for a, b in sentence_piece.merges(pieces, ids)}, {"ab", "cd"})
                else:
                    with self.assertRaisesRegex(Refused, "the same score"):
                        sentence_piece.merges(pieces, ids)

    def test_user_defined(self):
        pieces = [("<unk>", 0., 2), ("aa", 0., 4), ("a", 0., 4), ("b", -1., 1)]
        ids = {word: i for i, (word, _, _) in enumerate(pieces)}
        found = sentence_piece.added_tokens(pieces, ids, {}, {}, 0, False, apart=True)
        self.assertEqual([(x["id"], x["normalized"], x["special"]) for x in found], [(0, False, True), (1, True, False), (2, True, False)])
        with self.assertRaisesRegex(Refused, "user-defined piece"):
            sentence_piece.added_tokens(pieces, ids, {}, {}, 0, False)

    def test_reserved_user_rows(self):
        entry = {"3": dict(content="<|im_end|>", special=True)}
        settings = dict(tokenizer_class="InternLM2Tokenizer", added_tokens_decoder=entry)
        pieces = [("<unk>", 0., 2), ("<s>", 0., 3), ("</s>", 0., 3), ("[UNUSED_TOKEN_145]", 0., 4)]
        internlm_words.prepare(settings, pieces, {3: 2}, {})
        self.assertEqual(pieces[3][::2], ("<|im_end|>", 3))
        with self.assertRaisesRegex(Refused, "row 3"):
            internlm_words.prepare(settings, [*pieces[:3], ("word", 0., 4)], {3: 2}, {})

    def test_slow_reserved_literal(self):
        words = tokenizer(self.folder, makers.folders()["intern-3"])
        path = self.folder / "tokenizer.model"
        count = len(sentence_piece.read(path.read_bytes())[0])
        rows = b""
        for i in range(count, words.index("<|im_end|>") + 1):
            word = b"[UNUSED_TOKEN_145]" if words[i] == "<|im_end|>" else words[i].encode()
            rows += field(1, 2, field(1, 2, word) + field(3, 0, b"\x04"))
        path.write_bytes(path.read_bytes() + rows)
        _, notes, _ = metadata.describe(self.folder, check_template.small_config(128, 512))
        self.assertIn("[UNUSED_TOKEN_145]", " ".join(notes))
        self.assertIn("<|im_end|>", " ".join(notes))

    def test_im_end_without_generation(self):
        words = tokenizer(self.folder, makers.folders()["intern-3"])
        write(self.folder, "config", dict(model_type="internlm3", eos_token_id=2))
        tok = metadata.Tokenizer(self.folder, 128)
        chat = chat_template.Chat(plain_template(self.folder), tok.special)
        self.assertEqual(metadata.stop_tokens(self.folder, {}, tok, chat, []), [2, words.index("<|im_end|>")])
