"""Use tiny vocabularies to check the file the runtime sees, including added words."""
import json
from types import SimpleNamespace
from unittest.mock import patch

from fast import find_model, line_ends, metadata
from fast.byte_bpe import pattern, tokenizer_file
from fast.errors import Refused
from fast.template_render import plain_template, render
from tests.test_original import Folder


class Bytes(Folder):
    def save(self, name, data):
        (self.folder / name).write_text(json.dumps(data), encoding="utf-8")

    def setUp(self):
        super().setUp()
        self.save("vocab.json", {"Ġ": 0, "t": 1, "Ġt": 2, "<end>": 3})
        (self.folder / "merges.txt").write_text("#version: 0.2\nĠ t", encoding="utf-8")
        self.save("config.json", {"model_type": "gpt2"})
        self.save("special_tokens_map.json", {"bos_token": "<end>", "unk_token": "<end>",
                                             "additional_special_tokens": [{"content": "<extra>", "rstrip": True}]})
        self.save("added_tokens.json", {"next": 5, "first": 4})

    def test_defaults_and_pair(self):
        for name, key in (("GPT2TokenizerFast", "bos_token"), ("Qwen2Tokenizer", "pad_token")):
            with self.subTest(name):
                settings = dict(tokenizer_class=name, add_bos_token=True, add_eos_token=True,
                                added_tokens_decoder={}, extra_special_tokens=["<extra>"])
                if key == "pad_token":
                    settings.update(bos_token="<end>", add_prefix_space=None)
                self.save("tokenizer_config.json", settings)
                tokenizer = metadata.Tokenizer(self.folder, 8)
                end = "<|endoftext|>"
                self.assertEqual(tokenizer.special[key], end)
                self.assertEqual(tokenizer.special["unk_token"], end)
                self.assertEqual(tokenizer.special["eos_token"], end)
                self.assertEqual(tokenizer.ids[end], 4)
                self.assertEqual(tokenizer.ids["<extra>"], 5)
                start = tokenizer.special["bos_token"]
                self.assertEqual(tokenizer.markers, {start, end, "<extra>"})
                pre = tokenizer.read["pre_tokenizer"]
                self.assertIs(pre.get("pretokenizers", [pre])[-1]["add_prefix_space"], False)
                post = tokenizer.read["post_processor"]
                self.assertEqual(post["special_tokens"][end]["ids"], [4])

                def sequence(letter, i):
                    return [dict(SpecialToken=dict(id=start, type_id=i)), dict(Sequence=dict(id=letter, type_id=i)),
                            dict(SpecialToken=dict(id=end, type_id=i))]

                self.assertEqual(post["single"], sequence("A", 0))
                self.assertEqual(post["pair"], post["single"] + sequence("B", 1))

    def test_saved_prefix_space(self):
        from tests.compare_byte_bpe import encode

        self.save("tokenizer_config.json", dict(tokenizer_class="GPT2TokenizerFast", add_prefix_space=False))
        with tokenizer_file(self.folder) as path:
            doc = json.loads(path.read_bytes())
        self.save("tokenizer.json", doc)
        with tokenizer_file(self.folder) as path:
            self.assertEqual(path, self.folder / "tokenizer.json")
            self.assertEqual(encode(path.read_bytes(), 8, ["t"]), [[1]])
        self.save("tokenizer_config.json", dict(tokenizer_class="GPT2TokenizerFast", add_prefix_space=True))
        with self.assertRaisesRegex(Refused, "add_prefix_space"):
            metadata.Tokenizer(self.folder, 8)

    def test_explicit_null_and_legacy_files(self):
        self.save("tokenizer_config.json", dict(tokenizer_class="Qwen2Tokenizer", eos_token=None, pad_token=None,
                                                add_bos_token=True, add_eos_token=True, added_tokens_decoder={}))
        tokenizer = metadata.Tokenizer(self.folder, 5)
        self.assertEqual(tokenizer.special, {"unk_token": "<|endoftext|>"})
        self.assertFalse(tokenizer.read["post_processor"]["special_tokens"])
        self.save("tokenizer_config.json", dict(tokenizer_class="GPT2Tokenizer", eos_token="<end>"))
        tokenizer = metadata.Tokenizer(self.folder, 7)
        self.assertEqual(tokenizer.added, {"<end>": 3, "first": 4, "next": 5, "<extra>": 6})
        self.assertTrue(tokenizer.read["added_tokens"][-1]["rstrip"])

    def test_special_precedence(self):
        for name in ("GPT2Tokenizer", "Qwen2TokenizerFast"):
            settings = dict(tokenizer_class=name, eos_token="<end>", extra_special_tokens=["first"],
                            added_tokens_decoder={"3": dict(content="<end>", special=False, lstrip=True, normalized=True),
                                                  "4": dict(content="first", special=False)})
            self.save("tokenizer_config.json", settings)
            tokenizer = metadata.Tokenizer(self.folder, 8)
            eos, extra = tokenizer.read["added_tokens"][:2]
            self.assertTrue(eos["special"])
            self.assertEqual(eos["normalized"], name.startswith("GPT"))
            self.assertEqual(eos["lstrip"], name.startswith("GPT"))
            self.assertEqual(extra["special"], name.startswith("Qwen"))
        self.save("tokenizer_config.json", dict(added_tokens_decoder={}, extra_special_tokens={"image_token": "<image>"}))
        self.assertIn("<image>", metadata.Tokenizer(self.folder, 8).markers)

    def test_named_dictionary(self):
        image = {"__type": "AddedToken", "content": "<image>", "lstrip": True, "normalized": True, "special": True}
        for name in ("GPT2Tokenizer", "Qwen2Tokenizer"):
            with self.subTest(name):
                self.save("tokenizer_config.json", dict(tokenizer_class=name, image_token=image, added_tokens_decoder={}))
                tokenizer = metadata.Tokenizer(self.folder, 8)
                self.assertEqual(tokenizer.special["image_token"], "<image>")
                token = tokenizer.read["added_tokens"][-1]
                self.assertEqual((token["content"], token["id"], token["special"]), ("<image>", 5, True))
                self.assertEqual(token["lstrip"], name == "GPT2Tokenizer")
                self.assertEqual(token["normalized"], name == "GPT2Tokenizer")

    def test_legacy_token_number_takes_precedence(self):
        from tests.compare_byte_bpe import encode

        self.save("special_tokens_map.json", dict(eos_token=dict(content="<stop>", lstrip=True)))
        self.save("added_tokens.json", {"<stop>": 4})
        tokenizer = metadata.Tokenizer(self.folder, 8)
        self.assertEqual(encode(tokenizer.data, 8, ["t <stop>"]), [[1, 0, 4]])
        (self.folder / "added_tokens.json").unlink()
        tokenizer = metadata.Tokenizer(self.folder, 8)
        self.assertEqual(encode(tokenizer.data, 8, ["t <stop>"]), [[1, 5]])

    def test_rank_module(self):
        (self.folder / "tiktoken.model").touch()
        for name in ("chosen", "other"):
            (self.folder / (name + ".py")).write_text(f"class TikTokenTokenizer: pat_str = '{name}'")
        for code in (["chosen.TikTokenTokenizer", None], ["other.TikTokenTokenizer", "chosen.TikTokenTokenizer"]):
            for mapping in (code, {"AutoTokenizer": code}):
                settings = dict(tokenizer_class="TikTokenTokenizer", auto_map=mapping)
                self.assertEqual(pattern(self.folder, settings), "chosen")

    def test_nonstandard_settings(self):
        custom = {"AutoTokenizer": [None, "tokenization_custom.OwnTokenizer"]}
        for file in ("config.json", "tokenizer_config.json"):
            self.save(file, dict(auto_map=custom, tokenizer_class="Qwen2Tokenizer"))
            with self.assertRaisesRegex(Refused, "AutoTokenizer.*tokenizer.json.*transformers"):
                metadata.Tokenizer(self.folder, 8)
            self.save(file, dict(tokenizer_class="GPT2Tokenizer"))
        for key, value in (("split_special_tokens", True), ("add_prefix_space", None), ("extra_special_tokens", "text"),
                           ("tokenizer_truncation", {"max_length": 8}), ("tokenizer_padding", {"length": 8}), ("gguf_file", "other.gguf")):
            self.save("tokenizer_config.json", {key: value})
            with self.assertRaisesRegex(Refused, key):
                metadata.Tokenizer(self.folder, 8)
        self.save("tokenizer_config.json", dict(clean_up_tokenization_spaces=True,
                                                clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=True))
        with self.assertRaisesRegex(Refused, "clean_up_tokenization_spaces"):
            metadata.Tokenizer(self.folder, 8)

    def test_settings_and_numbers(self):
        for name in ("GPT2Tokenizer", "GPT2TokenizerFast", "Qwen2Tokenizer", "Qwen2TokenizerFast", None):
            with self.subTest(name=name):
                settings = dict(tokenizer_class=name, add_prefix_space=True, bos_token="<end>", eos_token="<end>",
                                unk_token="<end>", pad_token=None, additional_special_tokens=["<extra>"],
                                added_tokens_decoder={"4": dict(content="first", lstrip=True, normalized=False, single_word=True),
                                                      "5": dict(content="next"), "6": dict(content="<extra>", special=True, rstrip=True)})
                self.save("tokenizer_config.json", settings)
                tokenizer = metadata.Tokenizer(self.folder, 7)
                self.assertFalse(tokenizer.sentence_piece)
                doc = json.loads(line_ends.text_of(tokenizer.section()))
                self.assertEqual(doc["model"]["merges"], [["Ġ", "t"]])
                self.assertIsNone(doc["model"]["unk_token"])
                self.assertEqual(doc["decoder"]["type"], "ByteLevel")
                pre = doc["pre_tokenizer"]
                if name and name.startswith("Qwen"):
                    self.assertEqual(doc["normalizer"], {"type": "NFC"})
                    split, pre = pre["pretokenizers"]
                    self.assertEqual(split["behavior"], "Isolated")
                    self.assertFalse(pre["use_regex"])
                else:
                    self.assertIsNone(doc["normalizer"])
                    self.assertTrue(pre["use_regex"])
                self.assertTrue(pre["add_prefix_space"])
                self.assertEqual(tokenizer.added, {"<end>": 3, "first": 4, "next": 5, "<extra>": 6})
                self.assertEqual(tokenizer.markers, {"<end>", "<extra>"})
                self.assertEqual(doc["added_tokens"][1], dict(content="first", id=4, normalized=False, lstrip=True,
                                                             special=False, single_word=True, rstrip=False))
                self.assertEqual(doc["added_tokens"][3]["rstrip"], not (name and name.startswith("Qwen")))
                self.assertFalse((self.folder / "tokenizer.json").exists())

    def test_own_file_and_plain_start(self):
        self.save("tokenizer_config.json", {"add_bos_token": True, "eos_token": "<end>"})
        with tokenizer_file(self.folder) as path:
            self.assertNotEqual(path.parent, self.folder)
            self.assertEqual(path.name, "tokenizer.json")
            special = json.loads(path.read_bytes())["post_processor"]["special_tokens"]
            self.assertEqual(special["<end>"]["ids"], [3])
        self.assertFalse(path.exists())
        self.assertEqual(render(plain_template(self.folder), [], bos_token="<end>"), "<end>")

    def test_conflicting_class_and_missing_pair(self):
        self.save("config.json", {"model_type": "qwen2"})
        self.assertEqual(metadata.Tokenizer(self.folder, 8).read["normalizer"]["type"], "NFC")
        self.save("tokenizer_config.json", {"tokenizer_class": "RobertaTokenizerFast"})
        with self.assertRaisesRegex(Refused, "RobertaTokenizerFast"):
            metadata.Tokenizer(self.folder, 7)
        self.save("tokenizer_config.json", {})
        (self.folder / "merges.txt").write_text("t t")
        with self.assertRaisesRegex(Refused, "merges.txt"):
            metadata.Tokenizer(self.folder, 7)

    def test_both_downloads(self):
        files = [SimpleNamespace(rfilename=f, size=1) for f in find_model.BYTE_BPE]
        info = SimpleNamespace(sha="revision", siblings=files, last_modified=None, card_data=None)
        with patch("huggingface_hub.HfApi.model_info", return_value=info), patch.object(find_model, "download") as fetch:
            for small in (find_model.SMALL, find_model.TEXT_FILES):
                find_model.ask_server("owner/name", small=small)
                self.assertTrue(set(find_model.BYTE_BPE).issubset(fetch.call_args.args[2]))
            files.append(SimpleNamespace(rfilename="tokenizer.json", size=1))
            find_model.ask_server("owner/name")
            self.assertNotIn("merges.txt", fetch.call_args.args[2])
