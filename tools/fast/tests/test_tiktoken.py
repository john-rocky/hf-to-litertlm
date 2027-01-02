"""Check byte ranks and the published splitting pattern in LiteRT-LM."""
import base64
import json
import random
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from fast import find_model, metadata
from fast.byte_bpe import tokenizer_file
from fast.errors import Refused
from tests.moon_model import checkpoint, source
from tests.test_original import Folder, run_model

SCRIPTS = ("abcd", "абвг", "世界中文", "αβγδ")
PIECES = [
    ["Hello", "世界", "abc", "中文"],
    ["123", "456", "7"],
    ["I've", " paid", " ", "123", "45", "."],
    ["a", "   ", " b", "   "],
    ["a", "  \r\n\n", " b", "!\n", "c"],
    ["e\u0301é"],
]


def ranks():
    words = {bytes([i]) for i in range(256)}
    examples = ["".join(parts) for parts in PIECES]
    for alphabet in SCRIPTS:
        examples.extend(map("".join, product(alphabet, repeat=4)))
    for text in examples:
        raw = text.encode()
        # Even a merge across a wrong split must be possible.
        words.update(raw[i:j] for i in range(len(raw)) for j in range(i+2, len(raw)+1))
    ordered = sorted(words)
    random.Random(253).shuffle(ordered)
    return {word: i for i, word in enumerate(sorted(ordered, key=len))}


def plain(text, table):
    parts = [bytes([byte]) for byte in text.encode()]
    while len(parts) > 1:
        rank, i = min((table.get(parts[i] + parts[i+1], len(table)), i) for i in range(len(parts)-1))
        if rank == len(table):
            break
        parts[i:i+2] = [parts[i] + parts[i+1]]
    return [table[part] for part in parts]


class Ranks(Folder):
    def setUp(self):
        super().setUp()
        self.table = ranks()
        self.base = len(self.table)
        self.model = self.folder / "tiktoken.model"
        with self.model.open("w") as out:
            for word, rank in reversed(self.table.items()):
                print(base64.b64encode(word).decode(), rank, file=out)
        original = source("kimi_vl")
        self.script = self.folder / "tokenization_moonshot.py"
        self.script.write_text("raise RuntimeError()\nclass Other:\n    pat_str = bad()\n" +
                               (original / self.script.name).read_text())
        self.settings = self.folder / "tokenizer_config.json"
        config = json.loads((original / self.settings.name).read_text())
        tokens = config["added_tokens_decoder"]
        first = min(map(int, tokens))
        config["added_tokens_decoder"] = {str(self.base + int(i) - first): t for i, t in tokens.items()}
        self.settings.write_text(json.dumps(config))

    def test_tokens(self):
        config = json.loads(self.settings.read_text())
        token = dict(content="<extra>", lstrip=True, rstrip=False, single_word=True, normalized=True, special=False)
        config["added_tokens_decoder"][str(self.base+50)] = token
        self.settings.write_text(json.dumps(config))
        with tokenizer_file(self.folder) as path:
            doc = json.loads(path.read_bytes())
            self.assertEqual(len(doc["added_tokens"]), 258)
            self.assertEqual(doc["added_tokens"][50], token | dict(id=self.base+50))
            self.assertIsNone(doc["normalizer"])
            split, byte = doc["pre_tokenizer"]["pretokenizers"]
            self.assertFalse(byte["add_prefix_space"] or byte["use_regex"])
            self.assertIn(r"\p{Han}", split["pattern"]["Regex"])
            vocab = doc["model"]["vocab"]
            pairs = doc["model"]["merges"]
            expected = sorted((vocab[word], vocab[word[:i]], vocab[word[i:]]) for word in vocab
                              for i in range(1, len(word)) if word[:i] in vocab and word[i:] in vocab)
            self.assertEqual([(vocab[a+b], vocab[a], vocab[b]) for a, b in pairs], expected)
        self.assertFalse(path.exists())
        read = metadata.Tokenizer(self.folder, self.base+256)
        self.assertEqual(read.ids["<|media_pad|>"], self.base+21)
        self.assertEqual(read.ids["[UNK]"], self.base+255)
        self.assertIn(f"<|reserved_token_{self.base+49}|>", read.markers)
        self.assertEqual(len(read.added), 256)

    def test_refusals_and_precedence(self):
        for expr in ("compute()", "'|'.join(['a', variable])", "f'{value}'", "b'abc'"):
            self.script.write_text(f"class TikTokenTokenizer:\n    pat_str = {expr}\n")
            with self.subTest(expr=expr), self.assertRaisesRegex(Refused, "pat_str"):
                metadata.Tokenizer(self.folder, self.base+256)
        self.settings.write_text(json.dumps(dict(tokenizer_class="QWenTokenizer")))
        with self.assertRaisesRegex(Refused, "QWenTokenizer"):
            metadata.Tokenizer(self.folder, self.base+256)
        old = self.folder / "tokenizer.json"
        old.write_text("{}")
        with tokenizer_file(self.folder) as path:
            self.assertEqual(path, old)

    def test_literals(self):
        self.script.write_text("class TikTokenTokenizer:\n    pat_str: str = 'a' + '|' + 'b'\n")
        with tokenizer_file(self.folder) as path:
            split, _ = json.loads(path.read_bytes())["pre_tokenizer"]["pretokenizers"]
            self.assertEqual(split["pattern"], {"Regex": "a|b"})
        self.script.write_text("class Wrong:\n    pat_str = 'a'\n")
        with self.assertRaisesRegex(Refused, "TikTokenTokenizer"):
            metadata.Tokenizer(self.folder, self.base+256)

    def test_bad_ranks(self):
        for line in ("!", "YQ== 0", "YQ== 999", "!! 1", "YQ== -1"):
            self.model.write_text(line)
            with self.subTest(line=line), self.assertRaisesRegex(Refused, "tiktoken.model"):
                metadata.Tokenizer(self.folder, self.base+256)

    def test_download(self):
        names = [self.model.name, self.script.name]
        files = [SimpleNamespace(rfilename=f, size=1) for f in names]
        info = SimpleNamespace(sha="revision", siblings=files, last_modified=None, card_data=None)
        with patch("huggingface_hub.HfApi.model_info", return_value=info), patch.object(find_model, "download") as fetch:
            for small in (find_model.SMALL, find_model.TEXT_FILES):
                find_model.ask_server("owner/name", small=small)
                self.assertTrue(set(names).issubset(fetch.call_args.args[2]))

    def test_local_inputs(self):
        from fast import choosing, plain_replies
        from tests.test_original import write_original

        write_original(self.folder, "llama")
        (self.folder / "tokenizer.json").unlink()
        plain = plain_replies.Plain(self.folder)
        files = {name for name, *_ in plain.about["source_files"]}
        self.assertTrue({self.model.name, self.script.name} <= files)
        choice = SimpleNamespace(source=find_model.Source(self.folder, "local"), a=SimpleNamespace(kv_cache=False),
                                 work=SimpleNamespace(sums=lambda files: None))
        paths = choosing.Choice.inputs(choice, "careful")
        self.assertTrue({self.model, self.script} <= set(paths))

    def test_runtime(self):
        import litert_lm as lm

        checkpoint(self.folder, "kimi_vl", vocab_size=self.base+256, bos_token_id=self.base, eos_token_id=self.base+1)
        (self.folder / "tokenizer.json").unlink()
        config = self.folder / "config.json"
        config.write_text(json.dumps(json.loads(config.read_text()) | dict(media_placeholder_token_id=self.base+21)))
        (self.folder / "generation_config.json").write_text(json.dumps(dict(bos_token_id=self.base, eos_token_id=self.base+1)))
        path = self.folder / "model.litertlm"
        code, result = run_model(self.folder, path, "--bits", 8, "--threads", 1, "--context", 256)
        self.assertEqual(code, 0, result)
        with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=str(self.folder)) as engine:
            self.assertEqual(engine.tokenize("<|media_pad|>"), [self.base+21])
            for parts in PIECES:
                text = "".join(parts)
                ids = [i for part in parts for i in plain(part, self.table)]
                self.assertEqual(engine.tokenize(text), ids, text)
                self.assertEqual(engine.detokenize(ids), text)
            rng = random.Random(479)
            for _ in range(10_000):
                text = "".join(rng.choices(rng.choice(SCRIPTS), k=rng.randrange(1, 21)))
                self.assertEqual(engine.tokenize(text), plain(text, self.table), text)
