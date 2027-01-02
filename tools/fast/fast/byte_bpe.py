"""Rebuild a byte-level tokenizer in temporary storage so every reader sees the same file."""
import ast
import base64
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .errors import Refused, Unusable
from .find_model import BYTE_BPE, SENTENCE_PIECE, rank_files
from .read_hf import read_json

SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
BYTE = dict(type="ByteLevel", add_prefix_space=True, trim_offsets=True, use_regex=True)
FLAGS = "single_word", "lstrip", "rstrip", "normalized", "special"


def tokenizer_code(source):
    code = source.get("auto_map")
    if isinstance(code, dict):
        code = code.get("AutoTokenizer")
    # The library prefers the fast class in the second slot.
    return next((name for name in reversed(code) if name), None) if isinstance(code, list) else code


def family(config, settings):
    for source in (config, settings):
        if tokenizer_code(source):
            raise Refused("AutoTokenizer names custom code, so save tokenizer.json with the transformers library.")
    name = settings.get("tokenizer_class") or config.get("tokenizer_class")
    kind = config.get("model_type")
    if name:
        for cls in ("GPT2Tokenizer", "Qwen2Tokenizer"):
            if name in (cls, cls + "Fast"):
                return cls == "Qwen2Tokenizer"
    # Without a class name the split files cannot tell us whether digits were split separately.
    elif kind in ("gpt2", "gpt_bigcode", "gpt_neo"):
        return False
    elif kind in ("qwen2", "qwen2_moe", "qwen2_vl", "qwen2_5_vl", "qwen2_audio", "qwen3", "qwen3_moe", "qwen3_vl",
                  "qwen3_vl_moe", "qwen3_next", "qwen3_5", "qwen3_5_moe", "qwen3_vl_text", "qwen3_5_text", "qwen3_5_moe_text"):
        return True
    raise Refused(f"To use {name or kind or 'an unknown tokenizer'}, save tokenizer.json with the transformers library.")


def defaults_of(folder, config, settings):
    """Which class's default words hold: Qwen2's (True), GPT-2's (False) or, with tiktoken ranks, none."""
    return None if (folder / "tiktoken.model").is_file() else family(config, settings)


def content(token):
    return token["content"] if isinstance(token, dict) else token


def special_tokens(qwen, settings, legacy):
    """The decoder replaces both legacy files. Null disables a class default. Only the library's two classes have defaults."""
    keys = "bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"
    words = () if qwen is None else ("pad_token" if qwen else "bos_token", "eos_token", "unk_token")
    defaults = dict.fromkeys(words, "<|endoftext|>")
    custom = {k: v for k, v in settings.items() if k.endswith("_token") and k not in keys and isinstance(v, str)}
    if "added_tokens_decoder" in settings:
        legacy = {}
    extra = []
    for source in (settings, legacy):
        more = source.get("extra_special_tokens") or (None if extra else source.get("additional_special_tokens"))
        if more is None:
            continue
        if isinstance(more, dict):
            custom.update(more)
        elif isinstance(more, list):
            extra.extend(more)
        else:
            raise Refused("Give extra_special_tokens as a list of words or a mapping of names to words.")
    custom = custom or settings.get("model_specific_special_tokens") or {}
    settings = settings | legacy
    # The library recognizes serialized AddedToken values after collecting the explicit names.
    decoded = {k: v for k, v in settings.items() if k.endswith("_token") and k not in keys
               and (k in legacy and isinstance(v, (str, dict)) or isinstance(v, dict) and v.get("__type") == "AddedToken")}
    custom = decoded | custom
    named = {k: settings.get(k, defaults.get(k)) for k in keys} | custom
    return {k: v for k, v in named.items() if v is not None}, extra


def additions(vocab, settings, numbers, named, extra, qwen):
    """The library numbers decoder entries first, then named tokens, then extras."""
    if "added_tokens_decoder" in settings:
        numbers = {}
    # A legacy token number supplies its own spacing flags before the named tokens are added.
    details = {content(t): {"special": True} for t in (*named.values(), *extra) if content(t) in numbers}
    for i, token in (settings.get("added_tokens_decoder") or {}).items():
        word = token["content"]
        if numbers.setdefault(word, int(i)) != int(i):
            raise Refused(f"The settings give {word!r} two different token numbers.")
        details[word] = dict(token)
    for token in named.values():
        word = content(token)
        details.setdefault(word, dict(token) if isinstance(token, dict) else {})["special"] = True
    for token in extra:
        flags = dict(token) if isinstance(token, dict) else {}
        flags.setdefault("special", True)
        details.setdefault(content(token), flags)
    if qwen:
        # Qwen registers all special words again with the default spacing flags.
        for token in (*named.values(), *extra):
            details[content(token)] = {"special": True}
    if any(type(i) is not int or i < 0 for i in numbers.values()) or len(set(numbers.values())) != len(numbers):
        raise Refused("Check the token numbers in added_tokens.json and tokenizer_config.json.")
    added, ids = [], dict(vocab)
    for word in dict.fromkeys([*sorted(numbers, key=numbers.get), *details]):
        if not isinstance(word, str) or not word:
            raise ValueError
        if word in numbers and (numbers[word] > len(ids) or word in vocab and numbers[word] != vocab[word]):
            raise Refused(f"Check the number of {word!r} in the tokenizer settings against vocab.json.")
        flags = details.get(word, {})
        defaults = dict(normalized=not flags.get("special", False))
        values = {k: flags.get(k, defaults.get(k, False)) for k in FLAGS}
        if not all(type(v) is bool for v in values.values()):
            raise ValueError
        added.append(dict(id=ids.setdefault(word, len(ids)), content=word, **values))
    return sorted(added, key=lambda x: x["id"]), ids


def processor(settings, named, ids):
    special = {}

    def sequence(name, i):
        parts = [dict(Sequence=dict(id=name, type_id=i))]
        for key in ("bos_token", "eos_token"):
            word = content(named.get(key))
            if settings.get("add_" + key) and word is not None:
                parts.insert(0 if key == "bos_token" else len(parts), dict(SpecialToken=dict(id=word, type_id=i)))
                special[word] = dict(id=word, ids=[ids[word]], tokens=[word])
        return parts

    a, b = sequence("A", 0), sequence("B", 1)
    return dict(type="TemplateProcessing", single=a, pair=a + b, special_tokens=special)


def literal(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left) + literal(node.right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
            and not node.keywords and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple))):
        return literal(node.func.value).join(literal(item) for item in node.args[0].elts)
    raise Refused("Write pat_str with string literals, addition or a literal separator joining a list of strings.")


def pattern(folder, settings):
    name = settings.get("tokenizer_class")
    if name != "TikTokenTokenizer":
        raise Refused(f"Cannot convert tiktoken.model for {name or 'an unknown tokenizer'} without tokenizer.json.")
    if settings.get("add_prefix_space"):
        raise Refused(f"Turn off add_prefix_space for {name}.")
    # Only the named class defines the split. Never load checkpoint code.
    classes, files = [], rank_files(folder)[1:]
    module = str(tokenizer_code(settings)).split("--")[-1].split(".")[0] + ".py"
    for file in [module] if module in files else files:
        try:
            tree = ast.parse((folder / file).read_text(encoding="utf-8-sig"))
        except (SyntaxError, ValueError):
            continue
        classes.extend(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    if len(classes) != 1:
        raise Refused(f"Give one Python file defining {name} and its pat_str beside tiktoken.model.")
    values = []
    for node in classes[0].body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id == "num_reserved_special_tokens":
                if not isinstance(node.value, ast.Constant) or node.value.value != 256 or isinstance(node, ast.AugAssign):
                    raise Refused(f"Check num_reserved_special_tokens in {name}.")
            if target.id == "pat_str":
                if isinstance(node, ast.AugAssign):
                    raise Refused("Give pat_str as one constant string expression.")
                values.append(literal(node.value))
    if len(values) != 1 or not values[0]:
        raise Refused(f"Give one nonempty literal pat_str in {name}.")
    return values[0]


def ranked(folder):
    ranks = {}
    with (folder / "tiktoken.model").open("rb") as lines:
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                encoded, number = line.split()
                word = base64.b64decode(encoded, validate=True)
                if not word or word in ranks or not number.isdigit():
                    raise ValueError
                ranks[word] = int(number)
            except ValueError:
                raise Refused(f"Check the bytes and rank on line {i} of tiktoken.model.") from None
    if set(ranks.values()) != set(range(len(ranks))) or any(bytes([i]) not in ranks for i in range(256)):
        raise Refused("Give every byte a token and number the words of tiktoken.model from zero without gaps.")

    # ByteLevel maps spaces and other invisible bytes above the Latin-1 range.
    alphabet = list(map(chr, range(256)))
    for i, byte in enumerate((*range(33), *range(127, 161), 173)):
        alphabet[byte] = chr(256 + i)
    words = sorted(ranks, key=ranks.get)
    names = ["".join(alphabet[b] for b in word) for word in words]
    merges = []
    for word in words:
        splits = ((word[:i], word[i:]) for i in range(1, len(word)))
        pairs = sorted((ranks[a], ranks[b]) for a, b in splits if a in ranks and b in ranks)
        merges.extend([names[a], names[b]] for a, b in pairs)
    return {name: rank for rank, name in enumerate(names)}, merges


def reserved(settings, start):
    given = settings.get("added_tokens_decoder") or {}
    # The class reserves two more IDs after the usual 256. The embedding table may end earlier.
    tokens = {str(i): dict(content=f"<|reserved_token_{i}|>", special=True)
              for i in range(start, start + 256 + 2)}
    if given.keys() - tokens.keys():
        raise Refused("Check added_tokens_decoder against the reserved numbers after tiktoken.model.")
    for i, token in given.items():
        tokens[i] = dict(special=True) | token
    return settings | dict(added_tokens_decoder=tokens)


def split_files(folder, settings, config):
    qwen = family(config, settings)
    for key in ("add_bos_token", "add_eos_token", "add_prefix_space"):
        if type(settings.get(key, False)) is not bool and not (qwen and key == "add_prefix_space" and settings[key] is None):
            raise Refused(f"Use true or false for {key} in tokenizer_config.json.")
    if settings.get("split_special_tokens"):
        raise Refused("The runtime cannot split special tokens, so use a tokenizer with split_special_tokens disabled.")
    for key in ("vocab", "merges", "tokenizer_object", "tokenizer_truncation", "tokenizer_padding", "gguf_file"):
        if settings.get(key) is not None:
            raise Refused(f"Cannot apply {key} when building a tokenizer from vocab.json and merges.txt.")
    if settings.get("clean_up_tokenization_spaces") and settings.get("clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"):
        raise Refused("The runtime cannot apply clean_up_tokenization_spaces to BPE text.")
    vocab = read_json(folder, "vocab.json")
    if not vocab or any(type(i) is not int for i in vocab.values()) or set(vocab.values()) != set(range(len(vocab))):
        raise Refused("The numbers in vocab.json must run from zero to the last word without gaps.")
    merges = []
    with (folder / "merges.txt").open(encoding="utf-8-sig") as lines:
        for i, line in enumerate(lines, 1):
            if not line.strip() or i == 1 and line.startswith("#version:"):
                continue
            pair = line.split()
            if len(pair) != 2 or any(w not in vocab for w in (*pair, "".join(pair))):
                raise Refused(f"Check line {i} of merges.txt against vocab.json. Both words and their combination must be in the vocabulary.")
            merges.append(pair)
    return vocab, merges, qwen


def build(folder):
    def optional(name):
        return read_json(folder, name) if (folder / name).is_file() else {}

    settings = optional("tokenizer_config.json")
    tik = (folder / "tiktoken.model").is_file()
    if tik:
        split, qwen = pattern(folder, settings), None
        vocab, merges = ranked(folder)
        settings = reserved(settings, len(vocab))
    else:
        vocab, merges, qwen = split_files(folder, settings, optional("config.json"))
        split = SPLIT if qwen else None
    named, extra = special_tokens(qwen, settings, optional("special_tokens_map.json"))
    added, ids = additions(vocab, settings, optional("added_tokens.json"), named, extra, qwen)
    if tik and len(added) != len(settings["added_tokens_decoder"]):
        raise Refused("List every special token in added_tokens_decoder for tiktoken.model.")
    pre = BYTE | dict(add_prefix_space=bool(settings.get("add_prefix_space")), use_regex=not split)
    if split:
        split = dict(type="Split", pattern=dict(Regex=split), behavior="Isolated", invert=False)
        pre = dict(type="Sequence", pretokenizers=[split, pre])
    # tiktoken looks a whole piece up in the ranks before it joins anything.
    model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="", end_of_word_suffix="",
                 fuse_unk=False, byte_fallback=False, ignore_merges=tik, vocab=vocab, merges=merges)
    return dict(version="1.0", truncation=None, padding=None, added_tokens=added, normalizer=dict(type="NFC") if qwen else None,
                pre_tokenizer=pre, post_processor=processor(settings, named, ids), decoder=BYTE, model=model)


@contextmanager
def tokenizer_file(folder):
    """Prefer the original formats, including SentencePiece. Never add a file to a snapshot."""
    path = folder / "tokenizer.json"
    tik = (folder / "tiktoken.model").is_file()
    if path.is_file() and (folder / "tokenizer_config.json").is_file():
        settings = read_json(folder, "tokenizer_config.json")
        if settings.get("tokenizer_class") in ("GPT2Tokenizer", "GPT2TokenizerFast") and settings.get("add_prefix_space") is not None:
            pre = read_json(folder, path.name).get("pre_tokenizer") or {}
            for step in pre.get("pretokenizers", [pre]):
                if step.get("type") == "ByteLevel" and step.get("add_prefix_space", True) is not settings["add_prefix_space"]:
                    raise Refused("Match add_prefix_space in tokenizer_config.json and the ByteLevel step in tokenizer.json.")
    if path.is_file() or any((folder / f).is_file() for f in SENTENCE_PIECE) or not (tik or all((folder / f).is_file() for f in BYTE_BPE)):
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="fast-bpe-") as work:
        path = Path(work) / path.name
        try:
            path.write_text(json.dumps(build(folder), ensure_ascii=False), encoding="utf-8")
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError) as error:
            source = "tiktoken.model" if tik else "vocab.json, merges.txt"
            raise Unusable(f"Cannot build tokenizer.json from {source} and the tokenizer settings ({error}).") from None
        yield path
