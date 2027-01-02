"""Plain SentencePiece tokenizers for the Hugging Face section of a file."""
import base64
import json
import math
import re
import struct
from itertools import batched, chain

from google.protobuf.message import DecodeError

from . import internlm_words
from .check_text import _fields
from .errors import Refused

SPACE = "▁"
FLAGS = "single_word", "lstrip", "rstrip", "normalized", "special"


def fields(data):
    return {key: value for key, _, value in _fields(data)}


def read(data):
    pieces, trainer, normal = [], {}, {}
    for key, _, value in _fields(data):
        if key == 1:
            entry = fields(value)
            score, = struct.unpack("<f", entry.get(2, bytes(4)))
            word, kind = entry[1].decode(), entry.get(3, 1)
            if not word or not math.isfinite(score) or kind not in (1, 2, 3, 4, 5, 6):
                raise Refused("The SentencePiece model has an empty piece, an invalid score or an unsupported piece type.")
            pieces.append((word, score, kind))
        elif key == 2:
            trainer = fields(value)
        elif key == 3:
            normal = fields(value)
        elif key == 5 and value:
            raise Refused("The file cannot reproduce the SentencePiece denormalizer.")
    if trainer.get(3, 1) not in (1, 2):
        raise Refused("Only unigram and BPE SentencePiece models can be converted.")
    if trainer.get(24) or not normal.get(5, True):
        raise Refused("The tokenizer needs SentencePiece spaces before words, written as ▁.")
    unknown = [i for i, (_, _, kind) in enumerate(pieces) if kind == 2]
    if unknown != [trainer.get(40, 0)] or len({word for word, _, _ in pieces}) != len(pieces):
        raise Refused("The SentencePiece model needs distinct pieces and one unknown token at unk_id.")
    fallback = bool(trainer.get(35))
    expected = {f"<0x{i:02X}>" for i in range(256)} if fallback else set()
    if {w for w, _, k in pieces if k == 6} != expected:
        raise Refused("The byte pieces disagree with byte_fallback in the SentencePiece model.")
    return pieces, trainer, normal


def merges(pieces, ids):
    """SentencePiece ranks the resulting word, whichever pair made it."""
    pairs, level, uses = [], {}, {}
    unused = {word: score for word, score, kind in pieces if kind == 5}
    for word, score, kind in pieces:
        if kind == 1:
            for i in range(1, len(word)):
                left, right = word[:i], word[i:]
                if left in ids and right in ids:
                    if left in unused or right in unused or any(rank >= score and (piece.endswith(left) or piece.startswith(right))
                                                               for piece, rank in unused.items()):
                        raise Refused(f"An unused SentencePiece token can change the BPE merge for {word!r}.")
                    level.setdefault(score, {}).setdefault(word, []).append((left, right))
                    uses.setdefault(left, []).append((score, word, right, 1))
                    uses.setdefault(right, []).append((score, word, left, 0))
                    # At equal scores SentencePiece grows a run of spaces from the left.
                    first = ids[left] if word.strip(SPACE) else -len(left)
                    pairs.append((-score, first, ids[right], left, right))
    for score, words in level.items():
        if len(words) > 1 and "".join(words).strip(SPACE):
            same_order(score, words, uses)
    return [(left, right) for _, _, _, left, right in sorted(pairs)]


def same_order(score, words, uses):
    """Of two words with one score SentencePiece makes the left one first, the runtime one of them everywhere. The result is the same unless
    the two meet: one takes a piece that the other needs, at once or with a word of a higher score that grows out of it."""
    needs = {}  # the first tied word to take a piece on each side
    for word, cuts in words.items():
        taken, grown, seen = {(side, cut[side]) for cut in cuts for side in (0, 1)}, [word], {word}
        while grown:
            for rank, longer, partner, side in uses.get(grown.pop(), ()):
                if rank > score:
                    taken.add((side, partner))
                    if longer not in seen:
                        seen.add(longer)
                        grown.append(longer)
        for side, piece in taken:
            other = needs.get((1 - side, piece))
            if other and other != word:
                raise Refused(f"The runtime cannot give BPE merges for {other!r} and {word!r} the same score.")
            needs.setdefault((side, piece), word)


def model(pieces, ids, trainer):
    unknown, fallback = trainer.get(40, 0), bool(trainer.get(35))
    if trainer.get(3, 1) == 1:
        if fallback:
            for word, _, kind in pieces:
                if kind == 1 and re.search(r"<0(?:x[0-9A-F]{0,2})?\Z|<0x[0-9A-F]{2}>", word):
                    raise Refused(f"The byte split crosses the SentencePiece token {word!r}.")
        return dict(type="Unigram", vocab=[(word, score) for word, score, _ in pieces], unk_id=unknown, byte_fallback=fallback)
    return dict(type="BPE", vocab=ids, merges=merges(pieces, ids), unk_token=pieces[unknown][0], fuse_unk=True,
                byte_fallback=fallback, dropout=None, continuing_subword_prefix=None, end_of_word_suffix=None, ignore_merges=False)


def first_space(normal, settings):
    return settings.get("add_prefix_space", settings.get("add_dummy_prefix_space", normal.get(3, True)))


def spaces(normal, legacy, prefix, base, tokens):
    steps, before = [], None
    trim = normal.get(4, True)
    if table := normal.get(2):
        if normal.get(1) == b"nmt_nfkc":
            # The map reads CR and LF separately. Its discarded control keeps U+0344 from joining the previous letter.
            steps.extend([dict(type="Replace", pattern=dict(String="\r"), content=" "),
                          dict(type="Replace", pattern=dict(String="\u0344"), content="\x01\u0344")])
        if normal.get(1) in (b"nmt_nfkc", b"nfkc"):
            # Without this step the runtime leaves \u30AB\u3099 in two parts. With it, two marks of their own on one letter can join in another order than in SentencePiece.
            steps.append(dict(type="NFKC"))
        steps.append(dict(type="Precompiled", precompiled_charsmap=base64.b64encode(table).decode()))
    if trim:
        steps.extend([dict(type="Replace", pattern=dict(Regex=r"\A +|[ ▁]+\z"), content=""),
                      dict(type="Replace", pattern=dict(Regex=" {2,}"), content=" ")])
    if legacy or trim or table:
        if prefix:
            # Without trimming even a text that the table erases gets a prefix.
            steps.insert(len(steps) if trim else 0, dict(type="Prepend", prepend=" "))
        steps.append(dict(type="Replace", pattern=dict(String=" "), content=SPACE))
    else:
        if prefix:
            # Metaspace counts a leading space as the prefix. Supply one before splitting at added tokens.
            for token in tokens:
                if token["content"].startswith((" ", SPACE)) or token["lstrip"]:
                    raise Refused("The runtime cannot keep the SentencePiece prefix with these added token settings.")
                token["normalized"] = True
            steps.append(dict(type="Replace", pattern=dict(Regex=r"\A(?=[ ▁])"), content=SPACE))
        before = dict(type="Metaspace", replacement=SPACE, prepend_scheme="first" if prefix else "never", split=False)
    if base["type"] == "Unigram" and base["byte_fallback"]:
        # A byte name in the text must not match the whole reserved piece.
        split = dict(type="Split", pattern=dict(Regex=r"(?<=<)(?=0x[0-9A-F]{2}>)"), behavior="Isolated", invert=False)
        before = dict(type="Sequence", pretokenizers=[before, split]) if before else split
    after = [dict(type="Replace", pattern=dict(String=SPACE), content=" ")]
    if base["byte_fallback"]:
        after.append(dict(type="ByteFallback"))
    after.append(dict(type="Fuse"))
    if trim:
        after.append(dict(type="Replace", pattern=dict(Regex=r"\A +"), content=""))
    elif prefix:
        after.append(dict(type="Strip", content=" ", start=1, stop=0))
    return dict(normalizer=dict(type="Sequence", normalizers=steps) if steps else None, pre_tokenizer=before,
                decoder=dict(type="Sequence", decoders=after))


def added_tokens(pieces, ids, settings, added, count, unigram, apart=False):
    """With `apart` nothing but the text itself reaches a BPE model of SentencePiece. Then a user-defined piece, which never joins its neighbors, is an added token."""
    tokens = {}

    def add(item, number=None, special=False):
        entry = item if isinstance(item, dict) else dict(content=item)
        word = entry["content"]
        if not isinstance(word, str) or not word:
            raise Refused("An added token must have a nonempty name.")
        if number is None:
            number = ids.get(word, len(ids))
        if type(number) is not int or ids.setdefault(word, number) != number:
            raise Refused(f"The number of {word!r} disagrees with the SentencePiece vocabulary.")
        previous = tokens.get(word, {})
        flags = {key: entry.get(key, previous.get(key, False)) for key in FLAGS}
        if special:
            flags["special"] = True
        if any(type(x) is not bool for x in flags.values()):
            raise Refused(f"The flags of added token {word!r} must be true or false.")
        tokens[word] = dict(id=number, content=word, **flags)

    for i, (word, _, kind) in enumerate(pieces):
        if kind == 2 or i >= len(pieces) - count:
            add(word, i, True)
    for word, i in added.items():
        add(word, i)
    for i, entry in (settings.get("added_tokens_decoder") or {}).items():
        if not isinstance(entry, dict) or str(int(i)) != i:
            raise Refused("Each entry in added_tokens_decoder needs a decimal token number and its token settings.")
        add(entry, int(i))
    for key in ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"):
        if item := settings.get(key):
            add(item, special=True)
    extra = settings.get("additional_special_tokens") or []
    if not isinstance(extra, list):
        raise Refused("Give a list of tokens for additional_special_tokens.")
    for item in extra:
        add(item, special=True)
    for i, (word, _, kind) in enumerate(pieces):
        if kind == 4 and word not in tokens and apart and " " not in word:
            add(dict(content=word, normalized=True), i)  # in one search with all of its kind, in the text whose spaces are ▁ already
        elif kind == 4 and word not in tokens:
            raise Refused(f"The user-defined piece {word!r} is not an added token, so this kind of tokenizer.model cannot be converted exactly.")
        if kind == 5 and word in tokens:
            raise Refused(f"The tokenizer settings would make the unused SentencePiece token {word!r} readable.")
        if kind in (3, 5) and word not in tokens and (len(word) == 1 or unigram):
            raise Refused(f"The runtime could read the reserved SentencePiece token {word!r} as ordinary text.")
    return sorted(tokens.values(), key=lambda token: token["id"])


def processor(settings, special, ids, llama):
    start = settings.get("add_bos_token", llama)
    end = settings.get("add_eos_token", not llama)
    if not start and not end:
        return None
    markers = {}

    def mark(key, number):
        word = special[key]
        markers[word] = dict(id=word, ids=[ids[word]], tokens=[word])
        return dict(SpecialToken=dict(id=word, type_id=number))

    def part(letter, number):
        result = [mark("bos_token", number)] if start else []
        result.append(dict(Sequence=dict(id=letter, type_id=number)))
        if end:
            result.append(mark("eos_token", number))
        return result

    first = part("A", 0)
    return dict(type="TemplateProcessing", single=first, pair=first + part("B", int(llama)), special_tokens=markers)


def check(settings):
    name = settings.get("tokenizer_class")
    llama = name in ("LlamaTokenizer", "LlamaTokenizerFast")
    if name in internlm_words.CLASSES:
        internlm_words.check(settings)
        llama = True
    elif settings.get("auto_map") or not llama and name not in ("T5Tokenizer", "T5TokenizerFast"):
        raise Refused(f"The model has no tokenizer.json and {name!r} is not a plain Llama or T5 tokenizer.")
    for key in ("sp_model_kwargs", "do_lower_case", "strip_accents", "split_special_tokens", "extra_special_tokens",
                "spaces_between_special_tokens", "clean_up_tokenization_spaces"):
        if settings.get(key):
            raise Refused(f"The SentencePiece conversion cannot reproduce {key}.")
    for key in ("legacy", "add_prefix_space", "add_dummy_prefix_space", "add_bos_token", "add_eos_token"):
        if key in settings and type(settings[key]) is not bool and not (key == "legacy" and settings[key] is None):
            raise Refused(f"Give true or false for {key} in tokenizer_config.json.")
    prefix = settings.get("add_prefix_space")
    if prefix is not None and settings.get("add_dummy_prefix_space", prefix) != prefix:
        raise Refused("The settings add_prefix_space and add_dummy_prefix_space disagree.")
    if settings.get("keep_accents") is False:
        raise Refused("The SentencePiece conversion cannot remove accents.")
    return llama


def examples(data, table):
    yield from ("", " ", "  ", " a", "\ta", "\na", "a▁", "▁", "▁a", "a▁▁b", "a ▁ ",
                "👩‍💻 👨‍👩‍👧‍👦", "ｶﾞ", "ガ", "ガ", "ﾊﾟ パ パ", "日本語とＡＢＣ", "中文", "한국어", "مرحبا", "สวัสดี",
                "def f(x):\n    if x > 0:\n        return x + 1\n", "a<0x41>b")
    for space in (" ", "\t", "\n", "\r\n"):
        yield f"{space}a{space}{space}b{space}"
    for i in range(256):
        yield f"<0x{i:02X}>"
    if table:
        from sentencepiece import SentencePieceNormalizer

        for key, _ in SentencePieceNormalizer(model_proto=data).decompile():
            yield key
            yield f"a{key}b"


def compare(data, doc, table, prefix, marker_examples, texts_too=True):
    """Check piece numbers and decoded text against the configured SentencePiece model. A class that edits the decoded text itself is held to the numbers only."""
    from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2
    from tokenizers import Tokenizer

    reference = sentencepiece_model_pb2.ModelProto.FromString(data)
    reference.normalizer_spec.add_dummy_prefix = prefix
    reference.trainer_spec.unk_surface = reference.pieces[reference.trainer_spec.unk_id].piece
    original = SentencePieceProcessor(model_proto=reference.SerializeToString())
    converted = Tokenizer.from_str(json.dumps(doc, ensure_ascii=False))
    if hasattr(converted, "compile"):  # from version 1.0 on
        converted = converted.compile()
    special = {x["content"]: x["id"] for x in doc["added_tokens"] if x["special"]}
    for group in batched(chain(special, marker_examples, examples(data, table)), 4096):
        texts = list(group)
        wanted = original.encode(texts, num_threads=1)
        decoded = original.decode(wanted, num_threads=1)
        results = converted.encode_batch(texts, add_special_tokens=False)
        for text, ids, back, result in zip(texts, wanted, decoded, results, strict=True):
            if text in special:
                ids = [special[text]]
                back = text
            if result.ids != ids or texts_too and converted.decode(result.ids, skip_special_tokens=False) != back:
                raise Refused(f"The converted tokenizer disagrees with SentencePiece on {text!r}.")


def convert(path, settings, special, added, rows, notes=None):
    llama = check(settings)
    try:
        data = path.read_bytes()
        pieces, trainer, normal = read(data)
        intern = settings.get("tokenizer_class") in internlm_words.CLASSES
        if intern:
            normal = internlm_words.prepare(settings, pieces, trainer, normal, notes)
        count = settings.get("extra_ids", 0 if llama else 100)
        if type(count) is not int or not 0 <= count <= rows - len(pieces) or llama and count:
            raise Refused("The SentencePiece vocabulary and extra_ids do not fit the token table.")
        for key, field, default in (("unk_token", 40, 0), ("bos_token", 41, 1), ("eos_token", 42, 2), ("pad_token", 43, -1)):
            i = trainer.get(field, default)
            if 0 <= i < len(pieces) and pieces[i][2] != 4:
                special.setdefault(key, pieces[i][0])
        if special["unk_token"] != pieces[trainer.get(40, 0)][0]:
            raise Refused("The tokenizer and the SentencePiece model disagree on the unknown token.")
        pieces.extend((f"<extra_id_{i}>", 0., 3) for i in reversed(range(count)))
        ids = {word: i for i, (word, _, _) in enumerate(pieces)}
        vocab = ids.copy()
        own = {} if intern else settings
        apart = trainer.get(3, 1) == 2 and not (first_space(normal, own) or normal.get(4, True) or normal.get(2))
        tokens = added_tokens(pieces, ids, special | settings, added, count, trainer.get(3, 1) == 1, apart)
        base = model(pieces, vocab, trainer)
        legacy, prefix = own.get("legacy") is not False, first_space(normal, own)
        layout = spaces(normal, legacy, prefix, base, tokens)
        if intern:
            internlm_words.decoder(settings, layout["decoder"]["decoders"])
        doc = dict(version="1.0", truncation=None, padding=None, added_tokens=tokens, model=base,
                   post_processor=processor(settings, special, ids, llama), **layout)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, struct.error):
        raise Refused("The SentencePiece model or its tokenizer settings are damaged or incomplete.") from None
    try:
        marker_examples = (x for word, _, kind in pieces if kind == 4 and not legacy for x in (f"a{word}b", word.replace(SPACE, " ")))
        compare(data, doc, normal.get(2), prefix, marker_examples, not intern)
    except ImportError:
        raise Refused("Install sentencepiece and tokenizers to check the converted tokenizer.") from None
    except (RuntimeError, ValueError, TypeError, DecodeError) as e:
        raise Refused(f"The SentencePiece tokenizer could not be checked ({e}).") from None
    return doc
