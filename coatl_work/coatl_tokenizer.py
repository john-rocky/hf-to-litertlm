"""Write a tokenizer.json for Coatl-1 from the repo's vocabulary.json, without importing the author's Python.

The author's tokenizer marks case and word boundaries before BPE: each alphabetic run is wrapped in U+FDD0 (begin)
and U+FDD1 (end), lowercased behind U+FDD2 (a run of four or more capitals) or U+FDD3 (a capital followed by small
letters), and a single space between two runs is dropped. Digit runs split into groups of three from the left. The
other characters outside the 193-character BPE alphabet fall back to UTF-8 bytes.

This file expresses that with regex normalizers (Oniguruma lookaround, which LiteRT-LM's tokenizers build enables),
a Split pre-tokenizer and the author's BPE merges. Two approximations, both checked by check_tokenizer.py:
  * a run that keeps its capitals (mixed case such as "mRNA", or two or three capitals such as "DNA") keeps them only
    within its first KEEP_SPAN letters; later capitals in such a run are lowercased;
  * letters whose lowercase form changes the UTF-8 length or does not map back are treated like other letters.
Decoding follows the author's: a word that starts right after another word's end gets one space, a U+FDD3 marker
capitalizes the next letter, and the markers are dropped. A run behind U+FDD2 stays in small letters (no decoder of
tokenizers can raise the case of a whole run). LiteRT-LM (0.18.0 and later) decodes each step together with up to
eight earlier tokens, so a step that starts a word sees the end of the word before it.
"""
import argparse
import json
import sys
from pathlib import Path

BOW, EOW, CAPS, SHIFT = "﷐", "﷑", "﷒", "﷓"
KEEP, PROTECT = "﷔", "﷕"   # working marks, removed before the pre-tokenizer
SPECIALS = ["<|bos|>", "<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|constrain|>", "<|return|>"]
DIGITS = [str(v) for v in range(10)] + [f"{v:02d}" for v in range(100)] + [f"{v:03d}" for v in range(1000)]
BYTES = [f"<0x{v:02X}>" for v in range(256)]
KEEP_SPAN = 24
STRIP = "[\x01-\x08\x0b-\x1f\x7f\x80-\x9f]"
FUNNY_SPACE = "[\xa0  -     　]"
LETTER = r"\p{Letter}"
NOT_LETTER = r"(?!\p{Letter})"


def upper_letters():
    """Capitals the normalizer restores after Lowercase in a run that keeps its case."""
    out = []
    for cp in range(0x41, sys.maxunicode + 1):
        c = chr(cp)
        low = c.lower()
        if c.isupper() and len(low) == 1 and low != c and low.upper() == c:
            out.append(c)
    return out


def regex(pattern):
    return {"Regex": pattern}


def replace(pattern, content, is_regex=True):
    return {"type": "Replace", "pattern": regex(pattern) if is_regex else {"String": pattern}, "content": content}


def escape_class(chars):
    special = set("\\]^-[&")
    return "".join("\\" + c if c in special else c for c in chars)


def build(vocab_path):
    data = json.loads(Path(vocab_path).read_text())
    if data.get("version") != 1:
        raise ValueError(f"unsupported vocabulary version {data.get('version')!r}")
    pieces, merges = data["pieces"], data["merges"]
    head = BYTES + DIGITS + [BOW, EOW, CAPS, SHIFT] + SPECIALS
    if len(head) + len(pieces) != data["total_vocab_size"]:
        raise ValueError("vocabulary size differs from the layout bytes + digits + markers + specials + pieces")
    special_base = len(BYTES) + len(DIGITS) + 4
    vocab = {}
    for i, token in enumerate(head + pieces):
        # The author's lookup keeps the last id of a repeated string: BOW and EOW are also pieces. The specials stay
        # in the model vocabulary too, or tokenizers gives the added tokens new ids past the end.
        vocab[token] = i
    unused = [i for i, t in enumerate(head) if vocab.get(t) != i]
    for i in unused:  # never produced by the author's encoder
        vocab[f"<coatl_unused_{i}>"] = i
    alphabet = sorted(p for p in pieces if len(p) == 1)
    digit_merges = [[a, b] for a in "0123456789" for b in "0123456789"]
    digit_merges += [[a + b, c] for a in "0123456789" for b in "0123456789" for c in "0123456789"]
    digit_merges += [[a, b + c] for a in "0123456789" for b in "0123456789" for c in "0123456789"]

    letters = upper_letters()
    keep_behind = "|".join(f"{KEEP}{BOW}" + (f"{LETTER}{{{n}}}" if n else "") for n in range(KEEP_SPAN))
    normalizers = [
        {"type": "NFC"},
        replace(f"[{BOW}{EOW}{CAPS}{SHIFT}]", "�"),
        replace(STRIP, ""),
        replace(FUNNY_SPACE, " "),
        # four or more letters, none small, at least one capital
        replace(rf"(?<!\p{{Letter}})(?=[\p{{Letter}}&&[^\p{{Lowercase_Letter}}\p{{Titlecase_Letter}}]]{{4,}}{NOT_LETTER})(?=[\p{{Other_Letter}}\p{{Modifier_Letter}}]*\p{{Uppercase_Letter}})", CAPS),
        # a capital, then no capital
        replace(rf"(?<!\p{{Letter}})(?=\p{{Uppercase_Letter}}[\p{{Letter}}&&[^\p{{Uppercase_Letter}}\p{{Titlecase_Letter}}]]*{NOT_LETTER})", SHIFT),
        # any other run with a capital keeps its case
        replace(rf"(?<![\p{{Letter}}{CAPS}{SHIFT}])(?=\p{{Letter}}*[\p{{Uppercase_Letter}}\p{{Titlecase_Letter}}])", KEEP),
        replace(rf"(?<!\p{{Letter}})(?=\p{{Letter}})", BOW),
        replace(rf"(?<=\p{{Letter}})(?!\p{{Letter}})", EOW),
        replace(rf"(?<={keep_behind})(?=[\p{{Uppercase_Letter}}\p{{Titlecase_Letter}}])", PROTECT),
    ]
    # tokenizers' Lowercase normalizer panics on a string that a zero-width Replace has grown (0.22.2), so each
    # capital that no PROTECT mark precedes is replaced by its small letter
    normalizers += [replace(f"(?<!{PROTECT}){c}", c.lower()) for c in letters]
    normalizers += [
        replace(f"[{KEEP}{PROTECT}]", ""),
        replace(rf"(?<={EOW}) (?=[{CAPS}{SHIFT}]*{BOW})", ""),
    ]
    split = f"[{CAPS}{SHIFT}]|[0-9]{{1,3}}|[{escape_class(alphabet)}]+|[\\s\\S]"
    decoders = [{"type": "ByteFallback"}, {"type": "Fuse"}]
    decoders += [replace(SHIFT + BOW + c.lower(), BOW + c, is_regex=False) for c in letters]
    decoders += [replace(f"{EOW}[{CAPS}{SHIFT}]*{BOW}", " "), replace(f"[{BOW}{EOW}{CAPS}{SHIFT}]", "")]
    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": special_base + i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False, "special": True} for i, s in enumerate(SPECIALS)],
        "normalizer": {"type": "Sequence", "normalizers": normalizers},
        "pre_tokenizer": {"type": "Split", "pattern": regex(split), "behavior": "Isolated", "invert": False},
        "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": decoders},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": True, "ignore_merges": False,
                  "vocab": vocab, "merges": [list(m) for m in merges] + digit_merges},
    }
    return tok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("vocabulary", type=Path, help="the repo's vocabulary.json")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.write_text(json.dumps(build(a.vocabulary), ensure_ascii=False) + "\n")
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
