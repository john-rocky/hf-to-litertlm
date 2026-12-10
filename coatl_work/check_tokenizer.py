"""Compare the written tokenizer.json with the author's Python tokenizer, text by text. Imports the pinned author's
tokenizer code, for this check only. Prints one line per text and exits 1 if any text named in --must differs."""
import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from verify_quality import QUESTIONS, SUFFIX  # noqa: E402

TEXTS = {
    "plain": "the cat sat on the mat",
    "title": "Tokyo is the capital of Japan.",
    "caps": "WARNING: DO NOT MIX THESE TWO",
    "short_caps": "DNA and RNA carry ATP in the US.",
    "mixed": "The mRNA of iPhone users at McDonald's",
    "digits": "17 + 25 = 42; 1234567 and 3.14159, 2026-12-10",
    "dna": "ATGGCATGCGTTACAGGTCAAGTCCGATTAGCATCGATCGACTAGCTAGCATCGACTAGCATCGACTAGC",
    "protein": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV",
    "spaces": "two  spaces,\ttab\nnew line   three",
    "quotes": 'What is the opposite of "hot"? (Answer: \'cold\')',
    "unicode": "Café naïve résumé Ångström — 東京 и Москва Ελλάδα",
    "emoji": "I like 🍣 and ☕!",
    "code": "def f(x):\n    return x**2  # square",
    "single": "I am a A B C test",
    "fullwidth": "ＡＢＣＤ Ｔｏｋｙｏ ｉＰｈｏｎｅ ＡＢＣ",
    "far_capitals": "ⰀⰁⰂⰃ Ⰰⰱⰲ ꙀꙁꙂ 𐐀𐐨𐐩𐐪 Ꞌ",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("tokenizer_json", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    author = AutoTokenizer.from_pretrained(a.snapshot, trust_remote_code=True, local_files_only=True)
    ours = Tokenizer.from_file(str(a.tokenizer_json))
    texts = dict(TEXTS)
    for label, q, _ in QUESTIONS:
        texts[f"q:{label}"] = q + SUFFIX
    for label, q, _ in QUESTIONS:
        chat = [{"role": "user", "content": q + SUFFIX}]
        for thinking in (True, False):
            texts[f"render:{label}:{thinking}"] = author.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    rows, must_fail = [], []
    for name, text in texts.items():
        if name.startswith("render:"):
            label, thinking = name.split(":")[1], name.split(":")[2] == "True"
            want = author.apply_chat_template([{"role": "user", "content": dict(
                (lb, q) for lb, q, _ in QUESTIONS)[label] + SUFFIX}], add_generation_prompt=True,
                enable_thinking=thinking)[1:]  # without the BOS the runtime adds
        else:
            want = author.encode(text, add_special_tokens=False)
        got = ours.encode(text, add_special_tokens=False).ids
        same = got == want
        first = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
        dec_author = author.decode(want)
        dec_ours = ours.decode(got, skip_special_tokens=False)
        rows.append(dict(name=name, same_ids=same, n_author=len(want), n_ours=len(got), first_diff=None if same else first,
                         author_tokens=None if same else author.convert_ids_to_tokens(want[max(0, first - 3):first + 5]),
                         our_tokens=None if same else [ours.id_to_token(i) for i in got[max(0, first - 3):first + 5]],
                         decoded_author=dec_author if not name.startswith("render:") else None,
                         decoded_ours=dec_ours if not name.startswith("render:") else None))
        print(f"{'SAME' if same else 'DIFF'} {name}: {len(got)} vs {len(want)} ids" + ("" if same else f", first at {first}"))
        if not same and (name.startswith("q:") or name.startswith("render:")):
            must_fail.append(name)
    if a.out:
        a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n")
    same = sum(r["same_ids"] for r in rows)
    print(f"{same}/{len(rows)} texts give the author's ids; test prompts and renders differing: {len(must_fail)}")
    sys.exit(1 if must_fail else 0)


if __name__ == "__main__":
    main()
