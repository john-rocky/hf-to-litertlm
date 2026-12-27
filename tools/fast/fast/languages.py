"""The languages that a model's card names. A file whose rounding followed a text can get worse in a language that the text lacks; `read` and `compare` show it.

What the text lacks is seen by its letters alone. So languages that share a script are not told apart: Russian text counts for Ukrainian as well."""
import re
import unicodedata
from collections import Counter
from pathlib import Path

# How the Unicode names of a language's letters begin. Languages with Latin letters are left out, because their letters do not tell them apart.
LETTERS = {code: word for word, codes in {
    "ARABIC": "ar fa ps ur", "ARMENIAN": "hy", "BENGALI": "as bn", "CJK": "yue zh", "CYRILLIC": "be bg kk ky mk mn ru sr tg uk", "DEVANAGARI": "hi mr ne sa",
    "ETHIOPIC": "am ti", "GEORGIAN": "ka", "GREEK": "el", "GUJARATI": "gu", "GURMUKHI": "pa", "HANGUL": "ko", "HEBREW": "he yi", "HIRAGANA": "ja", "KANNADA": "kn",
    "KHMER": "km", "LAO": "lo", "MALAYALAM": "ml", "MYANMAR": "my", "ORIYA": "or", "SINHALA": "si", "TAMIL": "ta", "TELUGU": "te", "THAI": "th", "TIBETAN": "bo",
}.items() for code in codes.split()}  # fmt: skip
FEW = 500  # letters; a talk or two


def of_a_card(language):
    """What a card says behind `language:`, as a list of short codes: pt for pt-BR. Words that are no code, such as multilingual, are left out."""
    found = [language] if isinstance(language, str) else language if isinstance(language, list) else []
    codes = (re.fullmatch(r"([a-z]{2,3})([-_].*)?", x.strip().lower()) for x in found if isinstance(x, str))
    return list(dict.fromkeys(m[1] for m in codes if m))


def of_a_folder(folder):
    """The same from a README.md that lies beside the model."""
    try:
        from huggingface_hub.repocard import metadata_load

        return of_a_card((metadata_load(Path(folder) / "README.md") or {}).get("language"))
    except Exception:  # no such file, no such package, or a card that can not be read: then nothing is said about languages
        return []


def lacking(languages, talks):
    """The languages whose script the talks hardly hold. [[question, answer]]"""
    seen = Counter(unicodedata.name(x, "?").partition(" ")[0] for talk in talks for text in talk for x in text if x > "\x7f" and x.isalpha())
    return [x for x in languages if x in LETTERS and seen[LETTERS[x]] < FEW]


def warning(missing):
    these = " and ".join(filter(None, (", ".join(missing[:-1]), missing[-1])))
    return (f"The model's card names {these}, and the text that is read has fewer than {FEW} letters of {'its script' if len(missing) == 1 else 'each of their scripts'}. A file can get "
            "worse in a language that its text lacks. Give a text with such talks (--text FILE, a JSON list of [question, answer]), or at least read the file as the last lines say. "
            "This counts letters alone; languages with Latin letters are not looked at.")


def kinds(languages):
    """(the names for `pieces --kinds`, whether the card named any of them): the languages that the command has a text for, or English, and then prose and code."""
    from .pieces import sources

    known = {"en", *(x.partition("_")[0] for x in sources()["wmt24pp"]["languages"])}
    named = [x for x in languages if x in known]
    return [*(named or ["en"]), "novel", "python", "c"], bool(named)
