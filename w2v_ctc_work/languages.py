"""Fixed FLEURS selection, independent of model outputs."""
import regex

PREFERRED = ["en_us", "sw_ke", "hu_hu", "tr_tr", "vi_vn", "id_id"]
# FLEURS writing systems, including secondary scripts from CLDR languageData.
# Unicode Script also covers letters such as halfwidth katakana.
SCRIPTS = {
    "am": {"Ethiopic"}, "ar": {"Arabic", "Syriac"}, "as": {"Bengali"}, "az": {"Latin", "Cyrillic", "Arabic"},
    "be": {"Cyrillic"}, "bg": {"Cyrillic"}, "bn": {"Bengali"}, "bs": {"Latin", "Cyrillic"},
    "ckb": {"Arabic"}, "cmn": {"Han", "Bopomofo"}, "el": {"Greek"}, "fa": {"Arabic"},
    "de": {"Latin", "Runic"}, "en": {"Latin", "Shavian", "Deseret"}, "fr": {"Latin", "Duployan"},
    "ff": {"Latin", "Adlam", "Arabic"}, "fil": {"Latin", "Tagalog"}, "gu": {"Gujarati"},
    "ha": {"Latin", "Arabic"}, "he": {"Hebrew"}, "hi": {"Devanagari", "Latin", "Mahajani"},
    "hy": {"Armenian"}, "id": {"Latin", "Arabic"}, "ja": {"Han", "Katakana", "Hiragana"},
    "jv": {"Latin", "Javanese", "Arabic"}, "ka": {"Georgian"}, "kk": {"Cyrillic", "Arabic", "Latin"},
    "km": {"Khmer"}, "kn": {"Kannada"}, "ko": {"Hangul", "Han"}, "ky": {"Cyrillic", "Arabic", "Latin"},
    "lo": {"Lao"}, "mk": {"Cyrillic"}, "ml": {"Malayalam"}, "mn": {"Cyrillic", "Mongolian", "Phags_Pa"},
    "mr": {"Devanagari", "Modi"}, "ms": {"Latin", "Arabic"}, "my": {"Myanmar"}, "ne": {"Devanagari"},
    "om": {"Latin", "Ethiopic"}, "or": {"Oriya"}, "pa": {"Gurmukhi", "Arabic"}, "ps": {"Arabic"},
    "ro": {"Latin", "Cyrillic"}, "ru": {"Cyrillic"}, "sd": {"Arabic", "Devanagari", "Khojki", "Khudawadi"},
    "so": {"Latin", "Arabic", "Osmanya"}, "sr": {"Cyrillic", "Latin"}, "sw": {"Latin", "Arabic"},
    "ta": {"Tamil"}, "te": {"Telugu"}, "tg": {"Cyrillic", "Arabic", "Latin"}, "th": {"Thai"},
    "tr": {"Latin", "Arabic"}, "uk": {"Cyrillic"}, "ur": {"Arabic"}, "uz": {"Latin", "Cyrillic", "Arabic"},
    "vi": {"Latin", "Han"}, "wo": {"Latin", "Arabic"}, "yue": {"Han"},
}


def languages(card, pins, vocab):
    codes = (card or {}).get("language")
    if codes is None:
        codes = []
    codes = [codes] if isinstance(codes, str) else codes
    if not isinstance(codes, list):
        raise ValueError(f"invalid card language {codes!r}")
    names = list(pins["sha256"])
    candidates = []
    for code in codes:
        if not isinstance(code, str):
            raise ValueError(f"invalid card language {code!r}")
        key = code.lower().replace("-", "_")
        if key == "multilingual":
            continue
        alias = pins["aliases"].get(key, key)
        lang = next((s for s in names if s == alias or s.split("_")[0] == alias), None)
        if lang is None:
            raise ValueError(f"unrecognized FLEURS language {code!r}")
        if lang not in candidates:
            candidates.append(lang)
    # No language metadata means a multilingual probe on the same six scripts/regions.
    candidates = candidates or PREFERRED
    letters = "".join(c for c in vocab if len(c) == 1 and c.isalpha())
    dropped = []
    for lang in candidates:
        scripts = SCRIPTS.get(lang.split("_")[0], {"Latin"})
        if not any(regex.search(rf"\p{{Script={script}}}", letters) for script in scripts):
            dropped.append(lang)
    chosen = [k for k in dict.fromkeys(PREFERRED + candidates) if k in candidates and k not in dropped][:6]
    return chosen, dropped
