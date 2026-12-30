"""Offline scorer for one decoded facts.jsonl row and a short reply."""
import datetime
import re
import unicodedata
from decimal import Decimal
from functools import cache, lru_cache


def _norm(text):
    text = unicodedata.normalize("NFKC", text.replace("№", "#"))
    text = "".join("-" if unicodedata.category(c) == "Pd" or c == "−"
                   else str(unicodedata.decimal(c)) if c.isdecimal()
                   else c for c in text)
    return re.sub(r"[ـً-ٰٟ]", "", text.replace("’", "'").replace("٫", "."))


ORDINALS = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
            "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
            "nineteenth twentieth").split()
ORDINALS = {word: f"{i}" + {1: "st", 2: "nd", 3: "rd"}.get(i, "th") for i, word in enumerate(ORDINALS, 1)}
SMALL_BY_LANGUAGE = {
    "en": "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen",
    "es": "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte",
    "fr": "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf vingt",
    "pt": "zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis dezessete dezoito dezenove vinte",
    "it": "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici sedici diciassette diciotto diciannove venti",
    "de": "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn zwanzig",
    "ru": ("ноль один два три четыре пять шесть семь восемь девять десять "
           "одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать"),
    "ar": "صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة عشرة أحد-عشر اثنا-عشر ثلاثة-عشر أربعة-عشر خمسة-عشر ستة-عشر سبعة-عشر ثمانية-عشر تسعة-عشر عشرون",
}
TENS_BY_LANGUAGE = {
    "en": "twenty thirty forty fifty sixty seventy eighty ninety",
    "de": "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig",
    "fr": "vingt trente quarante cinquante soixante",
    "es": "veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa",
    "pt": "vinte trinta quarenta cinquenta sessenta setenta oitenta noventa",
    "it": "venti trenta quaranta cinquanta sessanta settanta ottanta novanta",
    "ru": "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто",
}
MULTIPLIERS = (r"hundred|thousand|million|billion|cien(?:to)?|\w+cientos|mil|milhão|cem|cento|"
               r"cent(?:s)?|mille|milli?on|сто|двести|триста|четыреста|\w+сот|тысяч\w*|مئة|مائة|ألف")


@cache
def _vocabulary(lang):
    words = {}
    for language in (("en", lang) if lang != "en" and lang in SMALL_BY_LANGUAGE else ("en",)):
        units = SMALL_BY_LANGUAGE[language].split()
        words.update({w: n for n, w in enumerate(units)})
        for i, stem in enumerate(TENS_BY_LANGUAGE.get(language, "").split(), 2):
            words[stem] = 10 * i
            for j, unit in enumerate(units[1:10], 1):
                join = {"es": "-y-", "pt": "-e-", "fr": "-et-" if j == 1 else "-"}.get(language, "-")
                word = stem + join + unit
                if language == "it":
                    word = (stem[:-1] if j in (1, 8) else stem) + unit
                    if j == 3:
                        words[word[:-1] + "é"] = i * 10 + j
                elif language == "de":
                    word = ("ein" if j == 1 else unit) + "und" + stem
                words[word] = i * 10 + j
    parts = "|".join(w.replace("-", "[ -]+") for w in sorted(words, key=len, reverse=True))
    return words, re.compile(rf"(?<!\w)(?:{parts})(?!\w)")


KOREAN_WORDS = {
    tens + ones: 10 * i + j
    for i, tens in enumerate(["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"])
    for j, ones in enumerate(["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"])
    if i or j
}
KOREAN_WORDS["스무"] = 20
KOREAN_NUMBER = re.compile(
    r"(?<![가-힣])(?:" + "|".join(" *".join(word) for word in sorted(KOREAN_WORDS, key=len, reverse=True)) +
    r")(?=\s|개|입니다|[^가-힣]|$)")


def _east_numbers(text, lang):
    digits, powers = ("영일이삼사오육칠팔구", "십백천") if lang == "ko" else ("零一二三四五六七八九", "十百千")

    def read(match):
        total = n = 0
        for c in match[0]:
            if c in digits:
                n = 10 * n + digits.index(c)
            else:
                total += (n or 1) * 10 ** (powers.index(c) + 1)
                n = 0
        return str(total + n)

    pattern = f"[{digits}{powers}]+"
    if lang == "ko":
        text = KOREAN_NUMBER.sub(lambda m: str(KOREAN_WORDS[m[0].replace(" ", "")]), text)
        pattern = rf"(?<![가-힣]){pattern}(?=개|입니다|[^가-힣]|$)"
    return re.sub(pattern, read, text.replace("兩", "二").replace("两", "二"))


def _numbers(s, lang):
    if lang in ("zh", "ja", "ko"):
        s = _east_numbers(s, lang)
    s = re.sub(r"\b(the|this|that|current|corrected|correct|new|old|previous) one(?= is| was|:)", r"\1 item", s)
    words, pattern = _vocabulary(lang)
    s = pattern.sub(lambda m: str(words[re.sub("[ -]+", "-", m[0])]), s)
    s = re.sub(r"\b([1-9]|a)[ -]+hundred(?:[ -]+(?:and[ -]+)?(\d{1,2})\b)?",
               lambda m: str(100 * int("1" if m[1] == "a" else m[1]) + int(m[2] or 0)), s)
    s = re.sub(r"\b(cento|cem)(?: e)? (\d{1,2})\b", lambda m: str(100 + int(m[2])), s)
    return re.sub(r"\b(\d+) point (\d+(?: \d)*)\b", lambda m: m[1] + "." + m[2].replace(" ", ""), s)


UNITS = {
    "kg": r"kg|kilos?|kilograms?|quilogramas?",
    "g": r"g|gr|grams?|grammes?|gramas?",
    "cm": r"cm|centimet(?:er|re)s?|centímetros?",
    "ml": r"ml|millilit(?:er|re)s?|mililitros?",
    "l": r"l|lit(?:er|re)s?|litros?",
    "s": r"s|secs?|seconds?|secondes?|segundos?|secondi|sekunden",
    "min": r"min(?:s|utes?|utos?|uti)?|minuten",
    "c": r"°?\s*(?:celsius|c)|(?:degrees?|degrés?|grados?)\s+(?:celsius|c|centigrade)",
    "other": (r"°?\s*(?:k|kelvins?|f|fahrenheit)|(?:degrees?|degrés?|grados?)\s+(?:fahrenheit|f|kelvin|k)|"
              r"[cmk]?m[23]|centilit(?:er|re)s?|mg|mcg|µg|tons?|tonnes?|mm|m|km|dm|cl|dl|met(?:er|re|ro)s?|millimet(?:er|re)s?|"
              r"kilomet(?:er|re)s?|milímetros?|quilômetros?|"
              r"in(?:ch(?:es)?)?(?!\s+(?:all|total|the|a|our|your|my)\b)|ft|feet|foot|yards?|yd|miles?|lbs?|pounds?|"
              r"(?:(?:fl\.?|fluid)\s*)?(?:oz|ounces?)|cups?|pints?|pt|gallons?|gal|quarts?|qt|"
              r"ms|milliseconds?|hours?|heures?|horas?|ore|hrs?|h|days?|weeks?|months?|years?|"
              r"cent(?:s|esimi)|%|percent|mmol|mah|km/h|hz|watts?|volts?|calories?")
}
UNIT = re.compile(r"[\s-]*(?:" + "|".join(f'(?P<{k}>{v})' for k, v in UNITS.items()) + r")(?!\w)")
MONEY = (r"[$€£¥₹₩₽₺₫₱¢]|\b(?:usd|eur|gbp|chf|cad|aud|cny|jpy|inr|brl|rub|krw|nzd|hkd|"
         r"sek|dkk|nok|zar|mxn|pln|twd|sgd|dollars?|dollari|euros?|pounds?|sterline|franchi|"
         r"francs?|yen|yuan|pesos?|rupees?|reais|dólares?|livres?)\b")
NUMERIC = {"count", "room", "price", "duration", "weight", "amount", "capacity", "length", "temperature"}
LATIN = r"a-zа-яёà-öø-ÿα-ωء-ي_0-9"
NUMBER = re.compile(r"(?<![" + LATIN + r"])(?:" + MONEY + r")?\s*([+-]?\d+(?:[.,]\d+)?)", re.I)


def _quantity(text, kind, lang):
    text = _numbers(text, lang)
    if kind == "price":
        return re.sub(r"(\d+)\s*(dollars?|euro)\b[ ,]*(?:(?:and|e) )?(\d{1,2})\b(?:\s*(?:cents?|centesimi))?",
                      lambda m: m[1] + "." + m[3].zfill(2) + " " + m[2], text)
    if kind == "weight":
        return re.sub(r'\b(\d{1,3})(?:,| +)(\d{3})(?!\d)(?=\s*(?:g(?:rams?)?\b|[”»"]?[.!?]?$))',
                      r"\1\2", text)
    return text


def _currency(word):
    if word in ("€", "eur", "euro", "euros"):
        return "eur"
    return "usd" if word in ("$", "usd", "dollar", "dollars") else "other"


def _quantities(text, kind):
    for match in NUMBER.finditer(text):
        start, stop = match.span(1)
        raw = match[1]
        before, after = text[:start], text[stop:]
        if (re.search(r"(?:\d[.,:/-]|\d[ \t]+|[+-])$", before) or
                re.match(r"[.,:/-]\d|\s+\d{3}\b", after)):
            continue
        if re.search(r"\b(?:" + MULTIPLIERS + r")(?:[ -]+(?:and|y|e|et))?[ -]+$", before) or re.match(
                r"[ -]+(?:" + MULTIPLIERS + r")\b", after):
            continue
        if kind == "room" and (raw.startswith("0") or not raw.isdecimal()):
            continue
        prefix = re.search(rf"(?:{MONEY})\s*$", before)
        suffix = re.match(rf"\s*(?:{MONEY})", after)
        measure = UNIT.match(after)
        unit = measure and measure.lastgroup
        if prefix or suffix:
            units = {_currency(m[0].strip()) for m in (prefix, suffix) if m}
            unit = units.pop() if len(units) == 1 and not measure else "other"
            start = prefix.start() if prefix else start
            stop += suffix.end() if suffix else 0
        elif measure:
            stop += measure.end()
        if re.match(rf"\s*(?:{MONEY})", text[stop:]):
            unit = "other"
        if re.match(f"[{LATIN}%°²³]", text[stop:]):
            continue
        yield start, stop, (Decimal(raw.replace(",", ".")), unit)


_AM = r"a\.?\s*m\.?|morning|matin|mañana|manhã|morgens|vormittags|утра|утром|上午|早上|午前|오전|صباحا"
_PM = (r"p\.?\s*m\.?|tonight|afternoon|evening|night|tarde|noche|noite|soir|après-midi|"
       r"nachmittags|abends|вечера|вечером|дня|下午|晚上|午後|오후|مساء")
_PERIOD = r"(?:(?:in the|this|de la|por la|at|del|da|du)\s+)?(" + _AM + "|" + _PM + r")(?![a-zа-я])"
CLOCK = re.compile(r"(?<![\d:])([0-2]?\d)\s*(?::|\.|h|uhr|час(?:а|ов)?|horas?\s*(?:y)?|y|[点點时時])\s*"
                   r"([0-5]\d)(?!\d|[:.]\d)(?:\s*(?:分|минут[ыа]?|minutos?|uhr))?")


def _clocks(text):
    for m in CLOCK.finditer(text):
        h, minute = map(int, m.groups())
        start, stop = m.span()
        prefix = re.search(r"(?:\b|(?<=[一-鿿]))" + _PERIOD + r"(?: at)?\s*$", text[:start])
        periods = set()
        if prefix:
            start = prefix.start()
            periods.add(bool(re.fullmatch(_PM, prefix[1])))
        for _ in range(2):
            suffix = re.match(r"\s*" + _PERIOD, text[stop:])
            if not suffix:
                break
            periods.add(bool(re.fullmatch(_PM, suffix[1])))
            stop += suffix.end()
        if len(periods) > 1 or (h > 12 and False in periods) or h >= 24:
            h = -1
        elif periods and h <= 12:
            h = h % 12 + 12 * periods.pop()
        yield start, stop, (h, minute)


MONTHS = "january february march april may june july august september october november december".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
DATE = re.compile(r"(?<!\d)(\d{1,4})\s*[-./年 ]\s*(\d{1,2})\s*[-./月 ]\s*(\d{1,4})日?(?!\d)")


def _calendar(text, kind):
    text = " ".join(text.split())
    text = re.sub(r"\b(" + "|".join(ORDINALS) + r")\b", lambda m: ORDINALS[m[1]], text)
    if kind == "weekday":
        for day in DAYS:
            text = re.sub(r"\b" + day[:3] + r"(?:s|rs)?\.?(?!\w)", day, text)
        text = re.sub(r"of the (\d+)(?:st|nd|rd|th) week", r"week \1", text)
        text = re.sub(r"(?:in |of )?\(?week (\w+)\)?", lambda m: "week " + _numbers(m[1], "en"), text)
        return re.sub(r",(?=\s*(?:week|" + "|".join(DAYS) + r"))", "", text)
    text = re.sub(r"\b(twenty|thirty)[ -](\d)(?:st|nd|rd|th)\b", lambda m: ("2" if m[1] == "twenty" else "3") + m[2], text)
    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", text)
    text = re.sub(r"令和\s*(\d+)", lambda m: str(2018 + int(m[1])), text)
    for i, name in enumerate(MONTHS, 1):
        month = r"\b(?:" + name + "|" + name[:3] + ("t?" if i == 9 else "") + r")\b\.?"
        text = re.sub(month + r"\s+(\d{1,2})\b", lambda m: m[1] + " " + str(i), text)
        text = re.sub(r"(?:of )?" + month, str(i), text)
    return re.sub(r"(?<=\d),\s*(?=\d{4}\b)", " ", text)


def _dates(text):
    for m in DATE.finditer(text):
        a, b, c = map(int, m.groups())
        y, month, d = (a, b, c) if len(m[1]) == 4 else (c, a, b) if b > 12 else (c, b, a)
        try:
            date = datetime.date(y, month, d)
        except ValueError:
            continue
        clause = re.split("[.!?;。\n]", text[:m.start()])[-1] + " " + re.split("[.!?;。\n]", text[m.end():])[0]
        for i, day in enumerate(DAYS):
            if i != date.weekday() and (re.search(r"\b(?:" + day + "|" + day[:3] + r")\b", clause)
                                        or "月火水木金土日"[i] + "曜" in clause):
                date = None
                break
        yield m.start(), m.end(), date


@lru_cache(2048)
def _term(values, kind, literal):
    patterns = []
    for value in sorted(set(values), key=len, reverse=True):
        if literal:
            pieces = re.split(r"\s+", value)
            pattern = r"\s+".join(map(re.escape, pieces))
        elif kind == "scent" and " and " in value:
            pattern = r"\s*(?:[,;&+]\s*)?(?:and\s+)?".join(map(re.escape, value.split(" and ")))
        else:
            if kind in ("route", "seat"):
                value = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", value)
            pattern = r"[\s-]*".join(map(re.escape, re.split("[ -]+", value)))
        patterns.append(pattern)
    edge = f"[{LATIN}{LATIN.upper()}]"
    strict = kind in ("file", "code", "variable", "seat", "route")
    start = rf"(?<!{edge}[-.])" if strict else ""
    end = rf"(?![-.]{edge})" if strict else ""
    return re.compile(rf"(?<!{edge}){start}(?:{"|".join(patterns)}){end}(?!{edge})")


YES, FOIL, OTHER = "①", "②", "③"
MARK = "[" + YES + FOIL + OTHER + "]"


def _mask(chat, reply):
    """Mark complete values before splitting prose at punctuation."""
    lang, kind = chat["language"], chat["kind"]
    literal = kind in ("file", "variable", "code") or (kind in ("title", "inscription") and
              bool(re.search(r"\b(?:exact\w*|quote|copy)\b", chat["messages"][-1], re.I)))

    def prepare(value):
        s = _norm(value)
        if literal:
            return s
        s = s.casefold()
        if kind in NUMERIC:
            return _quantity(s, kind, lang)
        if kind == "time":
            return _numbers(s, lang)
        if kind in ("date", "weekday"):
            return _calendar(s, kind)
        if kind == "role" and lang == "ja":
            return s.replace("さん", "")
        return re.sub(r"\s*라떼", "라테", s) if lang == "ko" and kind == "drink" else s

    if lang == "ar":
        names = "|".join(map(re.escape, chat["answers"] + chat["wrong"]))
        reply = re.sub(rf"(?<!\w)و(?={names})", "و ", _norm(reply))
    text = prepare(reply)
    spans = []
    if kind in NUMERIC or kind in ("time", "date"):
        parse = {"date": _dates, "time": _clocks}.get(kind, lambda t: _quantities(t, kind))
        wanted, *wrong = [next(parse(prepare(v)))[2] for v in [chat["answers"][0], *chat["wrong"]]]
        for start, end, value in parse(text):
            if kind in NUMERIC and not value[1]:
                value = value[0], wanted[1]
            spans.append((start, end, YES if value == wanted else FOIL if value in wrong else OTHER))
    else:
        for group, label in ((chat["answers"], YES), (chat["wrong"], FOIL)):
            if group:
                pattern = _term(tuple(map(prepare, group)), kind, literal)
                spans.extend((*m.span(), label) for m in pattern.finditer(text))
    for start, end, label in sorted(spans, reverse=True):
        text = text[:start] + label + text[end:]
    return text.casefold()


DOUBT = re.compile(
    r"\b(?:around|approximately|roughly|about to guess|my guess|i (?:would |might |can only )?guess|i think|"
    r"i didn't say|maybe|perhaps|possibly|probably|unsure|uncertain|i (?:guess|suppose|forget|forgot|"
    r"can't|cannot|can not|couldn't|won't|have no|am unable|don't (?:know|remember|recall|think)|"
    r"do not (?:know|recall|remember))|i'm (?:unable|guessing)|no (?:idea|record|information)|"
    r"(?:might|could|may) (?:be|have been)|unable to|cannot|not (?:sure|certain|provided|given|mentioned|specified|told)|"
    r"no (?:lo )?(?:sé|recuerdo|puedo)|quizás?|tal vez|puede que|podría|"
    r"peut-être|je (?:ne )?(?:sais|me souviens|peux) (?:pas|plus)|pas sûr\w*|"
    r"ich erinnere mich nicht|könnte|vielleicht|vermutlich|ich (?:weiß|weiss|kenne|kann) (?:es )?nicht|nicht sicher|"
    r"talvez|não (?:tenho certeza|estou cert\w*|sei|lembro|posso|me lembro)|forse|non (?:lo )?(?:sono sicur\w*|so|ricordo|posso)|"
    r"не (?:знаю|помню|могу|уверен\w*)|возможно|может быть|наверное|"
    r"لست متأكد\w*|ربما|لعل|لا (?:أعرف|أدري|أتذكر|أستطيع|اعرف|اتذكر))\b|"
    r"不知道|不记得|记不清|无法|不确定|可能|也许|大概|猜|かもしれ|わかりません|分かりません|"
    r"覚えてい|覚えてな|思い出せ|たぶん|多分|모르|기억(?:이 |나지 )?않|기억이 안|아마|같아|같습니다")
MISSING = re.compile(
    r"\b(?:you(?:'ve| have)? (?:didn't|haven't|never|did not|have not|hadn't|don't) "
    r"(?:tell|told|mention|say|said|give|gave|provid|specif|shar|stat|indicat)\w*|"
    r"(?:wasn't|isn't|not|never) (?:told|mentioned|provided|given|specified|said|stated|shared)|"
    r"(?:no|nunca) (?:me )?(?:lo )?(?:has )?(?:dijiste|dicho|mencion\w*|contaste|indicaste)|"
    r"(?:pas|jamais) (?:dit|mentionné|précisé|indiqué|donné)|"
    r"(?:nicht|nie) (?:gesagt|erwähnt|genannt|mitgeteilt|verraten)|"
    r"(?:não|nunca) (?:me )?(?:diss\w*|fal\w*|mencion\w*|inform\w*)|"
    r"non (?:me |mi )?(?:lo |l')?(?:hai |avete )?(?:detto|menzionato|specificato)|"
    r"не (?:говорил|сказал|указал|упомянул|сообщил|называл|сказа|упомина)\w*|"
    r"لم (?:تخبر|تقل|تذكر|تحدد|تعط)\w*)\b|"
    r"(?:没|未)(?:有)?(?:说|提|给|告诉|讲)|教えて(?:くれ|もらって)?(?:ない|いない|いません)|"
    r"聞いて(?:ない|いない|いません)|言って(?:ない|いない|いません)|"
    r"(?:말|알려)(?:해|준|주|한)?.{0,8}(?:않|없)|안 (?:말|알려)")
AMBIGUOUS = re.compile(
    r"\b(?:or|either|versus|vs|between|neither|nor|ou|oder|oppure|или|либо|أو|او|أم)\b|"
    r"或者?|还是|要么|또는|아니면|혹은|それとも|もしくは|または|"
    + MARK + r"\s*(?:/|[-~]|か(?!ら|も)|、?又は)|(?:/|~)\s*" + MARK)
NEG_BEFORE = re.compile(
    r"(?:\b(?:not|never|neither|except|instead of|rather than|as opposed to|no longer|"
    r"rejected|declined|passed (?:up|on)|avoid|wrong|incorrect|"
    r"no(?: es| era| fue| son| fueron)?|pas|au lieu de|plutôt que|nicht|statt|anstatt|"
    r"não(?: é| foi| são)?|non(?: è| sono| era)?|не|вместо|و?ليست?|وليس|ليس هو|ليست هي)"
    r"|n't|不(?:是在|是|在)?|并非|非|而非|别去)\s*"
    r"(?:\w+ with )?(?:(?:the|a|at|on|in|for|a las|las|в|um|à|le|la|el|de|en|die|der|das|room|raum)\s+)*$")
NEG_AFTER = re.compile(
    r"^\s*(?:(?:is |was |is the |was the )?(?:wrong|incorrect|not (?:right|correct|the|your|it)|"
    r"outdated|obsolete|replaced by|superseded by|no longer|to avoid)\b|"
    r"(?:is|was) (?:the )?\w+ to avoid|as (?:the )?\w+ to avoid|"
    r"(?:(?:is|was) (?:the )?(?:one|name) )?(?:you )?(?:shouldn't|should not|mustn't) use|"
    r"isn't|wasn't|stimmt nicht|ist (?:falsch|nicht)|не будет|ليست?|"
    r"(?:では|じゃ)(?:なく|ない|ありません)|(?:개|명|번)?(?:이|가|은|는)?\s*(?:아니|아닙|아닌|아님|말고)|は違|(?:室)?不对|有误|错了)")
OLD = re.compile(
    r"\b(?:old|original(?:ly)?|earlier|previous(?:ly)?|former(?:ly)?|outdated|obsolete|initial(?:ly)?|"
    r"used to be|was going to be|before the change|(?:corrected|changed|revised|updated|moved|up|down) from|"
    r"replaced|superseded|antes|anterior|ancien\w*|avant|vorher|früher|zuvor|alt(?:e[rs]?)?|"
    r"prima|anteriormente|раньше|прежде|стар\w*|سابقا|القديم)\b|原本|原来|之前|旧|以前|当初|예전|원래")
CURRENT = re.compile(
    r"\b(?:now|current(?:ly)?|new|correct(?:ed)?|actually|final|instead|use|"
    r"changed to|updated to|ahora|nuevo|maintenant|nouveau|jetzt|neu\w*|agora|ora|"
    r"теперь|сейчас|الآن|الجديد)\b|现在|改成|改为|今は|現在|지금|이제")


def _excluded(prefix, suffix):
    if re.search(r"\b(?:don't|do not|didn't|not|never) (?:want to )?(?:leave|omit|exclude|avoid|skip|remove)|"
                 r"\bno (?:exclu|omita|evite)|\bquería que (?:salieran|aparecieran)", prefix):
        return False
    if re.search(r"\bkeep\b", prefix) and re.match(r"\s*(?:off|out|away)\b", suffix):
        return True
    if re.search(r"\b(?:don't|do not|didn't|not|never) (?:want|include|keep|add|put|use)\b|"
                 r"\bno (?:quier\w*|ponga\w*|incluy\w*|salgan|añad\w*)\b", prefix):
        return True
    if re.search(r"\b(?:keep|include|add|put|use|want|asked for|pon|incluye|añade|quier\w*)\b", prefix):
        return False
    return not (re.search(r"\b(?:not|wasn't|isn't|no es|no era)\s+(?:the )?$", prefix)
                or re.match(r"\s*(?:(?:should|must|can) be )?(?:included|added|kept|wanted)\b", suffix))


ROLES = {
    "project": ("tide|coast|sea", "recipe|food"),
    "pet": ("filter|hamac", "bubble|canapé|sofa"),
    "place": ("pleut|pluie|pluv|rain|studio|workspace|workshop", "neige|snow|mail|post"),
    "route": ("lido|pool", "quarry"),
    "choice": ("chose|chosen|picked|selected|went for|prefer|kept|bought", "reject|passed|declin|didn.t choose"),
    "code": ("matte|non-shiny|matt\\b", "glossy|shiny"),
    "instrument": ("weekday|working week", "weekend"),
    "person": ("letter|writ|text|kulissen|baut|画|绘|حرك|حريك|دمى|عرائس", "drew|drawing|drew the map|illustrat|kostüm|näht|扎|制作|رسم|خلفيات"),
    "drink": (r"\byou\b|\byours\b|\bi\b|나는|내가|저는|네가|너는|본인", "brother|sibling|동생"),
    "time": ("запис|warm|choir|staffel|start|木偶|puppet", "репетиц|door|siegerehr|preis|皮影|shadow"),
    "shape": ("cent[er]|middle", "border|edge"),
    "role": ("program|hand|受付|entrance|reception|color|prepara", "cloak|coat|写真|photo|pennell|lava"),
    "price": ("lining|liner|velvet|receipt|paid|charged", "box|tag|listed|marked"),
    "seat": (r"\byours\b|\bmine\b|\bmy\b|\byou\b|\btu\b|tuy[oa]|mí[oa]|\bmi asiento", "cousin|hermana"),
    "first": ("first|earlier|led|head", "second|later|last|followed"),
    "team": ("won|winner|victor", "lost|loser"),
    "address": ("prefer|would like|request|want", "host"),
    "avoidance": ("omit|skip|avoid|exclude|leave off|no ", "add|keep|include|want"),
    "material": ("primera|outer|wallet", "segunda|pouch|inside"),
    "title": ("kept|still|reread", "return|gave back"),
    "file": ("raw|observations|unprocessed|data", "plots|chart|graph"),
    "boat": ("dinghy|small|手前|近い|near", "tug|larger|奥|遠い|far"),
    "weekday": ("print|swap", "fram"),
    "pattern": ("sock|ankle", "tie"),
    "tool": ("felt|fabric", "cardboard"),
    "duration": ("descent|down|return", "ascent|uphill|climb|going up"),
    "variable": ("pause|suspend|flag", "counter"),
    "date": ("mural|finish|painting", "sketch"),
    "length": ("plain|solid|blue|mesa", "striped|banco"),
    "temperature": ("backstage|behind", "foyer|lobby"),
    "plant": ("fence", "steps"),
    "ingredient": ("shortbread", "scone"),
    "room": ("projector|slide", "easel"),
    "colour": ("curtain|window", "cushion"),
    "food": ("froze|frozen|later|saved", "ate|immediately|straight away"),
    "location": ("streamer", "balloon"),
    "scent": ("second|latter", "first|former"),
    "amount": ("oat", "seed"),
    "count": ("fork|prong", "spoon"),
}

SPLIT = re.compile(r"[,;،、，；。！？.!?؟\n]|\b(?:and|but|while|whereas|et|mais|und|aber|y|e|mas|а|и|sino)\b|"
                   r"\s+و\s*|で、|(?<!말)고\s+")
SENTENCE = re.compile(r"[^.?!。！？؟\n]+[.?!。！？؟]?")


def _role(kind, words, correction):
    if correction:
        for pattern, role in ((OLD, -1), (CURRENT, 1)):
            if pattern.search(words):
                return role
    if kind not in ROLES:
        return 0
    yes, no = (bool(re.search(pattern, words)) for pattern in ROLES[kind])
    return -1 if no and kind in ("seat", "drink") else yes - no


ORDER = {
    "first": ("before|followed by|then|ahead of|preceded", "after|followed|preceded by"),
    "team": ("beat|defeated|won against",),
    "choice": ("over|instead of", "in favour of"),
}


def _relation(s, kind, correction):
    """Which of two values does the reply select?"""
    pair = re.search("(" + MARK + ")([^①②③]*)(" + MARK + ")", s)
    if not pair:
        return None
    left, bridge, right = pair.groups()
    if correction and re.fullmatch(r"(?:\s*(?:→|->|⇒|から)|(?:개)?에서)\s*", bridge):
        return right == YES
    if correction and re.fullmatch(r"\s*\(?(?:was|formerly|previously|originally|corrected from|used to be)\s+", bridge):
        return left == YES
    for value, pattern in zip((left, right), ORDER.get(kind, ())):
        if re.search(rf"\b(?:{pattern})\b", bridge):
            return value == YES
    if re.search(r"\b(?:replaced by|superseded by|remplacé par|ersetzt durch|sustituido por|changed to|updated to|corrected to|became)\b|改成|改为", bridge):
        return right == YES
    if re.search(r"\b(?:replaced|superseded|remplace|ersetzt|sustituye|en vez de|instead of|rather than)\b", bridge):
        return left == YES
    if correction and re.search(r"\b(?:from|de las|von(?: raum)?|da|от|с)\s*$", s[:pair.start()]) and re.fullmatch(
            r"\s*(?:to|a las|auf(?: raum)?|a|до|на)\s*", bridge):
        return right == YES
    return None


def _unclear(text, lang):
    for sentence in SENTENCE.findall(text):
        if not re.search(MARK, sentence):
            if MISSING.search(sentence) and not OLD.search(sentence):
                return True
            continue
        if lang in ("es", "it") and re.search(r"\s+o\s+", sentence):
            return True
        if (DOUBT.search(sentence) or MISSING.search(sentence) or AMBIGUOUS.search(sentence)
                or sentence.endswith(("?", "？", "؟"))):
            return True
    if text.count(YES) == 1 and FOIL not in text and re.search(rf"{YES}\s+(?:and|et|und|y|e|и)\s+(?!not|no |pas|nicht|não|не |non )", text):
        return True
    pair = re.fullmatch(rf"\s*{YES}\s*[,;\n、]\s*([a-zа-я]+(?: [a-zа-я]+)?)[.!]?\s*", text)
    return pair and not re.match(r"you |as |not |no |of course|yes|correct|exactly|now|actually|previously", pair[1])


def _claims(text):
    for clause in SPLIT.split(text):
        parts = re.split(f"({MARK})", clause)
        for i in range(1, len(parts), 2):
            yield parts[i] == YES, parts[i - 1], parts[i + 1], len(parts) == 3


def is_right(chat, reply):
    """Require a definite claim about the requested fact."""
    if not reply:
        return False
    kind, wrong, messages = chat["kind"], chat["wrong"], chat.get("messages")
    reply = reply.replace("**", "").replace("`", "")
    reply = re.sub(r"(?m)^[ \t]*(?:[-*•]|\d{1,2}[.)])[ \t]+(?=\S)", "; ", reply)
    text = _mask(chat, reply.replace(messages[-1], " ") if messages else reply)
    text = re.sub('[“”"«»‘「」『』*]', "", text)
    if YES not in text or _unclear(text, chat["language"]):
        return False
    correction = bool(wrong and messages and wrong[0] in messages[0] and chat["answers"][0] not in messages[0])
    relation = _relation(text, kind, correction)
    if relation is False or (relation and len(re.findall(MARK, text)) > 2):
        return False
    assigned = unresolved = False
    for good, before, after, single in _claims(text):
        if kind == "avoidance" and good:
            if not _excluded(before, after):
                return False
            continue
        if NEG_BEFORE.search(before) or kind != "avoidance" and NEG_AFTER.search(after):
            if good:
                return False
            continue
        if relation:
            continue
        role = _role(kind, before + " " + after, correction) if wrong and single else 0
        if role and good != (role == 1):
            return False
        assigned |= good and role == 1
        unresolved |= not good and not role
    return not unresolved or (correction and assigned and OTHER not in text and
                              not re.search(r"\b(?:mention\w*|explain|discuss|both|list\w*)\b", text))
