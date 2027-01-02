"""Keep a line end on the screen while the bytes of the next letter arrive."""
import json
import zlib

from .errors import Unusable

KIND = "HF_Tokenizer_Zlib"
FORM = "tokenizer.line_ends"
LINE = "<0x0A>"
WHAT = ('Keeping line ends before an emoji prevents “INTERNAL: Stable text shrunk compared to released.” '
        'The text of a finished reply stays the same. Only broken letters beside a line end can look different.')
HOW = f"To fix only the tokenizer, run uv run fast.py file OLD.litertlm NEW.litertlm --form {FORM}"


def entries(tokenizer):
    """Every word and number, including added tokens that also occur in the model."""
    words = tokenizer["model"].get("vocab") or {}
    if isinstance(words, dict):
        yield from words.items()
    else:
        for i, (word, _) in enumerate(words):
            yield word, i
    for token in tokenizer.get("added_tokens") or []:
        yield token["content"], token["id"]


def vocabulary(tokenizer):
    """The numbers of the words, including tokens added behind the vocabulary."""
    return dict(entries(tokenizer))


def renumbered(tokenizer):
    """(token, its number in the file, its number in the runtime) of the first added token for which the two differ, or None.
    The runtime counts on behind the last word of the model, in the order of the list, whatever number stands beside a token."""
    words = tokenizer["model"].get("vocab") or {}
    known = set(words) if isinstance(words, dict) else {word for word, _ in words}
    place = len(words)
    for token in tokenizer.get("added_tokens") or []:
        word, number = token["content"], token["id"]
        if not word or word in known:
            continue
        if number != place:
            return word, number, place
        known.add(word)
        place += 1
    return None


KEPT = "The tokenizer already keeps its line ends."
OWN = "The tokenizer has a token of its own for a line end and needs no change."
ABSENT = "The tokenizer has no line-end bytes to join with ByteFallback."
UNKNOWN = "The tokenizer has a form that this tool does not know."
BOUNDARIES = ("A decoder step reads separate pieces before they are joined. "
              "Changing line ends could change the finished text. The file keeps the original decoder.")
REPLACE = {"type": "Replace", "pattern": {"String": LINE}, "content": "\n"}


def sees_line_ends(step):
    """Whether a step can tell one piece with a line end in it from two. To replace a plain word without a line end is the same for both."""
    if step["type"] != "Replace":
        return True
    word = step["pattern"].get("String")
    if word is None:
        word = step["pattern"].get("Regex", "\n")
        if set(word) & set("\\^$.|?*+()[]{}"):
            return True
    return "\n" in word or "\r" in word


def steps(decoders):
    """Yield each step with its containing list and its place in that list."""
    if not isinstance(decoders, list):
        raise Unusable("The decoder steps are not a list.")
    for i, step in enumerate(decoders):
        if not isinstance(step, dict) or not isinstance(step.get("type"), str) or not step["type"]:
            raise Unusable("A decoder step lacks a type.")
        if step["type"] == "Sequence":
            yield from steps(step.get("decoders"))
        else:
            if step["type"] == "Replace" and (not isinstance(step.get("pattern"), dict) or not isinstance(step.get("content"), str)):
                raise Unusable("A Replace step lacks a pattern or text.")
            yield decoders, i, step


def mend(tokenizer, ids):
    """Separate the line end directly before the first step that joins bytes."""
    decoder = tokenizer.get("decoder")
    if decoder is None:
        return ABSENT
    root = [decoder]
    flat = list(steps(root))
    if LINE not in ids:
        return ABSENT
    for position, (parents, i, step) in enumerate(flat):
        if step["type"] == "Replace" and step["pattern"] == REPLACE["pattern"] and step["content"] == "\n":
            return KEPT
        if step["type"] == "ByteFallback":
            if "\n" in ids:
                return OWN
            if any(LINE in word and word != LINE for word in ids):
                return UNKNOWN
            behind = [s for _, _, s in flat[position + 1:]]
            joined = next((n for n, s in enumerate(behind) if s["type"] == "Fuse"), len(behind))
            if any(map(sees_line_ends, behind[:joined])):
                return BOUNDARIES
            parents.insert(i, REPLACE.copy())
            if parents is root:
                tokenizer["decoder"] = {"type": "Sequence", "decoders": parents}
            return None
    return ABSENT


def insert(tokenizer, ids):
    return mend(tokenizer, ids) is None


def text_of(data):
    """Read the byte count and the compressed tokenizer.json that follows it."""
    try:
        stream = zlib.decompressobj()
        text = stream.decompress(data[8:])
        if not stream.eof or stream.unused_data:
            raise ValueError("expected one complete zlib stream")
        if len(text) != int.from_bytes(data[:8], "little"):
            raise ValueError("the length of tokenizer.json differs from the length in the file")
        return text
    except (zlib.error, ValueError) as why:
        raise Unusable(f"The tokenizer in the file can not be read ({why}).") from None


def unpack(data):
    try:
        tokenizer = json.loads(text_of(data))
        ids = vocabulary(tokenizer)
        return tokenizer, ids
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as why:
        raise Unusable(f"The tokenizer in the file can not be read ({why}).") from None


def change(data):
    tokenizer, ids = unpack(data)
    try:
        reason = mend(tokenizer, ids)
        if reason:
            return None, reason
        return json.dumps(tokenizer, ensure_ascii=False, separators=(",", ":")).encode(), None
    except (TypeError, RecursionError, UnicodeError) as why:
        raise Unusable(f"The decoder cannot be read ({why}).") from None


def changed(data):
    """The new JSON, or None if even the compressed bytes should stay as they are."""
    return change(data)[0]


def only_line_ends(before, after):
    """Allow just the insertion, even when another version of zlib wrote the file."""
    try:
        expected = changed(before)
        return expected is not None and text_of(after) == expected
    except Unusable:
        return False


class LineEnds:
    """The one section to change, if any, and its new bytes."""

    def __init__(self, container, explicit=False):
        self.container, self.section, self.packed, self.growth = container, None, None, 0
        self.explicit = explicit
        self.reason = ABSENT
        found = [s for s in container.sections if s.kind == KIND]
        if not found:
            return
        try:
            if len(found) > 1 or any(s.kind == "SP_Tokenizer" for s in container.sections):
                raise Unusable("The file has more than one tokenizer.")
            text, self.reason = change(container.data(found[0]))
            if self.reason == UNKNOWN:
                raise Unusable("The line end also occurs as text.")
        except Unusable as why:
            if explicit:
                raise Unusable(f"{UNKNOWN} {why}") from None
            self.reason = UNKNOWN
            return
        if text:
            self.section = found[0]
            self.packed = len(text).to_bytes(8, "little") + zlib.compress(text)
            self.growth = max(0, len(self.packed) - (self.section.end - self.section.begin))

    def data(self, section):
        return self.packed if section is self.section else self.container.data(section)

    def notice(self):
        if self.reason == BOUNDARIES and not self.explicit:
            return {"tokenizer_notice": self.reason}
        return {}

    def report(self):
        if self.reason == UNKNOWN:
            return {"tokenizer_notice": f"{UNKNOWN} Copying it unchanged."}
        return {"tokenizer": {"form": FORM, "what": WHAT, "command": HOW}} if self.section else self.notice()
