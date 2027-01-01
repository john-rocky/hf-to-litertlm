"""Tokens of ordinary text for the checks, in the vocabulary of a file. Random tokens alone would only show what a model does with
words that hardly anybody writes.

The words are cut by the longest entries of the vocabulary. That is not always how the tokenizer of the runtime cuts them, but the
tokens are everyday ones all the same, and no runtime has to load the model for it."""
import json
import re
import zlib

from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

TEXT = """The old lighthouse stood at the end of the harbour, where the road turned into sand. Every evening at six the keeper climbed
its 214 steps, checked the lamp and wrote one line into a book: the date, the wind and the number of ships he had seen. "Nothing
unusual today," he wrote on Tuesday, although a small red boat had gone out in the morning and had not come back.

Is there a simple way to find out what happened? You could ask in the village first. Then look at the map, compare the two routes
and make a list:
1. Where was the boat last seen, and by whom?
2. How much fuel did it carry, and how far does that reach at 12 km per hour?
3. Which bays are open to the west?

def reach(fuel, use_per_hour, speed):
    return fuel / use_per_hour * speed

With 30 litres, 4.5 litres per hour and this speed the answer is 80 km. That is enough for the island and back, so the crew may have
stayed there because of the storm. In the end the phone rang, and a tired voice said that they were safe, wet and very hungry.
"""
TOKENIZERS = "HF_Tokenizer_Zlib", "SP_Tokenizer"
SPACES = {"\u2581": {" ": "\u2581"}, "\u0120": {" ": "\u0120", "\n": "\u010a"}}  # how vocabularies spell a space and a new line


def first_special(names):
    """Prioritize useful markers when a tokenizer reserves thousands of entries."""
    return sorted(names, key=lambda name: "unused" in name or "reserved" in name)[:1024]


def ordinary_tokens(file, count):
    """Up to `count` tokens, with the one that begins a text in front. Empty if the vocabulary can not be read."""
    vocabulary = Vocabulary(file)
    tokens = vocabulary.cut(TEXT)
    return (vocabulary.beginning + tokens)[:count] if tokens else []


class Vocabulary:
    """The entries of the tokenizer in a file. `numbers` holds {how an entry is written: its number}, and `special` those that stand for
    themselves, such as the mark in front of a question. Both are empty when the tokenizer is of a kind that is not known here."""

    def __init__(self, file=None, *, sections=None):
        self.numbers, self.special, start = {}, {}, None
        entries = file.others().items() if sections is None else (((kind, i), memoryview(data)) for i, (kind, _, data) in enumerate(sections))
        for (kind, _), data in entries:
            if kind == "HF_Tokenizer_Zlib":  # eight bytes for the size in front
                whole = json.loads(zlib.decompress(data[8:].tobytes()))
                entries = whole["model"]["vocab"]
                self.numbers = dict(entries) if isinstance(entries, dict) else {entry[0]: number for number, entry in enumerate(entries)}
                self.special = {entry["content"]: entry["id"] for entry in whole.get("added_tokens") or []}
            if kind == "SP_Tokenizer":
                pieces = list(_pieces(data.tobytes()))
                self.numbers = {piece: number for number, (piece, _) in enumerate(pieces)}
                self.special = {piece: number for number, (piece, special) in enumerate(pieces) if special}
            if kind == "LlmMetadataProto":
                start = LlmMetadata.FromString(data.tobytes()).start_token
        self.space = next((letter for letter in SPACES if f"{letter}the" in self.numbers), "\u0120")
        self.longest = min(24, max(map(len, self.numbers), default=0))
        self.beginning = []  # the token in front of every text, if there is one
        if start and start.token_ids.ids:
            self.beginning = [start.token_ids.ids[0]]
        elif start and start.token_str in {**self.numbers, **self.special}:
            self.beginning = [{**self.numbers, **self.special}[start.token_str]]

    def cut(self, text):
        """The tokens of a text."""
        special, tokens = sorted(filter(None, self.special), key=len, reverse=True), []
        for part in re.split(f"({'|'.join(map(re.escape, special))})", text) if special else [text]:
            tokens += [self.special[part]] if part in self.special else self._words(part)
        return tokens

    def _words(self, text):
        spelled = SPACES[self.space]
        if self.space == "\u2581" and "\n" not in self.numbers:
            text = text.replace("\n", " ")
        text, tokens, at = "".join(spelled.get(c, c) for c in text), [], 0
        while at < len(text) and self.numbers:
            size = next((n for n in range(self.longest, 0, -1) if text[at : at + n] in self.numbers), None)
            if size:
                tokens.append(self.numbers[text[at : at + size]])
            at += size or 1
        return tokens

    def word(self, number):
        """How a message names this token."""
        text = self.text(number)
        return f"number {number}, which has no text" if text is None else repr(text)

    def text(self, number):
        """What this token stands for, or None."""
        written = next((x for x, n in {**self.numbers, **self.special}.items() if n == number), None)
        if written is None:
            return None
        if self.space == "\u2581" or written in self.special:
            return written.replace("\u2581", " ")
        plain = [*range(33, 127), *range(161, 173), *range(174, 256)]  # GPT-2 writes these bytes as they are, and the others from 256 on
        letters = {chr(byte): byte for byte in plain} | {chr(256 + n): byte for n, byte in enumerate(b for b in range(256) if b not in plain)}
        return bytes(letters.get(c, 63) for c in written).decode(errors="replace")


def _fields(data):
    """(field, kind, value) for every field of a protobuf message. The kind is 0 for a number, 2 for bytes with a length, 1 and 5 for 8 and 4 bytes.
    A damaged message is a ValueError."""
    at = 0

    def number():
        nonlocal at
        value = shift = 0
        while at < len(data) and shift < 70:
            byte = data[at]
            at, value, shift = at + 1, value | (byte & 127) << shift, shift + 7
            if byte < 128:
                return value
        raise ValueError("damaged number")

    while at < len(data):
        field, wire = divmod(number(), 8)
        if not field or wire not in (0, 1, 2, 5):
            raise ValueError("damaged field")
        if wire == 0:
            yield field, 0, number()
            continue
        size = number() if wire == 2 else {1: 8, 5: 4}[wire]
        if at + size > len(data):
            raise ValueError("a field is cut off")
        yield field, wire, data[at : at + size]
        at += size


def _pieces(data):
    """(text, whether it is a special one) for the entries of a SentencePiece model: field 1 of the message, wherever it stands. In each of
    them the text is field 1, a score field 2, and the kind field 3: 3 for control, 4 for defined by the user."""
    for field, wire, entry in _fields(data):
        if field != 1:
            continue
        if wire != 2:
            raise ValueError("damaged entry")
        own = {}
        for number, wire, value in _fields(entry):
            if wire != {1: 2, 3: 0}.get(number, wire):
                raise ValueError("damaged entry")
            own[number] = value
        yield own.get(1, b"").decode(), own.get(3) in (3, 4)
