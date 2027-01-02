"""Keep the last mark of a reply when two stop sequences end at the same token."""
from . import line_ends, message_text

KIND = "LlmMetadataProto"
FORM = "metadata.stop_list"
MARKS = """ .,?!:;"')]}*"""
HOW = f"To fix only the stop list, run uv run fast.py file OLD.litertlm NEW.litertlm --form {FORM}"
KEPT = "The stop list needs no change."
NUMBERS = "The stop list names no mark in front of an end token as text. It stays as it is."
UNKNOWN = "The tokenizer or the stop list can not be read. The stop list stays as it is."
OTHER = "Changing the order would also change another stop. The stop list stays as it is."


def reader(kind, data):
    """Read a whole word by its number where it has one, and only then try breaking it up."""
    if kind == "SP_Tokenizer":
        from sentencepiece import SentencePieceProcessor

        tokenizer = SentencePieceProcessor(model_proto=bytes(data))

        def read(word):
            i = tokenizer.piece_to_id(word)
            return (i,) if i != tokenizer.unk_id() else tuple(tokenizer.encode(word))

        read.known = lambda i: 0 <= i < tokenizer.get_piece_size() and i != tokenizer.unk_id()
    elif kind == line_ends.KIND:
        import json
        from tokenizers import Tokenizer

        text = line_ends.text_of(data).decode()
        model = json.loads(text)["model"]
        tokenizer = Tokenizer.from_str(text)
        if hasattr(tokenizer, "compile"):  # from version 1.0 on
            tokenizer = tokenizer.compile()

        def read(word):
            i = tokenizer.token_to_id(word)
            return (i,) if i is not None else tuple(tokenizer.encode(word, add_special_tokens=False).ids)

        read.known = lambda i: i != model.get("unk_id") and tokenizer.id_to_token(i) not in (None, model.get("unk_token"))
    else:
        raise ValueError("unknown tokenizer")
    read.decode = tokenizer.decode
    return read


def cut(sequences, tokens):
    """Tokens read and tokens cut at the first stop. Only the first copy of a sequence enters the detector.
    At a tie, ProcessTokens remembers the length of the last sequence that finished."""
    progress = dict.fromkeys(map(tuple, sequences), 0)
    for count, token in enumerate(tokens, 1):
        length = 0
        for seq, at in progress.items():
            at = at + 1 if seq[at] == token else int(seq[0] == token)
            progress[seq] = at
            if at == len(seq):
                length = at
        if length:
            return count, length


def order(stops, ids, tails, decode):
    """Keep the order within each group, including duplicates. A number and a word can name the same end."""
    words = {s.token_str: seq for s, seq in zip(stops, ids) if s.token_str}
    bare = {seq for s, seq in zip(stops, ids) if len(s.token_ids.ids) == 1}
    bare.update(seq for word, seq in words.items() if any(w != word and w.endswith(word) for w in words))
    # A stop can itself end in another bare stop. Put the shortest last at every tie.
    rank = {end: 1 + sum(other != end and other[-len(end):] == end for other in bare) for end in bare}
    places = sorted(range(len(stops)), key=lambda i: rank.get(ids[i], 0))
    after = [ids[i] for i in places]
    if ids == after:
        return "", places

    # Try each entry as a reply. A shorter stop may already have ended it, for instance before a final line end.
    lost = []
    names = {seq: word for word, seq in words.items()}
    for seq in dict.fromkeys(ids):
        before, now = cut(ids, seq), cut(after, seq)
        if before == now:
            continue
        if now[0] != len(seq) or now[1] >= before[1]:
            return "", None
        suffix, marks = seq[-before[1]:], ""
        while len(suffix) > now[1]:
            word = names.get(suffix)
            end = tails.get(word)
            if not end or end not in bare or len(end) >= len(suffix) or suffix[-len(end):] != end:
                return "", None
            suffix, marks = end, marks + word[0]
        if len(suffix) != now[1] or decode(list(seq[:-now[1]])) != decode(list(seq[:-before[1]])) + marks:
            return "", None
        if marks not in lost:
            lost.append(marks)
    # Compare only the exact strings that can come back.
    return ("".join(lost) if all(len(m) == 1 for m in lost) else lost), places


def change(data, kind, tokenizer):
    """The new metadata, the marks and a reason where the original bytes must stay. `tokenizer` gives its bytes, which may have to be downloaded."""
    from .oldest import LlmMetadata, notes_about_model

    notes = notes_about_model(KIND, data)
    stops = list(notes.stop_tokens)
    marked = [s.token_str for s in stops if len(s.token_str) > 1 and s.token_str[0] in MARKS]
    if len(stops) < 2 or not marked:
        return None, "", NUMBERS if any(len(s.token_ids.ids) > 1 for s in stops) else KEPT
    try:
        read = reader(kind, tokenizer())
        ids = [tuple(s.token_ids.ids) or read(s.token_str) for s in stops]
        tails = {word: read(word[1:]) for word in marked}
        if not all(ids) or not all(read.known(i) for seq in ids for i in seq):
            return None, "", UNKNOWN
        lost, places = order(stops, ids, tails, read.decode)
    except ImportError as why:
        return None, "", f"Install {why.name} to check the stop list (pip install -r requirements.txt). The stop list stays as it is."
    except Exception:  # Older versions of tokenizers raise plain Exception for a tokenizer they cannot load.
        return None, "", UNKNOWN
    if not places:
        return None, lost, OTHER
    if not lost:
        return None, "", KEPT
    del notes.stop_tokens[:]
    notes.stop_tokens.extend(stops[i] for i in places)
    packed = notes.SerializeToString(deterministic=True)
    back, old = LlmMetadata.FromString(packed), LlmMetadata.FromString(bytes(data))
    same = back.stop_tokens == notes.stop_tokens
    del old.stop_tokens[:], back.stop_tokens[:]
    if not same or len(packed) != len(data) or back != old:
        return None, lost, "The new notes about the model would differ in more than the stop list."
    return packed, lost, None


def returned(old, new):
    """Whether two replies are the same, but for the mark that OLD's list cuts and NEW's keeps. Both files are paths."""
    from .container import Container

    a, b = (StopList(Container(path)) for path in (old, new))
    lost = set(a.lost) if a.sorted and not b.sorted else set()
    same = lambda x, y: x == y or y.startswith(x) and y[len(x):] in lost
    same.lost = lost
    return same


class StopList:
    """The new chat settings, with the tokenizer if the thought marks change too. `only` names the changes to take, None all of them."""
    token = tokenizer = thoughts = None
    sorted = taken = False

    def __init__(self, container, data=None, *, only=FORM, lines=None):
        self.container, self.section, self.packed = container, None, None
        self.lost, self.reason, self.message = "", KEPT, message_text.Mend()
        notes = [s for s in container.sections if s.kind == KIND]
        tokens = [s for s in container.sections if "Tokenizer" in s.kind]
        if len(notes) != 1 or len(tokens) != 1:
            self.reason = UNKNOWN
            return
        if data is None:
            data = container.data(notes[0])
        token = tokens[0]
        from .thought_marks import FORM as THOUGHTS

        wanted = (FORM, THOUGHTS, message_text.FORM) if only is None else (only,) if isinstance(only, str) else only
        self.message = message_text.change(data, token.kind, lambda: container.data(token))
        if message_text.FORM in wanted:
            self.reason = None if self.message.packed else message_text.OTHER + "." if self.message.lost else message_text.KEPT
            if self.message.packed:
                if lines:
                    lines.growth += len(self.message.packed) - len(data)
                self.taken, data = True, self.message.packed
        if FORM in wanted:
            self.packed, self.lost, self.reason = change(data, token.kind, lambda: container.data(token))
            self.sorted = bool(self.packed)
        elif THOUGHTS in wanted:
            self.reason = "The template needs no other thought marks."
        if THOUGHTS in wanted and token.kind == line_ends.KIND:
            from .oldest import notes_about_model
            from .thought_marks import change as thought_marks

            meta = notes_about_model(KIND, self.packed or data)
            self.tokenizer, self.thoughts = thought_marks(meta.jinja_prompt_template, lambda: (lines or container).data(token), meta)
            if only == THOUGHTS and self.thoughts and not self.tokenizer:
                self.reason = self.thoughts
            if self.tokenizer:
                self.token, self.packed = token, meta.SerializeToString(deterministic=True)
                if lines:
                    lines.growth += len(self.packed) - len(data) + max(0, len(self.tokenizer) - (token.end - token.begin))
        if self.taken:
            self.packed = self.packed or data
        if self.packed:
            self.section = notes[0]

    def report(self):
        note = {"thought_marks": self.thoughts, "thought_marks_checked": bool(self.token)} if self.thoughts else {}
        note |= self.message.report(self.taken)
        if not self.sorted:
            return note
        marks = " ".join("a space" if m == " " else m for m in MARKS if m in "".join(self.lost))
        what = f"Putting the end tokens last in the stop list keeps {marks} at the end of a reply."
        return note | {"stop_list": {"form": FORM, "what": what, "lost": self.lost, "command": HOW}}

    def expected(self, runtime):
        from .oldest import with_oldest_runtime

        return with_oldest_runtime(KIND, self.packed, runtime) if runtime else self.packed

    def parts(self, sections, runtime=None):
        """Replace the notes even where the graph and its sections were prepared ahead of time."""
        changes = {self.section.number: self.expected(runtime)}
        if self.token:
            changes[self.token.number] = self.tokenizer
        return [(kind, notes, (lambda k=kind: [changes[k]]) if kind in changes else pieces) for kind, notes, pieces in sections]

    def check(self, new, runtime=None):
        from .errors import Refused

        if self.token and [new.data(s) for s in new.sections if "Tokenizer" in s.kind] != [self.tokenizer]:
            raise Refused("The tokenizer differs from the planned thought marks.")
        found = [s for s in new.sections if s.kind == KIND]
        if len(found) != 1 or new.data(found[0]) != self.expected(runtime):
            raise Refused("The new notes about the model differ from the planned reply settings.")
