"""Check the tokenizer read back from the new file, one token at a time."""
import json
from types import SimpleNamespace

from .check_stopped import NotFinished
from .container import Container
from .errors import Refused, Unusable
from .line_ends import KIND, only_line_ends, steps, unpack
from .pack import PAGE

BAD = "\ufffd"


def rows():
    """Each row is a sequence of byte tokens. Its prefixes include incomplete letters."""
    for count in (1, 2, 3):
        for letter in ("\u00e9", "\u5b57", "\U0001f600"):
            yield b"\n" * count + letter.encode()
    yield b"\n"
    yield "😀\n".encode()
    yield b"\xff\xfe"
    yield b"\n\n\xff\xfe"
    yield b"\n\xe2"
    yield b"\xff\n"
    yield "\n\n😀\n".encode()


def joined(tokens):
    """ByteFallback gives one replacement character per byte of an invalid run."""
    run = bytearray()
    for word in [*tokens, ""]:
        if len(word) == 6 and word.startswith("<0x") and word.endswith(">"):
            run.append(int(word[3:5], 16))
            continue
        if run:
            try:
                yield run.decode()
            except UnicodeDecodeError:
                yield BAD * len(run)
            run.clear()
        yield word


def decode(steps, tokens):
    """The steps of a Llama decoder that act on these rows of byte tokens."""
    for step in steps:
        kind = step["type"]
        if kind == "Replace" and (pattern := step["pattern"].get("String")):
            tokens = [word.replace(pattern, step["content"]) for word in tokens]
        elif kind == "ByteFallback":
            tokens = list(joined(tokens))
        elif kind == "Fuse":
            tokens = ["".join(tokens)]
    return "".join(tokens)


def runtime_texts(data, ids, prefixes):
    """Let the runtime read the actual section on a small model, even for a graph it cannot run here."""
    from .check_original import in_own_process
    from .check_template import small_model
    from .metadata import LlmMetadata

    config = SimpleNamespace(vocab=max(256, len(ids)), cache=512)
    notes = LlmMetadata(max_num_tokens=config.cache)
    notes.llm_model_type.generic_model.SetInParent()
    notes.stop_tokens.add().token_ids.ids.append(0)
    sections = [("LlmMetadataProto", {}, notes.SerializeToString()), (KIND, {}, data)]
    numbers = [[ids[word] for word in row] for row in prefixes]
    with small_model(None, config, None, sections=sections) as path:
        texts, error = in_own_process("fast.check_template", path, "detokenize", data=json.dumps(numbers))
    if error or len(texts) != len(numbers):
        raise Refused(f"LiteRT-LM could not read the test replies with the tokenizer ({error}).")
    return texts


def texts(data, prefixes, runtime):
    tokenizer, ids = unpack(data)
    flat = [step for _, _, step in steps([tokenizer["decoder"]])]
    # A small test vocabulary may lack some of the byte tokens. Exercise the decoder steps on those too.
    present = [row for row in prefixes if runtime and all(word in ids for word in row)]
    result = dict(zip(present, runtime_texts(data, ids, present))) if present else {}
    return result | {row: decode(flat, row) for row in prefixes if row not in result}


def finished(raw, before, after):
    """A valid reply must be identical. A broken byte run used to hide even its line ends."""
    try:
        expected = raw.decode()
    except UnicodeDecodeError:
        if before != BAD * len(raw):
            raise Refused(f"The old tokenizer read the broken bytes {raw!r} in an unexpected way.")
        expected = "".join("\n" if byte == 10 else BAD for byte in raw)
    else:
        if before != after:
            raise Refused(f"The finished reply changed for {raw!r}.")
    if after != expected:
        raise Refused(f"The new tokenizer gave the wrong text for {raw!r}.")


def check_rows(old, new, runtime):
    samples = [tuple(f"<0x{b:02X}>" for b in row) for row in rows()]
    prefixes = list(dict.fromkeys(row[:i] for row in samples for i in range(1, len(row) + 1)))
    before, after = (texts(data, prefixes, runtime) for data in (old, new))
    for raw, row in zip(rows(), samples):
        stable = ""
        for end in range(1, len(row) + 1):
            # The runtime waits to release trailing replacement characters until the letter is complete.
            shown = after[row[:end]].rstrip(BAD)
            if not shown.startswith(stable) or shown.count("\n") != raw[:end].count(b"\n"):
                raise Refused(f"The reply lost text after token {end} of {raw!r}.")
            stable = shown
        finished(raw, before[row], after[row])
    return {"rows": len(samples), "prefixes": len(prefixes), "runtime": runtime}


def check(lines, path, runtime, tokenizer=None):
    """Check every new section's place and sum, then read the tokenizer by its new offsets."""
    try:
        new = Container(path)
        end = PAGE
        for s in new.sections:
            if s.begin != -(-end // PAGE) * PAGE or s.end < s.begin or not s.items.get("sha256"):
                raise Refused(f"The new section {s.kind} has a wrong place or lacks its sum.")
            end = s.end
        if end != new.source.size or int.from_bytes(new.source.read(24, 8), "little") != PAGE:
            raise Refused("The new file or its header has the wrong length.")
        checked = new.check_hashes()
        found = [s for s in new.sections if s.kind == KIND]
        old = lines.container.data(lines.section)
        if len(found) != 1 or new.data(found[0]) != (tokenizer or lines.packed) or not only_line_ends(old, lines.packed):
            raise Refused("The new tokenizer differs from the old one with the line end step.")
        return {"sections_checked": checked} | check_rows(old, new.data(found[0]), runtime)
    except NotFinished:
        raise
    except Unusable as why:
        raise Refused(str(why)) from None
