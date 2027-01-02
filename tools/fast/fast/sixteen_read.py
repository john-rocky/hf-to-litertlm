"""Use read's token boundaries and file format for all three simulated readings."""
import json
import os
import zlib
from pathlib import Path
from types import SimpleNamespace

from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from . import pieces, progress, reading
from .chat_template import parts
from .given import opened
from .template_render import TemplateError, render
from .check_original import in_own_process
from .check_text import Vocabulary
from .errors import Refused, Unusable
from .pack import digest_of


LONG = 2112


def same_file(path, opened):
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns

    try:
        if identity(os.stat(path)) == identity(opened):
            return
    except OSError:
        pass
    raise Refused("The model file changed during the check. Run it again on a file that stays in place and unchanged.")


def vocabulary(container):
    other = {(s.kind, i): container.data(s) for i, s in enumerate(container.sections) if s.kind in ("LlmMetadataProto", "HF_Tokenizer_Zlib", "SP_Tokenizer")}
    vocab = Vocabulary(SimpleNamespace(others=lambda: other))
    cut, template = vocab.cut, ""
    for (kind, _), data in other.items():
        if kind == "LlmMetadataProto":
            template = LlmMetadata.FromString(data.tobytes()).jinja_prompt_template
        if kind == "HF_Tokenizer_Zlib":
            try:
                from tokenizers import Tokenizer
            except ImportError:
                if vocab.space == "Ġ":
                    # Byte-level BPE spells UTF-8 bytes outside the printable ranges with extra letters.
                    missing = [i for i in range(256) if not (33 <= i <= 126 or 161 <= i <= 172 or 174 <= i)]
                    letters = {b: chr(i + 256) for i, b in enumerate(missing)}
                    cut = lambda text: vocab.cut("".join(letters.get(b, chr(b)) for b in text.encode()))
                continue
            tokenizer = Tokenizer.from_str(zlib.decompress(data[8:]).decode())
            if hasattr(tokenizer, "compile"):  # from version 1.0 on
                tokenizer = tokenizer.compile()
            cut = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    return vocab, cut, template


def samples(container, slots, short=False):
    """Two finished chats and three texts. Keep the ids for a later GPU comparison."""
    slots = opened(slots)
    vocab, cut, template = vocabulary(container)
    texts = json.loads(Path(__file__).with_name("sample_text.json").read_text("utf8"))
    pieces = {}
    if template:
        for n, (q, a) in enumerate([("What is six times seven?", "Forty-two."), ("Name a planet.", "Mars.")]):
            messages = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            try:
                prompt = render(template, parts(messages), add_generation_prompt=False, enable_thinking=False)
            except TemplateError:  # the texts below are enough for the numbers
                break
            pieces[f"chat{n}"] = cut(prompt)[:min(slots, 128) + 1]
    for n, length in ((0, 48), (1, 48), (2, LONG)):
        text = "\n\n".join("\n".join(pair) for pair in texts[n:n + (2 if short else 32)])
        pieces[f"text{n}"] = (vocab.beginning + cut(text))[:min(slots, length) + 1]
    if any(len(ids) < 2 for ids in pieces.values()):
        raise Refused("cannot read the file's tokens")
    return pieces


def sample_positions(container, slots):
    pieces = samples(container, slots, short=True)
    result = {}
    for name, ids in pieces.items():
        if name.startswith("chat"):
            if not any(other[:-1] == ids[:9][:-1] for other in result.values()):
                result[name] = ids[:9]
            continue
        length = 8 if name == "text2" else 4
        # Run contiguous windows so that each includes reads from a nonempty state.
        for i in range(0, length, 4):
            start = (len(ids) - 1) * (i + 1) // (length + 1)
            result[f"{name}.{i//4}"] = ids[min(start, max(0, len(ids)-5)):][:5]
    return result


class Reading:
    def __init__(self, path, source, container, slots):
        self.path = Path(path)
        self.opened = container.source.stat
        self.pieces, self.number = pieces.load(source)
        progress.step("cutting the pieces into tokens")
        pairs = [[p["given"], p["rest"]] for p in self.pieces]
        cut, error = in_own_process(reading.__name__, path, data=json.dumps(pairs))
        self.runtime = "sixteen"
        if error:
            vocab, encode, _ = vocabulary(container)
            cut = [(bool(vocab.beginning and before[:1] == vocab.beginning), vocab.beginning + before, encode(b))
                   for a, b in pairs for before in [encode(a)]]
            self.runtime += " (approximate tokenizer)"
            progress.say("tokens    using the file vocabulary, check the token hashes before comparing readings")
        self.ids, self.ends, self.logs = {}, {}, {}
        room = min(opened(slots), reading.TOKENS)
        for p, (own, before, rest) in zip(self.pieces, cut, strict=True):
            name = p["id"]
            if own:
                raise Unusable(f"the piece {name} {reading.OWN_START}")
            if not before or not rest or len(before) + len(rest) > room:
                raise Unusable(f"piece {name} needs a nonempty front and rest and at most {room} tokens in all")
            self.ids[name], self.ends[name] = before + rest, (before, rest)

    def collect(self, walk, logs, modes):
        for i, mode in enumerate(modes):
            valid = not i or not walk.reports[i].get("invalid")
            self.logs[mode] = {}
            for name, s in walk.ranges.items():
                front, rest = self.ends[name]
                values = logs[i, s][len(front)-1:]
                scores = reading.as_scores(values.tolist()) if valid else [None] * len(rest)
                self.logs[mode][name] = reading.of_tokens(front), reading.of_tokens(rest), scores

    def write(self, out):
        progress.step("identifying the file and writing the readings")
        same_file(self.path, self.opened)
        try:
            digest = digest_of(self.path)
            bits = reading.bits_of(self.path)
        finally:
            same_file(self.path, self.opened)
        about = dict(format=reading.FORMAT, set=self.number, runtime=self.runtime, backend="cpu", gpu=None,
                     file=self.path.name, bytes=self.opened.st_size, sha256=digest, bits=bits,
                     pieces_sha256=pieces.digest(self.pieces), in_front="")
        readings = {}
        for mode, found in self.logs.items():
            if any(None in scores for _, _, scores in found.values()):
                readings[mode] = about | dict(floats=mode, pieces=[
                    dict(id=p["id"], kind=p["kind"], front=front, rest=rest, scores=scores)
                    for p in self.pieces for front, rest, scores in [found[p["id"]]]])
            else:
                readings[mode] = reading.with_pieces(about | dict(floats=mode), self.pieces, found)
        json.dump(readings, out, allow_nan=False)
        same_file(self.path, self.opened)


def arguments(parsers, run):
    from .arguments import add_threads

    p = parsers.add_parser("sixteen", help="check 16-bit activations on a CPU",
                           description="Compare fp16 and fp16_fp32_accum with fp32 on short, identical token histories. "
                           "Above 4,096 tokens keep sums in 32 bits. Files with an 8-bit cache are unsupported. "
                           "Check a proposed rewrite if neither passes. A GPU must verify the result. "
                           "Use a text-only file. The CPU reads the stored output width and limits the batch to fit memory.",
                           epilog="The scan reads decode metadata and samples weights. It cannot certify accuracy. "
                           "Use --ablate on a repaired local file to measure the effect of each kind of rounding.")
    p.add_argument("file", metavar="FILE")
    p.add_argument("--ablate", action="store_true", help="measure KL on this file with one group at a time in fp32 (seven walks, coarse kernels)")
    p.add_argument("--graph-only", action="store_true", help="scan the decoder tables and selected weight rows of FILE or an HTTPS URL, without scoring tokens")
    p.add_argument("--json", action="store_true", help="print a report for programs")
    p.add_argument("--pieces", help="pieces of text as for read")
    p.add_argument("--reading", metavar="OUT", help="write one reading per activation type, keyed by its name")
    add_threads(p, "the decoder")
    p.set_defaults(run=run)
