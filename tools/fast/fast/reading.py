"""The command `read`: how likely a .litertlm file finds pieces of text, token by token.

    uv run fast.py read FILE PIECES READING
    uv run fast.py read REPLIES

With one file of saved replies, show the counts for each set, including repeats in long replies.

PIECES is a file of the command `pieces`, or a JSON list of your own: [{"id": "1", "kind": "poem", "given": "Tyger Tyger, ", "rest": "burning bright"}].
The first part of a piece is given, and the released runtime (with --plain and --original the decoder of this tool) says for every token of the rest the
logarithm of its chance. The two parts are cut into tokens apart; together, with the start token and the text of --front, they may have 2,048 tokens,
and no more than the file has room for. READING holds the logarithms, and with them what tells `compare` whether readings may lie side by side: the
tokens as counts and SHA-256, the pieces, the runtime, the machine, and whether --fp32 was asked for.

A file can answer short questions well and still have lost a language, or lose the thread in a longer text. Rounding does that, and so can a graph
that a GPU computes otherwise. A reading shows it, beside the reading of a file that is known to be good.

LiteRT-LM 0.21.0 puts the start token that a file names in front of a first text by itself, so leave it out of yours. Some chat models find text without the
marks of their chat very unlikely. With --front "TEXT" the beginning of a chat stands right in front of every piece, for both files
the same.
"""
import codecs
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .passes import is_looped, needs_ynnpack
from . import __version__, given, progress
from .errors import Refused, Unusable

FORMAT = 1
TOKENS = 2048  # room for a piece and its front
ASKED = "fp32, asked for"
OWN_START = "begins with the start token of the model, and LiteRT-LM puts that there by itself: leave it out"


def of_tokens(tokens):
    """[how many, SHA-256 of their numbers with commas between them]."""
    return [len(tokens), hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()]


def as_scores(values):
    """The logarithms as a reading keeps them. The runtime may be off by the last digit of its floats; more than that is no chance."""
    return [min(0.0, round(x, 5)) if math.isfinite(x) and x < 1e-3 else None for x in values]


def bits_of(path):
    """How many bits a weight of the decoder takes in the mean, its scales not counted, or None when the graph can not be read."""
    from .check_file import BITS, File, is_moe
    from .gate import Fault

    try:
        graph, seen = File(path, check_gates=True).decoder, {}
        sub = graph.subgraph("decode")
        experts = {i for op in sub.operators if is_moe(graph, op) for i in op.inputs[3:9:2]}
        for i, tensor in enumerate(sub.tensors):
            size = math.prod(map(int, tensor.shape)) if tensor.shape is not None else 0
            if (i in experts or size >= 1024 and len(tensor.shape) == 2) and tensor.type in BITS and graph.stored(tensor) is not None:
                seen[graph.place(tensor)] = size, BITS[tensor.type]
        return round(sum(n * bits for n, bits in seen.values()) / sum(n for n, _ in seen.values()), 2) if seen else None
    except Fault:
        raise
    except Exception:  # a graph of a kind that this tool does not know is read by the runtime all the same
        return None


def floats_of(path, asked):
    from .check_file import File

    try:
        note = File(path).activation_note
    except Exception:
        note = None
    return ASKED if asked else note or "as the runtime chooses"


def with_pieces(about, pieces, found):
    """The reading, when it is whole: `found` = {id: (tokens in front, tokens of the rest, scores)}."""
    rows = []
    for p in pieces:
        front, rest, scores = found[p["id"]]
        if len(scores) != rest[0] or not rest[0] or not front[0] or None in scores:
            raise Unusable(f"{about['file']} gives the piece {p['id']} a score that is no logarithm of a chance" if None in scores else
                           f"the piece {p['id']} has {front[0]} tokens in front, {rest[0]} behind and {len(scores)} scores")
        rows.append({"id": p["id"], "kind": p["kind"], "front": front, "rest": rest, "scores": scores})
    return about | {"pieces": rows}


class InvalidRun(Unusable):
    """Even completed replies from this worker cannot be used."""


def changed(path):
    return InvalidRun(f"{path} changed or became unreadable. The run did not finish. Try again with a stable file and a new output name.")


def model_stamp(path):
    try:
        info = os.stat(path)
    except OSError:
        raise changed(path) from None
    return info.st_size, info.st_mtime_ns


def unchanged(path, stamp):
    if stamp is not None and model_stamp(path) != stamp:
        raise changed(path)


def model_digest(path, stamp):
    from .pack import digest_of

    try:
        digest = digest_of(path)
    except OSError:
        raise changed(path) from None
    unchanged(path, stamp)
    return digest


class RuntimeLog:
    def __init__(self, path):
        self.path, self.offset, self.tail = path, 0, ""
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.failure = None

    def check(self):
        from .check_answers import broken_kernel

        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            said = self.decoder.decode(stream.read())
            self.offset = stream.tell()
        text = self.tail + said
        self.tail = text[-32:]  # Longer than any of the kernel diagnostic prefixes.
        if fault := broken_kernel(text):
            self.failure = InvalidRun(f"The run did not finish because {fault}. Try again with --cpu and a new output name.")
            raise self.failure
        return said


def read(path, pieces, cpu=False, floats32=False, threads=8, front="", *, capacity=None, folder=None):
    """The reading of a file as a dict. `front` stands in front of every piece."""
    import importlib.metadata

    from .check_answers import _adapter, _own_process
    from .check_original import error_line
    from .pieces import digest

    stamp = model_stamp(path)
    about = {
        "format": FORMAT, "file": Path(path).name, "bytes": stamp[0], "sha256": model_digest(path, stamp), "bits": bits_of(path),
        "runtime": f"LiteRT-LM {importlib.metadata.version('litert-lm-api')}", "backend": "cpu" if cpu else "gpu", "floats": floats_of(path, floats32),
        "pieces_sha256": digest(pieces), "in_front": front,
    }
    found, picks = {}, {}
    with nullcontext(folder) if folder else tempfile.TemporaryDirectory(prefix="fast-read-") as folder:
        given, log = Path(folder, "pieces.json"), Path(folder, "log.txt")
        given.write_text(json.dumps([p | {"given": front + p["given"]} for p in pieces]), encoding="utf-8")
        command = [sys.executable, "-m", __name__, str(Path(path).absolute()), str(given), about["backend"], str(int(floats32)), str(threads), str(folder)]
        if capacity:
            command.append(str(capacity))
        unchanged(path, stamp)
        diagnostics, messages = RuntimeLog(log), []
        with open(log, "wb") as errors, _own_process(command, stdout=subprocess.PIPE, stderr=errors, text=True, cwd=Path(__file__).resolve().parents[1]) as process:
            for line in process.stdout:
                if line.startswith("{"):
                    messages.append(diagnostics.check())
                    unchanged(path, stamp)
                    x = json.loads(line)
                    if "opened" in x:
                        continue
                    if "new_engine" in x:
                        about["new_engine_for_every_piece"] = x["new_engine"]
                    else:
                        found[x["id"]] = x["front"], x["rest"], x["scores"]
                        if "picks" in x:
                            picks[x["id"]] = {key: x[key] for key in ("picks", "next", "missed", "reply") if key in x}
                        progress.part(f"piece {len(found)} of {len(pieces)}")
            code = process.wait()
        messages.append(diagnostics.check())
        said = "".join(messages)
        unchanged(path, stamp)
    if code or len(found) != len(pieces):
        raise Unusable(f"the runtime did not read all pieces of {path}: {error_line(said)[:300]} (exit {code}, after {len(found)} of {len(pieces)} pieces)")
    data = with_pieces(about | {"gpu": None if cpu else _adapter(said)}, pieces, found)
    if picks:
        for row in data["pieces"]:
            row.update(picks[row["id"]])
    return data


def numbers_of(m, start, count, least=0):
    """Rows of a stored matrix as 32-bit numbers."""
    codes = np.frombuffer(m.codes(start, count), "u1").reshape(count, -1)
    if m.bits in (16, 32):
        return codes.reshape(-1).view(f"<f{m.bits // 8}").astype("f4").reshape(count, -1)
    if m.bits == 8:
        whole = codes.view("i1")
    elif m.bits == 4:
        # Spread both nibbles into adjacent bytes, then sign extend together.
        pair = np.left_shift(codes, 4, dtype=np.uint16)
        pair |= codes
        pair &= 0x0F0F
        pair ^= 0x0808
        whole = pair.astype("<u2", copy=False).view("i1")
        whole -= 8
    else:
        whole = np.empty((count, m.shape[1]), "i1")
        for n in range(4):
            whole[:, n::4] = (codes << (6 - 2 * n)).view("i1") >> 6
    scales = np.frombuffer(m.scales(start, count), "<f2" if m.scale_bits == 16 else "<f4").astype("f4").reshape(count, -1)
    if least:
        np.maximum(scales, least, out=scales)
    return (whole.reshape(count, scales.shape[1], -1) * scales[:, :, None]).reshape(count, -1)


class PlainRefused(Unusable):
    """The file needs a feature the plain reader does not support."""


def of_the_file(path):
    """(what the plain decoder has to know, the rows of a matrix by its name, the vectors of tokens by their numbers), all out of the file. Its
    graph is shown to compute this decoder first; a file that this tool can not read is refused."""
    from types import SimpleNamespace

    from .check_expert_weights import tables_by_layer
    from .check_file import File, tables, is_moe
    from .check_run import look_up
    from .rewrite import opened
    from .stored import StoredFilter, StoredMatrix, StoredRow

    old = fault = None
    try:
        old = opened(path)
    except Refused as why:
        fault = why
    if old and (old.front is not None or old.config.given_rotation):
        raise Unusable("--plain cannot run the operators before the layers in this file. Run read without --plain.")
    file = File(path)
    try:  # what is wrong with a router says more than what the reader of whole files says
        experts = any(is_moe(file.decoder, op) for op in file.decoder.subgraph("decode").operators)
        routing = old.experts.routing if old and old.experts else None
        banks = tables_by_layer(file.decoder, "decode", rebuild=True, mixture=routing) if experts else {}
    except Refused as why:
        raise PlainRefused(str(why)) from None
    if fault:
        raise PlainRefused(f"--plain reads the numbers of files that this tool knows, and not of {path}: {fault}")
    c = old.config
    if c.mamba_heads or not all(isinstance(m, (StoredMatrix, StoredRow)) for m in old.matrices.values()):
        raise PlainRefused("Use --cpu to read this graph with the runtime.")

    vectors = {name: m for name, m in old.matrices.items() if isinstance(m, StoredRow)}
    for name, m in old.matrices.items():
        if isinstance(m, StoredFilter):
            vectors[name] = SimpleNamespace(codes=lambda start, count, m=m: m.floats().tobytes())
    table = tables(file)[0]
    reader = SimpleNamespace(config=c, vectors=vectors, only_on_a_gpu=file.only_on_a_gpu)
    if old.experts:
        reader.expert_answer = stored_experts(old, banks)

    def rows(name):
        layer, _, role = name.rpartition(".")
        if role == "shared_gate" and old.experts and (part := old.experts.parts["decode"][int(layer)]).with_gate:
            return numbers_of(old.matrices[layer + ".expert_router"], part.n, 1)
        m = old.matrices[name]
        return numbers_of(m, 0, m.shape[0])

    rows.head = lambda start, n: numbers_of(old.matrices["head"], start, n)
    return reader, rows, lambda tokens: look_up(table, np.array(tokens))


def stored_experts(old, banks):
    """Use only the router layouts whose normalization can be read from the graph without a checkpoint."""
    from .grouped_experts import grouped
    from .reference import ACTIVATIONS

    parts = old.experts.parts["decode"]
    mixtures = {}
    for layer, part in parts.items():
        if not np.all(part.moe.inputs[-1].values() == 1) or "gate_codes" not in part.weights:
            raise PlainRefused(f"Use --cpu to read the expert layout in layer {layer + 1}.")
        mixtures[layer] = banks[layer]["up"].mixture

    def answer(layer, x, scores, pool):
        m, part = mixtures[layer], parts[layer]
        gate = None
        if m.inside and layer in old.config.gated_shared:
            gate = scores[:, m.padded] if part.with_gate else x @ numbers_of(old.matrices[f"{layer}.shared_gate"], 0, 1).T
        bias = banks[layer]["up"].bias if m.bias else None
        return grouped(x, scores[:, :m.experts], m, ACTIVATIONS[part.moe.attributes["activation"]],
                       lambda name, e: banks[layer][name].floats(e), pool, bias=bias, shared_gate=gate)

    return answer


def of_the_original(folder, slots, passes=None):
    from .read_hf import read_model

    original = read_model(folder, slots, passes)
    whole = lambda name: original.weights[name].rows(0, original.weights[name].shape[0])
    if not getattr(original.config, "hybrid", None):
        whole.head = original.weights["head"].rows
    return original, whole, lambda tokens: np.concatenate([original.weights["embed"].rows(t, 1) for t in tokens])


def of_both(file, folder, slots):
    """The numbers of the file in the decoder that the settings of the original describe. A file does not say all of them, such as how a router makes its shares."""
    from . import spread
    from .check_file import tables
    from .check_model import with_file_vectors
    from .check_products import Products
    from .check_run import look_up
    from .read_hf import read_model

    original = read_model(folder, slots, file.passes)
    if getattr(original.config, "hybrid", None):
        from .hybrid_proof import opened, stored, unpack

        bound = stored(opened(file.path), original.weights | original.vectors)
        return original, lambda name: unpack(bound[name]), None
    if file.spread:
        original, _ = spread.turned(original)
    original = with_file_vectors(original, file.path)
    products = Products(file, original)
    table = tables(file)[0]
    rows = lambda name: products.rows(name, 0, original.weights[name].shape[0])
    rows.head = lambda start, n: products.rows("head", start, n)
    return original, rows, lambda tokens: look_up(table, np.array(tokens)), products


def identity(source):
    """What tells one original from another: its revision on Hugging Face, or the SHA-256 of those of its files."""
    from .pack import digest_of

    return source.revision or hashlib.sha256(" ".join(digest_of(source.folder / name) for name in ["config.json", *source.read]).encode()).hexdigest()


def read_plainly(path, pieces, model=None, threads=8, front="", numbers=False):
    """The same by the plain decoder of this tool, in 32-bit floats: the numbers that the file holds, or with `model` those of that original.
    With `numbers` too the original gives the settings, and the file the numbers of its matrices. Of the runtime only the tokenizer is asked. All pieces pass a layer together, so one layer is in memory at a time."""
    from concurrent.futures import ThreadPoolExecutor

    from .check_file import File
    from .check_original import in_own_process
    from .check_texts import chances
    from .find_model import find_model
    from .pieces import digest

    products = None
    if not model and is_looped(path):
        raise Refused("To read dory2 with the plain decoder, use --original MODEL instead of --plain.")
    stamp = model_stamp(path)
    cut, error = in_own_process(__name__, path, data=json.dumps([[front + p["given"], p["rest"]] for p in pieces]))
    unchanged(path, stamp)
    if error:
        raise Unusable(f"the released runtime does not cut the pieces into tokens: {error}")
    file = File(path)
    room = min(TOKENS, given.opened(file.decoder.slots()))
    for p, (own_start, before, rest) in zip(pieces, cut, strict=True):
        if own_start:
            raise Unusable(f"the piece {p['id']} {OWN_START}")
        if not before or not rest or len(before) + len(rest) > room:
            raise Unusable(f"the piece {p['id']} has {len(before)} tokens in front and {len(rest)} behind; it needs both, and there is room for {room}")
    if model:
        source = find_model(model)
        source.get_weights(lambda text: progress.step(f"downloading {text}"))
    if model and not numbers:
        about = {"file": source.in_words(), "bytes": None, "sha256": identity(source), "bits": None}
        decoder, rows, vectors = of_the_original(source.folder, room, file.passes)
    else:
        about = {"file": Path(path).name, "bytes": stamp[0], "sha256": model_digest(path, stamp), "bits": bits_of(path)}
        decoder, rows, vectors, *more = of_both(file, source.folder, room) if model else of_the_file(path)
        products = more[0] if more else None
    progress.step(f"the plain decoder reads {len(pieces)} pieces", progress.BY_SIZE)
    texts = [before + rest for _, before, rest in cut]
    if getattr(decoder.config, "hybrid", None):
        from . import hybrid_reference as hybrid

        weights = {k: rows(k) for k in decoder.weights | decoder.vectors} if numbers else hybrid.numbers(decoder)
        keys = hybrid.keys_of(decoder)
        scores = []
        for tokens in texts:
            logits = hybrid.decode(decoder.config, weights, tokens, keys)[0][:-1]
            logits -= logits.max(1, keepdims=True)
            scores.append((logits[np.arange(len(logits)), tokens[1:]] - np.log(np.exp(logits).sum(1))).tolist())
    else:
        with ThreadPoolExecutor(threads) as pool:
            scores = chances(decoder, rows, vectors, texts, pool, progress.part, products)
    unchanged(path, stamp)
    about = {"format": FORMAT} | about | {"runtime": f"the plain decoder of fast.py {__version__}", "backend": "plain", "floats": "fp32", "gpu": None, "pieces_sha256": digest(pieces), "in_front": front}
    return with_pieces(about, pieces, {p["id"]: (of_tokens(before), of_tokens(rest), as_scores(s[len(before) - 1 :])) for p, (_, before, rest), s in zip(pieces, cut, scores, strict=True)})


def add_read_command(parsers):
    import argparse

    from .arguments import add_threads

    p = parsers.add_parser("read", help="how likely a file finds pieces of text", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", metavar="FILE", help="the .litertlm file")
    p.add_argument("pieces", metavar="PIECES", help="a file of the command pieces, or a JSON list of your own")
    p.add_argument("out", metavar="READING", help="the JSON file to write")
    p.add_argument("--cpu", action="store_true", help="read on a CPU. The runtime rounds what goes into a matrix product to 8 bits there, so lay it only beside another reading on a CPU")
    p.add_argument("--fp32", action="store_true", help="ask for 32-bit floats whatever the file says, for both files: does a loss change with them? Such a reading clears no file")
    p.add_argument("--plain", action="store_true", help="compute with the plain decoder of this tool instead of the runtime, in 32-bit floats, for a file that this tool can read. Needs no GPU, takes long for a large model, and says what the numbers of the file are worth, not what a GPU makes of them")
    p.add_argument("--original", metavar="MODEL", dest="author", help="read the author's own weights with the plain decoder: a folder, or a name on Hugging Face. FILE, a file of the same model, gives the tokenizer. With --plain it reads the numbers of FILE instead and takes only the settings of MODEL: so --plain reads every kind of file that model writes")
    p.add_argument("--front", default="", metavar="TEXT", help="text right in front of every piece, such as the beginning of a chat")
    add_threads(p, "reading on a CPU")
    p.set_defaults(run=_run)

    # Optional file names would stop argparse at the first option between them.
    saved = argparse.ArgumentParser(prog=p.prog, add_help=False)
    saved.add_argument("file", nargs="?")
    add_threads(saved)
    saved.set_defaults(run=_run, out=None)
    full = p.parse_known_args

    def parse(words, namespace=None):
        one, more = saved.parse_known_args(words, namespace)
        return (one, more) if one.file is not None and not more else full(words, namespace)

    p.parse_known_args = parse


def _run(a):
    from .new_file import need_runtime, whole_or_none
    from .next_steps import quoted
    from .pieces import load

    if a.out is None:
        from . import asking, right

        header, rows = right.load(a.file, allow_stop=True)
        asking.show([name for name in header["sets"] if any(r["set"] == name for r in rows)], rows, {})
        if stop := header["stop"]:
            print("stopped   after {stopped} of {of} questions. {why}".format(**stop))
        return 0
    plain = a.plain or a.author
    if plain and (a.cpu or a.fp32):
        raise Unusable("--plain and --original compute in 32-bit floats on the processor by themselves")
    need_runtime()
    pieces, number = load(a.pieces)
    if not os.path.isfile(a.file) or not a.file.endswith(".litertlm"):
        raise Unusable(f"{a.file} is no .litertlm file")
    if plain or a.cpu:
        from .container import Container
        from .pictures import drafted

        if notes := drafted(Container(a.file)):
            if plain:
                raise Unusable("For a plain reading, use the picture file from before draft.")
            if notes.get("backend_constraint") == "gpu":
                raise Unusable("This file requires a GPU. Run read without --cpu.")
    with whole_or_none(a.out) as out:
        if plain:
            reading = read_plainly(a.file, pieces, a.author, a.threads, a.front, a.plain)
        else:
            progress.step(f"the released runtime reads {len(pieces)} pieces", progress.BY_SIZE)
            reading = read(a.file, pieces, a.cpu, a.fp32, a.threads, a.front)
        from .coverage import readings
        reading["coverage"] = readings([reading], len(pieces), "read")
        json.dump({"set": number} | reading, out)
    print(*reading["coverage"]["lines"], sep="\n")
    by = {}
    for p in reading["pieces"]:
        by.setdefault(p["kind"], []).extend(p["scores"])
    where = reading["gpu"]["name"] if reading["gpu"] else reading["runtime"] if plain else f"a {reading['backend'].upper()}"
    print(f"read      {len(pieces)} pieces, {sum(map(len, by.values())):,} tokens on {where}; the logarithm of a token's chance in the mean:")
    print("          " + ", ".join(f"{kind} {sum(s) / len(s):.3f}" for kind, s in by.items()))
    print(f"written   {a.out}. These numbers say something only beside those of another file of the same model: uv run fast.py compare REFERENCE {quoted(a.out)}")
    return 0


def runtime_room(path, limit):
    from .check_file import File

    try:
        slots = File(path).decoder.slots()
        return min(limit, given.opened(slots))
    except (Refused, Unusable, KeyError, AttributeError, ValueError, OSError):
        return limit  # the runtime also reads files whose graphs this tool does not know


def attention_capacities(path):
    from .check_file import File
    from .metadata import LlmMetadata

    file = File(path)
    slots = file.decoder.slots()
    asked = next((LlmMetadata.FromString(data.tobytes()).max_num_tokens for (kind, _), data in file.others().items() if kind == "LlmMetadataProto"), 0)
    return sorted({given.by_itself(slots, asked), given.largest_room(slots)})


def probe(engine, piece, room):
    from bisect import bisect_left
    from .prompt_graphs import text_of

    bos, ends = engine.bos_token_id, engine.eos_token_ids
    count = lambda text: len(engine.tokenize(text)) + (bos is not None)
    after = piece.get("after", 0)
    # Leave one slot to score a token after each greedy choice.
    limit = min(room // 3, room - after - 2) if after + 4 <= room else room // 3
    for front, rest in ((piece["given"], piece["rest"]), ("A", "ab"), (" 7", " 1 2 3"), ("a", "abc")):
        try:
            while rest and len(engine.tokenize(rest)) > limit:
                rest = rest[:-1]
            behind = engine.tokenize(rest)
            high = room - len(behind)
            if after:
                low = min(after + 1, high - 1) if after + 4 <= room else max(2, high - 8)
                if front == piece["given"]:
                    front = text_of(count, low, high, tail=front) or text_of(count, low, high)
                else:
                    front *= bisect_left(range(high), low, lo=1, key=lambda n: count(front * n))
            if not front or not engine.tokenize(front) or count(front) >= high or len(behind) < 2:
                continue
            tokens = engine.tokenize(front) + behind
            if bos in tokens or any(tokens[i:i + len(end)] == end for end in ends for i in range(len(tokens))):
                continue
            prefixes = [engine.detokenize(behind[:i]) for i in range(1, len(behind))]
            if all(engine.tokenize(t) == behind[:i] for i, t in enumerate(prefixes, 1)):
                return front, rest, ["", *prefixes]
        except (ValueError, RuntimeError, KeyError, TypeError, IndexError):
            continue
    raise SystemExit(f"error: not settled. Could not encode {piece['id']} or its alternatives at capacity {room}.")


def _main(path, pieces, backend, floats32, threads, folder, capacity=None):
    import litert_lm as lm

    pieces, more = json.loads(Path(pieces).read_text(encoding="utf-8")), {"cache_dir": ":nocache"}
    where = lm.Backend.GPU()
    if backend == "cpu":
        where = lm.Backend.CPU(thread_count=int(threads))
        more = {"cache_dir": folder, "enable_ynnpack": needs_ynnpack(path)}
    if int(floats32):
        more["activation_data_type"] = lm.ActivationDataType.FLOAT32

    room = int(capacity) if capacity else runtime_room(path, TOKENS)

    def open_engine():
        return lm.Engine(path, backend=where, max_num_tokens=room, enable_benchmark=True, **more)

    replied = False

    def score(engine, piece, warming=False):
        nonlocal replied
        if capacity:
            prompt, target, prefixes = probe(engine, piece, room)
            missed = []
            if not prompt.endswith(piece["given"]) or target != piece["rest"]:
                missed.append("original text")
            piece = piece | {"given": prompt, "rest": target}
        own, given, rest = engine.bos_token_id, engine.tokenize(piece["given"]), engine.tokenize(piece["rest"])
        if own is not None and given[:1] == [own]:
            raise SystemExit(f"error: the piece {piece['id']} {OWN_START}")
        front = given if own is None else [own, *given]
        if not front or not rest:
            raise SystemExit(f"error: the piece {piece['id']} has {len(front)} tokens in front and {len(rest)} behind; it needs both")
        if len(front) + len(rest) > room:
            raise SystemExit(f"error: the piece {piece['id']} needs {len(front) + len(rest)} tokens and there is room for {room}")
        with engine.create_session(apply_prompt_template=False) as session:
            session.run_prefill([piece["given"]])
            took = session.get_benchmark_info().last_prefill_token_count
            if took != len(front):
                raise SystemExit(f"error: {piece['id']}: the runtime took {took} tokens in front, and {len(front)} were counted")
            scores = session.run_text_scoring([piece["rest"]]).token_scores[0]
        if len(scores) != len(rest):
            raise SystemExit(f"error: {piece['id']}: {len(scores)} chances for {len(rest)} tokens")
        result = {"id": piece["id"], "front": of_tokens(front), "rest": of_tokens(rest), "scores": as_scores(scores)}
        if capacity:
            if len(front) <= piece.get("after", 0):
                missed.append(f"past {piece['after']} tokens")
            greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
            result.update(picks=[], next=[], missed=missed)
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=1) as session:
                session.run_prefill([prompt])
                for i, prefix in enumerate(prefixes):
                    with session.clone() as copy:
                        if prefix:
                            copy.run_prefill([prefix])
                        answer = copy.run_decode()
                        ids = getattr(answer, "token_ids", None)
                        pick = ids or (answer.texts or [""])[0]
                        result["picks"].append(pick)
                        if not ids:
                            # Score from the sampled state. Re-encoding the text can give a different ID.
                            try:
                                value, = as_scores(copy.run_text_scoring([prefixes[1]]).token_scores[0])
                                if not pick or value is None:
                                    raise ValueError("empty reply or missing score")
                            except Exception as error:
                                raise SystemExit(f"error: not settled. {piece['id']} token {i + 1} has no clear next score ({error}).")
                            result["next"].append(value)
            if not warming and not replied:
                # One decode lets the reply graph continue from its own choices. A reply that ends at once says little, so the next piece answers too.
                limit = min(24, room - len(front))
                with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=limit) as session:
                    session.run_prefill([prompt])
                    answer = session.run_decode()
                    ids = getattr(answer, "token_ids", None)
                    if not ids:  # LiteRT-LM 0.21 returns only text.
                        text = (answer.texts or [""])[0]
                        ids = engine.tokenize(text) if text else []
                        if text and (not ids or len(ids) > limit or "\ufffd" in text or engine.detokenize(ids) != text):
                            raise SystemExit(f"error: not settled. Cannot tell the tokens of the reply for {piece['id']}.")
                        ends = [0, *(len(os.path.commonprefix([text, engine.detokenize(ids[:i])])) for i in range(1, len(ids) + 1))]
                        ids = [text[a:b] for a, b in zip(ends, ends[1:])]
                    result["reply"] = ids
                    replied = len(ids) >= 8
        return result

    with open_engine() as engine:
        print('{"opened": true}', flush=True)
        first, _, again = (score(engine, piece, warming=True) for piece in (pieces[0], pieces[min(1, len(pieces) - 1)], pieces[0]))
        forgets = first == again if capacity else first["scores"] == again["scores"]  # does the engine know nothing of what it has read before?
        print(json.dumps({"new_engine": not forgets}), flush=True)
        for piece in pieces if forgets else []:
            print(json.dumps(score(engine, piece)), flush=True)
    for piece in [] if forgets else pieces:
        with open_engine() as engine:
            print('{"opened": true}', flush=True)
            print(json.dumps(score(engine, piece)), flush=True)


def _cut(path):
    """[does the text begin with the start token of the file, the tokens in front with that token, those of the rest] of every piece."""
    import litert_lm as lm

    with tempfile.TemporaryDirectory(prefix="fast-read-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), max_num_tokens=runtime_room(path, 512), cache_dir=cache) as engine:
        own = [] if engine.bos_token_id is None else [engine.bos_token_id]
        cut = [[engine.tokenize(given), engine.tokenize(rest)] for given, rest in json.load(sys.stdin)]
    print(json.dumps([[bool(own) and front[:1] == own, own + front, rest] for front, rest in cut]))


if __name__ == "__main__":
    (_main if len(sys.argv) > 2 else _cut)(*sys.argv[1:])
