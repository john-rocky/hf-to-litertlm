"""Check the packed decoder, the two small models and the weights, then sample precision, the GPU path and greedy replies.

A changed token needs a near tie in the plain decoder, and so does every token behind it. Acceptance is a separate test.
"""
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path

import numpy as np

from . import check_draft_range, check_draft_source, precision, progress
from .check_conditions import compare_conditions
from .check_file import File, Line
from .check_opens import check_opens, reason_not_to_ask
from .check_stopped import NotFinished, Stopped, guarded, not_finished, raise_own_fault, reason, retry, twice, why_stopped
from .draft_replay import scores_behind
from .errors import Refused, Unusable
from .graph import WEIGHT, tfl
from .pack import STORED, Weight
from .passes import needs_ynnpack

TASKS = (  # (what the reply is, the question, what a right reply holds). Drafts are often right in a list, and seldom in prose
    ("a word", "What is the capital of Italy? Answer with one word.", re.compile(r"\b(rome|roma)\b", re.I)),
    ("a list", "Write the numbers from 1 to 40, separated by commas, and nothing else.", re.compile(r"1\D+2\D+3\D+4\D+5\D+6\D+7\D+8\D+9\D+10\D+11\D+12")),
    ("code", "Write a Python function that returns the n-th Fibonacci number. Only the code, please.", re.compile(r"def ")),
    ("prose", "Describe a morning in a small harbour town in about 100 words.", re.compile(r"\b(harbou?r|sea|boats?|fish\w*)\b", re.I)),
)
PASSAGE = "The ferry leaves the east pier at dawn. Bring a blue ticket, a warm coat and a map of the island."
COPY_TASKS = (TASKS[0], ("a quotation", f"Repeat exactly, with no introduction.\n\n{PASSAGE}", re.compile("east pier")), *TASKS[2:])
TOKENS = 160  # for one reply
CONTEXT = 1024
# Tokens for each pass, where one is a pass without any use of its drafts. MiniCPM5-2B with openbmb/MiniCPM5-2B-DSpark and 4 drafts, these questions:
# 3.3 with the layers that the draft model was trained on, 2.1 with layers two to four places behind them, and 1.0 with the first five layers or with the right ones in reverse.
KEPT = 1.5
NEAR = 1.0  # how far below the best score of the plain decoder a token of a right reply may lie. A GPU rounds, and takes another token where two lie close.
SCALES = "_scales"


def _plain(file):
    """Undo proved factors for the graph and weight comparisons only."""
    from .check_lift import without_lift

    return without_lift(file) if file.activation_note in precision.NOTES.values() else file


def lines(both, path, a):
    """Yields (name, Line). `both` holds what was proved and computed (drafting.py)."""
    progress.step("the checks graphs and numbers: the new file is read again")
    file = File(path)
    try:
        plain = _plain(file)
    except Refused as why:
        yield "graphs", Line(False, str(why))
        return
    yield "graphs", compare_graph(file, both.graph, both.matrices, File(a.old), plain=plain)
    prepared = compare_numbers(file, both.graph, both.matrices, plain=plain)
    yield "numbers", check_draft_source.compare(a.old, file, a.path, prepared) if prepared.passed else prepared
    if a.drafter == "copy":
        top = both.range["largest_digit"]
        yield "range", Line(top <= 2048, f"token digits up to {top} are exact in 16 bits, lookup uses INT32")
    else:
        yield "range", Line(None, "not asked: --no-test") if a.no_test else check_draft_range.compare(file, both.tokens, both.range, a.threads)
    yield "opens", Line(None, "not asked: --no-test") if a.no_test else check_opens(a.old, path, a.gpu, reason_not_to_ask(a))
    yield from replies(file, a, both.drafts)


def replies(file, a, drafts):
    if file.only_on_a_gpu and not a.gpu:
        if a.no_test or a.no_gpu:
            yield "replies", Line(None, "This file needs a GPU. Run draft with --gpu and a new output name to check replies.")
        else:
            yield "replies", not_finished("Only a GPU can run this file. Replies remain unchecked. Run draft with --gpu and a new output name.", again=False)
        return
    if a.no_test:
        yield "replies", Line(None, "not asked: --no-test")
        return
    pending = None
    for backend in ([] if file.only_on_a_gpu else ["cpu"]) + ["gpu"] * bool(a.gpu):
        times = "three times" if a.drafter == "copy" else "twice"
        where = "on the GPU" if backend == "gpu" else "on this processor"
        progress.step(f"the check replies: the released runtime answers {len(TASKS)} questions {times} {where}", progress.BY_SIZE)
        try:
            options = {"copy": True} if a.drafter == "copy" else {}
            if backend == "cpu":
                line = cpu_replies(file, a.old, a.threads, drafts, **options)
            else:
                line = compare_replies(file.path, backend, a.threads, drafts, old=a.old, **options)
        except NotFinished as why:
            line = not_finished(str(why), why.again)
        # The writer stops at the first unfinished check. Ask the GPU before reporting a CPU limitation.
        if backend == "cpu" and a.gpu and line.details.get("int2_unavailable"):
            pending = line
        else:
            yield "replies", line
    if pending:
        yield "replies", pending

def same(a, b):
    """Whether two parts of a graph are equal, field by field."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal([] if a is None else a, [] if b is None else b)
    if a is None or isinstance(a, (bool, int, float, str, bytes)):
        return a == b
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(same, a, b))
    return type(a) is type(b) and all(same(x, getattr(b, name)) for name, x in vars(a).items())


def check_looped(file, language):
    """Check all visits and CPU bodies before reusing the decoder weights."""
    from .pass_graph import write

    graph = write(language.config, language.lengths, legacy=language.legacy)
    if where := difference(tfl.ModelT.InitFromPackedBuf(graph, 0), file.decoder.model, language.matrices):
        raise Refused(f"The dory2 decoder differs from the expected graph because {where}.")
    expected = language.matrices.copy()
    for visit, first in check_draft_source.shared_weights(language.config):
        expected[visit] = expected[first]
    line = compare_numbers(file, graph, expected)
    if not line.passed:
        raise Refused(line.sentence)


def compare_graph(file, proved, matrices=None, old=None, *, plain=None):
    """The numbers of the weights have a line of their own; everything else has to be as in `proved`."""
    try:
        model = (plain or _plain(file)).decoder.model
    except Refused as why:
        return Line(False, str(why))
    graph = tfl.ModelT.InitFromPackedBuf(proved, 0)
    where = difference(graph, model, matrices)
    if where:
        return Line(False, f"the file does not hold the graphs that were proved: {where}")
    fault = compare_conditions(old, file)
    if fault:
        return fault
    count = sum(len(g.operators) for g in file.decoder.model.subgraphs)
    return Line(True, f"the {len(graph.signatureDefs)} graphs are the ones that were proved, {count:,} operators. Static checks found no known GPU incompatibility in the decoder")


def packed_operators(graph, matrices):
    """Apply the two changes to the proved operators using only the storage plan and OLD."""
    codes = graph.operatorCodes
    product, widen = tfl.BuiltinOperator.FULLY_CONNECTED, tfl.BuiltinOperator.DEQUANTIZE
    halves, products = {}, []

    def add(kind, version):
        code = tfl.OperatorCodeT()
        code.builtinCode = code.deprecatedBuiltinCode = kind
        code.version = version
        codes.append(code)
        return len(codes) - 1

    for g in graph.subgraphs:
        extra, low = len(g.tensors), {}
        for i, t in enumerate(g.tensors):
            if not t.name.startswith(WEIGHT.encode()):
                continue
            name = t.name[len(WEIGHT):].decode()
            w = Weight(name, matrices)
            if w.bits == 2:
                low[i] = w.parts
            if w.bits == 16 and not getattr(w.parts[0], "inside", False):
                if (codes[-1].builtinCode, codes[-1].version) != (widen, 3):
                    add(widen, 3)
                op = tfl.OperatorT()
                op.opcodeIndex, op.inputs, op.outputs = len(codes) - 1, [extra], [i]
                g.operators.insert(0, op)
                halves.setdefault(id(g), {})[i] = extra
                extra += 1
            if w.block:
                extra += 1  # the scale tensor precedes any later half matrix
        for op in g.operators:
            code = codes[op.opcodeIndex]
            if code.builtinCode == product and op.inputs[1] in low:
                version = max(getattr(getattr(m, "tensor", None), "version", code.version) for m in low[op.inputs[1]])
                products.append((op, version))
    versions = {c.version: i for i, c in enumerate(codes) if c.builtinCode == product}
    for op, version in products:
        if version not in versions:
            versions[version] = add(product, version)
        op.opcodeIndex = versions[version]
    return halves


def difference(graph, model, matrices=None):
    """Compare with a fresh copy of the proved model, including the operators required by packing."""
    halves = packed_operators(graph, matrices) if matrices and any(m.bits in (2, 16) for m in matrices.values()) else {}
    for name in ("operatorCodes", "signatureDefs"):
        if not same(getattr(graph, name), getattr(model, name)):
            return f"its {name} are others"
    if len(graph.subgraphs) != len(model.subgraphs):
        return f"it has {len(model.subgraphs)} parts, and not {len(graph.subgraphs)}"
    for a, b in zip(graph.subgraphs, model.subgraphs):
        name = (a.name or b"").decode()
        if not (same(a.inputs, b.inputs) and same(a.outputs, b.outputs) and same(a.operators, b.operators)):
            return f"an operator of {name} is another one, or is connected in another way"
        links = halves.get(id(a), {})
        if len(b.tensors) < len(a.tensors) or any(i >= len(b.tensors) for i in links.values()):
            return f"{name} lacks a tensor"
        if any(i not in links.values() and not t.name.decode().endswith(SCALES) for i, t in enumerate(b.tensors) if i >= len(a.tensors)):
            return f"{name} has a tensor more"
        if any(t.isVariable for t in b.tensors[len(a.tensors):]):
            return f"{name} has a variable in place of a weight"
        for i, (x, y) in enumerate(zip(a.tensors, b.tensors)):
            weight = x.name.startswith(WEIGHT.encode())
            if x.isVariable != y.isVariable:
                return f"the variable flag of {y.name.decode()} in {name} differs"
            if i in links:
                half = b.tensors[links[i]]
                if (y.name != x.name[len(WEIGHT):] + b"_as_32_bits" or y.type != STORED[32] or y.buffer or y.externalBuffer
                        or not same(x.shape, y.shape) or half.type != STORED[16] or half.isVariable):
                    return f"{name} widens {x.name.decode()} incorrectly"
                y = half
            if not same(x.shape, y.shape) or not weight and (x.type != y.type or x.externalBuffer != y.externalBuffer
                    or not same(graph.buffers[x.buffer], model.buffers[y.buffer])):
                return f"the tensor {y.name.decode()} of {name} is another one"
            if weight and b".expert_" in x.name and not x.name.endswith(b".expert_router") and not same(x.quantization, y.quantization):
                return f"{name} changed the scales of {y.name.decode()}"
            if weight and y.name.removeprefix(WEIGHT.encode()) != x.name[len(WEIGHT) :]:
                return f"{name} reads {y.name.decode()} in the place of {x.name[len(WEIGHT):].decode()}"
    return None


def below_floor(graph, tensor, scales):
    """Count nonzero rows or blocks directly in the packed file."""
    if scales is None:
        return 0
    tiny = scales.ravel() < 2**-14
    if not tiny.any():
        return 0
    data = graph.stored(tensor)
    if data is None or data.size % scales.size:
        return 0  # The byte comparison reports the size error.
    codes = data.reshape(-1, scales.size).T if tensor.quantization.quantizedDimension else data.reshape(scales.size, -1)
    return np.count_nonzero(tiny & codes.any(1))


OF_DRAFTS = re.compile(r"(draft|look|d[0-9]+)\.")


def small_scales(file):
    """What `draft` refuses to write, found again in a finished file: numbers of a draft model that a GPU would take for zero."""
    g, seen = file.decoder, set()
    for sub in g.model.subgraphs:
        for t in sub.tensors:
            name = (t.name or b"").decode(errors="replace").removeprefix(WEIGHT)
            if not OF_DRAFTS.match(name) or t.quantization is None or g.stored(t) is None:
                continue
            place = g.stored(t).ctypes.data
            if (name, place) in seen:
                continue
            seen.add((name, place))
            block, scales, _ = check_draft_source.layout(g, sub, t)
            if count := below_floor(g, t, scales):
                return f"{name} has {count:,} nonzero {'block' if block else 'row'}{'s' if count != 1 else ''} with scales below 2^-14, which a GPU loses in 16 bits"


def compare_numbers(file, proved, matrices, *, plain=None):
    notices = []
    try:
        found = (plain or _plain(file)).decoder
    except Refused as why:
        return Line(False, str(why))
    graph, checked = tfl.ModelT.InitFromPackedBuf(proved, 0), {}
    for a, b, raw in zip(graph.subgraphs, found.model.subgraphs, file.decoder.model.subgraphs):
        for i, x in enumerate(a.tensors):
            if x.name.startswith(WEIGHT.encode()):
                name = x.name[len(WEIGHT) :].decode()
                y = found.source(b, i)
                if y.name.removeprefix(WEIGHT.encode()) != name.encode() or not same(x.shape, y.shape):
                    return Line(False, f"The file reads another matrix in place of {name}.")
                try:
                    block, scales, zeros = check_draft_source.layout(found, b, y)
                    stored = file.decoder.source(raw, i)
                    if raw is not b:
                        _, scales, _ = check_draft_source.layout(file.decoder, raw, stored)
                except Refused as why:
                    return Line(False, str(why))
                place = (location(found, y), y.type, tuple(y.shape), block, zeros is None, *scaling(found, b, y))
                if (name, place) not in checked:
                    if count := below_floor(file.decoder, stored, scales):
                        unit = ("block" if block else "row") + ("s" if count != 1 else "")
                        note = f"{name} has {count:,} nonzero {unit} with scales below 2^-14"
                        if OF_DRAFTS.match(name):
                            return Line(False, f"{note}, which a GPU loses in 16 bits")
                        notices.append(f"{note}. A GPU loses precision there, in the language model as in OLD")
                    if fault := wrong(found, b, y, Weight(name, matrices)):
                        return Line(False, f"the numbers of {name} in the file are not the ones that were computed: {fault}")
                    checked[name, place] = True
    names = {name for name, _ in checked}
    sentence = f"{len(names)} prepared matrices and rows, every byte as computed"
    return Line(True, ". ".join([sentence, *notices]), {"weights": len(names)})


def location(graph, tensor):
    place = graph.place(tensor)
    return (*place, graph.external[tensor.externalBuffer].length) if tensor.externalBuffer else place


def scaling(graph, sub, tensor):
    """What tells the scales of two tensors apart."""
    q = tensor.quantization
    if q is None or q.details is None:
        return (None if q is None or q.scale is None else np.asarray(q.scale).tobytes(),)
    return location(graph, sub.tensors[q.details.scales]), sub.tensors[q.details.scales].type


def wrong(graph, sub, tensor, w):
    """What is wrong with a stored weight, or None."""
    stored, at = graph.stored(tensor), 0
    if w.name.endswith(".shared_gate") and tensor.shape[0] == 4 and stored is not None:
        if np.any(stored[w.size:]):
            return "the extra rows of the gate must be zero"
        stored = stored[:w.size]
    if w.name.endswith((".fade", ".filter")):
        if tensor.type != STORED[32] or stored is None or stored.size != 4 * math.prod(map(int, tensor.shape)):
            return "each element needs one 32-bit float"
        if not np.isfinite(stored.view("<f4")).all():
            return "a value is not finite"
    if w.name.endswith(".fade"):
        values = np.frombuffer(w.parts[0].codes(0, 1), "<f4")
        if not stored.size or stored.size % (12 * values.size):
            return "a row of fades is incomplete"
        steps = stored.view("<u4").reshape(-1, values.size, 3)
        if not (values > 0).all() or steps[:, :, 1:].any() or not (steps[:, :, 0] == values.view("<u4")).all():
            return "each head needs its positive fade on the first step and zero on the other two"
        return None
    if w.name.endswith(".filter") and 5 in tensor.shape[1:-1]:
        # A four-row history gives the four taps a leading row of zeros.
        pad = 4 * tensor.shape[-1]
        if np.any(stored[:pad]):
            return "the oldest row of the extended filter is not zero"
        stored = stored[pad:]
    if tensor.type != STORED[w.bits] or stored is None or stored.size != w.size:
        return "they are stored in another way"
    for piece in w.codes():
        piece = np.frombuffer(piece, "u1")
        if not np.array_equal(stored[at : at + piece.size], piece):
            return f"they differ behind byte {at:,}"
        at += piece.size
    if at != stored.size:
        return f"there are {stored.size:,} bytes, and not {at:,}"
    if not w.scale_bits:
        return None
    q, wanted = tensor.quantization, np.frombuffer(w.scales(), "<f4" if w.scale_bits == 32 else "<f2")
    if w.block:
        if q.details is None or q.details.blockSize != w.block or sub.tensors[q.details.scales].type != STORED[w.scale_bits]:
            return f"they have no scale for each {w.block} weights"
        made = graph.stored(sub.tensors[q.details.scales]).view(wanted.dtype)
    else:
        if q.details is not None or (w.bits != 2 and q.zeroPoint is None):
            return "their row scales or zero points are missing"
        made = q.scale
    return None if np.array_equal(made, wanted) and not np.any(q.zeroPoint if q.zeroPoint is not None else 0) and not q.quantizedDimension else "their scales are others"


def int2_unavailable(why):
    from .check_answers import NEWER

    line = not_finished(f"could not check INT2 answers on a CPU. {why.rstrip('.')}. To check the original file, {NEWER}.", again=False)
    return line._replace(details=line.details | {"backend": "cpu", "int2_unavailable": True, "now": NEWER})


def cpu_replies(file, old, threads, drafts, *, copy=False):
    options = {"copy": True} if copy else {}
    from .check_answers import needs_copies
    from .int2 import NOTE, copies, has_int2

    try:
        if has_int2(file) and has_int2(File(old)) and needs_copies(old, file.decoder.slots(), threads):
            with copies(old, file.path) as (before, after):
                result = compare_replies(after, "cpu", threads, drafts, old=before, **options)
            sentence = f"{NOTE}. {result.sentence[:1].upper()}{result.sentence[1:]}"
            details = result.details | {"int2_copies": True}
            if not result.passed and result.details.get("finished", True):
                return result._replace(sentence=sentence, details=details)
            line = int2_unavailable(sentence)
            return line._replace(details=details | line.details)
    except NotFinished:
        raise
    except (OSError, Unusable, Refused) as why:
        return int2_unavailable(str(why))
    return compare_replies(file.path, "cpu", threads, drafts, old=old, **options)


def endings(row):
    """The stops that can have ended a reply. A limit alone hides no tokens."""
    stop = row.get("stop")
    trouble = "The runtime trace does not explain how the reply ended. Check the stop tokens and run the test again."
    if not isinstance(stop, (list, tuple)) or len(stop) != 2:
        raise NotFinished(trouble)
    reason, count = stop
    if type(count) is not int or not len(row["tokens"]) <= count <= TOKENS or reason not in ("stop", "max_tokens"):
        raise NotFinished(trouble)
    hidden = count - len(row["tokens"])
    if not hidden and (reason == "max_tokens" or count == TOKENS):
        return [()]
    choices = set()
    for seq in row.get("ends") or []:
        if isinstance(seq, int):
            seq = [seq]
        if not isinstance(seq, (list, tuple)) or any(type(t) is not int or t < 0 for t in seq):
            raise NotFinished(trouble)
        if hidden and len(seq) == hidden:
            choices.add(tuple(seq))
    if not choices:
        raise NotFinished(trouble)
    return sorted(choices)


def disagreement(old, threads, x, y):
    """At the first difference judge both choices. Then follow the drafted reply through its entire stop. Many models have several stops, and the runtime
    does not say which one it took: then the best of them counts."""
    a, b, prompt = x["tokens"], y["tokens"], x["prompt"]
    lefts, rights = endings(x), endings(y)
    if prompt != y["prompt"]:
        return False, "different prompt tokens"
    if a == b and x["text"] != y["text"]:
        return False, "different text for the same tokens"
    if a == b:
        same = x["stop"] == y["stop"] and lefts == rights
        return same, "" if same else f"different stops after {len(b)} tokens ({x['stop']} and {y['stop']})"
    at = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
    if not prompt or at >= min(len(a) + len(lefts[0]), len(b) + len(rights[0])):
        raise NotFinished("The trace has no tokens to compare at the first difference. Run the test again.")
    # Each hidden token except the last is input to the score for the next one.
    rows = {front: scores_behind(old, prompt + b + list(front), len(prompt) + at - 1, threads) for front in {right[:-1] for right in rights}}
    judged = [follow(rows[right[:-1]], at, a + list(left), b + list(right), len(b)) for left in lefts for right in rights]
    return min(judged, key=lambda verdict: verdict[0])[1:]


def follow(rows, at, plain, drafted, shown):
    """(how far below the best the worst token lies, whether that is near enough, the evidence). The reply with drafts shows `shown` of its tokens."""
    if len(rows) < len(drafted) - at or any(not 0 <= t < rows.shape[1] for t in plain + drafted):
        raise NotFinished("The trace does not fit the scores of the language model. Check the tokenizer.")
    # One reply can go on with the tokens that end the other: then the difference lies further on.
    apart = next((i for i, (u, v) in enumerate(zip(plain[at:], drafted[at:])) if u != v), None)
    if apart is None:
        raise NotFinished("The trace has no tokens to compare at the first difference. Run the test again.")
    rows, at = rows[apart:], at + apart
    u, v, best = plain[at], drafted[at], float(rows[0].max())
    first, second = float(rows[0][u]), float(rows[0][v])
    words = f"after {at} tokens, {u} scored {first:.6g} and {v} scored {second:.6g}, gap {abs(first - second):.6g}, best in OLD {best:.6g}"
    below = [float(row.max() - row[t]) for row, t in zip(rows, drafted[at:])]
    worst = max(best - first, *(x if x == x else math.inf for x in below))
    if best - min(first, second) > NEAR:
        return worst, False, f"{words} (over {NEAR:g} below best)"
    far = next((i for i, x in enumerate(below, at) if not x <= NEAR), None)
    if far is not None:
        what = f"token {far + 1} of the reply with drafts" if far < shown else f"the end of the reply with drafts after {far} tokens"
        return worst, False, f"{words} (near tie), but {what} lies {below[far - at]:.3g} below the best"
    return worst, True, f"{words} (near tie). From there on, the tokens with drafts lie at most {max(below):.3g} below the best"


def compare_replies(path, backend, threads, drafts, *, old=None, copy=False):
    """Run each set of replies in its own process so a runtime crash gives an answer too."""
    from .check_answers import _place

    tasks = COPY_TASKS if copy else TASKS
    found, error, adapter, adapters = {}, None, None, {}
    modes = ("old", "off", "on") if copy else ("off", "on")
    for mode in modes:
        source = old if mode == "old" else path
        setting = "off" if mode == "old" else mode
        found[mode], error, adapter = retry(ask, source, backend, threads, "copy_" + setting if copy else setting)
        adapters[mode] = adapter
        if error:
            break
    place, gpu = _place(backend, adapter)
    details = {"backend": backend, "adapter": adapter, **({"adapters": adapters} if backend == "gpu" else {}), "gpu": gpu, "replies": {
        mode: [{key: row[key] for key in ("right", "text", "passes", "kept")} for row in rows] if rows else rows
        for mode, rows in found.items()
    }}
    which = "old" if mode == "old" else "new"
    if isinstance(error, Stopped):
        return not_finished(*twice(f"the run of the {which} file on {place}", error))
    if error and backend == "cpu" and "unsupported datatype (int2)" in error.lower():
        return int2_unavailable(error)
    if error:
        return Line(False, f"with drafts {setting} the runtime does not get through the {which} file on {place}: {error}", details)
    off, on = found["off"], found["on"]
    if any(not rows or len(rows) != len(tasks) for rows in found.values()):
        return not_finished("the runtime did not finish all questions")
    if any(not {"tokens", "prompt", "stop"} <= row.keys() for rows in found.values() for row in rows):
        return not_finished("the runtime did not give the reply tokens and stop positions")
    plain = found.get("old", off)
    identical = sum(x["tokens"] == y["tokens"] and x["stop"] == y["stop"] for x, y in zip(plain, on))
    lost = [question for (_, question, _), x, y, z in zip(tasks, plain, off, on) if (x["right"] or y["right"]) and not z["right"]]
    passes, tokens = sum(x["passes"] for x in on), sum(x["kept"] for x in on)
    each = tokens / passes if passes else 0.0
    details["tokens_for_each_pass"] = round(each, 2)
    equal = sum(x["text"] == y["text"] for x, y in zip(plain, on))
    kinds = ", ".join(f"{x['kept'] / x['passes']:.1f} in {kind}" for (kind, _, _), x in zip(tasks, on) if x["passes"] and x["kept"] > drafts + 1)
    unit = "token" if each == 1 else "tokens"
    comparison = "OLD without drafts and NEW with drafts" if copy else "with drafts"
    said = f"on {place} {comparison}, {equal} of {len(tasks)} exact text matches, {identical} token sequences with the same stop, {each:g} {unit} per speculative pass with {drafts} drafts"
    if kinds:
        said += f" ({kinds})"
    passed = True
    for (kind, _, _), x, y, other in zip(tasks, plain, on, off, strict=True):
        try:
            if copy:
                # A step for several tokens rounds in another way than a step for one, so near ties may fall to the other side here too.
                ok, why = disagreement(old, threads, other, y)
                if not ok:
                    return Line(False, f"{said}. The greedy reply or stop changed with copy enabled for {kind}: {why}. Keep OLD.", details)
            ok, why = disagreement(old, threads, x, y)
        except NotFinished as error:
            return not_finished(str(error), error.again)
        except (MemoryError, RuntimeError, OSError) as error:
            return check_draft_range.interrupted(error)
        if why:
            said += f". For {kind}, {why}"
        passed &= ok
    if not passes:
        return Line(False, f"on {place} the runtime made no pass with drafts, though it was asked to", details)
    if each <= 1:
        said += ". Acceptance is at random draft level. No speedup shown"
    if lost:
        return Line(False, f"{said}. Only the reply without drafts matched the expected answer to {lost[0]}", details)
    if copy and any(x["kept"] < x["passes"] for x in on):
        return Line(False, f"{said}. The runtime reported fewer tokens than passes.", details | {"finished": False})
    if copy and tokens == passes:
        return Line(False, f"{said}. No copied token was kept.", details)
    if not copy and each < KEPT:
        return Line(False, f"{said}. Too few tokens per pass. The minimum is {KEPT:g}. If the draft model uses a mask, check mask_token_id or --mask-token. "
                    "Check the pairing, layers, weights and draft hand-off.", details)
    return Line(passed, said, details)


def ask(path, backend, threads, mode):
    """([{"text", "right", "passes", "kept"}], None, what ran it), or (None, why it did not work, what ran it)."""
    from .check_answers import STATUS, _adapter, _run_process, broken_kernel

    done = _run_process([sys.executable, "-m", __name__, str(Path(path).absolute()), backend, str(threads), mode])
    raise_own_fault(done.returncode, done.stderr)
    adapter, answers = _adapter(done.stderr), []
    if fault := broken_kernel(done.stderr):
        return None, fault, adapter
    error = reason(done.returncode, done.stderr, f"exit {done.returncode}", gpu=backend == "gpu")
    if isinstance(error, Stopped):
        return None, error, adapter
    try:
        answers = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    except json.JSONDecodeError:
        return None, Stopped("incomplete runtime output"), adapter
    if done.returncode == 0 and len(answers) == len(TASKS):
        return answers, None, adapter
    said = [x for x in done.stderr.splitlines() if x.strip()]
    errors = [found[0] for x in said if (found := STATUS.search(x))][:1] or [x for x in said if "rror" in x] or said or ["no message"]
    kind = Stopped if not done.returncode else str
    return None, kind(why_stopped(done.stderr, f"{errors[-1].strip()[:200]} (exit {done.returncode}, after {len(answers)} answers)")), adapter


def stop_tokens(file, engine):
    from .check_text import Vocabulary
    from .metadata import LlmMetadata

    if sequences := getattr(engine, "eos_token_ids", None):
        return sequences
    notes = next((LlmMetadata.FromString(data.tobytes()) for (kind, _), data in file.others().items() if kind == "LlmMetadataProto"), None)
    if notes is None:
        return []
    words, ends = None, []
    for stop in notes.stop_tokens:
        if not stop.HasField("token_str"):
            ends.append(list(stop.token_ids.ids))
            continue
        if words is None:
            words = Vocabulary(file)
        word = stop.token_str
        token = words.special.get(word, words.numbers.get(word))
        ends.append([token] if token is not None else engine.tokenize(word))
    return ends


@contextmanager
def without_dumps(folder, every=2.0, still=5.0):
    """Remove what the runtime's debugger writes beside the list of reply tokens, while it writes.

    Around every prompt graph it writes the whole cache, twice: 17 GB each time for a model of 8 billion weights with room for 32,768 tokens. Nobody
    reads these files. One that has not grown for `still` seconds goes; where a system does not let go of an open file, the next round takes it."""
    done = threading.Event()

    def sweep():
        while not done.wait(every):
            try:
                found = list(Path(folder, "litert_lm_debugger").rglob("*.safetensors"))
            except OSError:
                continue
            for file in found:
                with suppress(OSError):
                    if time.time() - file.stat().st_mtime > still:
                        file.unlink(missing_ok=True)

    thread = threading.Thread(target=sweep, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _main(path, backend, threads, mode):
    import litert_lm as lm

    from .ask_engine import draft_metrics, message
    from .given import opened

    lm.ExperimentalFlags.enable_debugger = True

    where, more = lm.Backend.GPU(), {}
    if backend == "cpu":
        where, more = lm.Backend.CPU(thread_count=int(threads)), {"enable_ynnpack": needs_ynnpack(path)}
    file = File(path)
    room = min(CONTEXT, opened(file.decoder.slots()) if mode.startswith("copy_") else file.decoder.slots())
    tasks = COPY_TASKS if mode.startswith("copy_") else TASKS
    mode = mode.removeprefix("copy_")
    drafts = lm.SpeculativeDecodingConfig(mode=getattr(lm.SpeculativeDecodingMode, mode.upper()))
    cache_dir = os.environ.get("FAST_TEST_CACHE")
    with (nullcontext(cache_dir) if cache_dir else tempfile.TemporaryDirectory(prefix="fast-test-")) as cache, nullcontext() if cache_dir else without_dumps(cache), lm.Engine(
        path, backend=where, max_num_tokens=room, cache_dir=cache, enable_benchmark=True, speculative_decoding_config=drafts, **more
    ) as engine:
        ends = stop_tokens(file, engine)
        for _, question, answer in tasks:
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1), extra_context={"enable_thinking": False}) as talk:
                prompt = engine.tokenize(talk.render_message_to_string(message(question)))
                if engine.bos_token_id is not None and prompt[:1] != [engine.bos_token_id]:
                    prompt.insert(0, engine.bos_token_id)
                text, shown, last = "", "", None
                for piece in talk.send_message_stream(question, max_output_tokens=TOKENS):
                    shown, last = shown + str(piece), piece
                    text += "".join([*(piece.channels or {}).values(), str(piece)])
                trace = talk.get_debug_artifacts()
                if not trace or last is None or not last.finish_reason:
                    print("Incomplete runtime trace", file=sys.stderr)
                    return
                stop = [last.finish_reason, talk.get_benchmark_info().last_decode_token_count]
                try:
                    if trace.trace_log_path:
                        ids = [token for line in trace.trace_log_path.read_text().splitlines() for token in json.loads(line)["token_ids"][0]]
                    elif not text and endings(dict(stop=stop, tokens=[], ends=ends)) != [()]:
                        ids = []
                    else:
                        raise ValueError
                except (NotFinished, ValueError, KeyError, IndexError, TypeError, OSError):
                    print("Incomplete token trace", file=sys.stderr)
                    return
                if text and not ids:
                    print("Empty token trace", file=sys.stderr)
                    return
            for tensor in trace.tensor_paths:
                tensor.unlink(missing_ok=True)
            # A reply that ended by itself has to show the answer. One that was cut may still have been thinking.
            right = bool(answer.search(shown if last.finish_reason == "stop" else text))
            reply = dict(prompt=prompt, tokens=ids, stop=stop, ends=ends, text=text, right=right)
            print(json.dumps(reply | draft_metrics(last)), flush=True)


if __name__ == "__main__":
    guarded(_main, sys.argv[1:])
