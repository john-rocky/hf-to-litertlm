"""The line "weights" for a file that was made from an original model: is every number of the original in the file, in its place, and
rounded no further than it has to be?

The original is read once more from its safetensors files, by code that the writer of the file does not use. A matrix of the file is
found by the place where the graph works with it (see check_file.matrices), never by its name. A row of the matrix must then be this
very row of the original: q, k and v below each other, gate above up. What is allowed:

8 bits        every number lies within half a step of its scale
4 bits        the same, but for the numbers that a scale cuts off (code 7 or -8). There a block of columns may be no further off,
              in the sum of its squares, than with the scale of its largest number divided by 7: a search may only do better
gains, bias   equal, as 32-bit numbers

Whether the graph itself is right is not seen here."""
import json
import re
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .check_file import TYPE, Line, Refused, layers, matrices, tables
from .quantize import LEAST, LEAST_BLOCK_SCALE

HALF = 0.5 + 1e-3  # of a step; the rest is for the rounding of x / scale itself
WORSE = 1.01  # a block of 4 bits may be off by so much more than with the plain scale
KEPT = 2.0**-8  # a runtime keeps the 8 leading bits of such a scale, so the plain one may lie so much higher or lower
ROWS = 256  # so many rows are compared at once
STEPS = {"o": 1, "gate": 2, "up": 2, "down": 3}  # products behind the cache of a layer; the q, k and v of the next layer are the fourth
PARTS = {  # how the tensors of a layer end, and what they are; two names for one thing come from different types of models
    "self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.qkv_proj": "q k v", "self_attn.o_proj": "o",
    "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.gate_up_proj": "gate up", "mlp.down_proj": "down",
    "shared_mlp.input_linear": "gate up", "shared_mlp.output_linear": "down",
    "self_attn.q_norm": "qn", "self_attn.k_norm": "kn", "self_attn.query_layernorm": "qn", "self_attn.key_layernorm": "kn",
    "input_layernorm": "first norm", "post_attention_layernorm": "second norm", "post_feedforward_layernorm": "third norm",
}  # fmt: skip
ENDS = {"embed_tokens.weight": "table", "norm.weight": "last norm", "lm_head.weight": "head"}
NUMBERS = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}


class Tensor:
    """A tensor of the original, times the factor that the weights of the file carry for it."""

    def __init__(self, data, kind, shape, factor):
        self.data, self.brain, self.factor = data.view(NUMBERS[kind]).reshape(shape[0], -1), kind == "BF16", np.float32(factor)

    def floats(self, start, stop):
        x = self.data[start:stop]
        x = (x.astype("<u4") << 16).view("<f4") if self.brain else x.astype("<f4")
        return x if self.factor == 1 else x * self.factor


def compare_with_original(file, folder, threads):
    """`file` is a check_file.File, `folder` holds config.json and the safetensors files."""
    original, extra, passes = _original(Path(folder))
    count, own = layers(file.decoder), len({layer for layer, _ in original if layer is not None})
    if extra:
        return Line(False, f"the original has {extra[0]}, and these checks do not know where it belongs")
    if count != own * passes:
        return Line(False, f"the file has {count} layers, and the original has {own}" + (f", which it runs {passes} times" if passes > 1 else ""))
    wanted, gains = _by_place(original, count, own)
    stored = {signature: stored_by_place(file.decoder, signature) for signature in file.decoder.signatures}
    jobs, wrong, compared = [], [], set()
    for signature, places in {"decode": stored["decode"], **stored}.items():
        if signature == "decode" and (lost := sorted(set(wanted) - set(places))):
            wrong.append(f"the graph has no matrix for {wanted[lost[0]][0][0]}")
        for place, stack in places.items():
            if place not in wanted:
                wrong.append(f"{signature} has a matrix that the original has not, behind {place[1]} products of layer {place[0]}")
            elif (pair := (tuple(m.identity for m in stack), tuple(words for words, *_ in wanted[place]))) not in compared:
                compared.add(pair)  # the same matrix in the same role: another graph, or another pass through the layers
                jobs.append((signature, wanted[place], stack))
        wrong += [f"{signature}, {fault}" for fault in _compare_gains(file.decoder, signature, gains, all_of_them=signature == "decode")]
    jobs += [("the table of the tokens", [("the table of the tokens", original[None, "table"], None)], [m]) for m in tables(file)]
    with ThreadPoolExecutor(threads) as pool:
        results = [_compare(*job, pool) for job in jobs] if not wrong else []
    wrong += [fault for fault, *_ in results if fault]
    if wrong:
        return Line(False, wrong[0] + (f" (and {len(wrong) - 1} more)" if len(wrong) > 1 else ""), {"faults": wrong})
    furthest, cut, numbers = (f(r[n] for r in results) for n, f in ((1, max), (2, sum), (3, sum)))
    text = f"every number of the original is in the file, in its place: {len(results)} matrices with {numbers:,} numbers, none further off than {furthest:.3f} steps of its scale"
    text += f", but for {cut / numbers:.2%} that a scale of 4 bits cuts off" if cut else ""
    details = {"matrices": len(results), "numbers": numbers, "furthest_in_steps": furthest, "cut_off": cut, "vectors": len(gains)}
    return Line(True, f"{text}; {len(gains)} vectors are the same to the last bit", details)


def _original(folder):
    """({(layer or None, part): Tensor}, the names of tensors that these checks do not know, how many times the layers run)"""
    settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    whole = "text_config" in settings
    settings = settings.get("text_config", settings)
    table, part = settings.get("embedding_multiplier", 1.0), settings.get("residual_multiplier", 1.0)
    # The graph has no place for these factors of Granite, so the weights carry them; the last norm takes that of the table back.
    factors = {"table": table, "head": table, "o": part, "down": part, "last norm": 1 / (table * settings.get("logits_scaling", 1.0))}
    found, extra = {}, []
    for name, (data, kind, shape) in _tensors(folder).items():
        short = name.partition("model.")[2] if "model." in name else name
        if name.endswith("rotary_emb.inv_freq") or whole and not name.startswith("language_model."):
            continue
        layer = re.fullmatch(r"layers\.(\d+)\.(.+)\.(weight|bias)", short.removeprefix("model."))
        key = (int(layer[1]), PARTS.get(layer[2])) if layer else (None, ENDS.get(short.rpartition("model.")[2] if "lm_head" not in name else "lm_head.weight"))
        if key[1] is None or kind not in NUMBERS:
            extra.append(name)
            continue
        key = (key[0], f"{key[1]} bias") if layer and layer[3] == "bias" else key
        found[key] = Tensor(data, kind, shape, factors.get(key[1], 1.0))
    if not extra and settings.get("tie_word_embeddings", (None, "head") not in found) or (None, "head") not in found:
        found[None, "head"] = Tensor.__new__(Tensor)
        found[None, "head"].__dict__ = found[None, "table"].__dict__ | {"factor": np.float32(factors["head"])}
    return found, extra, settings.get("num_loops") or 1


def _tensors(folder):
    """{name: (its bytes, type, shape)} of all safetensors files that belong to the model."""
    index = folder / "model.safetensors.index.json"
    one = folder / "model.safetensors"
    files = [one] if one.is_file() else [folder / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    found = {}
    for path in files:
        data = np.memmap(path, "u1", "r")
        size = struct.unpack("<Q", data[:8].tobytes())[0]
        for name, x in json.loads(data[8 : 8 + size].tobytes()).items():
            if name != "__metadata__":
                begin, end = x["data_offsets"]
                found[name] = data[8 + size + begin : 8 + size + end], x["dtype"], x["shape"] or [1]
    return found


def product_places(count):
    """Yields (layer, the parts that lie below each other there, place) for every product of a decoder with so many layers."""
    for i in range(count):
        yield i, ("q", "k", "v"), (i, 4) if i else (0, 1)
        yield i, ("o",), (i + 1, 1)
        yield i, ("gate", "up"), (i + 1, 2)
        yield i, ("down",), (i + 1, 3)
    yield None, ("head",), (count, 4)


def _by_place(original, count, own):
    """({place: [(words, Tensor, bias or None)] in the order of the rows}, {(place, position there): (words, Tensor)} for the gains).
    A model that runs its `own` layers several times has the last norm behind every pass."""
    wanted, gains = defaultdict(list), {}
    for i, parts, place in product_places(count):
        for part in dict.fromkeys([*parts, " ".join(parts)]):  # some originals have them in one matrix
            n = i if i is None else i % own
            if (n, part) in original:
                words = f"{part} of layer {n}" if n is not None else "the matrix that gives the scores"
                wanted[place].append((words, original[n, part], original.get((n, f"{part} bias"))))
    for i in range(count):
        n, first = i % own, (i, 4) if i else (0, 1)
        if i and n == 0:
            gains[len(gains)] = (i, 3), "the gain of the last norm", original[None, "last norm"]
        for part, place in (("first norm", (i, 3) if i else (0, 0)), ("qn", first), ("kn", first), ("second norm", (i + 1, 1)), ("third norm", (i + 1, 3))):
            if (n, part) in original:
                gains[len(gains)] = place, f"the gain {part} of layer {n}", original[n, part]
    gains[len(gains)] = (count, 3), "the gain of the last norm", original[None, "last norm"]
    return dict(wanted), gains


def stored_by_place(graph, signature):
    places = defaultdict(list)
    for place, matrix in matrices(graph, signature):
        if place != ("table", 0):
            places[place].append(matrix)
    return places


def _compare(signature, parts, stack, pool):
    """(what is wrong or None, the largest distance in steps, how many numbers are cut off, how many there are)"""
    if sum(m.rows for m in stack) != sum(len(t.data) for _, t, _ in parts) or {m.columns for m in stack} != {t.data.shape[1] for _, t, _ in parts}:
        return f"{signature}: {' and '.join(words for words, *_ in parts)} have another shape in the file", 0, 0, 0
    jobs, at = [], 0
    ends = np.cumsum([0] + [m.rows for m in stack])
    for words, tensor, bias in parts:
        for start in range(0, len(tensor.data), ROWS):
            for m, begin, end in zip(stack, ends, ends[1:]):
                low, high = max(at + start, begin), min(at + min(start + ROWS, len(tensor.data)), end)
                if low < high:
                    jobs.append((words, m, low - begin, high - begin, tensor, low - at, bias))
        at += len(tensor.data)
    results = list(pool.map(lambda job: _some_rows(*job), jobs))
    fault = next((fault for fault, *_ in results if fault), None)
    return f"{signature}: {fault}" if fault else None, max(r[1] for r in results), sum(r[2] for r in results), sum(m.rows * m.columns for m in stack)


def _some_rows(words, m, start, stop, tensor, first, bias):
    x, y = tensor.floats(first, first + stop - start), m.floats(start, stop)
    if (bias is None) != (m.bias is None) or bias is not None and not np.array_equal(bias.floats(first, first + stop - start).ravel(), m.bias[start:stop].ravel().astype("f4")):
        return f"the bias of {words} is not the original's", 0, 0
    if m.bits > 8:
        return (None if np.array_equal(x, y) else f"{words} is not the original's"), 0, 0
    scales = m.scales[start:stop]
    x, y = (z.reshape(*scales.shape, -1) for z in (x, y))
    steps, codes = (x - y) / scales[:, :, None], np.rint(y / scales[:, :, None])
    cut = ((codes == 7) & (steps > HALF) | (codes == -8) & (steps < -HALF)) if m.bits == 4 else np.zeros(1, "?")
    furthest = float(np.abs(np.where(cut, 0, steps)).max())
    if not furthest <= HALF:
        return f"{words} is not the original's: a number is {furthest:.2f} steps of its scale away (allowed: half a step)", furthest, 0
    # Half a step says little where the steps are too large: with a scale that is far too coarse even zeros are "half a step" away.
    most, least = (7, LEAST_BLOCK_SCALE) if m.bits == 4 else (127, LEAST / np.float32(127))
    plain = np.maximum(np.abs(x).max(2) / np.float32(most), least)
    blocks = (scales > plain * (1 + KEPT)) | cut.any(-1)
    if blocks.any():
        x, y, plain = x[blocks], y[blocks], plain[blocks][:, None]
        allowed = np.max([np.square(np.clip(np.rint(x / scale), -most - (m.bits == 4), most) * scale - x).sum(1) for scale in (plain, plain * (1 - KEPT), plain * (1 + KEPT))], 0)
        if worse := int((np.square(y - x).sum(1) > allowed * WORSE).sum()):
            return f"{words} is not the original's: {worse:,} {'blocks' if m.bits == 4 else 'rows'} are further off than with the scale of their largest number", furthest, 0
    return None, furthest, int(cut.sum())


def _compare_gains(graph, signature, gains, all_of_them):
    """What is wrong with the vectors that a graph multiplies by. Those of one place are compared in the order of the graph."""
    sub, (inputs, _) = graph.subgraph(signature), graph.ports(signature)
    here = {tensor: (int(name.rsplit("_", 1)[1]) + 1, 0) for name, tensor in inputs.items() if name.startswith("kv_cache")}
    sizes, found = {t.data.size for _, _, t in gains.values()}, defaultdict(list)
    rows = [(place, t.floats(0, len(t.data)).ravel()) for place, _, t in gains.values()]
    equal = {(place, float(x[0])) for place, x in rows if np.all(x == x[0])}
    for op in sub.operators:
        place, name = max((here[i] for i in op.inputs if i in here), default=(0, 0)), graph.name(op)
        stored = [i for i in op.inputs if i >= 0 and i not in here and sub.tensors[i].type == TYPE.FLOAT32 and graph.stored(sub.tensors[i]) is not None]
        if name == "FULLY_CONNECTED":
            place = place[0], place[1] + 1
        elif name != "EMBEDDING_LOOKUP":
            values = [graph.constant(sub.tensors[i]).ravel() for i in stored]
            # a row of equal numbers is a scale of the graph's own, unless the original has such a gain in this place
            found[place] += [x for x in values if x.size in sizes and (not np.all(x == x[0]) or (place, float(x[0])) in equal)]
        here.update({i: place for i in op.outputs})
    wrong = []
    for place in {place for place, *_ in gains.values()}:
        wanted, there = [(words, t) for at, words, t in gains.values() if at == place], found.get(place, [])
        if not all_of_them and len(there) < len(wanted):  # a prompt graph leaves out what it does not need
            wanted = [w for w in wanted if any(np.array_equal(w[1].floats(0, w[1].data.size).ravel(), x) for x in there)]
        for n, (words, tensor) in enumerate(wanted):
            if n >= len(there) or not np.array_equal(tensor.floats(0, len(tensor.data)).ravel(), there[n]):
                wrong.append(f"{words} is not the original's")
    return wrong
