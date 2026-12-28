"""The line "weights" for a file that was made from an original model: is every number of the original in the file, in its place, and
rounded no further than it has to be?

The original is read once more from its safetensors files, by code that the writer of the file does not use. A matrix of the file is
found by the place where the graph works with it (see check_file.matrices), never by its name. A row of the matrix must then be this
very row of the original: q, k and v below each other, gate above up. What is allowed:

8-bit and plain INT4 values may differ by up to 0.501 scale steps when unclipped.
Clipped blocks and unusually coarse scales must pass a baseline squared-error check with scale and 1% error allowances.
INT4 rows that were rounded with a text may lie further off, because a weight makes up for the errors of others. The yardstick is plain
rounding in the same form, 32 weights or a row with one scale; the scale is that of the largest number of the original, whatever the file has,
but a 16-bit scale of a block is never below 2^-14, the smallest that this test lets a file hold.
A row may have 8 times its squared error, and the rows of a matrix twice in the mean; right files stay well below that.
A row beyond 2 times must not be nearer to another row of the original. Such an error may lie where no input goes, or not: that is the
business of the line "products" (check_products.py).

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
from .check_spread import in_the_coordinates_of_the_file
from .hf_config import TYPES, settled
from .quantize import LEAST, LEAST_BLOCK_SCALE

HALF = 0.5 + 1e-3  # of a step; the rest is for the rounding of x / scale itself
WORSE = 1.01  # a block of 4 bits may be off by so much more than with the plain scale
KEPT = 2.0**-8  # a runtime keeps the 8 leading bits of such a scale, so the plain one may lie so much higher or lower
FURTHER = 8.0  # times the squared error of plain rounding, for a row that was rounded with a text
WHOLE = 2.0  # the same for the mean of the rows of a matrix
LOOK = 2.0  # a row that is further off must not be nearer to another row of the original
ROWS = 256  # so many rows are compared at once
NOTHING = 1e-9  # two directions that lie nearer than this are one
STEPS = {"o": 1, "gate": 2, "up": 2, "down": 3}  # products behind the cache of a layer; the q, k and v of the next layer are the fourth
PARTS = {  # how the tensors of a layer end, and what they are; two names for one thing come from different types of models
    "self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.qkv_proj": "q k v", "self_attn.o_proj": "o",
    "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.gate_up_proj": "gate up", "mlp.down_proj": "down",
    "shared_mlp.input_linear": "gate up", "shared_mlp.output_linear": "down",
    "self_attn.q_norm": "qn", "self_attn.k_norm": "kn", "self_attn.query_layernorm": "qn", "self_attn.key_layernorm": "kn",
    "input_layernorm": "first norm", "post_attention_layernorm": "second norm", "post_feedforward_layernorm": "third norm",
    "linear_attn.in_proj_qkv": "channels", "linear_attn.in_proj_z": "z", "linear_attn.in_proj_b": "b", "linear_attn.in_proj_a": "a", "linear_attn.out_proj": "o",
    "linear_attn.conv1d": "filter", "linear_attn.A_log": "a_log", "linear_attn.dt_bias": "a_bias", "linear_attn.norm": "norm in front of z",
    "conv.in_proj": "a b c", "conv.conv": "filter", "conv.out_proj": "o", "self_attn.out_proj": "o", "self_attn.gate_proj": "head gate",
    "self_attn.q_layernorm": "qn", "self_attn.k_layernorm": "kn", "feed_forward.w1": "gate", "feed_forward.w3": "up", "feed_forward.w2": "down",
    "operator_norm": "first norm", "post_operator_norm": "norm behind the first part", "ffn_norm": "second norm", "post_ffn_norm": "third norm",
}  # fmt: skip
NOT_THE_DECODER = "visual.", "vision_tower.", "multi_modal_projector.", "merger.", "mtp."  # what may stand beside it in a checkpoint; the file has none of it
GATE_IN_Q = "qwen3_5_text",  # the types whose q_proj holds, for each head, its rows of q and then those of the gate behind the attention
FROM_ONE = "qwen3_5_text",  # and those that store the gains of these norms as what they are more than 1
FROM_ONE_NORMS = "first norm", "second norm", "qn", "kn", "last norm"
ENDS = {"embed_tokens.weight": "table", "norm.weight": "last norm", "embedding_norm.weight": "last norm", "lm_head.weight": "head"}
NUMBERS = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
BACK = "the matrix in front of the output matrix"  # of a file with a spread hidden state, see spread.py
ANSWER = "channel_gate ", "head gate ", "z "  # what of the last layer only the answer needs: a prompt graph that ends with the states has no such product


class Tensor:
    """A tensor of the original, times the factor that the weights of the file carry for it. `more`: what is added to its numbers."""

    def __init__(self, data, kind, shape, factor, more=0.0):
        self.data, self.brain, self.factor, self.more = data.view(NUMBERS[kind]).reshape(shape[0], -1), kind == "BF16", np.float32(factor), np.float32(more)

    def floats(self, start, stop):
        x = self.data[start:stop]
        x = (np.ascontiguousarray(x).astype("<u4") << 16).view("<f4") if self.brain else x.astype("<f4")
        x[np.abs(x) < np.finfo("f4").tiny] = 0  # a GPU does the same, and a CPU is slow with such numbers
        x = x if self.factor == 1 else x * self.factor
        return x + self.more if self.more else x

    def cut(self, run):
        """Two tensors: the rows that take turns in this one, `run` of the first and then `run` of the second."""
        rows = self.data.reshape(-1, 2, run, self.data.shape[1])
        parts = [Tensor.__new__(Tensor) for _ in range(2)]
        for n, part in enumerate(parts):
            part.__dict__ = self.__dict__ | {"data": rows[:, n].reshape(-1, self.data.shape[1])}
        return parts


def compare_with_original(file, folder, threads, by_text=None):
    """`file` is a check_file.File, `folder` holds config.json and the safetensors files. `by_text`: 4 bits are rounded by the inputs of a text."""
    by_text = file.rounding == "text" if by_text is None else by_text
    original, extra, passes, groups, tied = _original(Path(folder))
    if file.spread and not extra:
        original = in_the_coordinates_of_the_file(original, tied, groups)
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
                parts = wanted[place]
                if signature != "decode" and place == ((count - 1, 4) if count > 1 else (0, 1)) and sum(m.rows for m in stack) < sum(len(t.data) for _, t, _ in parts):
                    parts = [p for p in parts if not p[0].startswith(ANSWER)]
                jobs.append((signature, parts, stack, by_text))
        wrong += [f"{signature}, {fault}" for fault in _compare_gains(file.decoder, signature, gains, signature == "decode", bool(file.spread), groups)]
    heads = {m.identity for places in stored.values() for m in places.get((count, 4 + ((None, "back") in original)), [])}
    lookups = tables(file)
    shared = all(m.identity in heads for m in lookups)
    if len({m.bits for m in lookups}) != 1:
        wrong.append("the graphs have token tables with different numbers of bits")
    for m in lookups:
        together = m.identity in heads
        if m.bits == 4 and together != tied:
            wrong.append("the INT4 token table and output matrix must " + ("share their numbers" if tied else "have their own numbers"))
        if not together or not tied:
            jobs.append(("the table of the tokens", [("the table of the tokens", original[None, "table"], None)], [m], False))
    with ThreadPoolExecutor(threads) as pool:
        results = [_compare(signature, parts, stack, pool, text) for signature, parts, stack, text in jobs] if not wrong else []
    wrong += [fault for fault, *_ in results if fault]
    if wrong:
        return Line(False, wrong[0] + (f" (and {len(wrong) - 1} more)" if len(wrong) > 1 else ""), {"faults": wrong})
    cuts, numbers = (sum(r[n] for r in results) for n in (2, 3))
    plain, fitted = [], []
    for (_, _, stack, uses_text), (_, distance, _, _) in zip(jobs, results):
        (fitted if uses_text and any(m.bits == 4 for m in stack) else plain).append(distance)
    furthest = max(plain, default=0.)
    text = f"every number of the original is in the file, in its place: {len(results)} matrices with {numbers:,} numbers, none further off than {furthest:.3f} steps of its scale"
    text += f", but for {cuts / numbers:.2%} that a scale of 4 bits cuts off" if cuts else ""
    if fitted:
        off = max(fitted)
        text = f"{len(results)} matrices with {numbers:,} numbers have the rows of the original in their places; those that a text rounded have up to {off:.1f} times the squared error of plain rounding"
    details = {"matrices": len(results), "numbers": numbers, "furthest_in_steps": furthest, "cut_off": cuts, "vectors": len(gains),
               "table_bits": lookups[0].bits, "table_shared": shared}
    if lookups[0].bits == 4:
        text += ", with one INT4 matrix for lookup and output" if shared else ", with separate INT4 matrices for lookup and output"
    if fitted:
        details["most_times_plain_error"] = round(off, 3)
    return Line(True, f"{text}; {len(gains)} vectors are the same to the last bit", details)


def _original(folder):
    """The original tensors, any unknown names, the number of passes through the layers, over how many groups of channels the norms run,
    and whether the tables are tied."""
    outer = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    settings = settled(outer.get("text_config", outer))
    model_type = settings.get("model_type")
    tie = "tie_word_embeddings"
    said = {s[tie] for s in (outer, settings) if s.get(tie) is not None}
    if len(said) > 1:
        raise Refused(f"config.json says both true and false for {tie}.")
    table, part = settings.get("embedding_multiplier", 1.0), settings.get("residual_multiplier", 1.0)
    # The graph has no place for these factors of Granite, so the weights carry them; the last norm takes that of the table back.
    factors = {"table": table, "head": table, "o": part, "down": part, "last norm": 1 / (table * settings.get("logits_scaling", 1.0))}
    found, extra = {}, []
    for name, (data, kind, shape) in _tensors(folder).items():
        short = re.sub(r"^(model\.|language_model\.)+", "", name)
        if name.endswith("rotary_emb.inv_freq") or short.startswith(NOT_THE_DECODER):
            continue
        layer = re.fullmatch(r"layers\.(\d+)\.(.+?)(?:\.(weight|bias))?", short)
        key = (int(layer[1]), PARTS.get(layer[2])) if layer else (None, ENDS.get(short))
        if key[1] is None or kind not in NUMBERS:
            extra.append(name)
            continue
        key = (key[0], f"{key[1]} bias") if layer and layer[3] == "bias" else key
        found[key] = Tensor(data, kind, shape, factors.get(key[1], 1.0), float(model_type in FROM_ONE and key[1] in FROM_ONE_NORMS))
        if key[1] == "filter":  # stored channel by channel; the file has the channels of the oldest token first
            found[key].data = found[key].data.T
        if key[1] == "q" and model_type in GATE_IN_Q:
            found[key], found[key[0], "channel_gate"] = found[key].cut(shape[0] // (2 * settings["num_attention_heads"]))
    kind = TYPES.get(model_type)
    tied = bool(next(iter(said), settings.get(tie, kind and kind.tied))) or (None, "head") not in found  # null means no
    if tied and (None, "table") in found:
        found[None, "head"] = Tensor.__new__(Tensor)
        found[None, "head"].__dict__ = found[None, "table"].__dict__ | {"factor": np.float32(factors["head"])}
    return found, extra, settings.get("num_loops") or 1, settings.get("layernorm_num_groups") or 1, tied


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


def product_places(count, back=False):
    """Yields (layer, the parts that lie below each other there, place) for every product of a decoder with so many layers. `back`: see spread.py."""
    for i in range(count):
        first = "q", "k", "v", "channel_gate", "head_gate", "abc", "channels", "z", "b", "a"  # of these a layer has the ones that its kind needs
        yield i, first, (i, 4) if i else (0, 1)
        yield i, ("o",), (i + 1, 1)
        yield i, ("gate", "up"), (i + 1, 2)
        yield i, ("down",), (i + 1, 3)
    if back:
        yield None, ("back",), (count, 4)
    yield None, ("head",), (count, 4 + back)


def _by_place(original, count, own):
    """({place: [(words, Tensor, bias or None)] in the order of the rows}, {(place, position there): (words, Tensor)} for the gains).
    A model that runs its `own` layers several times has the last norm behind every pass."""
    wanted, gains = defaultdict(list), {}
    for i, parts, place in product_places(count, (None, "back") in original):
        for part in dict.fromkeys([*parts, "q k v" if "q" in parts else " ".join(parts)]):  # some originals have them in one matrix
            part = {"head_gate": "head gate", "abc": "a b c"}.get(part, part)
            n = i if i is None else i % own
            if (n, part) in original:
                words = f"{part} of layer {n}" if n is not None else "the matrix that gives the scores" if part == "head" else BACK
                wanted[place].append((words, original[n, part], original.get((n, f"{part} bias"))))
    for i in range(count):
        n, first = i % own, (i, 4) if i else (0, 1)
        if i and n == 0:
            gains[len(gains)] = (i, 3), "the gain of the last norm", original[None, "last norm"]
        inner = [(part, (i + 1, 0)) for part in ("filter", "a_log", "a_bias", "norm in front of z")]
        for part, place in (("first norm", (i, 3) if i else (0, 0)), ("qn", first), ("kn", first), *inner, ("norm behind the first part", (i + 1, 1)), ("second norm", (i + 1, 1)), ("third norm", (i + 1, 3))):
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


def _compare(signature, parts, stack, pool, by_text):
    """(what is wrong or None, the largest distance in steps, or for a text the most times the error of plain rounding, how many numbers are
    cut off, how many there are)"""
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
    results = list(pool.map(lambda job: _some_rows(*job, by_text), jobs))
    fault = next((fault for fault, *_ in results if fault), None)
    for words, tensor, _ in parts if not fault else ():
        found = [(job[1:4], job[5], rows) for job, (*_, rows) in zip(jobs, results) if job[0] == words and rows]
        fault = fault or found and _whole_matrix(words, tensor, found)
    return f"{signature}: {fault}" if fault else None, max(r[1] for r in results), sum(r[2] for r in results), sum(m.rows * m.columns for m in stack)


def _some_rows(words, m, start, stop, tensor, first, bias, by_text):
    x = tensor.floats(first, first + stop - start)
    if (bias is None) != (m.bias is None) or bias is not None and not np.array_equal(bias.floats(first, first + stop - start).ravel(), m.bias[start:stop].ravel().astype("f4")):
        return f"the bias of {words} is not the original's", 0, 0, None
    if m.bits > 8:
        return (None if np.array_equal(x, m.floats(start, stop)) else f"{words} is not the original's"), 0, 0, None
    scales = m.scales[start:stop]
    if not np.isfinite(scales).all() or (scales <= 0).any():
        return f"{words} has a scale that is not finite and positive", 0, 0, None
    if m.bits == 4 and m.block and m.raw_scales.dtype != np.dtype("<f2"):
        return f"{words} has INT4 blocks without 16-bit scales", 0, 0, None
    if by_text and m.bits == 4:
        if m.block and (scales < LEAST_BLOCK_SCALE).any():
            return f"{words} has a scale below 2^-14, and a GPU raises such a scale", 0, 0, None
        return _rows_by_text(words, m.block, x, m.floats(start, stop))
    y = m.floats(start, stop)
    x, y = (z.reshape(*scales.shape, -1) for z in (x, y))
    steps, codes = (x - y) / scales[:, :, None], np.rint(y / scales[:, :, None])
    cut = ((codes == 7) & (steps > HALF) | (codes == -8) & (steps < -HALF)) if m.bits == 4 else np.zeros(1, "?")
    furthest = float(np.abs(np.where(cut, 0, steps)).max())
    if not furthest <= HALF:
        return f"{words} is not the original's: a number is {furthest:.2f} steps of its scale away (allowed: half a step)", furthest, 0, None
    # Half a step says little where the steps are too large: with a scale that is far too coarse even zeros are "half a step" away.
    most = 7 if m.bits == 4 else 127
    least = LEAST_BLOCK_SCALE if m.bits == 4 and m.block or words == BACK else LEAST / np.float32(most)
    plain = np.maximum(np.abs(x).max(2) / np.float32(most), least)
    kept = KEPT if m.block or m.bits != 4 else 0
    blocks = (scales > plain * (1 + kept)) | cut.any(-1)
    if blocks.any():
        x, y, plain = x[blocks], y[blocks], plain[blocks][:, None]
        allowed = np.max([np.square(np.clip(np.rint(x / scale), -most - (m.bits == 4), most) * scale - x).sum(1) for scale in (plain, plain * (1 - kept), plain * (1 + kept))], 0)
        if worse := int((np.square(y - x).sum(1) > allowed * WORSE).sum()):
            return f"{words} is not the original's: {worse:,} {'blocks' if m.bits == 4 else 'rows'} are further off than with the scale of their largest number", furthest, 0, None
    return None, furthest, int(cut.sum()), None


def _whole_matrix(words, tensor, found):
    """The rule for the text-rounded rows of a whole matrix, given the file slices and results of its jobs."""
    times = np.concatenate([times for _, _, (times, _) in found])
    if wrong := int((~(times <= FURTHER)).sum()):
        return f"{words} is not the original's: {wrong:,} of {len(times):,} rows are more than {FURTHER:g} times as far off as with plain rounding"
    if not times.mean() <= WHOLE:
        return f"{words} is not the original's: its rows are {times.mean():.1f} times as far off as with plain rounding in the mean (allowed: {WHOLE:g})"
    # A row that is far off may be another one: two tokens can lie so near that the size of the error does not tell. The angle between the rows
    # does, also where the scale cuts off a weight that is far longer than the others.
    unit = lambda x: x / np.maximum(np.sqrt(np.square(x).sum(1, keepdims=True)), 1e-30)
    far = [(m, first + i, offset + i) for (m, first, _), offset, (_, rows) in found for i in map(int, rows)]
    for some in (far[n : n + ROWS] for n in range(0, len(far), ROWS)):
        y = unit(np.concatenate([m.floats(at, at + 1) for m, at, _ in some]).astype("f8"))
        own = unit(np.concatenate([tensor.floats(i, i + 1) for *_, i in some]).astype("f8"))
        distance = 1 - (y * own).sum(1)
        for start in range(0, len(tensor.data), ROWS):
            angles = 1 - y @ unit(tensor.floats(start, min(start + ROWS, len(tensor.data))).astype("f8")).T
            if (nearer := angles < 0.99 * distance[:, None] - NOTHING).any():
                row, other = np.argwhere(nearer)[0]
                return f"{words} is not the original's: row {some[row][2]:,} is nearer to row {start + other:,} of the original than to its own"
    return None


def finer(file):
    """The advice to take more scales, for a file that was rounded with a text and can have them."""
    blocks = {(m.block, m.columns) for stack in stored_by_place(file.decoder, "decode").values() for m in stack if m.bits == 4}
    return ", or take --scales 32" if any(block != 32 for block, _ in blocks) and not any(columns % 32 for _, columns in blocks) else ""


def plain(x, block, back=False):
    """Rows of the original rounded one by one to 4 bits, with one scale for `block` numbers or, 0, for the row; and those scales. Where the
    numbers lie on such a grid already the error is nearly 0, so what is held against it also gets that of evenly spread errors, scale^2 / 12.
    `back`: the matrix in front of the output matrix, which has 8 bits and a scale that no GPU has to raise."""
    parts, most = x.reshape(len(x), -1, block or x.shape[1]), np.float32(127 if back else 7)
    scales = np.maximum(np.abs(parts).max(2) / most, LEAST_BLOCK_SCALE if block or back else LEAST / most)
    return (np.rint(parts / scales[:, :, None]) * scales[:, :, None]).reshape(x.shape), scales


def _rows_by_text(words, block, x, y):
    """The last result is what _whole_matrix wants of these rows."""
    other, scales = plain(x, block)
    error, allowed = (np.square(z - x, dtype="f8").sum(1) for z in (y, other))
    allowed = np.maximum(allowed, np.square(scales, dtype="f8").sum(1) * (block or x.shape[1]) / 12)
    times = error / allowed
    return None, float(times.max()), 0, (times, np.flatnonzero(~(times <= LOOK)))


def _compare_gains(graph, signature, gains, all_of_them, spread, groups):
    """What is wrong with the vectors that a graph multiplies by. Those of one place are compared in the order of the graph. `spread`: every gain
    of the hidden state is one number for all channels. `groups`: its norms run over so many groups of channels, each beside a row of ones."""
    sub, (inputs, _) = graph.subgraph(signature), graph.ports(signature)
    here = {tensor: (int(name.rsplit("_", 1)[1]) + 1, 0) for name, tensor in inputs.items() if name.startswith("kv_cache")}
    sizes, found = {t.data.size for _, _, t in gains.values()}, defaultdict(list)
    rows = [(place, t.floats(0, len(t.data)).ravel()) for place, _, t in gains.values()]
    equal, ones, wrong = {(place, float(x[0])) for place, x in rows if np.all(x == x[0])}, np.ones(max(sizes) // groups, "f4"), []
    for op in sub.operators:
        place, name = max((here[i] for i in op.inputs if i in here), default=(0, 0)), graph.name(op)
        stored = [i for i in op.inputs if i >= 0 and i not in here and sub.tensors[i].type == TYPE.FLOAT32 and graph.stored(sub.tensors[i]) is not None]
        sure = spread and name == "odml.rms_norm"  # what stands beside the state there is its gain, whatever the numbers are
        if name == "FULLY_CONNECTED":
            place = place[0], place[1] + 1
        elif name != "EMBEDDING_LOOKUP":
            values = [graph.constant(sub.tensors[i]).ravel() for i in stored]
            if sure and groups > 1 and not all(np.array_equal(x, ones) for x in values):
                wrong.append(f"a norm of layer {place[0]} does not run over {groups} groups of channels with nothing but ones beside it")
            # a row of equal numbers is a scale of the graph's own, unless the original has such a gain in this place
            found[place] += [x for x in values if x.size in sizes and (sure or not np.all(x == x[0]) or (place, float(x[0])) in equal)]
        here.update({i: place for i in op.outputs})
    last = max(layer for (layer, _), *_ in gains.values())
    for place in {place for place, *_ in gains.values()}:
        wanted, there = [(words, t) for at, words, t in gains.values() if at == place], found.get(place, [])
        if not all_of_them and len(there) < len(wanted):  # a prompt graph leaves out what only its end needs
            if spread:  # there the query of the last layer and all behind it
                wanted = [w for w in wanted if not (place[0] == last or place == (last - 1, 4) and "gain qn" in w[0])]
            else:
                wanted = [w for w in wanted if any(np.array_equal(w[1].floats(0, w[1].data.size).ravel(), x) for x in there)]
        for n, (words, tensor) in enumerate(wanted):
            if n >= len(there) or not np.array_equal(tensor.floats(0, len(tensor.data)).ravel(), there[n]):
                wrong.append(f"{words} is not the original's")
    return wrong
