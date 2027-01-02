"""A line of the test for low scores: would a GPU take a true score of an attention for a hidden one?

An attention hides a slot of the cache by giving it a score so low that it gets no weight. The body of odml.sdpa_transposed can use a
number that no true score reaches. Some kernels use -10,000, one of them for scores that it has multiplied by 1 / ln 2 before. A model
with large queries and keys can have true scores as low as that. Then hidden slots get weight, on a GPU only.

So the queries, the cache and the mask of every attention are taken from the run for the line logits, with the real weights, and the
result of each kernel is computed from them. What the kernels do was read in the source of LiteRT (e12b78b3,
ml_drift_delegate/delegate/composite, sdpa_transposed_kernel.cc and sdpa_transposed_support.cc).

Measured on 2026-12-23 with small random models in which one head gives every token a score near one number, against the plain graph:
LiteRT-LM 0.21.0, WebGPU, Apple M4 Max         right down to -9,500, no number at all at -10,500 and -12,000
LiteRT-LM 0.21.0, WebGPU, software driver      the same (llvmpipe)
Two products with the softmax between them were right everywhere. A file has to pass the limit
that the source gives for Metal, too: a later version may open it with Metal."""
import math

import numpy as np

from .check_file import Line, TYPE

LIMIT = 1e-4  # a larger difference, as a part of the largest number in v, is a fault
NEAR = 25  # a score that is higher than the limit by so much leaves no weight for the hidden slots
ROUNDED = .5  # room for rounding: 128 products of one sign that add up to -10,000 in 32 bits can be off by .08, and their factors are rounded, too
METAL, OTHERS = "Metal", "WebGPU and OpenCL"
HIDE_METAL, HIDE_OTHERS, CUT_METAL = -10000 * math.log(2), -10000.0, -9000.0


def attention_mask(op, values):
    """Four-input decode compares each cache slot with the live end in param_tensor."""
    mask = values[int(op.inputs[3])]
    if len(op.inputs) == 4 and mask.dtype == np.int32:
        return np.arange(values[int(op.inputs[1])].shape[2]) < mask[..., 2:3]
    return mask


def retained(program):
    """Trace attention through its layout changes to the slice before the output matrix."""
    sub, graph = program.sub, program.graph
    outputs = set(program.outputs.values()).union(getattr(sub, "outputs", ()))
    live = outputs.copy()
    for step in reversed(sub.operators):
        if live.intersection(step.outputs):
            live.update(step.inputs)

    source, widths, full = {}, {}, set()
    for step in sub.operators:
        if not live.intersection(step.outputs):
            continue
        kind = graph.name(step)
        if kind == "odml.sdpa_transposed":
            source[step.outputs[0]] = step.outputs[0]
        for position, tensor in enumerate(step.inputs):
            if tensor not in source:
                continue
            attention = source[tensor]
            if not position and kind == "RESHAPE":
                source[step.outputs[0]] = attention
                continue
            if not position and kind == "TRANSPOSE":
                order = sub.tensors[step.inputs[1]]
                shape = sub.tensors[tensor].shape
                if (shape[-1] % sub.tensors[attention].shape[-1] == 0 and graph.stored(order) is not None
                        and graph.constant(order)[-1] == len(shape) - 1):
                    source[step.outputs[0]] = attention
                    continue
            if not position and kind == "SLICE":
                shape = tuple(sub.tensors[tensor].shape)
                if (len(shape) == 4 and shape[-1] == sub.tensors[attention].shape[-1]
                        and all(graph.stored(sub.tensors[i]) is not None for i in step.inputs[1:3])):
                    start, size = (graph.constant(sub.tensors[i]) for i in step.inputs[1:3])
                    if not start.any() and tuple(size[:-1]) == shape[:-1] and 0 < size[-1] < shape[-1]:
                        widths[attention] = max(widths.get(attention, 0), int(size[-1]))
                        continue
            full.add(attention)
    full.update(source[t] for t in outputs if t in source)
    return {t: width for t, width in widths.items() if t not in full}


class Limits:
    """What the kernels would make of the attentions of one file. `lowest` holds {(path, part): score}, where the part is "prompt" or
    "decode", and `faults` holds the worst fault for each (path, part, text, layer, token). `sampled`: some entries of the vocabulary stood for all in
    the later layers. `whole`: for these parts ("prompt", "decode") the other file was read whole, so this one has to be as well."""
    sampled, whole = False, frozenset()

    def __init__(self, reads, decode):
        """`reads(position)` gives (the kind of text, the token) there. `decode`: the program of the graph for one token."""
        self.reads, self.lowest, self.faults = reads, {}, {}
        self.widths, self.read_whole = {}, set()
        shapes = {(decode.sub.tensors[op.inputs[0]].shape[2], causal) for ops in decode.attentions.values() for op, causal in ops}
        self.decode = {kernel for rows, causal in shapes for kernel in _kernels(rows, causal)}

    def kernels(self, program, attention):
        """[(kernel, part)] for an attention of a program. A token gets the same scores in a prompt and alone, so the rows of a prompt
        are held against the kernels of decode as well."""
        op, causal = attention
        kernels = [(kernel, "decode") for kernel in sorted(self.decode)]
        if program.signature != "decode":
            kernels += [(kernel, "prompt") for kernel in _kernels(program.sub.tensors[op.inputs[0]].shape[2], causal)]
        return kernels

    def look(self, question, op, causal, values, pool, prompt=None, reads=None):
        """`op` is an odml.sdpa_transposed that has just run, and `values` hold its inputs and results."""
        q, k, v = (values[int(i)] for i in op.inputs[:3])
        if k.dtype == np.int8:
            # Quantized attention uses the products path, without the float Flash kernels.
            return
        kernels = self.kernels(question.program, (op, causal))
        if not kernels and not prompt:
            return
        layer = next(int(name.rsplit("_", 1)[1]) for name, i in question.program.outputs.items() if i == op.inputs[1])
        if prompt:
            kernels += prompt.get(layer, [])
        if not kernels:
            return
        signature = question.program.signature
        if signature not in self.widths:
            self.widths[signature] = retained(question.program)
        v = v[:, :, :self.widths[signature].get(op.outputs[0])]
        end = question.start + question.count
        if signature == "verify" and (block := question.program.blocks.get(op.inputs[1])):
            end = min(k.shape[2], question.start + question.program.count + block)
        heads, group = k.shape[1], q.shape[1] // k.shape[1]
        mask = attention_mask(op, values)
        allowed = mask[..., :end] if mask.dtype == bool else mask[..., :end] > -1
        allowed = np.broadcast_to(allowed[0], (*q.shape[1:3], end))

        def rows(part):
            head, first = part
            some = slice(first, first + 256)
            scores = q[0, head, some] @ k[0, head // group, :end].T
            best = np.where(allowed[head, some], scores, -np.inf).max(1)
            return [self._judge(kernel, scores, allowed[head, some], best, v[0, head // group, :, :end]) for kernel, _ in kernels]

        parts = [(head, first) for head in range(heads * group) for first in range(0, q.shape[2], 256)]
        for (head, first), found in zip(parts, pool.map(rows, parts)):
            for ((path, limit, _), part), (lowest, rows_off) in zip(kernels, found):
                self.lowest[path, part] = min(self.lowest.get((path, part), np.inf), lowest)
                for row, score, gap in rows_off:
                    position = question.start + (first + row if question.count > 1 else 0)
                    text, token = (reads or self.reads)(position)
                    key = path, part, text, layer, token
                    if gap > self.faults.get(key, {"difference": 0})["difference"]:
                        fault = {"path": path, "part": part, "layer": layer, "lowest_score": score, "limit": limit, "difference": gap}
                        self.faults[key] = fault | {"position": position, "text": text, "token": token}

    @staticmethod
    def _judge(kernel, scores, allowed, best, v):
        """(the lowest score that is the best one of its row, [(row, its best score, how far its result is off)] for the faults)."""
        _, limit, cuts = kernel
        rows = np.flatnonzero(best < limit + NEAR)
        if not len(rows):
            return float(best.min()), []
        scores, allowed, best = scores[rows], allowed[rows], best[rows, None]
        right = np.where(allowed, np.exp(np.minimum(scores - best, 0)), 0)
        if cuts:
            shares = np.where(scores >= limit, right, 0)
        else:
            shares = np.exp(np.where(allowed, scores, limit) - np.maximum(best, limit))
        total = shares.sum(1, keepdims=True)
        change = np.divide(shares, total, out=np.zeros_like(shares), where=total > 0) - right / right.sum(1, keepdims=True)
        peak = np.abs(v).max()
        if peak == 0:
            return float(best.min()), []
        gaps = np.abs(change @ v.T).max(1) / peak
        return float(best.min()), [(int(rows[n]), float(best[n, 0]), float(gaps[n])) for n in np.flatnonzero(gaps >= LIMIT)]


def _kernels(rows, causal):
    """[(path, limit, whether scores below it are cut away instead)]. Three rows and more go to the kernels for prompts."""
    if rows > 2:
        return [(METAL, HIDE_METAL, False), (OTHERS, HIDE_OTHERS, False)]
    return [] if causal else [(METAL, CUT_METAL, True)]  # a causal operator gets no mask there, and then nothing is cut


def prompt_kernels(programs):
    """The old prompt kernels by layer, for use with scores from the graph for one token."""
    layers = {}
    for program in programs:
        outputs = {i: int(n.rsplit("_", 1)[1]) for n, i in program.outputs.items() if n.startswith("kv_cache_k_")}
        for group in program.attentions.values():
            for op, causal in group:
                layer = outputs[op.inputs[1]]
                kernels = layers.setdefault(layer, {})
                kernels.update(dict.fromkeys((kernel, "prompt") for kernel in _kernels(program.sub.tensors[op.inputs[0]].shape[2], causal)))
    return {layer: list(kernels) for layer, kernels in layers.items()}


WHERE = {  # the kinds of text, the most common one first
    "conversation": "in every conversation, at {word}",
    "ordinary": "in an ordinary text, at {word}",
    "special": "in a text with the special token {word}, when nothing in front of it scores higher",
    "vocabulary": "in a plain text with {word}{others}, when nothing in front of it scores higher",
    "random": "in a text of random tokens, at {word}",
}


def just_over(fault):
    """Whether rounding alone can have moved a token over the limit. A score is a sum of products in 32 bits, so the same weights in another graph
    give it another last digit. Where the old file has faults too, a token that it keeps just inside the limit can then lie just outside.
    A weight of the softmax grows by exp(x) with a score that grows by x."""
    if "difference" in fault:
        return fault["difference"] <= LIMIT * math.exp(ROUNDED)
    return fault["lowest_score"] >= fault["limit"] + (0 if fault["limit"] == CUT_METAL else NEAR) - ROUNDED


def compare_limits(old, new, word=str, read=""):
    """The line for the Limits of both files. A fault that the old file has as well does not count against the new one. `word` gives the
    text of a token, and `read` says what the new file has read besides the text of the line logits."""
    if not new.lowest:
        return Line(True, "no operator of the new file goes to a kernel that hides slots with a number")
    lowest = min(new.lowest.values())
    known = {key[:2] for key in old.faults}
    excused = {key for key, fault in new.faults.items() if key in old.faults or key[:2] in known and just_over(fault)}
    news = [fault for key, fault in new.faults.items() if key not in excused]
    both = [fault for key, fault in new.faults.items() if key in excused]
    details = {"lowest_score": lowest, "limit": LIMIT, "read": read, "faults": news, "faults_of_both_files": both}
    if both:
        details["matching_old_faults"] = [f for key, f in old.faults.items() if key in new.faults]
    if hasattr(new, "vocabulary_bound"):
        details["vocabulary_lower_bound"] = new.vocabulary_bound
    if scan := getattr(new, "vocabulary", None):
        details["vocabulary"] = scan
    if not new.faults:
        limits = f"on {METAL} {HIDE_METAL:,.0f}, on {OTHERS} {HIDE_OTHERS:,.0f}"
        observed = "lowest measured" if hasattr(new, "vocabulary_bound") or new.sampled else "lowest"
        score = "measured score" if scan or new.sampled else "score"
        text = f"no {score} of an attention is so low that a GPU takes it for a hidden one: the {observed} is {lowest:,.0f}, the limit {limits}"
        return Line(True, text + (f"; read: {read}" if read else ""), details)
    text = min((fault["text"] for fault in news or both), key=list(WHERE).index)
    told = [fault for fault in news or both if fault["text"] == text]
    first = min(told, key=lambda fault: fault["lowest_score"])
    others = f" or one of {first['entries'] - 1:,} other entries of the vocabulary" if first.get("entries", 1) > 1 else ""
    where = WHERE[text].format(word=word(first["token"]), others=others)
    limits = " and ".join(dict.fromkeys(f"on {fault['path']} below {fault['limit']:,.0f}" for fault in told))
    why = f"its best score in layer {first['layer']} is {first['lowest_score']:,.0f}, and there hidden slots get weight or true ones lose it {limits}"
    if scan:
        why += f". Read {read}"
    if news:
        return Line(False, f"right on a CPU, but a GPU would answer differently {where}: {why}", details)
    return Line(True, f"a GPU answers differently from a CPU {where}, but with the old file as well: {why}", details)


def hides_with(graph):
    """The highest number with which an operator of the file hides a slot, when a true score can be as low, or None. The largest models have scores of -11,000."""
    found = []
    for sub in graph.model.subgraphs:
        for op in sub.operators:
            for i in op.inputs[1:] if graph.name(op) in ("SELECT", "SELECT_V2") else ():
                numbers = graph.stored(sub.tensors[i]) if sub.tensors[i].type == TYPE.FLOAT32 else None
                if numbers is not None and len(numbers) == 4:
                    found.append(float(numbers.view("<f4")[0]))
    return max((n for n in found if -65504 < n <= -1000), default=None)
