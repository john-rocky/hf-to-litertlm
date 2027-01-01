"""Compare the two ends of a copied router and mixture independently of the attention."""
import tempfile

import numpy as np

from .check_experts import is_moe, router
from .check_file import Refused
from .gate import layer_numbers


def boundaries(program, required=False):
    """Map router products and mixture results to layer numbers, without relying on tensor names.

    The first cache that can see a mixture is the next layer's, even when attention
    and experts work side by side. Work backwards from there and from the logits.
    """
    sub, graph = program.sub, program.graph
    count = sum(is_moe(graph, op) for op in sub.operators)
    if not count and not getattr(graph.file, "blocks", ""):
        return {}, {}
    made = {i: op for op in sub.operators for i in op.outputs}
    routers, results = {}, {}
    if getattr(graph.file, "blocks", ""):
        from .record import scheduled_layers

        scheduled = scheduled_layers(graph.file.blocks, "logits" in program.outputs)
        if len(scheduled) != count:
            raise Refused("Use one expert operator per scheduled E block.")
    else:
        scheduled = None
    beside = graph.counter(program.signature)
    for op, layer in layer_numbers(sub.operators, {name: i for name, i in program.outputs.items() if name not in beside}):
        if not is_moe(graph, op):
            continue
        product = router(graph, sub, op, made)
        if product is None:
            if required:
                raise Refused(f"Use a single projection of the expert input for each router in {program.signature}.")
            return {}, {}  # an edit in place leaves everything in front of the router alone
        routers[int(product.outputs[0])] = results[int(op.outputs[0])] = layer if scheduled is None else scheduled.pop()
    return routers, results


# The copied experts get the same input in both files, and their bytes are compared elsewhere. But a processor may add the sums of a token alone in another
# order than those of a prompt: on an Intel Xeon with AVX-512 the last bits differed. A larger part than this of the largest number is a fault.
ROUNDING = 1e-4


class Branches:
    """The old text, one row per position at each end of each branch.

    The old prompt can be cut differently from any new question. Store real rows
    by absolute position, with just one extra row for the distant last slot.
    """

    def __init__(self, size):
        self.size = size
        self.reset()

    def __enter__(self):
        self.file = tempfile.TemporaryFile()
        return self

    def __exit__(self, *args):
        self.file.close()

    def reset(self):
        self.writing = True
        self.gate_sizes = {}
        self.offsets, self.present, self.length = {}, {}, 0

    def rows(self, question, layer, side, value):
        key = layer, side
        rows = value[0, :question.filled]
        width = rows.shape[1] * rows.itemsize
        start = min(question.start, self.size)
        places = slice(start, start + len(rows))
        if key not in self.offsets:
            self.offsets[key] = self.length, width
            self.length += (self.size + 1) * width
            self.present[key] = np.zeros(self.size + 1, "?")
        offset, size = self.offsets[key]
        known = self.present[key][places]
        if width != size or value.dtype != np.float32 or len(known) != len(rows):
            raise Refused(f"{question}: unexpected expert {side} shape or type in layer {layer}.")
        self.file.seek(offset + start * width)
        if self.writing:
            if question.writes or not known.all():
                # A prompt ending at the cache omits the final branch. Decode
                # supplies those rows, as well as the one beyond the text.
                self.file.write(np.ascontiguousarray(rows))
                known[:] = True
                return value
            # Old decode also measures logits at positions already read.
            # It needs the prompt's inputs to make the same choices there.
            if side == "output":
                return value
        elif not known.all():
            raise Refused(f"{question}: no old expert {side} in layer {layer} at token {start + int(known.argmin())}.")
        stored = np.frombuffer(self.file.read(rows.nbytes), "f4").reshape(rows.shape)[None]
        return stored if len(rows) == value.shape[1] else np.concatenate((stored, value[:, len(rows):]), axis=1)

    def measure_gate(self, question, layer, x, weight):
        """Read the live score before the router takes the saved input."""
        score = x @ weight.T
        if not self.writing and not self.gate_sizes[layer] and score.any():
            # A sum of n products can lose n half ulps of their absolute sum.
            terms = np.abs(x.astype("f8") * weight)
            bound = np.count_nonzero(terms, axis=-1, keepdims=True) * 2**-24 * terms.sum(-1, keepdims=True)
            score = np.where(np.isfinite(bound) & (np.abs(score) <= bound), 0, score)
        self.gate(question, layer, score)

    def gate(self, question, layer, score):
        """Use the largest reference score of the layer, since a single dot product can nearly cancel."""
        old = self.rows(question, layer, "gate", score)
        if self.writing:
            self.gate_sizes[layer] = max(self.gate_sizes.get(layer, 0.), np.abs(score[:, :question.filled]).max())
        else:
            delta = np.abs((score - old)[:, :question.filled]).max()
            scale = self.gate_sizes[layer]
            gap = delta / scale if scale else np.inf if delta else 0.
            question.gaps[f"gate_{layer}"] = float(gap) if np.isfinite(gap) else np.inf
        return old

    def input(self, question, layer, value):
        old = self.rows(question, layer, "input", value)
        if not self.writing:
            # The control can lower the limit and low attention scores can
            # raise it. Keep a maximum per token until both runs have ended.
            size = np.abs(old).max()
            difference = (old - value)[:, :question.filled]
            gaps = np.abs(difference, out=difference).max(axis=-1).ravel()
            if size:
                gaps /= size
            else:
                gaps[gaps != 0] = np.inf
            gaps[~np.isfinite(gaps)] = np.inf
            name = f"router_{layer}"
            question.gaps[name] = float(gaps.max())
            question.router_gaps[name] = gaps
        return old

    def output(self, question, layer, value):
        old = self.rows(question, layer, "output", value)
        if not self.writing:
            gap = np.abs(old - value)[:, :question.filled].max(axis=-1)
            different = ~(gap <= ROUNDING * np.abs(old[:, :question.filled]).max(axis=-1))
            if different.any():
                token = question.start + int(different.argmax())
                raise Difference(f"{question}: the expert result differs in layer {layer} at token {token}")


class Difference(Exception):
    """The copied branch gives another result for the same input."""
