"""The scores of a file with drafts, filled up to a multiple of four.

On a GPU, LiteRT-LM 0.21.0 reads the rows of `verify` as if each ended on a multiple of four. With 248,094 words
it takes the second row two words too far, and the greedy reply holds the word 581 in place of 579. The first row is
always right, so a run in which no draft is accepted shows nothing. Up to three scores that never win close the gap.
The runtime wants decode, verify and the model that hands out the drafts to agree on the number.
"""
import numpy as np

from .errors import Refused

LOW = -10000.0  # 16-bit floats hold it, and no real score comes near


def filled(count):
    return -(-count // 4) * 4


def fill(g, scores):
    *rows, count = g.shapes[scores]
    more = [*rows, filled(count) - count]
    return g.concat([scores, g.constant(np.full(more, LOW), more)], len(rows)) if more[-1] else scores


def real(graph, scores):
    """The scores in front of the filling. A filling with another number or size stays, and every comparison then finds too many scores."""
    op = next((o for o in reversed(graph.operators) if o.outputs[0] is scores), None)
    if op is None or op.kind != "CONCATENATION" or len(op.inputs) != 2 or op.option(0) not in (-1, len(scores.shape) - 1) or op.option(1, "b"):
        return scores
    inner, rest = op.inputs
    if rest is None or not rest.place:
        return scores
    *rows, count = scores.shape
    if ({inner.type, rest.type} != {scores.type} or any(len(t.shape) != len(scores.shape) or list(t.shape[:-1]) != rows for t in (inner, rest))
            or inner.shape[-1] + rest.shape[-1] != count):
        raise Refused(f"The {count:,} scores of a row are joined from {inner.shape} and {rest.shape}, which do not fit together. The file is damaged.")
    if scores.type != "FLOAT32" or not 1 <= rest.shape[-1] <= 3 or count != filled(inner.shape[-1]) or not (rest.values() == LOW).all():
        return scores
    return inner
