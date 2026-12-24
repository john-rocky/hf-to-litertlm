"""What the operators of one layer say about the choices in which decoders of this family differ."""
import math
from functools import cached_property

import numpy as np

from .errors import Refused
from .rotation import given, looked_up, read_tables


class Layer:
    """`tables` keeps what was read from tables of cosine and sine, because all layers read the same ones."""

    def __init__(self, roles, layer, tables):
        self.flow, self.roles, self.layer, self.p, self.known = roles.flow, roles, layer, f"{layer}.", tables
        flow, p = self.flow, self.p
        q = roles.steps[p + "q"]
        ahead = {s.index for s in flow.forward(q.outputs, roles.stop - set(roles.gains))[0]}
        soft = [s for s in flow.steps if s.index in ahead and s.kind == "SOFTMAX"]
        if len(soft) != 1:
            raise Refused(f"The attention of layer {layer} has {len(soft)} softmax operators, not one.")
        cache = {s.index for s in flow.steps if any(x in flow.outputs for x in s.outputs)}
        self.scores = [s for s in flow.backward(soft[0].inputs, roles.stop - set(roles.gains) | cache)[0] if s.index in ahead]
        self.rotations = [s for s in self.scores if s.kind == "MUL" and roles.positions.intersection(s.inputs)]
        self.norm = p + ("attn_post_norm" if roles.norms_behind else "in_norm")

    # The attention

    @cached_property
    def passes(self):
        """The epsilon of a norm on q that only lets the numbers pass, because it is far above any mean square; else 0."""
        found = [n for _, n in self.flow.numbers_of(self.scores, ("ADD",)) if n > 1e6]
        return found[0] if found else 0.0

    @cached_property
    def q_scale(self):
        scale = 1.0
        inside = self.flow.in_norms(self.scores)
        for s, n in self.flow.numbers_of(self.scores, ("MUL", "DIV")):
            if n != -1.0 and s.index not in inside:
                scale *= n if s.kind == "MUL" else 1 / n
        if self.passes:  # its gain, a row of equal numbers, holds the scale
            scale /= math.sqrt(self.passes)
            scale *= math.prod(n for s in self.scores if s.kind == "MUL" for n in self._equal_row(s))
            return scale
        return float(np.float32(scale))

    def _equal_row(self, step):
        rows = [self.flow.values(x) for x in step.inputs if x in self.flow.fixed and self.flow.size(x) == self.roles.head_dim]
        return [float(r.reshape(-1)[0]) for r in rows if r.min() == r.max()]

    # The rotation

    @cached_property
    def _angles(self):
        """The values that q is multiplied by and that depend on the position: cosine and sine."""
        return tuple(sorted({x for s in self.rotations for x in s.inputs if x in self.roles.positions}))

    @cached_property
    def given(self):
        """Whether they come from operators that are taken as they are."""
        return given(self.flow, self._angles)

    @cached_property
    def tables(self):
        """The tables in which the graph looks them up, else None."""
        if self.given:
            return None
        if self._angles not in self.known:
            self.known[self._angles] = looked_up(self.flow, self._angles)
        return self.known[self._angles]

    @cached_property
    def _from_tables(self):
        key = tuple(self.flow.tensors[x].place[0] for x in self.tables.sources)
        if key not in self.known:
            cosine = self.tables.cosine
            left, right = cosine[:, : cosine.shape[1] // 2], cosine[:, cosine.shape[1] // 2 :]
            once = not np.array_equal(left, right)  # else the table has a column for both halves of the part of a head that turns
            self.known[key] = read_tables(self.tables, min(self.roles.head_dim, cosine.shape[1] * (1 + once)))
        return self.known[key]

    @cached_property
    def rope_gain(self):
        """A factor on cosine and sine."""
        if self.given:
            return 1.0
        if self.tables:
            return self._from_tables[1]
        steps = self.flow.backward(self._angles)[0]
        ends = {s.outputs[0] for s in steps if s.kind in ("COS", "SIN")}
        behind = {s.index for s in self.flow.forward(ends)[0]}
        found = {n for _, n in self.flow.numbers_of([s for s in steps if s.index in behind], ("MUL",))}
        if len(found) > 1:
            raise Refused("Cosine and sine of the rotation have different factors, which this tool does not know.")
        return found.pop() if found else 1.0

    @property
    def exact_angles(self):
        """Whether its cosine and sine come from a table that was made with angles in 64 bits."""
        return bool(self.tables) and self._from_tables[2]

    @cached_property
    def frequencies(self):
        """The numbers that the positions are multiplied by, as a tuple."""
        if not self.rotations or self.given:
            return ()
        if self.tables:
            return self._from_tables[0]
        fixed = [x for x in self.flow.backward(self._angles)[2] if x in self.flow.fixed and self.flow.tensors[x].type == "FLOAT32" and self.flow.size(x) > 1]
        rows = {tuple(self.flow.values(x).astype("<f4").reshape(-1).tolist()) for x in fixed if self.flow.size(x) <= self.roles.head_dim // 2}
        if len(rows) != 1:
            raise Refused("The rotation of the heads does not come from one row of frequencies, which is the only kind this tool knows.")
        return rows.pop()

    @property
    def turned(self):
        """How many numbers of a head the positions turn."""
        return self.roles.head_dim if self.rotations and self.given else 2 * len(self.frequencies)

    # The norms

    def _inside(self, name):
        """The steps of the norm that ends with the gain `name`, and the sums of the hidden state in front of it."""
        return self.flow.backward([x for x in self.roles.steps[name].inputs if x != self.roles.tensors[name]], self.roles.stop)[0]

    @cached_property
    def epsilon(self):
        found = self.flow.numbers_of(self._inside(self.norm), ("ADD", "MAXIMUM"))
        if not found or found[0][0].kind != "ADD":
            raise Refused("The norms of the hidden state are not RMS norms with an epsilon.")
        return found[0][1]

    @cached_property
    def by_sum(self):
        return not any(s.kind == "MEAN" for s in self._inside(self.norm))

    @cached_property
    def norm_groups(self):
        mean = next((s for s in self._inside(self.norm) if s.kind in ("MEAN", "SUM")), None)
        width = self.flow.tensors[self.roles.tensors[self.norm]].shape[-1]
        return 1 if mean is None else width // self.flow.tensors[mean.inputs[0]].shape[-1]

    @cached_property
    def qk_norm(self):
        if self.p + "qn" not in self.roles.tensors:
            return "none"
        behind = {s.index for s in self.flow.forward(self.roles.steps[self.p + "qn"].outputs)[0]}
        if not any(s.index in behind for s in self.rotations):
            return "after"
        width = self.flow.size(self.roles.tensors[self.p + "qn"])
        return "before" if width == self.roles.head_dim else "whole"


def alike(layers, field, words):
    """The value of a field that all of these layers share."""
    first = getattr(layers[0], field)
    for x in layers:
        if getattr(x, field) != first:
            raise Refused(f"Layer {x.layer} {words} than layer {layers[0].layer}, which this tool does not write.")
    return first
