"""A small front for the tests of the writer: some operators in front of the layers, as a model that reads pictures has them (fast/front.py), once as
operators of a graph and once in numpy. In a wide input a token has its own vector, one more for each layer behind which something is added, and
four numbers. The first of these says how much lower the place of the token lies than its position, as behind a picture. A model with a narrow input
has its pictures at a fixed place, so all tokens stand as much lower."""
import numpy as np

from fast.graph import OP, frequencies

LOWER = 5.0


def front_of(config):
    """The front for a Config that speaks of one, else None."""
    return SmallFront(config) if config.input_width or config.given_rotation or config.vectors_between else None


def width_of(hidden, vectors):
    """How wide the input is for so many further vectors."""
    return hidden * (1 + vectors) + 4


class SmallFront:
    """What fast/front.py makes of an old file, as far as the writer and the proof ask for it."""

    table = None  # its cosine and sine are copied, as where they do not come from the position alone

    def __init__(self, config):
        self.c = config

    def values(self, rows, places):
        c, n = self.c, self.c.hidden
        lower = LOWER * rows[:, -4:-3] if c.input_width else LOWER
        angles = np.tile((places[:, None] - lower) * frequencies(c.theta, c.head_dim).astype("f8"), 2)
        between = {layer: rows[:, n * i : n * (i + 1)] for i, layer in enumerate(c.vectors_between, 1)}
        return rows[:, :n], {"given": (np.cos(angles), np.sin(angles)), "between": between}

    def of_new(self, model):
        return self  # there is no old model to hold the new one against

    def operators(self, signature):
        return ()  # no activation is built into any of them

    def copy(self, name, g, ports):
        return Written(self.c, g, ports)


class Written:
    """The same as operators of the graph `g`."""

    def __init__(self, config, g, ports):
        self.c, self.g, self.ports, self.t = config, g, ports, g.shapes[ports["input_pos"]][0]

    def _numbers(self, start, count):
        return self.g.slice(self.ports["embeddings"], [0, 0, start], [1, self.t, count])

    @property
    def hidden(self):
        return self._numbers(0, self.c.hidden)

    @property
    def turn(self):
        g, c = self.g, self.c
        position, lower, half = g.reshape(g.cast(self.ports["input_pos"]), [1, self.t, 1]), g.number(LOWER), c.head_dim // 2
        place = g.subtract(position, g.multiply(self._numbers(c.input_width - 4, 1), lower) if c.input_width else lower)
        angle = g.op(OP.MUL, [place, g.constant(frequencies(c.theta, c.head_dim), [half])], [1, self.t, half])
        angle = g.concat([angle, angle], 2)
        return g.each(OP.COS, angle), g.each(OP.SIN, angle)

    def between(self, layer):
        return self._numbers(self.c.hidden * (1 + self.c.vectors_between.index(layer)), self.c.hidden)
