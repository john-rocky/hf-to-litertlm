"""The tokens of a picture turn by a time, a row and a column of their own, and the text behind it goes on at an earlier position."""
import inspect
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from fast import places
from fast.decoder import write_graph
from fast.errors import Refused
from fast.prove import LIMIT
from fast.prove_new import prove_graph
from tests.test_moe_layer import ATTENTION, LENGTHS, MIXED, stand_weights

FORMS = "published", "max", "products"
FAULTS = {  # what goes wrong: the function that writes it, its words, and other words that still make a graph
    "the last token of a picture counts twice": ("begin", "g.cast(g.subtract(u, fewer), INT32)", "g.cast(u, INT32)"),
    "the row and the column change places": ("factors", "np.arange(n) + axis *", "np.arange(n) + np.array([0, 2, 1])[axis] *"),
    "all pairs turn by the time": ("factors", "np.arange(n) + axis *", "np.arange(n) + 0 *"),
    "an answer leaves an old number in its slot": ("summed", "call.result(v_port, v)", "call.result(v_port, v if call.t > 1 else v_cache)"),
    "an answer goes on behind the tokens of a picture": ("begin", "call.positions = g.reshape(place, [1, t])", "call.positions = g.reshape(call.input_pos, [1, t])"),
    "empty rows keep the numbers of an earlier picture": (
        "begin", "g.multiply(g.slice(vectors, [0, 0, c.hidden], [1, t, COLUMNS]), call.real[0])", "g.slice(vectors, [0, 0, c.hidden], [1, t, COLUMNS])"),
    "slots that a token does not see are counted": ("summed", "g.cast(call.mask)", "g.add(g.multiply(g.cast(call.mask), g.number(0)), g.number(1))"),
    "the rest below 16 is lost": ("begin", "in_column(g.subtract(fewer, whole), 1)", "in_column(whole, 1)"),
}  # fmt: skip
PICTURE = dict(places=(6, 5, 5), prefill_input="embeddings", decode_input="tokens")
QUARTER = dict(places=(2, 1, 1), turned=8, prefill_input="embeddings", decode_input="tokens")


def by_the_author(c, rows):
    """The angles as the class of Qwen 3.5 makes them: the time for all pairs, then every third one is overwritten by the row or the column."""
    row = 1 / c.theta ** (np.arange(0, c.turned or c.head_dim, 2) / (c.turned or c.head_dim))
    angle = rows[:, :, None] * row
    found = angle[0].copy()
    for axis in (1, 2):
        at = slice(axis, c.places[axis] * 3, 3)
        found[:, at] = angle[axis][:, at]
    return found


class Places(unittest.TestCase):
    def test_the_graph_computes_the_decoder(self):
        for name, c in ("whole heads", replace(ATTENTION, **PICTURE)), ("a part of each head", replace(MIXED, **QUARTER)):
            for form in FORMS:
                with self.subTest(name, form=form):
                    self.assertLess(prove_graph(write_graph(c, form, LENGTHS), c, stand_weights(c)), LIMIT)

    def test_the_proof_finds_a_fault(self):
        for name, c in ("whole heads", replace(ATTENTION, **PICTURE)), ("a part of each head", replace(MIXED, **QUARTER)):
            for fault, (function, right, wrong) in FAULTS.items():
                with self.subTest(name, fault=fault):
                    text = inspect.getsource(getattr(places, function))
                    self.assertEqual(text.count(right), 1)
                    made = {}
                    exec(text.replace(right, wrong), vars(places), made)
                    with mock.patch.object(places, function, made[function]):
                        graph = write_graph(c, "published", LENGTHS)
                    try:
                        self.assertGreater(prove_graph(graph, c, stand_weights(c)), LIMIT)
                    except Refused:
                        pass

    def test_pairs_take_turns_as_the_author_has_them(self):
        for c in (replace(ATTENTION, **PICTURE), replace(MIXED, **QUARTER), replace(ATTENTION, **PICTURE | dict(places=(8, 4, 4)))):
            trial = places.Trial(c, np.arange(40, 48), np.arange(40, 48), np.tril(np.ones((48, c.cache), bool), 0)[40:])
            angle = by_the_author(c, trial.places)
            cosine, sine = trial.turn()
            np.testing.assert_allclose(cosine, np.cos(angle), atol=2e-6)
            np.testing.assert_allclose(sine, np.sin(angle), atol=2e-6)


if __name__ == "__main__":
    unittest.main()
