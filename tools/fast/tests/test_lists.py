"""Which lists of numbers a written file holds once and which it holds for each place that names them.

The runtime puts the real number of tokens into the shapes of a graph where they lie in the file. It finds them by their size, a prime
number, such as 4,099 for the cache or the 53 tokens of a prompt graph here. If the shape [53] and the inputs of an operator that reads
tensor 53 were the same bytes, that operator would read another tensor afterwards. No check of the tables sees it, only an answer does.
No download; about a minute.

    python -m unittest tests.test_lists        or        python tests/test_lists.py"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import write_sections  # noqa: E402

from fast import pack  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.fields import open_graph  # noqa: E402
from fast.inplace import find_decoder, plan_edits  # noqa: E402
from fast.rewrite import Rewrite  # noqa: E402

PROMPTS = 53, 41
CACHE = 2053  # the questions of same_answers ask for 2,048 places


class Scores(tiny_file._Decoder):
    """The plain decoder, and its prompt graphs give scores too, so that there is something to take away in place."""

    def build(self, signature):
        if self.tokens is None:
            return super().build(signature)
        with mock.patch.object(tiny_file._Graph, "sign", lambda *_: None):
            super().build(signature)
        g = self.g
        y = int(g.sub.operators[-1].outputs[0])
        self.outputs["logits"] = g.product(g.norm(y, "norm", self.s["eps"]), "head")
        g.sign(signature, self.inputs, self.outputs)


def whole_numbers(path):
    """Where each list of 32-bit whole numbers begins in the graph of a file: [(address, what it is)]."""
    container = Container(path)
    model = open_graph(container, find_decoder(container)).model
    found = []

    def note(numbers, what):
        if len(numbers):
            found.append((numbers.__array_interface__["data"][0], what))

    for s in range(model.SubgraphsLength()):
        g = model.Subgraphs(s)
        for i in range(g.TensorsLength()):
            note(g.Tensors(i).ShapeAsNumpy() if g.Tensors(i).ShapeLength() else (), f"graph {s}: the shape of tensor {i}")
        for i in range(g.OperatorsLength()):
            note(g.Operators(i).InputsAsNumpy() if g.Operators(i).InputsLength() else (), f"graph {s}: the inputs of operator {i}")
            note(g.Operators(i).OutputsAsNumpy() if g.Operators(i).OutputsLength() else (), f"graph {s}: the outputs of operator {i}")
        note(g.InputsAsNumpy(), f"the inputs of graph {s}")
        note(g.OutputsAsNumpy(), f"the outputs of graph {s}")
    return found


def twice(path):
    first, again = {}, []
    for address, what in whole_numbers(path):
        if address in first:
            again.append((first[address], what))
        first.setdefault(address, what)
    return again


class Lists(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.at = Path(cls.folder.name)
        tiny_file.write_tiny_file(cls.at / "plain.litertlm", cache=CACHE, prompts=PROMPTS)
        with mock.patch.object(tiny_file, "_Decoder", Scores):
            tiny_file.write_tiny_file(cls.at / "scores.litertlm", cache=CACHE, prompts=PROMPTS)

    def in_place(self, name):
        plan = plan_edits(Container(self.at / "scores.litertlm"))
        write_sections(self.at / name, plan.sections, plan.container.system)
        return self.at / name

    def test_none_is_shared(self):
        new = self.at / "written_anew.litertlm"
        Rewrite(self.at / "plain.litertlm").write(new)
        for path in (new, self.in_place("in_place.litertlm")):
            with self.subTest(path.name):
                self.assertGreater(len(whole_numbers(path)), 500)
                self.assertEqual(twice(path), [])

    def test_scales_are_there_once(self):
        """What is shared on purpose: every graph names the scales of the same matrices."""
        path = self.in_place("in_place_2.litertlm")
        container = Container(path)
        model = open_graph(container, find_decoder(container)).model
        rows = [
            q.ScaleAsNumpy().__array_interface__["data"][0]
            for s in range(model.SubgraphsLength())
            for q in (model.Subgraphs(s).Tensors(i).Quantization() for i in range(model.Subgraphs(s).TensorsLength()))
            if q is not None and q.ScaleLength() > 8
        ]
        self.assertLess(len(set(rows)), len(rows) / 2)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_answers(self):
        """The released runtime answers with the file; with one list for a shape and an operator it does not."""
        from fast.run_inplace import same_answers

        self.assertTrue(same_answers(self.at / "scores.litertlm", self.in_place("right.litertlm"), 2)["passed"])

        def shared(self, x, first=pack.Builder.CreateNumpyVector):
            if x.dtype.itemsize == 1:
                return first(self, x)
            key = x.dtype.str, x.tobytes()
            if key not in self.seen:
                self.seen[key] = super(pack.Builder, self).CreateNumpyVector(x)
            return self.seen[key]

        with mock.patch.object(pack.Builder, "CreateNumpyVector", shared):
            wrong = self.in_place("wrong.litertlm")
        self.assertTrue(twice(wrong))
        with self.assertRaisesRegex(Refused, "The old file runs here, but .* does not run on this CPU"):
            same_answers(self.at / "scores.litertlm", wrong, 2)


if __name__ == "__main__":
    unittest.main()
