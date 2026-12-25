"""Norms that are spelled out, as public files have them: each becomes one operator. A norm that is written in another way stays as it is, and
every damage to the new tables is refused. A small random model, no download; the whole takes about two minutes.

    python -m unittest tests.test_norms        or        python tests/test_norms.py"""
import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from flatbuffers import flexbuffers

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import OP, OddDecoder, write_sections  # noqa: E402
from test_linear import answer  # noqa: E402

from fast import folded, inplace, norms, rms_norm  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.inplace import NothingToEdit, find_decoder, plan_edits  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.plans import plan_for  # noqa: E402

EDIT = inplace.Edit("rms_norm", "One operator a norm.", norms.find, norms.change, norms.only_norms)
KNOWN = {rms_norm.NAME: rms_norm.check}
WIDTH, EPSILON = 48, float(np.float32(1e-6))
A_LAYER = ["0.in_norm", "0.post_norm", "1.in_norm", "1.post_norm"]
IN_DECODE = [*A_LAYER, "norm", "norm"]  # the small model computes its scores twice there, see OddDecoder
PLAIN, PlainDecoder = tiny_file._Graph.norm, tiny_file._Decoder


class Spelled:
    """The norm of the small model in ordinary operators. `other` says what is written in another way than converters write it."""

    other = {}

    def __new__(cls, g, x, name, eps):
        how = cls.other.get
        shape = g.shapes[x]
        if name == "norm" and shape[1] == 1 and not any(t.name == b"norm" for t in g.sub.tensors):
            return PLAIN(g, x, name, eps)  # OddDecoder looks for what stands in front of this one, and takes it for a single operator
        first, axis, tokens = shape[:-1], how("axis", len(shape) - 1), shape[1]
        kept = how("keeps", tokens == 1)  # the public files keep the axis for one token and drop it for a prompt
        one = [1 if i == axis else n for i, n in enumerate(shape)]
        x2 = g.mul(x, how("squares", lambda g, x: x)(g, x))
        mean = g.add(how("sum", OP.MEAN), [x2, g.ints(how("axis_as", axis))], one if kept else [n for i, n in enumerate(shape) if i != axis], options="ReducerOptions", keepDims=kept)
        under = g.plus(mean, g.floats(how("eps", eps), how("eps_shape", [1] * len(g.shapes[mean]))))
        if not kept:
            under = g.reshape(under, *one)
        root = g.add(OP.RSQRT, [under], one)
        if how("read_twice", False):
            root = g.mul(root, g.plus(root, g.floats(1, [])))
        pair = [how("times", lambda g, x: x)(g, x), root]
        y = g.mul(*pair[:: how("order", 1)])
        gain = g.tensor(how("gain_shape", [1, 1, WIDTH]), name=name, data=g.model.weights[name][: int(np.prod(how("gain_shape", [WIDTH])))].tobytes())
        y = g.mul(*[y, how("gain", lambda g, gain: gain)(g, gain)][:: how("order", 1)])
        for op in g.sub.operators[-1:]:
            op.builtinOptions.fusedActivationFunction = how("behind", 0)
        return y


def negative(g, x):
    return g.mul(x, g.floats(-1, []))


FORMS = {  # what a norm may be written like
    "as converters write it": {},
    "the axis kept everywhere": {"keeps": True},
    "the axis dropped everywhere": {"keeps": False},
    "the last axis as -1": {"axis_as": -1},
    "epsilon as a scalar": {"eps_shape": []},
    "the gain as a plain list": {"gain_shape": [WIDTH]},
    "the factors in another order": {"order": -1},
}
OTHERS = {  # what the kernel would not compute, or does not take
    "the mean over the tokens": {"axis": 1},
    "a sum": {"sum": OP.SUM},
    "x times something else": {"squares": negative},
    "another vector divided": {"times": negative},
    "the root read twice": {"read_twice": True},
    "no epsilon": {"eps": 0},
    "a large epsilon": {"eps": 2},
    "a zero epsilon in a singleton tensor": {"eps_shape": [1, 1, 1], "keeps": True, "eps": 0},
    "one gain for all": {"gain_shape": [1, 1, 1]},
    "a gain that is computed": {"gain": negative},
    "only what is above zero": {"behind": 1},
}


class Norms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)

    def setUp(self):
        self.enterContext(mock.patch.dict(folded.MEANINGS, KNOWN))

    def file(self, name, other, decoder=OddDecoder, **sizes):
        path = Path(self.folder.name) / f"{name.replace(' ', '_')}.{decoder.__name__}.litertlm"
        if not path.exists():
            with mock.patch.object(tiny_file, "_Decoder", decoder), mock.patch.object(tiny_file._Graph, "norm", lambda g, *a: Spelled(g, *a)), mock.patch.object(Spelled, "other", other):
                tiny_file.write_tiny_file(path, hidden=WIDTH, cache=512, prompts=(16, 4), **sizes)
        return path

    def test_only_the_edits_that_were_asked_for(self):
        """--in-place: a model that the tool would write anew keeps its layers, and only the norms change; for a CPU there is nothing to do."""
        old = self.file("a model that is understood", {}, decoder=PlainDecoder)
        self.assertNotEqual(plan_for(old).report()["rewrite"], "in_place")
        plan = plan_for(old, in_place=True)
        report = plan.report()
        self.assertEqual((report["rewrite"], [edit["name"] for edit in report["edits"]]), ("in_place", ["rms_norm"]))
        self.assertIn("--in-place applies supported edits", next(iter(plan.words(report))))
        plan.write(new := old.with_suffix(".in_place.litertlm"))
        self.assertTrue(plan.compare(new)["passed"])
        with self.assertRaises(NothingToEdit):
            plan_for(old, path="cpu", in_place=True)

    def edited(self, name, other, *edits, decoder=OddDecoder):
        old = self.file(name, other, decoder)
        with mock.patch.object(inplace, "EDITS", [*edits, EDIT]):
            plan = plan_edits(Container(old))
            new = old.with_name(f"{old.stem}.{len(edits)}.new.litertlm")
            write_sections(new, plan.sections, plan.container.system)
            self.assertTrue(plan.check(new)["passed"])
        return plan, old, new

    def test_forms(self):
        for name, other in FORMS.items():
            with self.subTest(name):
                plan, _, new = self.edited(name, other, inplace.EDITS[0])
                container = Container(new)
                model = Model(container.source, find_decoder(container).begin)
                for signature in plan.operators:
                    call = model.signature(signature)
                    kinds = [o.kind for o in call.graph.operators]
                    self.assertNotIn("RSQRT", kinds, signature)
                    blocks = [o for o in call.graph.operators if o.kind == rms_norm.NAME]
                    names = IN_DECODE if signature == "decode" else A_LAYER  # the last norm of a prompt works for its scores, and goes with them
                    self.assertEqual(len(blocks), len(names), signature)
                    for o, of in zip(blocks, names):
                        self.the_inputs(o, of, container)

    def the_inputs(self, o, name, container):
        """What a kernel gets."""
        x, gain = o.inputs
        self.assertEqual({k: (type(v), v) for k, v in o.attributes.items()}, {"epsilon": (float, EPSILON)})
        self.assertEqual((x.shape, gain.shape, o.outputs[0].shape), (x.shape[:-1] + (WIDTH,), (WIDTH,), x.shape))
        np.testing.assert_array_equal(gain.values(), self.gains()[name])

    def gains(self):
        return tiny_file._random_weights(tiny_file.SIZES | {"hidden": WIDTH}, 8, np.random.default_rng(0))

    def test_the_end_of_the_prompt_is_left_to_its_own_edit(self):
        plan, _, new = self.edited("as converters write it", {})
        container = Container(new)
        model = Model(container.source, find_decoder(container).begin)
        left = {s: sum(o.kind == "RSQRT" for o in model.signature(s).graph.operators) for s in plan.operators}
        self.assertEqual(left, {"prefill_16": 1, "prefill_4": 1, "decode": 0})

    def test_a_graph_that_was_turned(self):
        """Where the values lie in the cache like the keys, the reader puts operators of its own into the graph. They have no number in the file."""
        old = self.file("values like keys", {}, values_like_keys=True)

        def find(skim):
            for name in skim.signatures:
                skim.model.signature(name)
            self.assertTrue(any(o.added for o in skim.model.signature("decode").graph.operators))
            return norms.find(skim)

        for edit in (EDIT, EDIT._replace(find=find)):
            with mock.patch.object(inplace, "EDITS", [inplace.EDITS[0], edit]):
                plan = plan_edits(Container(old))
                self.assertTrue(plan.sections)
                self.assertEqual({n["before"] - n["after"] for s, n in plan.operators.items() if s == "decode"}, {5 * 5})

    def test_same_bytes_every_time(self):
        a, b = (self.edited("as converters write it", {})[2].read_bytes() for _ in range(2))
        self.assertEqual(a, b)

    def test_others_stay(self):
        for name, other in OTHERS.items():
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaises(NothingToEdit):
                plan_edits(Container(self.file(name, other)))

    def test_gain_outside_half_range(self):
        def large(g, gain):
            g.sub.tensors[gain].buffer = g.model.buffer(np.full(WIDTH, 70000, "<f4").tobytes())
            return gain

        with mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaises(NothingToEdit):
            plan_edits(Container(self.file("large gain", {"gain": large})))

    def test_no_kernel_is_known(self):
        folded.MEANINGS.pop(rms_norm.NAME)
        with mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaisesRegex(Refused, "can not tell whether a kernel"):
            plan_edits(Container(self.file("as converters write it", {}))).sections

    def test_damaged(self):
        old = self.file("as converters write it", {})
        for name, (damage, why) in [("nothing", (lambda t: None, "")), *WRONG.items()]:
            for graph in (b"decode", b"prefill_16"):
                with self.subTest(name, graph=graph.decode()):
                    self.one(old, graph, damage, why)

    def one(self, old, graph, damage, why):
        def change(model, claims):
            norms.change(model, claims)
            damage(Tables(model, graph))

        with mock.patch.object(inplace, "EDITS", [EDIT._replace(change=change)]):
            plan = plan_edits(Container(old))
            if why:
                with self.assertRaisesRegex(Refused, why):
                    plan.sections
            else:
                self.assertTrue(plan.sections)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_same_answers(self):
        """The released runtime on a CPU, which has a kernel for the composite: the same tokens, and the same scores but for the last digits."""
        for name in ("as converters write it", "the axis kept everywhere"):
            with self.subTest(name):
                _, old, new = self.edited(name, FORMS[name], decoder=PlainDecoder)
                (words, a), (same, b) = answer(old), answer(new)
                self.assertEqual(words, same)
                a, b = (np.array([float.fromhex(x) for x in s]) for s in (a, b))
                self.assertGreater(len(a), 20)
                np.testing.assert_allclose(a, b, rtol=0, atol=2e-5)


# Damage


class Tables:
    """The tables of one graph behind the edit."""

    def __init__(self, model, name):
        self.model = model
        self.g = next(model.subgraphs[s.subgraphIndex] for s in model.signatureDefs if s.signatureKey == name)
        self.blocks = [op for op in self.g.operators if op.builtinOptions2 is not None and getattr(op.builtinOptions2, "name", b"") == rms_norm.NAME.encode()]
        self.bodies = [model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex] for op in self.blocks]

    def change(self, graph, tensor, function):
        """Gives a constant other numbers, for this tensor alone."""
        t = graph.tensors[tensor]
        b = copy.copy(self.model.buffers[t.buffer])
        b.data = np.frombuffer(function(np.asarray(b.data, "u1").view("<i4" if t.type == 2 else "<f4").copy()).tobytes(), "u1")
        self.model.buffers.append(b)
        t.buffer = len(self.model.buffers) - 1

    def exchange(self, at, side="inputs"):
        a, b = (getattr(op, side) for op in self.blocks[:2])
        a[at], b[at] = b[at], a[at]

    def attributes(self, **values):
        options = self.blocks[1].builtinOptions2
        have = flexbuffers.Loads(np.asarray(options.compositeAttributes, "u1").tobytes()) | values
        options.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({k: v for k, v in have.items() if v is not None})), "u1")


def last_operator_left_out(t):
    body = t.bodies[1]
    body.outputs = np.array(body.operators[-2].outputs, "<i4")
    body.operators.pop()


def one_body_for_both(t):
    t.blocks[1].builtinOptions2.decompositionSubgraphIndex = t.blocks[0].builtinOptions2.decompositionSubgraphIndex


def without_the_gain(t):
    t.blocks[1].inputs = t.blocks[1].inputs[:1]


def another_name(t):
    t.blocks[1].builtinOptions2.name = b"odml.layer_norm"


def gain_of_x(t):
    """The body reads the gain where it should read x."""
    t.bodies[1].operators[-2].inputs[0] = 1


COPIED = "The new graph is not the old one"  # the comparison with the old operators sees it
KERNEL = "A kernel for odml.rms_norm would not compute"  # only the definition of the kernel does: no operator of the body shows it
a_little_more = np.array([1 + 1e-6] + [1] * (WIDTH - 1), "<f4")
WRONG = {
    "the other norm's vector": (lambda t: t.exchange(0), COPIED),
    "the other norm's result": (lambda t: t.exchange(0, "outputs"), COPIED),
    "the other norm's body": (one_body_for_both, COPIED),
    "the last operator left out": (last_operator_left_out, COPIED),
    "the gain in place of the vector": (gain_of_x, COPIED),
    "one number of the gain, inside": (lambda t: t.change(t.bodies[1], int(t.bodies[1].operators[-1].inputs[1]), lambda x: x * a_little_more), COPIED),
    "without the gain": (without_the_gain, COPIED),
    "the other norm's gain": (lambda t: t.exchange(1), KERNEL),
    "one number of the gain, outside": (lambda t: t.change(t.g, int(t.blocks[1].inputs[1]), lambda x: x * a_little_more), KERNEL),
    "another name for epsilon": (lambda t: t.attributes(epsilon=None, eps=EPSILON), KERNEL),
    "another epsilon": (lambda t: t.attributes(epsilon=EPSILON * (1 + 1e-6)), KERNEL),
    "no epsilon": (lambda t: t.attributes(epsilon=None), KERNEL),
    "epsilon as a whole number": (lambda t: t.attributes(epsilon=0), KERNEL),
    "one attribute more": (lambda t: t.attributes(axis=1), KERNEL),
    "another name": (another_name, "can not tell whether a kernel"),
}


if __name__ == "__main__":
    unittest.main()
