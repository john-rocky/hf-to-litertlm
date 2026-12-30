"""Old operators in another form: three matrix products become one, and what stands behind them the body of a composite. The right edit
passes and computes the same to the last bit, together with the cut of the prompt's end, and every wrong one is refused.
No download; the whole takes about two minutes.

    python -m unittest tests.test_folded        or        python tests/test_folded.py"""
import copy
import functools
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import LAYER, OP, TYPE, OddDecoder, write_sections  # noqa: E402

from fast import check_inplace, folded, inplace  # noqa: E402
from fast.check_inplace import Claim, check_claims  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.fields import open_graph  # noqa: E402
from fast.folded import Fold, Join, Row  # noqa: E402
from fast.forms import version  # noqa: E402
from fast.inplace import plan_edits, together  # noqa: E402
from fast.pack import notes_about_model, oldest_runtime  # noqa: E402

BLOCK = b"nobody.block"
SIZE = 11  # operators of a layer that become two, or with a row nine that become two behind the first product


class ThreeProducts(OddDecoder):
    """Two layers of an unknown kind behind the plain ones, each with three products of the same vector, the third with something to add."""

    def build(self, signature):
        weights = self.model.weights
        for n in range(2):
            codes, scales = weights["0.o"][0][:, :48], weights["0.o"][1]
            weights |= {f"{n}.z": (codes * (1 - 2 * n), scales), f"{n}.b": (codes[:, ::-1], scales), f"{n}.a": (codes[::-1], scales[::-1])}
        super().build(signature)

    def unknown_layer(self, x, state):
        """The two, and a third layer behind them that nobody edits, so that all of them work for a state."""
        t, y = self.t, x
        shapes = [1, t, 1, 1], [1, t, 1]  # one mask in two shapes: the layers read the first, and an operator that stays the second
        casts = {"options": "CastOptions", "inDataType": TYPE.INT32, "outDataType": TYPE.FLOAT32}
        self.wide, narrow = (self.g.add(OP.CAST, [self.g.reshape(self.positions, *s)], s, **casts) for s in shapes)
        y = self.g.mul(y, self.g.plus(narrow, self.g.floats(1, [])))
        for n in range(2):
            y, self.outputs[f"kv_cache_c_{n + 1}"] = self.block(y, self.port(f"kv_cache_c_{n + 1}", [1, 1, self.s["hidden"]]), n)
        return super().unknown_layer(y, state)

    def block(self, x, state, n):
        g, width = self.g, self.s["hidden"]
        z, b, a = (g.product(x, f"{n}.{name}") for name in "zba")
        g.sub.operators[-1].inputs[2] = g.floats(np.linspace(-1, 1, width) * (n + 1), [width])
        y = g.mul(z, g.add(OP.LOGISTIC, [b], g.shapes[b]))
        y = g.mul(g.reshape(g.plus(y, a), 1, self.t, width, 1), self.wide)
        y, new = super().unknown_layer(g.reshape(y, 1, self.t, width), state)
        return g.mul(y, g.floats(np.linspace(0.5, 1.5, width) + n, [width])), new


def find(skim, row=False):
    claims = {}
    for name, call in skim.signatures.items():
        ops = call.graph.operators
        layers = [i - 9 for i, op in enumerate(ops) if op.name == LAYER.decode() and ops[i - 7].name == "FULLY_CONNECTED"]
        masks = {i for i in range(layers[0]) if ops[i].name in ("RESHAPE", "CAST")}
        gone, proofs, number = {max(i for i in masks if ops[i].name == kind) - 2 for kind in ("RESHAPE", "CAST")}, [], 0
        starts = {first + 3: first for first in layers}  # the new operators stand behind the last of the three products
        for first in layers:
            gone |= set(range(first + row, first + SIZE))
        for i in range(len(ops)):
            if (first := starts.get(i)) is not None:
                products = tuple(range(first, first + 3))
                new = [Join(0, products[row:]), Fold(0, tuple(range(first + 3, first + SIZE)))]
                if row:
                    new.insert(1, Row(0, tuple(ops[p].outputs[0] for p in products)))
                proofs += [p._replace(new=number + k) for k, p in enumerate(new)]
                number += len(new)
            number += i not in gone
        claims[name] = Claim(gone=frozenset(gone), added=frozenset(p.new for p in proofs), proofs=tuple(proofs))
    return claims


class Maker:
    """The edit. Its methods are small, so that a wrong one can differ in one of them."""

    def __call__(self, model, claims):
        self.model, self.made = model, {}
        for s in model.signatureDefs:
            g, claim = model.subgraphs[s.subgraphIndex], claims[s.signatureKey.decode()]
            size, new = 3 if any(isinstance(p, Row) for p in claim.proofs) else 2, {}
            for k in range(0, len(claim.proofs), size):
                layer = claim.proofs[k : k + size]
                others = [g.operators[i] for i in layer[-1].old]
                products = [g.operators[i] for i in range(layer[-1].old[0] - 3, layer[-1].old[0])]
                new |= dict(zip((p.new for p in layer), self.new(g, products, others, size == 3)))
            stay = iter([op for i, op in enumerate(g.operators) if i not in claim.gone])
            g.operators = [new[n] if n in new else next(stay) for n in range(len(g.operators) - len(claim.gone) + len(new))]
        return self.made

    def new(self, g, products, others, row):
        joined = self.join(g, products[row:])
        if not row:
            return [joined, self.fold(g, products, joined, others)]
        both = self.row(g, products[0], joined)
        return [joined, both, self.fold(g, products, both, others)]

    def row(self, g, first, joined):
        parts = [int(o.outputs[0]) for o in (first, joined)]
        like = g.tensors[parts[0]]
        size = np.array([*like.shape[:-1], sum(int(g.tensors[t].shape[-1]) for t in parts)], "<i4")
        op, code = tfl.OperatorT(), next(i for i, c in enumerate(self.model.operatorCodes) if c.builtinCode == OP.CONCATENATION)
        op.opcodeIndex, op.inputs, op.outputs = code, np.array(self.parts(parts), "<i4"), np.array([self.add(g, like, name=b"zba", shape=size)], "<i4")
        op.builtinOptionsType, op.builtinOptions = tfl.BuiltinOptions.ConcatenationOptions, tfl.ConcatenationOptionsT()
        op.builtinOptions.axis = 2
        return op

    def parts(self, tensors):
        return tensors

    def add(self, graph, like, **values):
        t = copy.copy(like)
        for name, value in values.items():
            setattr(t, name, value)
        graph.tensors.append(t)
        return len(graph.tensors) - 1

    def buffer(self, numbers):
        b = tfl.BufferT()
        b.data = np.frombuffer(numbers.tobytes(), "u1")
        self.model.buffers.append(b)
        return len(self.model.buffers) - 1

    # one product

    def join(self, g, products):
        weights = [g.tensors[o.inputs[1]] for o in products]
        rows = [int(w.shape[0]) for w in weights]
        q = copy.copy(weights[0].quantization)
        q.scale, q.zeroPoint = self.scales(np.concatenate([w.quantization.scale for w in weights])), np.zeros(sum(rows), "<i8")
        w = self.add(g, weights[0], name=b"joined", shape=np.array([sum(rows), weights[0].shape[1]], "<i4"), quantization=q, **self.stored(weights))
        bias = g.tensors[products[-1].inputs[2]]
        numbers = np.concatenate([np.zeros(sum(rows[:-1]), "<f4"), self.numbers(bias)])
        c = self.add(g, bias, name=b"joined_bias", shape=np.array([sum(rows)], "<i4"), buffer=self.buffer(self.bias(numbers)))
        out = g.tensors[products[0].outputs[0]]
        out = self.add(g, out, name=b"zba", shape=np.array([*out.shape[:-1], sum(rows)], "<i4"))
        op = copy.copy(products[0])
        op.inputs, op.outputs = np.array([products[0].inputs[0], w, c], "<i4"), np.array([out], "<i4")
        return op

    def numbers(self, tensor):
        return np.asarray(self.model.buffers[tensor.buffer].data, "u1").view("<f4")

    def stored(self, weights):
        ids = self.order([w.externalBuffer for w in weights])
        found = {b.id: b for b in self.model.externalBuffers}
        new = next((n for n, olds in self.made.items() if olds == ids), None)
        if new is None:
            b = copy.copy(found[ids[0]])
            b.id = new = max(found) + 1
            b.length = sum(found[i].length for i in ids)
            self.model.externalBuffers.append(b)
            self.made[new] = ids
        return {"externalBuffer": new}

    def order(self, ids):
        return tuple(ids)

    def scales(self, numbers):
        return numbers

    def bias(self, numbers):
        return numbers

    # one composite

    def fold(self, g, products, joined, others):
        body = tfl.SubGraphT()
        body.name, body.tensors, body.operators, self.map = b"nobody.block.impl", [], [], {}
        made = {int(t) for o in others for t in o.outputs} | {int(o.outputs[0]) for o in products}
        wide, state = (int(t) for o in others for t in o.inputs if int(t) not in made and not self.is_constant(g.tensors[t]))
        zba = int(joined.outputs[0])
        outer = [zba, self.state(g, state), self.mask(g, wide)]
        inner = [self.add(body, g.tensors[t]) for t in outer]
        self.map[state] = inner[1]
        start, kind = 0, next(i for i, c in enumerate(self.model.operatorCodes) if c.builtinCode == OP.SLICE)
        axes = len(g.tensors[zba].shape)
        for o in products:
            t = g.tensors[o.outputs[0]]
            size = [int(n) for n in t.shape]
            numbers = [np.array(x, "<i4") for x in ([0] * (axes - 1) + [start], size)]
            constants = [self.add(body, t, name=b"at", type=TYPE.INT32, shape=np.array([axes], "<i4"), buffer=self.buffer(x)) for x in numbers]
            self.map[int(o.outputs[0])] = self.add(body, t)
            cut = tfl.OperatorT()
            cut.opcodeIndex, cut.inputs, cut.outputs = kind, np.array([inner[0], *constants], "<i4"), np.array([self.map[int(o.outputs[0])]], "<i4")
            body.operators.append(cut)
            start += size[-1]
        self.widen(g, body, wide, inner[2])
        for o in self.inside(others):
            o = copy.copy(o)
            o.inputs = np.array([self.inner(g, body, int(t)) for t in o.inputs], "<i4")
            o.outputs = np.array([self.inner(g, body, int(t)) for t in o.outputs], "<i4")
            body.operators.append(o)
        results = [int(others[-1].outputs[0]), int(others[-2].outputs[1])]
        body.inputs, body.outputs = np.array(inner, "<i4"), np.array([self.map[t] for t in results], "<i4")
        self.model.subgraphs.append(body)
        op, layer = copy.copy(others[-2]), copy.copy(others[-2].builtinOptions2)
        layer.name, layer.decompositionSubgraphIndex = BLOCK, len(self.model.subgraphs) - 1
        op.builtinOptions2, op.inputs, op.outputs = layer, np.array(outer, "<i4"), np.array(self.results(results), "<i4")
        return op

    def is_constant(self, tensor):
        return bool(tensor.buffer or tensor.externalBuffer)

    def inner(self, g, body, t):
        if t not in self.map:
            self.map[t] = self.add(body, g.tensors[t])
        return self.map[t]

    def inside(self, operators):
        return operators

    def state(self, g, tensor):
        return tensor

    def mask(self, g, wide):
        """The same mask in the shape that an operator outside reads."""
        casts = [int(o.outputs[0]) for o in g.operators if self.model.operatorCodes[o.opcodeIndex].builtinCode == OP.CAST]
        return casts[casts.index(wide) + 1]

    def widen(self, g, body, wide, mask):
        """The operator that gives the mask its other shape, inside the body."""
        cast = next(o for o in g.operators if int(o.outputs[0]) == wide)
        op = copy.copy(next(o for o in g.operators if o.outputs[0] == cast.inputs[0]))
        op.inputs, op.outputs = np.array([mask, self.inner(g, body, int(op.inputs[1]))], "<i4"), np.array([self.inner(g, body, wide)], "<i4")
        body.operators.append(op)

    def results(self, tensors):
        return tensors


# Wrong ones


class RowsInAnotherOrder(Maker):
    def order(self, ids):
        return ids[2], ids[1], ids[0]


class OneScale(Maker):
    def scales(self, numbers):
        numbers[50] *= np.float32(1.01)
        return numbers


class OneNumberAdded(Maker):
    def bias(self, numbers):
        numbers[-1] += np.float32(1e-6)
        return numbers


class NothingAdded(Maker):
    def bias(self, numbers):
        return numbers * np.float32(0)


class OneLeftOut(Maker):
    def inside(self, operators):  # the addition; what reads its result gets one of its inputs
        a, b, add, *others = operators
        first = copy.copy(others[0])
        first.inputs = np.array([b.outputs[0], first.inputs[1]], "<i4")
        return [a, b, first, *others[1:]]


class InputsSwapped(Maker):
    def inside(self, operators):
        a, b, add, *others = operators
        add = copy.copy(add)
        add.inputs = np.array(add.inputs)[::-1].copy()
        return [a, b, add, *others]


class AnotherConstant(Maker):
    def inner(self, g, body, t):
        new = t not in self.map and self.is_constant(g.tensors[t])
        i = super().inner(g, body, t)
        if new:
            numbers = self.numbers(g.tensors[t]).copy()
            numbers[-1] *= np.float32(1.001)
            body.tensors[i].buffer = self.buffer(numbers)
        return i


class OtherState(Maker):
    def state(self, g, tensor):
        found = [i for i in map(int, g.inputs) if g.tensors[i].name.startswith(b"kv_cache_c_")]
        return next(i for i in found if i != tensor)


class ResultsSwapped(Maker):
    def results(self, tensors):
        return tensors[::-1]

class InFrontOfItsProduct(Maker):
    """With numbers that fit: only the order is wrong."""

    def new(self, *layer):
        return super().new(*layer)[::-1]

    def find(skim):
        turn = lambda join, fold: (join._replace(new=join.new + 1), fold._replace(new=fold.new - 1))
        return {n: c._replace(proofs=tuple(p for two in zip(*[iter(c.proofs)] * 2) for p in turn(*two))) for n, c in find(skim).items()}


class OtherMask(Maker):
    """The result of the operator that stays and reads the right mask: the same type and size, and other numbers."""

    def mask(self, g, wide):
        right = super().mask(g, wide)
        return next(int(o.outputs[0]) for o in g.operators if o.inputs[0] == right)


class MaskAsItWas(Maker):
    """Takes the mask before it was turned into floats."""

    def mask(self, g, wide):
        right = super().mask(g, wide)
        return next(int(o.inputs[0]) for o in g.operators if int(o.outputs[0]) == right)


class RowTurned(Maker):
    """Only with a row: what the products give stands in another order."""

    def parts(self, tensors):
        return tensors[::-1]


class RowTwice(Maker):
    def parts(self, tensors):
        return [tensors[0], tensors[0]]


WRONG = (RowsInAnotherOrder, OneScale, OneNumberAdded, NothingAdded, OneLeftOut, InputsSwapped, AnotherConstant, OtherState, ResultsSwapped,
         InFrontOfItsProduct, OtherMask, MaskAsItWas)  # fmt: skip
WRONG_ROWS = RowTurned, RowTwice, OneScale, OneNumberAdded, OtherState


def edit(change, find=find):
    return inplace.Edit("block", "A block.", find, change, lambda old, claims: None)


class Folded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.old = Path(cls.folder.name) / "old.litertlm"
        with mock.patch.object(tiny_file, "_Decoder", ThreeProducts):
            tiny_file.write_tiny_file(cls.old, cache=64, prompts=(16, 4))
        cls.enterClassContext(mock.patch.dict(folded.MEANINGS, {BLOCK.decode(): lambda f: None}))

    def plan(self, *edits):
        with mock.patch.object(inplace, "EDITS", list(edits)):
            plan = plan_edits(Container(self.old))
            plan.sections  # writes and proves
        return plan

    def test_unnamed_constants(self):
        class Unnamed(ThreeProducts):
            def build(self, signature):
                super().build(signature)
                for tensor in self.g.sub.tensors:
                    tensor.name = None

        self.old = self.old.with_name("unnamed.litertlm")
        with mock.patch.object(tiny_file, "_Decoder", Unnamed):
            tiny_file.write_tiny_file(self.old, cache=64, prompts=(16, 4))
        plan = self.plan(edit(Maker()))
        new = self.old.with_name("folded.litertlm")
        write_sections(new, plan.sections, plan.container.system)
        self.assertTrue(plan.check(new)["passed"])

    def test_right(self):
        """In every graph, alone and together with the cut of the prompt's end; and with a row, where only two products can be one."""
        end, block, row = inplace.EDITS[0], edit(Maker()), edit(Maker(), functools.partial(find, row=True))
        for n, (edits, fewer) in enumerate((([block], 20), ([end, block], 20), ([block, end], 20), ([row], 16), ([end, row], 16))):
            with self.subTest(n):
                plan = self.plan(*edits)
                new = self.old.with_name(f"new{n}.litertlm")
                write_sections(new, plan.sections, plan.container.system)
                self.assertTrue(plan.check(new)["passed"])
                decode, prompt = plan.operators["decode"], plan.operators["prefill_16"]
                self.assertEqual(decode["before"] - decode["after"], fewer)
                self.assertGreaterEqual(prompt["before"] - prompt["after"], fewer + 2 * (len(edits) - 1))
                if importlib.util.find_spec("ai_edge_litert"):
                    from fast.run_inplace import same_states

                    self.assertTrue(same_states(self.old, new, 2)["passed"])

    def test_wrong(self):
        for wrong, form in [(w, find) for w in WRONG] + [(w, functools.partial(find, row=True)) for w in WRONG_ROWS]:
            with self.subTest(wrong.__name__, row=form is not find), self.assertRaisesRegex(Refused, "not the old one"):
                self.plan(edit(wrong(), getattr(wrong, "find", form)))

    def test_wrong_beside_the_cut(self):
        for wrong in WRONG[:3]:
            with self.subTest(wrong.__name__), self.assertRaisesRegex(Refused, "not the old one"):
                self.plan(inplace.EDITS[0], edit(wrong()))

    def test_meaning(self):
        """No comparison of the body says what a kernel makes of a composite, so a name that nobody has looked into is refused."""
        with mock.patch.dict(folded.MEANINGS, clear=True), self.assertRaisesRegex(Refused, "can not tell whether a kernel"):
            self.plan(edit(Maker()))

    def test_nothing_shown(self):
        """An operator that was added without a proof, and one that is said to stand in two of them."""

        def silent(skim):
            return {name: c._replace(proofs=()) for name, c in find(skim).items()}

        def twice(skim):
            again = lambda join, fold, *more: (join, fold._replace(old=join.old[:1] + fold.old), *more)
            return {name: c._replace(proofs=again(*c.proofs)) for name, c in find(skim).items()}

        proved = find
        for wrong in (silent, twice):
            change = Maker()
            with self.subTest(wrong.__name__), self.assertRaisesRegex(Refused, "nothing shows"):
                self.plan(edit(lambda model, claims: change(model, proved(self.skim())), wrong))

    def skim(self):
        with mock.patch.object(inplace, "EDITS", [edit(Maker())]):
            return plan_edits(Container(self.old)).skim

    def test_a_later_release(self):
        """What the edit makes needs a later release, so the new file asks for that one; and nothing else in that section may change."""
        plan = self.plan(edit(Maker())._replace(runtime="0.20.0"))
        new = self.old.with_name("later.litertlm")
        write_sections(new, plan.sections, plan.container.system)
        self.assertTrue(plan.check(new)["passed"])
        self.assertGreaterEqual(version(oldest_runtime(Container(new))), (0, 20, 0))
        for runtime in ("", "99.0.0"):  # nobody said that it would change; and it does not ask for enough
            plan.runtime = runtime
            with self.subTest(runtime), self.assertRaisesRegex(Refused, "section LlmMetadataProto"):
                plan.check(new)
        plan.runtime = "0.20.0"
        kinds = [s.kind for s in plan.container.sections]
        at, notes = kinds.index("LlmMetadataProto"), notes_about_model("LlmMetadataProto", Container(new).data(Container(new).sections[kinds.index("LlmMetadataProto")]))
        notes.max_num_tokens += 1
        sections = list(plan.sections)
        sections[at] = (*sections[at][:2], notes.SerializeToString())
        write_sections(self.old.with_name("longer.litertlm"), sections, plan.container.system)
        with self.assertRaisesRegex(Refused, "section LlmMetadataProto"):
            plan.check(self.old.with_name("longer.litertlm"))

    def test_effects(self):
        """Operators that may do more than compute their outputs keep their order; the others may move."""
        container = Container(self.old)
        old = open_graph(container, inplace.find_decoder(container))
        g = old.model.Subgraphs(old.signatures["decode"].SubgraphIndex())
        first, second = [i for i in range(g.OperatorsLength()) if old.codes[g.Operators(i).OpcodeIndex()] == "LOGISTIC"][:2]
        claims = lambda *order: {"decode": Claim(frozenset({first, second}), frozenset({first}), proofs=(Fold(first, order),))}
        check_claims(old, claims(second, first))
        with mock.patch.object(check_inplace, "has_effect", lambda graph, op: graph.codes[op.OpcodeIndex()] == "LOGISTIC"):
            check_claims(old, claims(first, second))
            with self.assertRaisesRegex(Refused, "changes the order"):
                check_claims(old, claims(second, first))

    def test_together(self):
        """The numbers of new operators when three edits meet in one graph of ten operators."""
        a = Claim(gone=frozenset({2, 3, 4}), added=frozenset({2}), proofs=(Fold(2, (2, 3, 4)),))
        b = Claim(gone=frozenset({0, 9}), closed=("logits",))
        c = Claim(gone=frozenset({7}), added=frozenset({7, 8}), proofs=(Join(7, (7,)), Fold(8, ())))
        claim, order = together(10, [a, b, c])
        self.assertEqual(order, [(None, 1), (0, 2), (None, 5), (None, 6), (2, 7), (2, 8), (None, 8)])
        self.assertEqual((sorted(claim.added), [p.new for p in claim.proofs], claim.closed), ([1, 4, 5], [1, 4, 5], ("logits",)))
        with self.assertRaisesRegex(Refused, "same operator"):
            together(10, [a, Claim(gone=frozenset({4}))])


if __name__ == "__main__":
    unittest.main()
