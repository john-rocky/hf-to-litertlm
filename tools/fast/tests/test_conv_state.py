"""Short convolutions whose state lies as older public files have it, [1, numbers, tokens]: it is turned in every graph, and nothing else
changes. A small random model, no download; the whole takes about a minute.

    python -m unittest tests.test_conv_state        or        python tests/test_conv_state.py"""
import copy
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import OP, TYPE, OddDecoder, write_sections  # noqa: E402
from test_linear import answer  # noqa: E402

from fast import answer_tasks, check_answers, conv_state, inplace  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.inplace import NothingToEdit, find_decoder, plan_edits  # noqa: E402
from fast.old_graph import Model  # noqa: E402

HIDDEN = 48
END, EDIT = inplace.EDITS[0], next(e for e in inplace.EDITS if e.name == "conv_state")
LFM2 = {"conv_L_cache": 3}  # what is not said is as the kernel takes it: with gates, and without a SiLU
QWEN = {"conv_L_cache": 4, "is_gated": False, "use_silu": True}


class OlderStates(OddDecoder):
    """Two short convolutions, and behind them a layer with a state of another kind. `other` says what is written in another way than in the
    public files."""

    other = {}

    def how(self, name, default=None):
        return self.other.get(name, default)

    def build(self, signature):
        weights, random, width = self.model.weights, np.random.default_rng(5), self.s["hidden"]
        for n in range(2):
            if f"{n}.in" not in weights:
                for name, rows in (("in", 3 * width), ("one", width), ("out", width)):
                    codes = np.clip(np.round(random.normal(0, 40, (rows, width))), -127, 127).astype("i1")
                    weights[f"{n}.{name}"] = codes, (random.uniform(0.5, 1.5, (rows, 1)) * 9 / 127 / width**0.5).astype("<f4")
                weights[f"{n}.before"], weights[f"{n}.taps"] = random.uniform(0.7, 1.3, width).astype("<f4"), random.normal(0, 0.5, (width, 1, 9)).astype("<f4")
        super().build(signature)

    def unknown_layer(self, x, state):
        g = self.g
        self.count = None
        if self.how("half_constant"):
            half = g.tensor([], TYPE.FLOAT16, data=np.float16(1).tobytes())
            x = g.mul(x, g.add(OP.DEQUANTIZE, [half], [], options="DequantizeOptions"))
        if self.tokens:  # `decode` has one token, and the public files do not count it
            real = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.tensor([1, 1], TYPE.INT32, data=np.int32(self.how("empty", 7)).tobytes())], [1, self.t], TYPE.BOOL)
            real = g.add(OP.CAST, [real], [1, self.t], TYPE.INT32, options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.INT32)
            self.count = g.reshape(g.add(OP.SUM, [real, g.ints(0, 1)], [], TYPE.INT32, options="ReducerOptions"), 1)
        for n in range(2):
            x = g.plus(x, g.product(self.short_conv(g.norm(x, f"{n}.before", 1e-6), n), f"{n}.out"))
        new = g.plus(g.mul(state, g.floats(0.5, [])), g.slice(x, [0, self.t - 1, 0], [1, 1, self.s["hidden"]]))
        return g.plus(x, new), new

    def short_conv(self, x, n):
        g, width, attributes = self.g, self.s["hidden"], self.how("attributes", LFM2)
        gated, length = attributes.get("is_gated", True), attributes["conv_L_cache"]
        older = self.how("older", lambda signature, n: True)(self.tokens, n)
        shapes = ([1, width, length - 1], [width, 1, length]) if older else ([1, length - 1, width], [1, length, width])
        numbers = self.model.weights[f"{n}.taps"][:, :, :length]
        weight = g.tensor(shapes[1], name=f"{n}.taps", data=(numbers if older else numbers.transpose(1, 2, 0)).tobytes())
        if self.how("made_weights"):
            weight = g.plus(weight, g.floats(0, []))
        state = self.port(f"kv_cache_c_{n + 1}", shapes[0])
        ins = [g.product(x, f"{n}.in" if gated else f"{n}.one"), state, weight, *([] if self.count is None else [self.count])]
        body = self.body([(g.shapes[i], g.sub.tensors[i].type) for i in ins], older, gated, self.how("silu", attributes.get("use_silu", False)), length)
        y = g.add(OP.STABLEHLO_COMPOSITE, ins, [1, self.t, width])
        op, new = g.sub.operators[-1], g.tensor(shapes[0])
        op.outputs.append(new)
        op.builtinOptions2Type, op.builtinOptions2 = tfl.BuiltinOptions2.StableHLOCompositeOptions, tfl.StableHLOCompositeOptionsT()
        op.builtinOptions2.name, op.builtinOptions2.decompositionSubgraphIndex = conv_state.NAME.encode(), body
        op.builtinOptions2.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attributes | self.how("more", {}))), "u1")
        self.outputs[f"kv_cache_c_{n + 1}"] = new
        if self.how("read_twice"):
            y = g.plus(y, g.add(OP.MEAN, [state, g.ints(0, 1, 2)], [], options="ReducerOptions"))
        return y

    def body(self, ports, older, gated, silu, length):
        """In ordinary operators: gate, tokens in the last axis, one MUL and one ADD for each token of the convolution."""
        g, t, width = tiny_file._Graph(self.model, f"{conv_state.NAME}.impl_{len(self.model.schema.subgraphs)}"), self.t, self.s["hidden"]
        x, state, weight, *count = (g.input(shape, kind) for shape, kind in ports)
        third = lambda k: g.slice(x, [0, 0, k * width], [1, t, width])
        new = g.transpose(g.mul(third(0), third(2)) if gated else x, 0, 2, 1)
        line, flat = g.concat([state if older else g.transpose(state, 0, 2, 1), new], 2), g.reshape(weight if older else g.transpose(weight, 2, 0, 1), width, length)
        y = None
        for k in range(length):
            part = g.mul(g.slice(line, [0, 0, k], [1, width, t]), g.slice(flat, [0, k], [width, 1]))
            y = part if y is None else g.plus(y, part)
        y = g.transpose(g.mul(y, g.add(OP.LOGISTIC, [y], g.shapes[y])) if silu else y, 0, 2, 1)
        if count:
            rows = g.add(OP.ADD, [count[0], g.ints(*range(length - 1))], [length - 1], TYPE.INT32, options="AddOptions")
            kept = g.add(OP.GATHER, [line, rows], [1, width, length - 1], options="GatherOptions", axis=2)
        else:
            kept = g.slice(line, [0, 0, t], [1, width, length - 1])
        g.sub.outputs = [g.mul(third(1), y) if gated else y, kept if older else g.transpose(kept, 0, 2, 1)]
        return g.number


FORMS = {
    "as in LFM2": {"attributes": LFM2},
    "as in Qwen 3.5": {"attributes": QWEN},
    "with the SiLU outside": {"attributes": QWEN | {"use_silu": False}},
}
TODAY = {"older": lambda tokens, n: False}
OTHERS = {
    "a file of today": TODAY,
    "a state that lies in two ways": {"older": lambda tokens, n: tokens is None},
    "a state that somebody else reads": {"read_twice": True},
    "weights that the graph makes": {"made_weights": True},
    "an attribute that nobody knows": {"more": {"padding": 1}},
    "a sum behind it": {"more": {"residual_scale": 0.5}},
    "more tokens than the kernel takes": {"attributes": {"conv_L_cache": 9}},
}


class TurnedStates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)

    def file(self, name, other):
        path = Path(self.folder.name) / f"{name.replace(' ', '_')}.litertlm"
        if not path.exists():
            with mock.patch.object(tiny_file, "_Decoder", OlderStates), mock.patch.object(OlderStates, "other", other):
                tiny_file.write_tiny_file(path, hidden=HIDDEN, cache=512, prompts=(16, 4))
        return path

    def edited(self, name, other, *edits):
        old = self.file(name, other)
        with mock.patch.object(inplace, "EDITS", [*edits, EDIT]):
            plan = plan_edits(Container(old))
            new = old.with_name(f"{old.stem}.{len(edits)}.new.litertlm")
            write_sections(new, plan.sections, plan.container.system)
            self.assertTrue(plan.check(new)["passed"])
            self.assertTrue(inplace.plan_of_pair(old, new).check(new)["passed"])
        return plan, old, new

    def test_forms(self):
        """Name by name what a kernel gets (short_conv_step_parser.h), and what a CPU computes."""
        for name, other in FORMS.items():
            plan, old, new = self.edited(name, other, END)
            length = other["attributes"]["conv_L_cache"]
            for signature in plan.operators:
                before, call = (Model(c.source, find_decoder(c).begin).signature(signature) for c in map(Container, (old, new)))
                with self.subTest(name, signature=signature):
                    olds, blocks = ([o for o in c.graph.operators if o.kind == conv_state.NAME] for c in (before, call))
                    self.assertEqual((len(olds), len(blocks)), (2, 2))
                    for n, (a, b) in enumerate(zip(olds, blocks)):
                        self.assertEqual(b.attributes, other["attributes"])
                        self.assertEqual([x.shape for x in b.inputs[1:3]], [(1, length - 1, HIDDEN), (1, length, HIDDEN)])
                        self.assertIs(call.inputs[f"kv_cache_c_{n + 1}"], b.inputs[1])
                        self.assertIs(call.outputs[f"kv_cache_c_{n + 1}"], b.outputs[1])
                        np.testing.assert_array_equal(b.inputs[2].values().transpose(2, 0, 1), a.inputs[2].values())
                        inside = b.inputs[0].model.graph(b.body).operators
                        self.assertEqual([o.kind for o in inside], ["TRANSPOSE", conv_state.NAME, "TRANSPOSE"])
                        self.assertEqual([o.kind for o in b.inputs[0].model.graph(inside[1].body).operators], [o.kind for o in a.inputs[0].model.graph(a.body).operators])

    def test_the_file_asks_for_a_runtime(self):
        from fast.pack import notes_about_model

        _, old, new = self.edited("as in LFM2", FORMS["as in LFM2"])
        asked = [next(notes_about_model(s.number, c.data(s)).min_runtime_version for s in c.sections if s.kind == "LlmMetadataProto") for c in map(Container, (old, new))]
        self.assertEqual(asked, ["0.19.0", "0.20.0"])

    def test_a_long_convolution_asks_for_a_later_runtime(self):
        from fast.pack import notes_about_model
        from fast.plans import InPlace

        three = FORMS["as in LFM2"]
        _, old, new = self.edited("over 7 tokens", three | {"attributes": three["attributes"] | {"conv_L_cache": 7}})
        c = Container(new)
        asked = next(notes_about_model(s.number, c.data(s)).min_runtime_version for s in c.sections if s.kind == "LlmMetadataProto")
        self.assertEqual((asked, InPlace(old, "").oldest_runtime), ("0.21.0", "0.21.0"))

    def test_operator_positions_follow_the_file(self):
        plan, _, _ = self.edited("with a half constant", {"half_constant": True})
        self.assertEqual([len(claim.turned) for claim in plan.claims.values()], [2, 2, 2])

    def test_look(self):
        """One line with the old layout's sizes, and none for the same model with today's layout."""
        for name, other in FORMS.items():
            kept = other["attributes"]["conv_L_cache"] - 1
            for which, more in ("older", {}), ("today", TODAY):
                path = self.file(f"{name} {which}", other | more)
                done = subprocess.run([sys.executable, "-B", str(HERE.parent / "fast.py"), "look", str(path)], capture_output=True, text=True)
                with self.subTest(name, which=which):
                    self.assertEqual(done.returncode, 0, done.stderr)
                    said = [line for line in done.stdout.splitlines() if "GPU" in line and "0.20.0" in line and line.startswith("fact")]
                    self.assertEqual(len(said), which == "older")
                    if said:
                        self.assertIn(f"as [1, {HIDDEN}, {kept}], and since then a GPU takes [1, {kept}, {HIDDEN}] alone", said[0])

    def test_others_stay(self):
        for name, other in OTHERS.items():
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaises(NothingToEdit):
                plan_edits(Container(self.file(name, other)))

    def test_a_body_that_does_something_else(self):
        """A GPU goes by the attributes, so a file whose operators do not do what they say is not touched."""
        for name, other in {"a SiLU that only the attributes have": {"attributes": QWEN, "silu": False}, "one that only the body has": {"attributes": LFM2, "silu": True}}.items():
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaisesRegex(Refused, "its body and its kernel disagree about the result"):
                plan_edits(Container(self.file(name, other))).sections

    def test_wrong_edits(self):
        """Every fault that an edit could make is seen by the proof, which uses no code of the edit."""
        old = self.file("as in LFM2", FORMS["as in LFM2"])
        for name, (fault, words) in FAULTS.items():
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT._replace(change=fault)]), self.assertRaisesRegex(Refused, words):
                plan_edits(Container(old)).sections

    def test_wrong_claims(self):
        old = self.file("as in LFM2", FORMS["as in LFM2"])
        for name, (change, words) in CLAIMS.items():
            find = lambda skim, change=change: change(conv_state.find(skim))
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT._replace(find=find)]), self.assertRaisesRegex(Refused, words):
                plan_edits(Container(old)).sections

    def test_same_bytes_every_time(self):
        a, b = (self.edited("as in LFM2", FORMS["as in LFM2"])[2].read_bytes() for _ in range(2))
        self.assertEqual(a, b)

    def test_gpu_compares_with_the_old_file_on_a_cpu(self):
        plan, old, new = self.edited("as in LFM2", FORMS["as in LFM2"], END)
        task = answer_tasks.SENTENCES[0][0]
        for score, got_right, why in ((-1.2, True, None), (-1.5, True, "limit 0.4"), (-1.2, False, "the old file gets this one right")):
            def ask(path, context, backend, threads, tasks, graphs):
                if Path(path) == old:
                    self.assertEqual(backend, "cpu")
                    return {task: (True, "Paris"), "chances": (True, [-1.0])}, None, None
                self.assertEqual((Path(path), backend), (new, "gpu"))
                return {task: (got_right, "Paris" if got_right else "Rome"), "chances": (True, [score])}, None, {"name": "GPU", "software": False}

            with self.subTest(score=score, got_right=got_right), mock.patch.object(check_answers, "_ask", ask):
                if why:
                    with self.assertRaisesRegex(Refused, why):
                        plan.run_on_gpu(new, 2)
                else:
                    self.assertEqual(plan.run_on_gpu(new, 2)["old_backend"], "cpu")

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_same_answers(self):
        """The released runtime on a CPU: the same tokens, and the same bits in the score of every token."""
        for name, other in FORMS.items():
            with self.subTest(name):
                _, old, new = self.edited(name, other, END)
                a, b = answer(old), answer(new)
                self.assertEqual(a, b)
                self.assertGreater(len(a[1]), 20)

    @unittest.skipUnless(importlib.util.find_spec("ai_edge_litert"), "needs ai-edge-litert")
    def test_same_states(self):
        """A state that lies the other way counts as the old one, and only where the edit says so."""
        from fast.run_inplace import same_states

        for name, other in FORMS.items():
            plan, old, new = self.edited(name, other, END)
            states = sorted({s for claim in plan.claims.values() for s in claim.turned})
            with self.subTest(name):
                self.assertEqual(states, ["kv_cache_c_1", "kv_cache_c_2"])
                self.assertTrue(same_states(old, new, 2, states)["passed"])
                with self.assertRaisesRegex(Refused, "gives other numbers"):
                    same_states(old, new, 2, states[:1])


# Faults that somebody could make


def graphs_of(model):
    return {s.signatureKey.decode(): model.subgraphs[s.subgraphIndex] for s in model.signatureDefs}


def turned(change):
    """The edit, and then `change(model, operator, its body)` for the first convolution of `decode`."""

    def fault(model, claims):
        conv_state.change(model, claims)
        op = graphs_of(model)["decode"].operators[min(claims["decode"].added)]
        op.builtinOptions2 = copy.copy(op.builtinOptions2)
        body = model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex]
        change(model, graphs_of(model)["decode"], op, body)

    return fault


def numbers_of(model, tensor, change):
    """Gives a constant other numbers, in a buffer of its own."""
    b = tfl.BufferT()
    b.data = change(np.array(model.buffers[tensor.buffer].data))
    tensor.buffer = len(model.buffers)
    model.buffers.append(b)


def one_bit(data):
    data[0] ^= 1
    return data


def one_weight(model, g, op, body):
    numbers_of(model, g.tensors[op.inputs[2]], one_bit)


def reversed_taps(model, g, op, body):
    numbers_of(model, g.tensors[op.inputs[2]], lambda data: data.view("<f4").reshape(-1, HIDDEN)[::-1].copy().view("u1").reshape(-1))


def other_order(k):
    """The state stays as it is where it comes or goes, and only its shape says something else."""

    def change(model, g, op, body):
        numbers_of(model, body.tensors[body.operators[k].inputs[1]], lambda data: np.array([0, 1, 2], "<i4").view("u1"))

    return change


def other_attribute(model, g, op, body):
    op.builtinOptions2.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(LFM2 | {"use_silu": True})), "u1")


def old_state_goes(model, g, op, body):
    body.operators[2].inputs = np.array([body.operators[0].outputs[0], body.operators[2].inputs[1]], "<i4")


def no_more_turning(model, g, op, body):
    del body.operators[2]


def other_input(model, g, op, body):
    """The convolution reads the hidden state of the layer in front of it."""
    wide = next(o for o in g.operators if len(g.tensors[o.outputs[0]].shape) == 3 and g.tensors[o.outputs[0]].shape[-1] == 3 * HIDDEN and o is not op and o.outputs[0] != op.inputs[0])
    op.inputs = np.array([wide.outputs[0], *op.inputs[1:]], "<i4")


def scaled(model, g, op, body):
    """Something is done to the state on its way out."""
    more = copy.copy(body.operators[1])
    body.operators.insert(1, more)


FAULTS = {
    "one bit of a weight": (turned(one_weight), "its weights"),
    "weights from the last token to the first": (turned(reversed_taps), "its weights"),
    "the state that comes is not turned": (turned(other_order(0)), "does not exchange the axes"),
    "the state that goes is not turned": (turned(other_order(2)), "does not exchange the axes"),
    "another attribute": (turned(other_attribute), "is not the composite in whose place it stands"),
    "the old state goes on": (turned(old_state_goes), "does not exchange the axes"),
    "a state that nobody turns": (turned(no_more_turning), "is not the old operator between two TRANSPOSEs"),
    "an operator too many": (turned(scaled), "is not the old operator between two TRANSPOSEs"),
    "another input": (turned(other_input), "reads or makes something else"),
    "nothing at all": (lambda model, claims: None, "kv_cache_c_1 in|the inputs of"),
}


def without_one(claims):
    """One state of one graph is not named."""
    return claims | {"decode": claims["decode"]._replace(turned=claims["decode"].turned[:1])}


def one_graph(claims):
    return {"decode": claims["decode"]}


def one_operator_twice(claims):
    c = claims["decode"]
    return claims | {"decode": c._replace(proofs=(c.proofs[0], c.proofs[0]))}


CLAIMS = {
    "a state too few": (without_one, "can not be turned in this way"),
    "one graph alone": (one_graph, "a state of prefill_16 does not lie as in the other graphs"),
    "one operator twice": (one_operator_twice, "nothing shows that it computes"),
}

if __name__ == "__main__":
    unittest.main()
