"""Layers with linear attention that are spelled out, as public files have them: each becomes one operator, and a layer that is written in
another way stays as it is. A small random model, no download; the whole takes about two minutes.

    python -m unittest tests.test_linear        or        python tests/test_linear.py"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_inplace import OP, TYPE, OddDecoder, write_sections  # noqa: E402

from fast import check_weights, inplace, linear  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.inplace import NothingToEdit, find_decoder, plan_edits  # noqa: E402
from fast.old_graph import Model  # noqa: E402

HIDDEN, HEADS, VALUE, KEY = 144, 2, 16, 128  # two heads of v share one of q and k: a mix-up of the two kinds shows
WIDTHS = KEY, KEY, HEADS * VALUE
EDIT = next(e for e in inplace.EDITS if e.name == "linear_block")._replace(asked=False, runtime="")


class SpelledOut(OddDecoder):
    """Two layers of linear attention in ordinary operators, and behind them a third one with a state of another kind. `other` says what is written in
    another way than in the files on Hugging Face."""

    other = {}

    def how(self, name, default):
        return self.other.get(name, default)

    def build(self, signature):
        weights, random = self.model.weights, np.random.default_rng(5)
        if "0.zba" not in weights:
            weights["0.zba"] = None
            codes, scales = weights["head"]
            weights["prompt_head"] = codes[::-1].copy(), scales[::-1].copy()
            weights["last"] = np.tile(weights["0.o"][0][:, :48], 3), weights["0.o"][1].copy()
            for n in range(2):
                for name, rows in (("conv", sum(WIDTHS)), ("z", HEADS * VALUE), ("b", HEADS), ("a", HEADS), ("out", self.s["hidden"])):
                    columns = HEADS * VALUE if name == "out" else self.s["hidden"]
                    limit, blocks = (7, HIDDEN // 16) if name == "z" and self.how("mixed", False) else (127, 1)
                    codes = np.clip(np.round(random.normal(0, limit / 3, (rows, columns))), -limit, limit).astype("i1")
                    scales = (random.uniform(0.5, 1.5, (rows, blocks)) * 9 / limit / columns**0.5).astype("<f2" if blocks > 1 else "<f4")
                    weights[f"{n}.{name}"] = codes, scales
                weights[f"{n}.before"], weights[f"{n}.gain"] = random.uniform(0.7, 1.3, self.s["hidden"]).astype("<f4"), random.uniform(0.7, 1.3, VALUE).astype("<f4")
                weights[f"{n}.q_gain"] = np.full(KEY, self.how("q_gain", 1 / KEY), "<f4")
                weights[f"{n}.k_gain"] = np.full(KEY, self.how("k_gain", KEY**-0.5), "<f4")
                weights[f"{n}.rate"] = -random.uniform(0.01, 1.5, HEADS).astype("<f4")
                weights[f"{n}.bias"] = (random.uniform(-5, 9, HEADS) + self.how("more_bias", 0)).astype("<f4")
        super().build(signature)

    def unknown_layer(self, x, state):
        g = self.g
        self.real = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.tensor([1, 1], TYPE.INT32, data=np.int32(7).tobytes())], [1, self.t], TYPE.BOOL)
        self.masks = {}
        for n in ("third", 0, 1) if self.how("last", False) else (0, 1, "third"):
            if n == "third":  # in ordinary operators: the released runtime does not run the composite of OddDecoder, whose body reads one of its own results
                new = g.plus(g.mul(state, g.floats(0.5, [])), g.slice(x, [0, self.t - 1, 0], [1, 1, self.s["hidden"]]))
                x = g.plus(x, new)
            else:
                x = g.plus(x, g.product(self.linear(g.norm(x, f"{n}.before", 1e-6), n), f"{n}.out"))
        return x, new

    def real_tokens(self, *shape):
        """The mask as floats. All layers share it."""
        if shape not in self.masks:
            real = self.g.reshape(self.how("other_mask", lambda decoder, shape: decoder.real)(self, shape), *shape)
            self.masks[shape] = self.g.add(OP.CAST, [real], shape, options="CastOptions", inDataType=self.g.sub.tensors[real].type, outDataType=TYPE.FLOAT32)
        return self.masks[shape]

    def product_of_floats(self, x, name, bias=-1):
        codes, scales = self.model.weights[name]
        g, rows = self.g, len(codes)
        w = g.tensor(codes.shape, name=name, data=(codes * scales).astype("<f4").tobytes())
        g.sub.tensors[w].quantization = tfl.QuantizationParametersT()  # a table with nothing in it, as in the files on Hugging Face
        return g.add(OP.FULLY_CONNECTED, [x, w, bias], [1, self.t, rows], options="FullyConnectedOptions", keepNumDims=True, asymmetricQuantizeInputs=True)

    def small(self, x, name, bias=-1):
        """The products for b and a: their matrices are 32-bit floats in the files whose z has 4 bits."""
        if self.how("mixed", False):
            return self.product_of_floats(x, name, bias)
        y = self.g.product(x, name)
        self.g.sub.operators[-1].inputs[2] = bias
        return y

    def heads_first(self, x, *order):
        """The heads in front of the tokens, or behind them again."""
        g = self.g
        return g.reshape(x, *[g.shapes[x][i] for i in order]) if self.t == 1 else g.transpose(x, *order)

    def linear(self, x, n):
        conv = self.g.mul(self.g.product(x, f"{n}.conv"), self.real_tokens(1, self.t, 1))
        return self.after_conv(x, n, conv)

    def after_conv(self, x, n, conv):
        g, t, w = self.g, self.t, self.model.weights
        one = lambda code, y: g.add(code, [y], g.shapes[y])
        b = one(OP.LOGISTIC, self.small(x, f"{n}.b"))
        q, k, v = (g.slice(conv, [0, 0, sum(WIDTHS[:i])], [1, t, WIDTHS[i]]) for i in self.how("cuts", (0, 1, 2)))
        q, k, v = g.reshape(q, 1, t, 1, KEY), g.reshape(k, 1, t, 1, KEY), g.reshape(v, 1, t, HEADS, VALUE)
        alone = self.how("bias_by_itself", False) and t == 1
        if alone or t > 1 and (moved := self.how("bias_behind_the_mask", None)) is not None:
            # A prompt graph of an exporter: the padding goes out of the product first, and the bias has an ADD of its own.
            a = self.small(x, f"{n}.a")
            if not alone:
                a = g.plus(g.mul(a, self.real_tokens(1, t, 1)), g.mul(self.real_tokens(1, t, 1), g.floats(0, [])))
            a = g.plus(a, g.floats(w[f"{n}.bias"] + np.float32(moved if n == 1 and not alone else 0), [1, 1, HEADS]))
        else:
            a = self.small(x, f"{n}.a", g.floats(w[f"{n}.bias"], [HEADS]))
        if self.how("softplus", "limited") == "limited":
            a = one(OP.EXP, g.add(OP.MINIMUM, [a, g.floats(self.how("limit", 50), [])], g.shapes[a]))
            a = one(OP.LOG, g.plus(a, g.floats(self.how("one", 1), [])))
        else:
            a = g.plus(one(OP.RELU, a), one(OP.LOG, g.plus(one(OP.EXP, one(OP.NEG, one(OP.ABS, a))), g.floats(1, []))))
        a = g.mul(a, g.floats(w[f"{n}.rate"] * np.float32(self.how("times", 1)), [1, 1, HEADS]))
        wide = self.real_tokens(1, t, 1, 1)
        q, k, v = (g.mul(y, wide) for y in (q, k, v))
        b, a = g.mul(b, self.real_tokens(1, t, 1)), g.mul(a, self.real_tokens(1, t, 1))
        q, k = g.norm(q, f"{n}.q_gain", self.how("q_eps", 1e-6) / KEY), g.norm(k, f"{n}.k_gain", 1e-6 / KEY)
        q, k, v = (self.heads_first(y, 0, 2, 1, 3) for y in (q, k, v))
        b, a = self.heads_first(b, 0, 2, 1), self.heads_first(a, 0, 2, 1)
        y = g.add(OP.CUSTOM, [q, k, v, b, a, self.port(f"kv_cache_r_{n}", [1, HEADS, KEY, VALUE])], [1, HEADS, t, VALUE])
        op, state = g.sub.operators[-1], g.tensor([1, HEADS, KEY, VALUE])
        op.outputs.append(state)
        op.customOptions = np.frombuffer(bytes(flexbuffers.Dumps({"mode": self.how("mode", 0), "state_dtype": "float32"})), "u1")
        next(c for c in self.model.schema.operatorCodes if c.builtinCode == OP.CUSTOM).customCode = b"gated_delta_update"
        self.outputs[f"kv_cache_r_{n}"] = state
        y = self.heads_first(y, 0, 2, 1, 3)
        z = g.reshape(g.product(x, f"{n}.z"), 1, t, HEADS, VALUE)
        y = g.norm(y, f"{n}.gain", 1e-6)
        if self.how("read_twice", False) and n == 0:
            self.outputs["kv_cache_x_0"] = y
        return g.reshape(g.mul(y, g.mul(z, one(OP.LOGISTIC, z)) if self.how("gate", "silu") == "silu" else one(OP.LOGISTIC, z)), 1, t, HEADS * VALUE)


def another_mask(decoder, shape):
    """q, k and v get the mask of other tokens than b and a."""
    g = decoder.g
    if len(shape) == 3:
        return decoder.real
    return g.add(OP.NOT_EQUAL, [decoder.inputs["tokens"], g.tensor([1, 1], TYPE.INT32, data=np.int32(8).tobytes())], [1, decoder.t], TYPE.BOOL)


def two_for_a_token(decoder, shape):
    """The operators multiply v by the mask, and the kernel does not."""
    g = decoder.g
    if "two" not in decoder.masks:
        one = g.add(OP.CAST, [decoder.real], [1, decoder.t], TYPE.INT32, options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.INT32)
        decoder.masks["two"] = g.add(OP.ADD, [one, one], [1, decoder.t], TYPE.INT32, options="AddOptions")
    return decoder.masks["two"]


NEAR = {"more_bias": 50, "times": 0.01}  # a decay so slow that softplus(50) and softplus(60) are not the same in it
FORMS = {  # what the files on Hugging Face differ in
    "one matrix": {},
    "z in 4 bits": {"mixed": True},
    "a softplus without a limit": {"softplus": "unlimited"},
}
LAST = "a layer of this kind at the end", {"last": True}
OTHERS = {  # what the kernel would not compute, or does not take
    "q and k exchanged": {"cuts": (1, 0, 2)},
    "another scale for q": {"q_gain": 1 / 64},
    "another scale for k": {"k_gain": 1.0},
    "two numbers under the roots": {"q_eps": 1e-5},
    "a limit that counts": {"limit": 5},
    "a limit that few numbers reach": {"limit": 20},
    "a bias near the limit": NEAR,
    "log(2 + exp(a))": {"one": 2},
    "a state that grows": {"times": -1},
    "a gate without z": {"gate": "sigmoid"},
    "a mask of other tokens": {"other_mask": another_mask},
    "a mask of numbers": {"other_mask": two_for_a_token},
    "another way through the tokens": {"mode": 1},
    "a result that somebody else reads": {"read_twice": True},
}


class LinearLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)

    def file(self, name, other):
        path = Path(self.folder.name) / f"{name.replace(' ', '_')}.litertlm"
        if not path.exists():
            with mock.patch.object(tiny_file, "_Decoder", SpelledOut), mock.patch.object(SpelledOut, "other", other):
                tiny_file.write_tiny_file(path, hidden=HIDDEN, cache=512, prompts=(16, 4))
        return path

    def edited(self, name, other, *edits):
        old = self.file(name, other)
        with mock.patch.object(inplace, "EDITS", [*edits, EDIT]):
            plan = plan_edits(Container(old))
            new = old.with_name(f"{old.stem}.{len(edits)}.new.litertlm")
            write_sections(new, plan.sections, plan.container.system)
            self.assertTrue(plan.check(new)["passed"])
        return plan, old, new

    def test_forms(self):
        for name, other in FORMS.items():
            with self.subTest(name):
                plan, _, new = self.edited(name, other)
                row = "mixed" in other  # one product for b and a and one CONCATENATION, in place of one product for all three
                for n in plan.operators.values():
                    self.assertEqual(n["before"] - n["after"], 2 * (32 + 3 * (other.get("softplus") == "unlimited") + (2 - 3 if row else 3 - 2)) + 2)
                for signature, call in ((s, Model(Container(new).source, find_decoder(Container(new)).begin).signature(s)) for s in plan.operators):
                    blocks = [o for o in call.graph.operators if o.kind == linear.NAME]
                    self.assertEqual(len(blocks), 2, signature)
                    self.assertFalse(any(o.kind == linear.UPDATE for o in call.graph.operators))
                    for o in blocks:
                        self.the_inputs(o, call, row)

    def the_inputs(self, o, call, row):
        """Name by name what a kernel gets (ml_drift_delegate/delegate/composite/gated_delta_update_parser.h)."""
        t = call.inputs["input_pos"].shape[0]
        self.assertEqual({k: (type(v), round(v, 12)) for k, v in o.attributes.items()}, {"eps": (float, 1e-6), "mode": (int, 0), "norm_eps": (float, 1e-6)})
        conv, joined, a_log, dt_bias, gain, state, mask = o.inputs
        self.assertEqual([x.shape for x in o.inputs], [(1, t, sum(WIDTHS)), (1, t, HEADS * VALUE + 2 * HEADS), (HEADS,), (HEADS,), (VALUE,), (1, HEADS, KEY, VALUE), (1, t, 1)])
        self.assertEqual([x.shape for x in o.outputs], [(1, t, HEADS * VALUE), (1, HEADS, KEY, VALUE)])
        body = o.inputs[0].model.graph(o.body)
        rate = next(x for op in body.operators if op.kind == "MUL" for x in op.inputs if x.shape == (1, 1, HEADS) and id(x) not in body.made)
        np.testing.assert_allclose(-np.exp(a_log.values().astype("f8")), rate.values().reshape(-1), rtol=2e-7)
        self.assertFalse(dt_bias.values().any())
        n = next(name[-1] for name, x in call.inputs.items() if x is state)
        self.assertIs(call.outputs[f"kv_cache_r_{n}"], o.outputs[1])
        product = next(op for op in call.graph.operators if joined in op.outputs)
        self.assertEqual(product.kind, "CONCATENATION" if row else "FULLY_CONNECTED")
        if row:
            product = next(op for op in call.graph.operators if product.inputs[1] in op.outputs)
        bias = product.inputs[2].values()
        self.assertEqual((np.count_nonzero(bias[:-HEADS]), np.count_nonzero(bias[-HEADS:])), (0, HEADS))

    def test_bias_behind_the_mask(self):
        """The prompt graphs add the bias after the mask, and the graph for one token holds it in the product or adds it by itself: the same weights,
        unless a number differs."""
        def differences(moved, alone=False):
            graph = File(self.file(f"bias behind the mask {moved} {alone}", {"bias_behind_the_mask": moved, "bias_by_itself": alone})).decoder
            own, found = check_weights._by_place(graph, "decode"), []
            for signature in graph.signatures:
                for place, stack in check_weights._by_place(graph, signature).items():
                    if place != check_weights.TABLE:
                        found.append(check_weights._match(own[place], stack, False, True)[0])
            return [reason for reason in found if reason]

        self.assertEqual(differences(0), [])
        self.assertEqual(differences(0, alone=True), [])
        for alone in (False, True):
            self.assertEqual(differences(1, alone), ["2 of 2 rows have other bias"] * 2)  # the second layer of both prompt graphs

    def test_whose_bias_it_is(self):
        """A stored vector behind a product is its bias only where nothing else comes in between and every product of this matrix gets the same one.
        Two of them add up, and so do one in the product and one behind it."""
        add, other, short = (np.arange(n, dtype="<f4") + k for n, k in ((4, 1), (4, 2), (2, 1)))
        product, relu = ("FULLY_CONNECTED", "w", None), SimpleNamespace(fusedActivationFunction=1)
        for name, steps, bias in (
            ("right behind it", [product, ("ADD", add)], add), ("another length", [product, ("ADD", short)], None), ("a factor", [product, ("MUL", add)], None),
            ("an activation first", [("FULLY_CONNECTED", "w", relu), ("ADD", add)], None),
            ("the same twice", [product, ("ADD", add), product, ("ADD", add)], add), ("two vectors", [product, ("ADD", add), product, ("ADD", other)], None),
            ("one product without", [product, ("ADD", add), product, ("TANH",)], None), ("the product read elsewhere", [product, ("ADD", add), ("TANH", 0)], None),
            ("one behind the other", [product, ("ADD", add), ("ADD", other)], add + other), ("a factor behind it", [product, ("ADD", add), ("MUL", other)], add),
            ("a bias in the product too", [("FULLY_CONNECTED", "own", None), ("ADD", add)], add + 3), ("only in the product", [("FULLY_CONNECTED", "own", None), ("TANH",)], None),
        ):
            operators, tensors, last = [], [], None
            tensor = lambda data=None: tensors.append(SimpleNamespace(type=TYPE.FLOAT32, shape=(1, 4) if data is None else data.shape, data=data)) or len(tensors) - 1
            tensor(), tensor()
            for kind, *more in steps:
                inputs = [0, 1] if kind == "FULLY_CONNECTED" else [operators[more[0]].outputs[0]] if kind == "TANH" and more else [last, *map(tensor, more)]
                last = tensor()
                operators.append(SimpleNamespace(kind=kind, inputs=inputs, outputs=[last], builtinOptions=more[1] if kind == "FULLY_CONNECTED" else None))
            graph = mock.Mock(**{"name.side_effect": lambda op: op.kind, "stored.side_effect": lambda t: t.data, "constant.side_effect": lambda t: t.data})
            graph.matrix.return_value = mock.Mock(rows=4, bias=np.full((4, 1), 3, "<f4") if steps[0][1] == "own" else None)
            with self.subTest(name):
                found = check_weights._added_behind(graph, SimpleNamespace(operators=operators, tensors=tensors, outputs=[last]))
                self.assertEqual([x.tolist() for _, x in found], [] if bias is None else [bias.tolist()])

    def test_with_the_end_of_the_prompt(self):
        plan, _, _ = self.edited("one matrix", {}, inplace.EDITS[0])
        self.assertEqual([e["name"] for e in plan.edits], [inplace.EDITS[0].name, "linear_block"])
        self.assertEqual(plan.report["outputs_that_are_no_caches"], [])

    def test_only_for_those_who_ask(self):
        """As a switch: the plan says that it could be done and leaves the layers as they are; a pair of files tells whether it was asked for,
        also where the edit does not wait to be asked."""
        name = EDIT.form
        for file, other in ("one matrix", {}), LAST:
            old = self.file(file, other)
            with self.subTest(file), mock.patch.object(inplace, "EDITS", [inplace.EDITS[0], EDIT._replace(asked=True)]):
                for asked, edits in ((), ["prompt_end"]), ([name], ["prompt_end", "linear_block"]):
                    plan, new = plan_edits(Container(old), asked), old.with_name(f"asked{len(asked)}.litertlm")
                    self.assertEqual([e["name"] for e in plan.edits], edits)
                    self.assertEqual(any(name in fact for fact in plan.facts), not asked)
                    write_sections(new, plan.sections, plan.container.system)
                    self.assertTrue(inplace.plan_of_pair(old, new).check(new)["passed"])
                with self.assertRaisesRegex(NothingToEdit, f"--form {name}"):  # the end is cut already, and nobody asked for the rest
                    plan_edits(Container(old.with_name("asked0.litertlm")))
                with self.assertRaisesRegex(Refused, "nothing that it could change"):
                    plan_edits(Container(old.with_name("asked1.litertlm")), [name])
            with self.subTest(file, asked=False), mock.patch.object(inplace, "EDITS", [inplace.EDITS[0], EDIT]):
                for plan in plan_edits(Container(old)), plan_edits(Container(old), [name]):
                    self.assertEqual([e["name"] for e in plan.edits], ["prompt_end", "linear_block"])
                    self.assertFalse(any(name in fact for fact in plan.facts))
                for new in "asked0.litertlm", "asked1.litertlm":
                    self.assertTrue(inplace.plan_of_pair(old, old.with_name(new)).check(old.with_name(new))["passed"])

    def test_a_layer_for_the_scores_alone(self):
        """Behind the last layer of a prompt come only the scores, and with them goes what makes its result. Its state is still needed."""
        _, _, new = self.edited(*LAST, inplace.EDITS[0])
        model = Model(Container(new).source, find_decoder(Container(new)).begin)
        for name, blocks in ("decode", 2), ("prefill_16", 1), ("prefill_4", 1):
            kinds = [o.kind for o in model.signature(name).graph.operators]
            self.assertEqual((kinds.count(linear.NAME), kinds.count(linear.UPDATE)), (blocks, 2 - blocks), name)

    def test_the_proof_sees_the_limit_too(self):
        for other in NEAR, NEAR | {"mixed": True}:
            old = self.file(f"near {len(other)}", other)
            with self.subTest(other), mock.patch.object(linear, "ROOM", -100), mock.patch.object(inplace, "EDITS", [EDIT]):
                with self.assertRaisesRegex(Refused, "its body and its kernel disagree"):
                    plan_edits(Container(old)).sections

    def test_same_bytes_every_time(self):
        a, b = (self.edited("one matrix", {})[2].read_bytes() for _ in range(2))
        self.assertEqual(a, b)

    def test_others_stay(self):
        for name, other in OTHERS.items():
            with self.subTest(name), mock.patch.object(inplace, "EDITS", [EDIT]), self.assertRaises(NothingToEdit):
                plan_edits(Container(self.file(name, other)))

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_same_answers(self):
        """The released runtime on a CPU: the same tokens, and the same bits in the score of every token."""
        for name, other in [*FORMS.items(), LAST]:
            with self.subTest(name):
                _, old, new = self.edited(name, other, inplace.EDITS[0])
                a, b = answer(old), answer(new)
                self.assertEqual(a, b)
                self.assertGreater(len(a[1]), 20)


def answer(path):
    import litert_lm as lm

    text = "One layer of four looks back at all tokens."
    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
    with tempfile.TemporaryDirectory() as cache, lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=2), max_num_tokens=512, cache_dir=cache, enable_ynnpack=False) as engine:
        with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=12) as session:
            session.run_prefill([text])
            words = session.run_decode().texts[0]
        with engine.create_session(apply_prompt_template=False, sampler_config=greedy) as session:
            session.run_prefill([text])
            scores = session.run_text_scoring(["The others keep a state."], store_token_lengths=True).token_scores[0]
    return words, [float(x).hex() for x in scores]


if __name__ == "__main__":
    unittest.main()
