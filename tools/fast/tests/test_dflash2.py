"""DFlash 2 on small models, including changes that the proof must see.

    python -m unittest tests.test_dflash2
"""
import json
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_drafted import DFLASH, LANGUAGE, made, proved, shapes  # noqa: E402
from test_drafter import Folder, LAYERS, LIBRARY, write_drafter, write_tensors  # noqa: E402
from test_original import write_original  # noqa: E402

from fast import contract, dflash2, drafter, spread  # noqa: E402
from fast.container import Container, Source  # noqa: E402
from fast.dflash2_settings import KERNELS, with_kernels  # noqa: E402
from fast.drafted import Drafted, late_class  # noqa: E402
from fast.drafter_weights import matrices  # noqa: E402
from fast.errors import Differs, Refused  # noqa: E402
from fast.graph import Graph, Model, OP  # noqa: E402
from fast.late import LateDrafted  # noqa: E402
from fast.old_graph import Model as Read  # noqa: E402
from fast.prove import Weights  # noqa: E402
from fast.prove_drafts import stand_ins  # noqa: E402
from fast.prove_new import stand_in_by_name  # noqa: E402
from fast.quantize import Rounded  # noqa: E402
from fast.reading import numbers_of  # noqa: E402
from fast.simulate import run  # noqa: E402

BLOCK = dict(conv_kernel_size=2, conv_group_size=16, selector_rank=256, selector_top_k=16, block_size=8, mask_token_id=7)
SMALL = LAYERS | BLOCK | dict(target_layer_ids=[0, 1])
C = replace(LANGUAGE, cache=96, vocab=523)
RANDOM = np.random.default_rng(10)
BASES = {f"d{i}.{k}": RANDOM.normal(0.25, 0.5, (2, 2, 64)).astype("f4") for i in range(2) for k in KERNELS}
D = replace(DFLASH, config=replace(DFLASH.config, cache=C.cache, vocab=C.vocab), kind="dflash2", bases=BASES, block=8, causal=(False, True), windows=(0, 13))


class Settings(Folder):
    def test_forms(self):
        flat = SMALL | dict(is_causal=False, layer_types=["sliding_attention", "full_attention"], sliding_window=40)
        nested = LAYERS | dict(dflash_config=BLOCK | dict(target_layer_ids=[0, 1], attention_mode="gqa"))
        outer = nested | dict(block_size=8)
        library = LIBRARY | BLOCK | dict(speculators_model_type="dflash2", sliding_window_non_causal=True)
        for settings in (flat, nested, outer, library, SMALL | dict(block_size=16)):
            with self.subTest(settings=settings):
                d = self.read(settings)
                self.assertEqual((d.kind, d.taps, d.causal, d.front, d.rows(4)), ("dflash2", (0, 1), (False, False), 1, 5))
                self.assertEqual(d.most, settings.get("block_size", 8) - 1)
                self.assertEqual(d.windows, (40, 40) if settings is library else (40, 0) if settings is flat else (0, 0))

    def test_unknown(self):
        for field, value in dict(conv_kernel_size=3, conv_group_size=8, selector_top_k=17, selector_rank=128, mask_token_id=-1, attention_mode="mla",
                                 selector_bias=True, is_causal="false", block_size=1, prediction_tokens=9, verified_anchor_tokens=2).items():
            with self.subTest(field), self.assertRaisesRegex(Refused, field):
                self.read(SMALL | {field: value})
        with self.assertRaisesRegex(Refused, "two values for block_size"):
            self.read(SMALL | dict(dflash_config={"block_size": 16}))

    def test_native_names_and_pairs(self):
        native = SMALL | dict(norm_eps=1e-5, rope_is_neox_style=False, model_type="lfm3_dflash2_draft")
        for key in ("rms_norm_eps", "mask_token_id"):
            del native[key]
        native["native_model_kwargs"] = native.copy()
        with self.assertRaisesRegex(Refused, "mask_token_id"):
            self.read(native)
        d = self.read(native | dict(mask_token_id=12))
        self.assertTrue(d.pairs)
        self.assertEqual(d.config.norm_eps, 1e-5)
        replacements = {"o_proj": "out_proj", "q_norm": "q_layernorm", "k_norm": "k_layernorm", "gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
        tensors = {}
        for role, shape in d.shapes().items():
            name = drafter.tensor(role)
            for old, new in replacements.items():
                name = name.replace("." + old + ".", "." + new + ".")
            if name.endswith("_codebook"):
                name += ".weight"
            tensors[name] = np.arange(np.prod(shape), dtype="f4").reshape(shape)
        write_tensors(self.folder / "model.safetensors", tensors)
        w = drafter.Checkpoint(self.folder, d)
        np.testing.assert_array_equal(w.row("0.qn"), np.r_[0:16:2, 1:16:2])
        np.testing.assert_array_equal(w("0.k").rows(1, 1)[0], np.arange(128, 192))
        np.testing.assert_array_equal(with_kernels(w).bases["d0.mlp_conv"], np.arange(256).reshape(2, 2, 64))
        language = mock.Mock(conv_layers=(0,), linear_heads=0, mamba_heads=0, expert_layers=())
        self.assertIs(late_class(language), LateDrafted)
        language.expert_layers = (1,)
        self.assertIs(late_class(language), LateDrafted)

    def test_weights(self):
        write_drafter(self.folder, SMALL, table=True)
        d = replace(self.read(SMALL), state=64)
        w = drafter.Checkpoint(self.folder, d)
        self.assertEqual(drafter.own_table(self.folder, d.config).shape, (258, 64))
        gain = np.linspace(.5, 1.5, 64, dtype="f4")
        with ThreadPoolExecutor(1) as pool:
            plain = matrices(w, pool)
            for role in ("attention_conv", "mlp_conv", "draft.pred", "draft.succ", "draft.state"):
                self.assertEqual(plain[role if "." in role else "d0." + role].bits, 8)
            for role in ("in_norm", "post_norm", "last_norm"):
                name = "draft." if role == "last_norm" else "d0."
                np.testing.assert_array_equal(numbers_of(plain[name + role], 0, 1)[0], w.row(("" if role == "last_norm" else "0.") + role))
            for role in ("q", "k", "v", "o", "gate", "up", "down"):
                current = plain["d0." + role]
                self.assertEqual(current.bits, 4)
                count = current.shape[0]
                full = Rounded(w("0." + role), 4, pool, 32, "error")
                self.assertEqual(current.codes(0, count), full.codes(0, count))
                scales = np.frombuffer(current.scales(0, count), "<f2")
                self.assertGreater(scales.min(), 2**-22)
                np.testing.assert_array_equal(scales * (64 if role in ("o", "down") else 1), np.frombuffer(full.scales(0, count), "<f2"))
            r = spread.spread(np.eye(64), 4)
            for last in (None, gain):
                turned = matrices(w, pool, 4, True, last)
                self.assertEqual(turned["draft.turn"].bits, 8)
                np.testing.assert_allclose(numbers_of(turned["draft.unturn"], 0, 64), r, atol=.002)
                np.testing.assert_allclose(numbers_of(turned["draft.turn"], 0, 64), r.T if last is None else r.T / last, atol=.003)
                for role in ("q", "o", "down", "attention_conv"):
                    name = "d0." + role
                    self.assertEqual(turned[name].codes(0, 8), plain[name].codes(0, 8))


class Proof(unittest.TestCase):
    def test_block_longer_than_the_window(self):
        with self.assertRaisesRegex(Refused, "window"):
            replace(D, block=16)

    def test_passes(self):
        for count in range(1, 7):
            for check in ("one_operator", "pairs", "rows"):
                with self.subTest(count=count, check=check):
                    c = replace(C, back=count == 6, norm_groups=4 if count == 6 else 1)
                    d = replace(D, back=count >= 4, short={2: 100, 5: 300}.get(count, 0), block=8 if count % 2 else 16,
                                windows=D.windows if count % 2 else (0, 16), table_scale=1 / 12 if count == 4 else 1)
                    graph, worst = proved(c, d, count, "max", check, (4, 16, 32) if count == 5 else (16,))
                    self.assertLess(worst, 1e-12)
                    self.assertEqual(contract.broken(Read(Source(graph))), [])
        for count in (0, 7):
            with self.assertRaisesRegex(ValueError, "1 to 6 drafts"):
                made(C, D, count)

    def test_ties_and_two_high_scores_in_one_group(self):
        model = Model()
        g = model.graph("main")
        scores = g.tensor([1, 1, 523], name="scores")
        call = Drafted.__new__(Drafted)
        call.g = g
        ids, best, allowed = dflash2.candidates(call, scores)
        model.signature(g, {"scores": scores}, dict(ids=ids, best=best, allowed=allowed))
        graph = Read(Source(model.serialize())).signature("main")
        row = np.zeros((1, 1, 523))
        row[0, 0, [3, 259, 522, 255]] = 8, 9, 1, 7
        seen = {}
        run(graph.graph, [row], lambda t: None, watch=lambda t, x: seen.update({t.name: x}))
        self.assertEqual(seen["group winners"][0, 0, 3], 259)
        self.assertEqual(seen["group winners"][0, 0, 10], 522)
        np.testing.assert_array_equal(np.flatnonzero(seen["candidates"]), np.r_[0:15, 255])


class Faults(unittest.TestCase):
    def fault(self, target, name, wrong, words="scores", d=D):
        with mock.patch.object(target, name, wrong), self.assertRaisesRegex(Differs, words):
            proved(C, d, 3)

    def test_the_neighbour(self):
        self.fault(dflash2, "neighbours", lambda n: [1, 2, 2, 3, 3, 4, 4, 0])
        self.fault(dflash2, "neighbours", lambda n: [1, 1, 2, 1, 3, 2, 4, 3])

    def test_the_kernel(self):
        mix, linear, constant = dflash2.mix, Drafted.linear, Graph.constant
        self.fault(dflash2, "mix", lambda g, x, k, side: mix(g, x, k, 1 - side))

        def no_base(g, x, shape, *args):
            return constant(g, x * 0 if shape == [1, 1, 16, 16] else x, shape, *args)

        def reversed_groups(call, x, name, *args):
            y = linear(call, x, name, *args)
            order = np.arange(16).reshape(4, 4)[:, ::-1].ravel()
            return call.g.gather(y, call.g.integers(order), 2) if name.endswith("_conv") else y

        self.fault(Graph, "constant", no_base)
        self.fault(Drafted, "linear", reversed_groups)

    def test_the_choice(self):
        choose, weight, product = dflash2.choose, Graph.weight, Graph.product

        def old_anchor(call, anchor, x):
            return choose(call, call.g.reshape(call.g.slice(call.inputs["tokens"], [0, 0], [1, 1]), [1]), x)

        def swap(g, name, shape):
            return weight(g, {"draft.pred": "draft.succ", "draft.succ": "draft.pred"}.get(name, name), shape)

        def no_first(g, x, y):
            fit = product(g, x, y)
            if g.shapes[fit] == [1, 1, 256] and not getattr(g, "missed", False):
                g.missed = True
                return g.multiply(fit, g.number(0))
            return fit

        for target, name, wrong in ((dflash2, "choose", old_anchor), (Graph, "weight", swap), (Graph, "product", no_first)):
            self.fault(target, name, wrong, "fit of draft 1")

    def test_the_best_of_a_group(self):
        largest = Drafted.largest

        def least(call, x, axis):
            if len(call.g.shapes[x]) == 4:
                x = call.g.slice(x, [0, 0, 0, 0], [1, 3, 1, 256])
            return largest(call, x, axis)

        self.fault(Drafted, "largest", least, "group winners")

    def test_scale_and_turn(self):
        linear = Drafted.linear

        def wrong(call, x, name, rows, *rest):
            y = linear(call, x, name, rows, *rest)
            return call.scaled(y, 64) if name == "d0.down" else y

        self.fault(Drafted, "linear", wrong)
        self.fault(Drafted, "linear", lambda call, x, name, *args: x if name == "draft.turn" else linear(call, x, name, *args), d=replace(D, back=True))

    def test_the_gain_of_the_state_for_the_fit(self):
        linear = Drafted.linear

        def without_gain(call, x, name, *args):
            if name == "draft.state":
                x = call.g.op(OP.DIV, [x, call.g.weight("draft.last_norm", [64])], call.g.shapes[x])
            return linear(call, x, name, *args)

        self.fault(Drafted, "linear", without_gain, "fit of draft 1")

    def test_a_short_range(self):
        views = Drafted.views
        with mock.patch.object(Drafted, "views", lambda call, *args: (views(call, *args)[0], call.live)):
            faults = contract.broken(Read(Source(made(C, D))))
        self.assertIn("live_range", {fault.check for fault in faults})


class Range(Folder):
    def test_a_million(self):
        """The gate and up each give 125. Down writes 64 times their product into an empty channel."""
        settings = SMALL | dict(vocab_size=C.vocab, num_hidden_layers=1)
        down = np.zeros((64, 96), "f4")
        down[0, :2] = [448, 64]  # the scale of the block is 64 and the first input is zero
        identity = np.zeros((2, 2, 64), "f4")
        identity[:, 0] = 1
        write_drafter(self.folder, settings, C, **{"layers.0.mlp.down_proj.weight": down, "layers.0.mlp_conv.base_kernel": identity})
        w = drafter.Checkpoint(self.folder, replace(self.read(settings, C), state=64))
        d = with_kernels(w)
        weights = stand_ins(Weights(shapes(C)), d)
        table = np.ones((C.vocab, 64))
        table[:, 0] = 0
        weights.made["embed"] = table
        weights.made["d0.o"] = np.zeros((64, 64))
        weights.made["d0.mlp_conv"] = np.zeros((16, 64))
        weights.made["d0.post_norm"] = np.full(64, np.sqrt(63 / 64 + np.float32(d.config.norm_eps)))
        for role in ("gate", "up"):
            weights.made["d0." + role] = np.zeros((96, 64))
            weights.made["d0." + role][1, 1] = 125
        with ThreadPoolExecutor(1) as pool:
            m = matrices(w, pool)["d0.down"]
            weights.made["d0.down"] = numbers_of(m, 0, 64).astype("f8")
        signature = Read(Source(made(C, d, 4))).signature("verify")
        ports = signature.inputs
        given = {t: np.zeros(t.shape) for t in ports.values()}
        for name, x in dict(tokens=np.arange(5), input_pos=np.arange(5), mask=np.tri(5, C.cache, dtype=bool), param_tensor=np.array([0, 5, 5, 0, 0, 0, 0])).items():
            given[ports[name]] = x.reshape(ports[name].shape)
        graph = signature.graph
        state = next(o.inputs[0] for o in graph.operators if o.kind == "odml.rms_norm" and o.inputs[1].name == "weight:draft.last_norm")
        for half in (False, True):
            seen = {}

            def check(t, value):
                if t is state:
                    seen["state"] = value
                if value.dtype.kind == "f":
                    self.assertTrue(np.isfinite(value).all(), t.name)
                    self.assertLess(np.abs(value[value != -65504]).max(initial=0), 65504, t.name)  # the mask itself is the lowest finite number

            run(graph, [given[t] for t in graph.inputs], stand_in_by_name(weights), watch=check, half_width=half)
            np.testing.assert_allclose(seen["state"][..., 0] * 64, 1_000_000, rtol=.001 if half else 1e-6)


class Command(Folder):
    def test_file(self):
        def call(*args):
            result = subprocess.run([sys.executable, str(HERE.parent / "fast.py"), *args], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return result.stdout

        self.assertIn("DSpark, DFlash or DFlash 2", call("draft", "--help"))
        original = self.folder / "original"
        original.mkdir()
        old, new, report = (self.folder / name for name in ("old.litertlm", "new.litertlm", "report.json"))
        options = ["--no-test", "--threads", "1"]
        call("model", write_original(original, "llama"), old, "--bits", "8", "--context", "256", *options)
        d = write_drafter(self.folder / "draft", SMALL | dict(vocab_size=128), replace(C, vocab=128))
        self.assertIn("(dflash2)", call("draft", old, d, new, "--json", report, *options))
        result = json.loads(report.read_text())
        self.assertTrue(result["test"]["passed"])
        self.assertEqual((result["drafts"]["kind"], result["drafts"]["for_each_pass"]), ("dflash2", 5))
        self.assertIn("dflash2 5 one_operator", [section.items.get("model_drafts") for section in Container(new).sections])


if __name__ == "__main__":
    unittest.main()
