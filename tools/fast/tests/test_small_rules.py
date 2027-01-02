"""Small cases: the settings of a draft model, rules for a graph, pictures, verdicts and long contexts.

    python -m unittest tests.test_small_rules
"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast import (bailing, check_drafts, check_original, contract, draft_settings, drafter, graph, kv_cache, operators, pack, picture_graph,
                  pictures, prompt_lengths)
from fast.check_conditions import compare_conditions
from fast.check_file import File, Line
from fast.choose_steps import finished
from fast.container import Source
from fast.errors import Refused
from fast.graph import BOOL, INT32, tfl
from fast.old_graph import Model
from tests.test_contract import written
from tests.test_drafter import DFLASH, DSPARK, LANGUAGE

SHAPE = [1, 2, 4]


def chosen(shape):
    """A decode graph that chooses between its input and a constant of this shape."""
    m = graph.Model()
    g = m.graph("decode")
    x, mask = g.tensor(SHAPE), g.tensor([1, 2, 1], BOOL)
    y = g.select(mask, x, g.constant(range(int(np.prod(shape))), shape))
    m.signature(g, dict(x=x, mask=mask), dict(y=y))
    return Model(Source(m.serialize()))


class Settings(unittest.TestCase):
    def read(self, raw):
        return drafter.configured(draft_settings.read(raw, LANGUAGE), LANGUAGE)

    def test_parts_of_a_layer(self):
        for name, value in (("extra_norm", 1), ("rope_interleave", True), ("feature_tap_mode", "input"), ("full_attention_causal", 1)):
            for base in (DFLASH, DSPARK):
                with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                    self.read(base | {name: value})

    def test_cap_of_one(self):
        self.assertEqual(self.read(DFLASH | dict(final_logit_softcapping=1.)), self.read(DFLASH))
        with self.assertRaisesRegex(Refused, "softcapping"):
            self.read(DSPARK | dict(final_logit_softcapping=1.))

    def test_training(self):
        for base in (DFLASH, DSPARK):
            for extra in (dict(loss_scale=1024), dict(max_grad_norm=1.5), dict(residual_multiplier=1), dict(extra_norm=False), dict(rope_interleave=False)):
                self.assertEqual(self.read(base | extra), self.read(base))


class Rules(unittest.TestCase):
    def test_choice_by_axes(self):
        for shape in ([1, 4, 2], [1, 1, 4]):
            with self.subTest(shape=shape):
                self.assertEqual([f.check for f in contract.broken(chosen(shape))], ["select_shape"])
        for shape in (SHAPE, [1], [2, 4]):  # the last lines up with the last axes
            self.assertFalse(contract.broken(chosen(shape)))

    def test_state_in_a_norm(self):
        m = graph.Model()
        g = m.graph("decode")
        live, x = g.tensor([1, 1, 1, 7], INT32), g.tensor(SHAPE)
        y = operators.rms_norm(g, x, g.constant([1.]*4, [4]), SimpleNamespace(norm_eps=1e-6, mean_by_sum=False))
        m.signature(g, dict(param_tensor=live, kv_cache_r_0=x), dict(kv_cache_r_0=y))
        self.assertIn("states", [f.check for f in contract.broken(Model(Source(m.serialize())))])

    def test_step_through_a_reshape(self):
        x, y = (SimpleNamespace(type="INT8", shape=(1, 4), scale=s) for s in (.5, .25))
        for kind in ("RESHAPE", "TRANSPOSE", "SLICE"):
            body = SimpleNamespace(operators=[SimpleNamespace(kind=kind, inputs=[x], outputs=[y])])
            with self.subTest(kind=kind), patch.object(kv_cache, "scale", lambda t: t.scale), self.assertRaisesRegex(Refused, "changes its scale"):
                kv_cache.check_padding(body)

    def test_number_of_a_cache(self):
        port = SimpleNamespace(type="INT8", shape=(1, 1, 4, 4))
        for digit in ("²", "01", "x"):
            ports = {f"kv_cache_{p}_{digit}": port for p in "kv"}
            model = SimpleNamespace(signature_names=["decode"], signature=lambda _: SimpleNamespace(inputs=ports, outputs=ports))
            with self.subTest(digit=digit), self.assertRaisesRegex(Refused, "a key and a value port"):
                kv_cache.scales(model)


class Pictures(unittest.TestCase):
    def file(self, folder, kind, outside=False):
        m = graph.Model()
        g = m.graph("serving_default")
        x, mask, row = g.tensor(SHAPE), g.tensor([1, 2, 1], BOOL), g.constant(range(8), SHAPE)
        if kind == "product":
            value = g.multiply(row, g.number(2))
            g.sub.operators[-1].inputs[1] = g.number(2)  # without axes, as a writer without the repair stores it
            y = g.add(x, value)
        else:
            y = g.select(mask, x, row)
        parts = [("TFLiteModel", dict(model_type="tf_lite_prefill_decode"), lambda: [written("max", (), 4)]),
                 ("TFLiteModel", dict(model_type=pictures.ENCODER, backend_constraint="gpu, cpu"), lambda: [m.serialize()])]
        if outside:
            group, buffer = tfl.ExternalBufferGroupT(), tfl.ExternalBufferT()
            group.name = pack.OUTSIDE
            buffer.id, buffer.length, buffer.group, buffer.offset = pack.FIRST_ID, 32, 0, 0
            m.schema.externalBuffers, m.schema.externalBufferGroups = [buffer], [group]
            g.sub.tensors[row].externalBuffer, g.sub.tensors[row].buffer = buffer.id, 0
            parts.append(("TFLiteWeights", dict(model_type=pictures.ENCODER), lambda: [np.arange(8, dtype="<f4").tobytes()]))
        m.signature(g, dict(x=x, mask=mask), dict(y=y))
        path = Path(folder)/f"{kind}{outside}.litertlm"
        pack.write_sections(path, parts)
        return File(path)

    def test_encoder(self):
        with TemporaryDirectory() as folder:
            line = compare_conditions(None, self.file(folder, "product"))
            self.assertFalse(line.passed)
            self.assertIn("only constant inputs of the wrong rank", line.sentence)
            for outside in (False, True):
                line = compare_conditions(None, self.file(folder, "choice", outside))
                self.assertTrue(line is None or line.passed, line)

    def test_number_in_a_choice(self):
        m = graph.Model()
        g = m.graph("serving_default")
        x, mask = g.tensor(SHAPE), g.tensor([1, 2, 1], BOOL)
        y = g.select(mask, x, g.number(0, [1, 1, 1]))
        picture_graph.signed(g, dict(x=x, mask=mask), dict(y=y))

    def test_size_in_the_advice(self):
        from tests.ocr_model import checkpoint

        with TemporaryDirectory() as folder:
            c = replace(checkpoint(Path(folder))[2], cells=856, prepared=True)
        words = next(s for s in pictures.Pictures.words(SimpleNamespace(config=c, info={}, document=True, form_notes=[], context=2048, lengths=None)) if "prepare_page" in s)
        self.assertIn(f"prepare_page(rgb, 856, size={c.size})", words)


class Verdicts(unittest.TestCase):
    def test_reply_without_its_own_token(self):
        def row(kept):
            return dict(prompt=[1], tokens=[2, 3], stop=["max_tokens", 2], text="xy", right=True, passes=1, kept=kept)

        for first, told in ((0, True), (1, False)):
            rows = [row(first), row(2), row(2), row(2)]
            with patch.object(check_drafts, "ask", return_value=(rows, None, None)), patch.object(check_drafts, "disagreement", return_value=(True, "")):
                line = check_drafts.compare_replies("new", "cpu", 1, 3, old="old", copy=True)
            self.assertEqual("fewer tokens than passes" in line.sentence, told, line)

    def test_failed_check(self):
        def end(check):
            return finished("model", 0, dict(test=dict(passed=True, checks=[check])), dict(outputs={"m": {}}), "m")

        for check in (dict(status="failed", passed=None), dict(passed=0), dict(passed=None), dict(passed=False)):
            self.assertFalse(end(check), check)
        for check in (dict(passed=True), dict(passed=None, status="not run"), dict(passed=False, status="inconclusive")):
            self.assertTrue(end(check), check)

    def test_rules_for_inkling(self):
        file = SimpleNamespace(mamba_fault=lambda: None)
        original = SimpleNamespace(config=SimpleNamespace(inkling=True), folder=None)
        for passed in (True, False):
            with (patch("fast.check_conditions.compare_conditions", return_value=Line(passed, "seen")), patch.object(check_original.check_memory, "shortage", return_value=None),
                  patch.object(check_original, "_read", return_value=iter([("prompts", Line(True, "ok"))])), patch.object(check_original, "judge_answers", return_value=Line(True, "ok"))):
                names = [name for name, _ in check_original._lines("dummy", None, original, 1, False, file=file)]
            self.assertEqual(names, ["kernels", "prompts", "answers"] if passed else ["kernels"])


class Lengths(unittest.TestCase):
    def test_large_context(self):
        from tests.test_prompt_forms import Layers

        case = Layers()
        try:
            case.setUp()
            case.two_caches()
            c = replace(case.c, cache=65536, heads=32, linear_heads=32)
        finally:
            case.doCleanups()
        form = dict(prompt=dict(kimi_scan="tiles"))
        self.assertEqual(bailing.lengths(form, c.cache)[0], 1024)
        chosen = bailing.fitting(form, c)
        self.assertEqual(chosen, [256, 64, 16, 4])
        prompt_lengths.check(chosen, c)


if __name__ == "__main__":
    unittest.main()
