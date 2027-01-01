"""Small experiments with fixed outputs of the installed HunYuan class. No torch or downloads."""
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast import hf_config as hf
from fast.describe import coverage, explain
from fast.describe_fit import distance, fit, layout, nearest, registry, statement
from fast.describe_measure import audit, cases, example
from fast.describe_probe import Call, difference, miniature, variations
from fast.errors import Refused


# HunYuanDenseV1ForCausalLM, transformers 5.27.1. Compare every position and the input to o_proj.
LOGITS = np.array([
    [-1.21877253, .04008012, -.37156564, .25947547, .14690265, -.18859284, -1.01082361, -.48502433],
    [-.21704444, -.70945597, -.20101097, -.85550839, .34145734, -.08821565, -.21910161, .06430624],
    [-1.08462179, -.414395, -.53566682, -.53939885, .16828452, -.28889179, -.80971235, -.43585345],
], "f4")
ATTENDED = np.array([[
    [-.06761205, 1.04315448, .27674589, .09319541, -.06761205, 1.04315448, .27674589, .09319541],
    [.41978511, .77748132, .22889875, .05673311, .06735276, .96958703, .26349655, .08309866],
    [.12449159, .89893532, .14089367, -.02670428, .04267832, .93933129, .13648976, -.03180055],
]], "f4")
KIND = "hunyuan_v1_dense"
CLASS = "HunYuanDenseV1ForCausalLM"


def fixture():
    c = dict(example(KIND), architectures=[CLASS], num_hidden_layers=1, hidden_size=8, num_attention_heads=2,
             num_key_value_heads=1, head_dim=4, intermediate_size=12, vocab_size=8)
    shapes = {"lm_head": (8, 8), "model.embed_tokens": (8, 8), "model.norm": (8,)}
    layer = {"input_layernorm": (8,), "post_attention_layernorm": (8,), "mlp.down_proj": (8, 12),
             "mlp.up_proj": (12, 8), "mlp.gate_proj": (12, 8), "self_attn.q_proj": (8, 8),
             "self_attn.k_proj": (4, 8), "self_attn.v_proj": (4, 8), "self_attn.o_proj": (8, 8),
             "self_attn.query_layernorm": (4,), "self_attn.key_layernorm": (4,)}
    shapes.update({"model.layers.0." + k: v for k, v in layer.items()})
    rng = np.random.default_rng(42)
    weights = {k + ".weight": rng.normal(float(len(s) == 1), .25, s).astype("f4") for k, s in sorted(shapes.items())}
    path = "model.layers.0.self_attn.o_proj"
    call = Call(path, [ATTENDED], [ATTENDED @ weights[path + ".weight"].T])
    return c, weights, [([1, 2, 4], LOGITS, [call])]


class Describe(unittest.TestCase):
    def test_all_registries(self):
        tables = hf.TYPES, hf.DECODERS, hf.HYBRIDS, hf.WHOLES
        before = [t.copy() for t in tables]
        inputs = cases()
        self.assertEqual(inputs.keys(), hf.DECODERS.keys() | hf.WHOLES.keys())
        for kind, settings in inputs.items():
            self.assertEqual(settings["model_type"], kind)
            with self.subTest(kind=kind), registry(kind):
                for table in tables:
                    self.assertNotIn(kind, table)
                neighbors = dict(nearest(settings, {}))
                self.assertEqual(neighbors, hf.DECODERS)
            self.assertEqual(before, list(tables))

    def test_explicit_config_folder(self):
        settings = example(KIND) | dict(hidden_size=256)
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / KIND
            model.mkdir()
            (model / "config.json").write_text(json.dumps(settings))
            self.assertEqual(cases(Path(folder)), cases() | {KIND: settings})

    def test_find_order_and_detect_plant(self):
        before = hf.TYPES.copy(), hf.DECODERS.copy()
        with registry(KIND):
            self.assertNotIn(KIND, hf.TYPES)
            self.assertNotIn(KIND, hf.DECODERS)
            c, weights, samples = fixture()
            _, start = nearest(c, weights)[0]
            entry = layout(c, CLASS, weights, samples[0][2], {}, start)
            report = {}
            found = fit(c, entry, weights, samples, report)
            self.assertEqual(found.config["qk_norm"], "after")
            self.assertLess(report["errors"][0], 2e-6)
            self.assertIn("qk_norm", statement(KIND, found))
            wrong = replace(found, config={"qk_norm": "before"})
            with self.assertRaisesRegex(Refused, "self_attn.o_proj"):
                fit(c, wrong, weights, samples, {}, search=False)
            weights["unexplained.weight"] = np.ones(3, "f4")
            with self.assertRaisesRegex(Refused, "unexplained"):
                fit(c, found, weights, samples, {})
        self.assertEqual(before, (hf.TYPES, hf.DECODERS))

    def test_first_changed_call(self):
        call = Call("gate", [LOGITS], [ATTENDED])
        other = replace(call, outputs=[ATTENDED + 1e-6])
        self.assertIsNone(difference([call], [call]))
        self.assertEqual(difference([call, other], [other, call]), "gate")
        self.assertEqual(difference([], [call]), "gate")
        self.assertGreater(distance(LOGITS, LOGITS * np.nan), 1)

    def test_infer_unfamiliar_projection_names(self):
        c, weights, samples = fixture()
        prefix = "model.layers.0."
        for role, alias in (("up", "red"), ("gate", "green"), ("down", "blue")):
            weights[prefix + alias + ".weight"] = weights.pop(prefix + "mlp." + role + "_proj.weight")

        def project(name, x):
            return Call(prefix + name, [x], [x @ weights[prefix + name + ".weight"].T])

        up, gate = project("red", LOGITS), project("green", LOGITS)
        g = gate.outputs[0]
        down = project("blue", up.outputs[0] * g / (1 + np.exp(-g)))
        with registry(KIND):
            candidate = layout(c, CLASS, weights, [up, gate, down], {}, hf.Type(CLASS))
            self.assertEqual(candidate.tensors["gate"], "green.weight")
            fit(c, candidate, weights, samples, {})

    def test_missing_evidence(self):
        settings = dict(sliding_window=513, num_hidden_layers=7, layer_types=["full_attention"] * 6 + ["conv"])
        tiny = miniature(settings)
        self.assertEqual(tiny["sliding_window"], 64)
        self.assertEqual(len(coverage(settings, tiny, ["branch"], [1, 3, 64])), 3)
        self.assertFalse(coverage(tiny, tiny, [], [1, 3, 65]))

    def test_blind_score_can_be_wrong(self):
        settings, _, _ = fixture()
        report = dict(model_type=KIND, reader_settings=settings, status="found")
        known = hf.TYPES[KIND]
        audit(report, known)
        self.assertEqual(report["status"], "found")
        audit(report, replace(known, config={"qk_norm": "before"}))
        self.assertEqual(report["status"], "wrong")

    def test_nested_experiments(self):
        settings = dict(rope_parameters=dict(rope_theta=10000, rope_type="default"), use_sliding_window=False)
        probes = dict(variations(settings))
        self.assertEqual(len(probes), 3)
        self.assertEqual(probes["rope_parameters.rope_theta"]["rope_parameters"]["rope_type"], "default")
        self.assertEqual(settings["rope_parameters"]["rope_theta"], 10000)

    def test_new_part(self):
        name = "model.layers.0.self_attn"
        report = {}
        explain([Call(name, [ATTENDED], [LOGITS], "attention.py:31")], {name + ".sinks": np.zeros(2)},
                {"window": {"first": name}}, report)
        first = report["first"]
        self.assertEqual(first["weights"], {name + ".sinks": [2]})
        self.assertEqual(first["source"], "attention.py:31")
        self.assertEqual(first["settings"], ["window"])


if __name__ == "__main__":
    unittest.main()
