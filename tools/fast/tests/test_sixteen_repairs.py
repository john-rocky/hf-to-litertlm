"""Positions and the fifth bit of a product lift."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import tiny_file
from fast import lift
from fast.check_inplace import compare_graphs
from fast.check_lift import Restored
from fast.errors import Refused
from fast.sixteen_ops import rotate
from fast.sixteen_product import half
from test_sixteen import command


class Repairs(unittest.TestCase):
    def test_centered_norm_ablation_message(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "centered.litertlm"
            tiny_file.write_tiny_file(path, centered=True, layers=1, cache=32, prompts=(4,))
            code, words = command("sixteen", path, "--ablate", "--threads", 1)
            self.assertEqual(code, 0, words)
            self.assertRegex(words, r"norms\s+This command cannot switch this model's norms")
            code, words = command("sixteen", path, "--ablate", "--threads", 1, "--json")
            self.assertEqual(code, 0, words)
            norms = json.loads(words)["trials"]["norms"]
            self.assertEqual(norms["operators"], 0)
            self.assertIn("cannot switch", norms["reason"])

    def test_positions(self):
        p = np.array([2049, 200001], "i4")
        x = np.zeros((2, 1, 1, 1, 128), "f4")
        x[..., :64] = 1
        y, = rotate("odml.rope", dict(max_timescale=5000000.), 1, x, p)
        angle = p[:, None] / (5000000. ** (np.arange(64) / 64))
        expected = np.concatenate([np.cos(angle), np.sin(angle)], 1)
        np.testing.assert_allclose(y.reshape(2, 128), expected, atol=.02)
        np.testing.assert_array_equal(y[..., 0].ravel(), half(np.cos(p.astype("f4"))))

    def test_fifth(self):
        codes = np.full((32, 128), 37, "i1")
        scales = np.full((32, 1), .003, "f4")
        scales[2], scales[5] = 2.**-19, 2.**-15
        model = tiny_file._Model({"w": (codes, scales)})
        g = tiny_file._Graph(model, "run")
        x = g.input([2, 128])
        y = g.product(x, "w")
        # A separate consumer, like the norm or activation behind a projection.
        z = g.mul(y, g.floats(.5, []))
        g.sign("run", {"x": x}, {"y": z})
        before = model.serialize()
        graph = lift.assembled([before], {})
        plan = lift.Lifts(graph)
        self.assertEqual(plan.count("run"), {"MUL": 1})
        factors, = plan.factors.values()
        self.assertEqual((factors[2], factors[5], factors[8]), (1/32, .5, 1))
        after = b"".join(plan.write())
        compare_graphs(graph, Restored(lift.assembled([after], {})).tables(), {})
        data = np.full((2, 128), 2.**-21, "f4")
        data[1] = 1
        self.assertEqual(half(data/32)[0, 0], 0)

        def run(buf):
            cpu = Interpreter(model_content=buf, num_threads=1)
            cpu.allocate_tensors()
            return cpu.get_signature_runner("run")(x=data)["y"]

        np.testing.assert_array_equal(run(before), run(after))
        factors[5] = .25
        with self.assertRaises(Refused):
            compare_graphs(graph, Restored(lift.assembled(plan.write(), {})).tables(), {})

    def test_interventions(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from fast import sixteen, sixteen_ablate
        from fast.container import Container
        from fast.plans import plan_for

        with tempfile.TemporaryDirectory() as folder:
            source, new = (Path(folder) / name for name in ("source.litertlm", "new.litertlm"))
            tiny_file.write_tiny_file(source, layers=1, cache=64, prompts=(4,))
            plan_for(source).write(new)
            c = Container(new)
            call = sixteen.decoder(c).signature("decode")
            pieces = {"a": [1, 2, 3, 5, 6]}
            actual = dict(sixteen_ablate.trials(call, c, 1, pieces))
            with patch.object(sixteen_ablate, "together", lambda walks: [walk.run() for walk in walks]):
                separate = dict(sixteen_ablate.trials(call, c, 1, pieces))
            self.assertEqual(actual, separate)
            self.assertEqual(set(actual), {"baseline", *sixteen_ablate.GROUPS})
            self.assertEqual(actual["state"]["operators"], 2)
            line = sixteen.check(c, 1, pieces=pieces)
            for mode in sixteen.MODES[1:]:
                baseline = line.details["columns"][mode]["details"]["mean_kl"]
                for name, result in actual.items():
                    with self.subTest(mode=mode, name=name):
                        if name != "baseline":
                            self.assertGreater(result["operators"], 0)
                        self.assertAlmostEqual(result[mode]["mean_kl"] + result[mode]["removed"], baseline)
