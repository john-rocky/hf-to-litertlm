"""Small CPU graphs at the cache boundary and the choices that precede them."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import (check_draft_source, choose_steps, choosing, coverage, cpu_budget, graph, kv_balance, kv_cache,
                  model, operators, pictures, read_lm, simulate, sixteen, sixteen_memory, text_inputs)
from fast.check_stopped import NotFinished
from fast.container import Container, Source
from fast.errors import Refused, Unusable
from fast.old_graph import Model
from fast.record import Config
from tests.test_original import Folder, run_model, write_original


class Cache(Folder):
    def test_padded_bytes(self):
        new = graph.Model()
        g = new.graph("prefill_4")
        keys, values = (g.tensor([1, 2, 4, 8]) for _ in range(2))
        live = g.tensor([1, 1, 1, 7], graph.INT32)
        old = [g.cache_scale(g.tensor(shape), step) for shape, step in
               (([1, 2, 16, 8], .25), ([1, 2, 8, 16], .5))]
        offsets = [g.tensor([4], graph.INT32) for _ in old]
        operators.cache_update(g, keys, values, live, *old, *offsets, padded=True)
        body = Model(Source(new.serialize())).graph(1)
        self.assertEqual(list(map(kv_cache.scale, body.outputs)), [.25, .5])
        x = np.arange(2 * 4 * 8, dtype="f4").reshape(1, 2, 4, 8) - 17
        for start in (2, 14, 15):
            count = min(2, 16 - start)
            caches = [np.full(t.shape, 37, "i1") for t in body.outputs]
            end = start + count
            params = np.array([start, end, end, count, 0, 0, 0], "i4").reshape(1, 1, 1, 7)
            args = [x, -x, params, *caches, np.array([0, 0, start, 0]), np.array([0, 0, 0, start])]
            k, v = simulate.run(body, args, lambda _: None)
            for rows, source, step in ((k, x, .25), (v.swapaxes(-2, -1), -x, .5)):
                np.testing.assert_array_equal(rows[:, :, :start], 37)
                np.testing.assert_array_equal(rows[:, :, start:end], kv_cache.codes(source[:, :, :count], step))
                np.testing.assert_array_equal(rows[:, :, end:], 37)

    def test_incompatible_attention(self):
        for changed, why in ((dict(query_rank=8), "ordinary attention"), (dict(sinks=True), "ordinary attention"),
                             (dict(window=32), "full attention")):
            config = SimpleNamespace(expert_layers=(), mixture=None, latent=False, heads_per_layer=(), mamba_heads=0,
                                     **(dict(query_rank=0, sinks=False, window=0) | changed))
            with self.assertRaisesRegex(Refused, why):
                kv_balance.eligible(None, {"model_type": "llama"}, config)

    def test_pictures(self):
        with patch("fast.model.find_model", side_effect=AssertionError), self.assertRaisesRegex(Refused, "text-only"):
            run_model(self.folder, self.folder / "out.litertlm", "--bits", 4, "--pictures", "--kv-cache", "int8")
        box = SimpleNamespace(sections=[SimpleNamespace(model_type=pictures.ENCODER)])
        with self.assertRaisesRegex(Refused, "sixteen needs a text-only"):
            sixteen.decoder(box)
        old = self.folder / "vision.litertlm"
        old.touch()
        args = SimpleNamespace(old=old, new=self.folder / "new.litertlm", hours=None, kinds=None, work=None)
        with patch.object(choosing, "Container", return_value=box), self.assertRaisesRegex(Refused, "choose needs a text-only"):
            choosing.arguments(args)

    def test_choose_keeps_the_build_measurements(self):
        path = self.folder / "result.litertlm"
        path.write_bytes(b"finished")
        report = self.folder / "report.json"
        details = dict(output_choice={"bits": 8}, output_bits=8, table=8, table_shared=True,
                       cpu_memory={"peak_bytes": 1000}, coverage={"status": "passed"})
        report.write_text(json.dumps(details | dict(output={"path": str(path), "sha256": "digest"})))
        step = dict(model=str(path), report=str(report), exit=0)
        work = SimpleNamespace(step=lambda *args: step, digest=lambda _: "digest")
        choice = choosing.Choice.__new__(choosing.Choice)
        choice.a = SimpleNamespace(threads=1, kv_cache="int8", cpu=True)
        choice.work, choice.model = work, "checkpoint"
        choice.inputs = lambda name: []
        choice.cost = SimpleNamespace(memory=0)
        row = {}
        self.assertEqual(choice.write("careful", row), path)
        self.assertEqual(choice.cost.memory, 1000)
        for key, value in details.items():
            self.assertEqual(row[key], value)
        stopped = dict(coverage={"status": "unfinished"}, test={"passed": True})
        self.assertFalse(choose_steps.finished("model", 0, stopped, {"outputs": [str(path)]}, path))

    def test_choose_keeps_another_record(self):
        folder = self.folder / "work"
        with choose_steps.working(folder, {}) as work:
            other = folder / "other"
            other.write_bytes(b"another record")
            other.replace(work.path)
            with self.assertRaisesRegex(Unusable, "changed"):
                work.save()
            self.assertEqual(work.path.read_bytes(), b"another record")

    def test_budget(self):
        c = Config(1, 64, 8, 2, 16, 96, 128, 1280, 10000., 1e-6)
        plan = cpu_budget.Plan(c, [16], kv_cache=True, auto_output=True, sums=False)
        _, result = plan.fit(1, None)
        self.assertTrue({"scores", "output_choice", "texts", "kv_cache"} <= result["stages"].keys())
        self.assertGreaterEqual(result["peak_bytes"], result["stages"]["kv_cache"])

    def test_width_and_cache(self):
        write_original(self.folder, "llama")
        path, report = self.folder / "small.litertlm", self.folder / "report.json"
        with (patch.object(model, "LENGTHS", (16,)), patch.object(text_inputs, "LONG", 32),
              patch("fast.model_rounding.tokens_of", return_value=[[1, *range(2, 90)]] * 6)):
            code, said = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 256,
                                   "--kv-cache", "int8", "--json", report)
        self.assertEqual(code, 0, said)
        summary = json.loads(report.read_text())
        self.assertEqual(read_lm.read(path).matrices["head"].bits, summary["output_choice"]["bits"])
        self.assertIn("kv_cache", summary["cpu_memory"]["stages"])
        for drafter in ("copy", "trained"):
            with self.assertRaisesRegex(Refused, "keys and values in 8 bits"):
                check_draft_source.check_ports(Container(path), drafter)

    def test_width_with_reused_layers(self):
        write_original(self.folder, "llama")
        old, new = (self.folder / name for name in ("old.litertlm", "new.litertlm"))
        args = "--bits", 4, "--context", 256, "--threads", 1
        with patch.object(model, "LENGTHS", (16,)):
            run_model(self.folder, old, *args, "--output-bits", 8)
            code, said = run_model(self.folder, new, *args, "--layers-from", old)
        self.assertEqual(code, 0, said)
        report = sixteen.check(Container(new), 1, pieces={"short": [11, 48, 96, 8, 4]})
        self.assertIn("coverage", report.details, report.sentence)
        self.assertEqual(report.details["coverage"]["positions"], {"short": 4})
        self.assertEqual(report.details["output_bits"], read_lm.read(new).matrices["head"].bits)
        call = sixteen.decoder(Container(new)).signature("decode")
        with patch("fast.parallel.available", return_value=1), self.assertRaises(NotFinished):
            sixteen_memory.plan(call, {"short": [1, 2]}, 1)

    def test_copy_coverage(self):
        row = dict(name="replies", backend="cpu", replies={})
        for mode, word in (("old", "A"), ("on", "B"), ("off", "B")):
            row["replies"][mode] = [dict(text=word, right=True) for _ in range(4)]
        compared = coverage.answers(row)
        self.assertEqual((compared["same"], compared["old_same"], compared["old_compared"]), (4, 0, 4))
