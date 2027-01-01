"""Rank safety in a stored graph and during a rewrite."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import forms
from fast.check_choice import Choice
from fast.choice import ranked
from fast.container import Source
from fast.errors import Refused
from fast.graph import Graph, Model
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.old_graph import Model as Reader
from fast.plans import plan_for
from fast.read_lm import read
from fast.simulate import COMPUTE
from tests import choice_model
from tests.test_original import Folder


def make(corrected, scale=True, n=128):
    model = Model()
    g = model.graph("decode")
    scores = g.tensor([1, 1, n])
    value = g.add(scores, g.constant(np.linspace(-.01, .01, n), [1, 1, n])) if corrected else scores
    _, ids = ranked(g, value, n, 8, corrected=corrected and scale)
    model.signature(g, {"scores": scores}, {"ids": ids})
    return Reader(Source(model.serialize())).signature("decode").graph


def inspect(graph):
    made = {t: op for op in graph.operators for t in op.outputs}
    return Choice(made, graph.outputs[0], graph.inputs[0].shape[-1])


class Rank(Folder):
    def test_required_steps(self):
        for n in (128, 512):
            with self.assertRaisesRegex(Refused, "multiplier"):
                inspect(make(True, False, n))
            for corrected in (False, True):
                graph = make(corrected, n=n)
                inspect(graph)
                cast = next(op for op in graph.operators if op.kind == "CAST")
                last = [op for op in graph.operators if op.kind == "SUM"][-1]
                cast.inputs[0] = last.outputs[0]
                with self.assertRaisesRegex(Refused, "MINIMUM"):
                    inspect(graph)

    def test_near_ties(self):
        for n in (128, 512):
            near = np.empty(n, "f4")
            near[-3:] = 1/32 + np.arange(3) * 2**-15
            near[:-3] = (1 - near[-3:].sum()) / (n - 3)
            for corrected in (False, True):
                graph = make(corrected, n=n)
                for flush in (True, False):
                    for scores in (near, np.ones(n, "f4"), np.arange(n, dtype="f4") / n):
                        with self.subTest(n=n, corrected=corrected, flush=flush, first=scores[0]):
                            self.calculate(graph, scores, corrected, flush, scores is near)

    def calculate(self, graph, scores, corrected, flush, near):
        def half(x):
            y = x.astype("f2").astype("f4")
            return np.where(np.abs(y) < 2**-14, np.float32(0), y) if flush else y

        n = len(scores)
        values = {graph.inputs[0]: half(scores.reshape(1, 1, -1))}
        for op in graph.operators:
            args = [values[t] if t in values else half(t.values()) if t.type == "FLOAT32" else t.values() for t in op.inputs]
            out, = op.outputs
            y = COMPUTE[op.kind](op, *args)
            values[out] = half(y) if out.type == "FLOAT32" else y.astype("i4")
            if op.kind == "ADD" and corrected and y.size == n:
                chosen = values[out].ravel()
            if op.kind == "SUM":
                raw = values[out].ravel()
        ids = values[graph.outputs[0]].ravel()
        self.assertTrue(((ids >= 0) & (ids < n)).all())
        if near and flush and not corrected:
            np.testing.assert_array_equal(raw[:3], [0, 3 * (n - 2), 0])
            np.testing.assert_array_equal(ids[:3], [0, n - 1, 0])
        else:
            order = np.argsort(-(chosen if corrected else half(scores)), kind="stable")
            np.testing.assert_array_equal(ids, order[:8])

    def biased_file(self, correction, tag="biased"):
        c = choice_model.config()
        c = replace(c, mixture=replace(c.mixture, shares="sigmoid", bias=True, total=2.5))
        old = self.folder / f"{tag}.litertlm"
        original = choice_model.matrix

        def matrix(name, value, folder):
            if name == "1.expert_bias":
                value[0, 0] = correction
            return original(name, value, folder)

        with patch.object(choice_model, "matrix", matrix):
            choice_model.write(self.folder, c, {old.name: []})
        return old

    def test_stored_correction(self):
        old = self.biased_file(-7.25)
        for switch in ("experts.by_rank", "decode:experts.by_rank"):
            with self.assertRaisesRegex(Refused, "correction"):
                plan_for(old, [switch])
        ledger = forms.load()
        next(e for e in ledger["forms"] if e["id"] == "experts.by_rank")["status"] = "default"
        with patch.object(forms, "load", return_value=ledger):
            plan = plan_for(old, ["attention.two_products"])
            self.assertNotEqual(plan.form["decode"].get("choice"), "by_rank")
            self.assertIn("correction", " ".join(plan.report()["warnings"]))
            new = self.folder / "kept.litertlm"
            plan.write(new)
            self.assertFalse(read(new).experts.parts["decode"][1].choice.by_rank)

    def test_boundary_included(self):
        plan = plan_for(self.biased_file(7.), ["experts.by_rank"])
        new = self.folder / "rank.litertlm"
        plan.write(new)
        self.assertTrue(read(new).experts.parts["decode"][1].choice.by_rank)

    def test_exchanged_sides(self):
        add, weight = Graph.add, Graph.weight

        def flat(g, name, shape):
            return weight(g, name, [16] if reshape and name.endswith(".expert_bias") else shape)

        def swap(g, x, y):
            if not any(t == y and name.endswith(".expert_bias") for name, t in g.weights.items()):
                return add(g, x, y)
            scores = add(g, x, y)
            g.sub.operators[-1].inputs.reverse()
            if reshape:
                scores = g.reshape(g.reshape(scores, [g.shapes[scores][1], 16]), g.shapes[scores])
            return scores

        for reshape in (False, True):
            for correction in (.01, 7.25):
                with self.subTest(reshape=reshape, correction=correction):
                    with patch.object(Graph, "add", swap), patch.object(Graph, "weight", flat):
                        old = self.biased_file(correction, f"swap-{reshape}-{correction}")
                    experts = read(old).experts
                    self.assertEqual(bool(experts.rank_warning()), correction > 7)
                    if correction > 7:
                        with self.assertRaisesRegex(Refused, "correction"):
                            plan_for(old, ["experts.by_rank"])
                        continue
                    plan = plan_for(old, ["experts.by_rank"])
                    new = self.folder / f"exchanged-{reshape}.litertlm"
                    plan.write(new)
                    self.assertTrue(plan.compare(new)["same"])
                    m = replace(choice_model.config().mixture, shares="sigmoid", bias=True, total=2.5)
                    tables = tables_by_layer(File(new).decoder, "decode", rebuild=True, mixture=m)
                    self.assertAlmostEqual(tables[1]["up"].bias.ravel()[0], correction)
