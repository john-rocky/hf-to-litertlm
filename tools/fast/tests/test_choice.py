"""Check the rank arithmetic at both precisions and score the same text through both readers."""
import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import litert_lm as lm
import numpy as np

from fast import check_experts, forms
from fast.check_file import File
from fast.check_logits import Question, Text, ask
from fast.check_run import Program
from fast.choice import ranked
from fast.container import Source
from fast.decoder import write_graph
from fast.graph import Model
from fast.mixtures import UngatedConfig
from fast.old_graph import Model as Reader
from fast.prove import LIMIT
from fast.prove_new import prove_graph
from fast.simulate import COMPUTE
from tests.choice_model import config, write
from tests.test_moe_layer import stand_weights
from tests.test_original import Folder

RANK, GATE, DENSE = "experts.by_rank", "router.with_gate", "experts.with_dense"


def calculate(graph, x):
    # The proof normally widens floats to double. Keep every intermediate in the requested type here.
    values = {graph.inputs[0]: x.reshape(1, 1, -1)}
    for op in graph.operators:
        args = [values[t] if t in values else t.values().astype(x.dtype if t.type == "FLOAT32" else "i4") for t in op.inputs]
        out, = op.outputs
        y = COMPUTE[op.kind](op, *args)
        values[out] = y.astype(x.dtype if out.type == "FLOAT32" else "i4")
    return [values[t] for t in graph.outputs]


class Choice(unittest.TestCase):
    def test_numbers(self):
        rng = np.random.default_rng(4332)
        for (n, k), dtype, extra in product(((256, 8), (128, 8), (512, 22), (64, 16)), (np.float16, np.float32), (0, 4)):
            model = Model()
            g = model.graph("decode")
            scores = g.tensor([1, 1, n + extra])
            values, ids = ranked(g, scores, n, k)
            model.signature(g, {"scores": scores}, {"ids": ids, "values": values})
            graph = Reader(Source(model.serialize())).signature("decode").graph
            base = dtype(1.e-7)
            rows = [rng.normal(size=n), rng.integers(-2, 3, n), np.ones(n), np.linspace(-60, 60, n),
                    np.linspace(-1.e-7, 1.e-7, n), np.resize([base, np.nextafter(base, dtype(1))], n),
                    np.resize([dtype(1), np.nextafter(dtype(1), dtype(2))], n)]
            for j, row in enumerate(rows):
                x = np.asarray([*row, *([61.] * extra)], dtype=dtype)
                with self.subTest(n=n, k=k, dtype=dtype, extra=extra, row=j):
                    actual, selected = calculate(graph, x)
                    order = np.argsort(-x[:n], kind="stable")[:k]
                    np.testing.assert_array_equal(actual.ravel(), order)
                    np.testing.assert_array_equal(selected.ravel(), x[order])

    def test_squared_relu(self):
        for inside in (0, 1):
            c = config()
            m = replace(c.mixture, gate=False, shares="sigmoid", bias=True, total=2.5, inside=inside)
            c = UngatedConfig(**(vars(c) | dict(activation="relu2", mixture=m)))
            for switches in ([RANK], [GATE], [RANK, GATE]):
                form, _ = forms.choose(c, "", 4, switches=switches + [DENSE] * inside)
                graph = write_graph(c, form, (4, 1))
                self.assertLess(prove_graph(graph, c, stand_weights(c)), LIMIT)

    def test_forms(self):
        c = config()
        for bad, name in ((replace(c, gated_shared=()), GATE), (replace(c, mixture=replace(c.mixture, chosen=7)), RANK),
                          (config(n=1028), RANK), (c, "prompt:" + RANK), (c, "decode:" + GATE)):
            with self.assertRaises(forms.LedgerError):
                forms.choose(bad, "", 4, switches=[name])
        for inside, switches, mode in product((0, 1), ([RANK], [GATE], [RANK, GATE]), ("chosen", "all", "sigmoid", "bias")):
            m = replace(c.mixture, shares="sigmoid" if mode == "bias" else mode, bias=mode == "bias", total=2.5 if mode == "bias" else 0., inside=inside)
            case = replace(c, mixture=m)
            form, _ = forms.choose(case, "", 4, switches=switches + [DENSE] * inside)
            with self.subTest(m=m, switches=switches):
                graph = write_graph(case, form, (4, 1))
                self.assertLess(prove_graph(graph, case, stand_weights(case)), LIMIT)
                model = Reader(Source(graph))
                for name in model.signature_names:
                    ops = [op.kind for op in model.signature(name).graph.operators]
                    self.assertEqual("TOPK_V2" in ops, name != "decode" or RANK not in switches)


def evaluator(path, tokens, prompt):
    file = File(path)
    text = Text(tokens)
    programs = [Program(file.decoder, name) for name in (f"prefill_{prompt}", "decode")]
    seen = [set(), set()]
    compute = check_experts.compute

    def track(program, op, have, *args):
        seen[program.mixtures[op.outputs[0]]].update(have[op.inputs[2]].ravel())
        return compute(program, op, have, *args)

    def store(question, name, before, after):
        text.cache[name] = after.copy()

    scores = []
    with patch.object(check_experts, "compute", track):
        for i in [0, *range(prompt, len(tokens))]:
            program = programs[int(i > 0)]
            question = Question(program, i, program.count, writes=True)
            ask([question], text, 1, store)
            scores.append(question.answers["logits"])
    return np.stack(scores), seen


class Answers(Folder):
    def test_scores(self):
        c = config()
        cases = {"base.litertlm": [], "rank.litertlm": [RANK], "gate.litertlm": [GATE], "both.litertlm": [RANK, GATE]}
        write(self.folder, c, cases, prompt_logits=True)
        results = []
        for filename in cases:
            path = self.folder / filename
            with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=c.cache, cache_dir=str(self.folder), enable_ynnpack=False) as engine:
                front, rest = "abcdefghijklmnop", "qrstuvwxyz!"
                tokens, target = engine.tokenize(front), engine.tokenize(rest)
                self.assertEqual((len(tokens), len(target)), (16, 11))
                with engine.create_session(apply_prompt_template=False) as session:
                    session.run_prefill([front])
                    cpu = np.array(session.run_text_scoring([rest]).token_scores[0])
            self.assertEqual(cpu.shape, (11,))
            scores, seen = evaluator(path, tokens + target[:-1], len(tokens))
            self.assertEqual(seen, [set(range(c.mixture.experts))] * 2)
            results.append((cpu, scores))
        for base, rank, gate, both in zip(*results):
            np.testing.assert_equal(base.tobytes(), rank.tobytes())
            np.testing.assert_equal(gate.tobytes(), both.tobytes())
            print("scores", base.shape, "largest gate difference", np.max(abs(gate - base)))
            np.testing.assert_allclose(base, gate, rtol=0, atol=.01)
