"""Inject errors before packing so the graph and its hashes agree."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from bailing_compare import prepare
from laguna_model import checkpoint
from test_laguna_file import byte_settings
from test_original import Folder, run_model

from fast import decoder, model, moe_layer, prove, read_hf
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.check_rounding import compare_with_original
from fast.errors import Differs
from fast.graph import BOOL, OP, Graph, Model
from fast.parts import LingForm


class Boundaries(Folder):
    def test_untouched_slot(self):
        held = np.ones((1, 257, 32))
        value = held.copy()
        slots = np.arange(41, 57)
        value[:, slots] = -1
        self.assertEqual(prove.unchanged(value, held, slots), 0)
        sample = np.abs(prove.random("slots", 97) * 257).astype(int) % 257
        for side in (np.arange(41), np.arange(57, 257)):
            row = np.setdiff1d(side, sample)[0]
            for wrong in (0., np.nan):
                value[0, row, 0] = wrong
                self.assertGreater(prove.unchanged(value, held, slots), prove.LIMIT)
            value[0, row, 0] = 1

    def faulty(self, *args):
        path = self.folder / "bad.litertlm"
        prove = model.Plan.prove

        def check(plan):
            # Also exercise the independent file reader with the rejected graph.
            with self.assertRaises(Differs):
                prove(plan)
            return 0.

        with patch.object(model.Plan, "prove", check):
            code, told = run_model(self.folder, path, "--threads", 1, "--context", 256, "--prompt-lengths", 16, *args)
        self.assertEqual(code, 0, told)
        return File(path)

    def test_equal_groups(self):
        prepare(self.folder)
        op = Graph.op
        config = read_hf.read_model(self.folder, 256).config

        def winners():
            net = Model()
            g = net.graph("choose")
            x = g.tensor([1, 1, config.hidden])
            call = SimpleNamespace(g=g, t=1, c=config, form=LingForm(kimi_router="reuse"))
            ids, shares = moe_layer.choose(call, 0, x)
            net.signature(g, dict(x=x, bias=g.weights["0.expert_bias"], matrix=g.weights["0.expert_router"]),
                          dict(ids=ids, shares=shares))
            run = Interpreter(model_content=net.serialize(), num_threads=1).get_signature_runner("choose")
            n = config.mixture.experts
            result = run(x=np.zeros((1, 1, config.hidden), "f4"), bias=np.zeros((1, 1, n), "f4"),
                         matrix=np.zeros((n, config.hidden), "f4"))
            return result["ids"].ravel().tolist()

        def prefer_last(g, code, inputs, shape, *args, **kwargs):
            if code == OP.TOPK_V2 and g.shapes[inputs[0]] == [1, 1, 4]:
                bonus = g.constant(np.arange(4) * 2.**-20, [1, 1, 4])
                inputs = [g.add(inputs[0], bonus), inputs[1]]
            return op(g, code, inputs, shape, *args, **kwargs)

        self.assertEqual(winners(), [0, 1])
        with patch.object(Graph, "op", prefer_last):
            self.assertEqual(winners(), [4, 5])
            file = self.faulty("--bits", 4, "--form", "kimi_router.reuse")
        line = compare_with_original(file, self.folder, 1)
        self.assertFalse(line.passed, line.sentence)
        self.assertIn("differ for expert", line.sentence)

    def test_first_eviction(self):
        def changed(c, w):
            c["sliding_window"] = 41
            byte_settings(c, w)

        checkpoint(self.folder, alter=changed)
        remember = decoder.Call.remember

        def wrong(call, i, k, v):
            if call.decode and i == 1:
                g = call.g
                flip = g.op(OP.EQUAL, [call.input_pos, g.integers([41])], [1], BOOL)
                k = g.multiply(k, g.select(flip, g.number(-1., [1]), g.number(1., [1])))
            return remember(call, i, k, v)

        with patch.object(decoder.Call, "remember", wrong):
            file = self.faulty("--bits", 8)
        line, _ = AgainstTheOriginal(file, read_hf.read_model(self.folder, 256), 1).run()
        self.assertFalse(line.passed, line.sentence)
        self.assertIn("41", line.sentence)
