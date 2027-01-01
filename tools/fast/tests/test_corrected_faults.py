"""The independent logits check must distinguish each incorrect calculation."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import moe_layer
from fast.container import Source
from fast.decoder import Call, write_graph
from fast.old_graph import Model
from fast.read_hf import read_model
from tests.corrected_model import checkpoint
from tests.corrected_plain import logits
from tests.test_latent_logits import arrays, gap, TOKENS
from tests.test_original import Folder


class LogitFaults(Folder):
    def setUp(self):
        super().setUp()
        c, w = checkpoint(self.folder, "glm4_moe", routed_scaling_factor=2.5, use_qk_norm=True)
        self.expected = logits(c, w, TOKENS)
        original = read_model(self.folder, 128)
        self.data = arrays(original, 0)
        self.c = replace(original.config, prefill_input="tokens")

    def rejected(self):
        form = {"prompt": {"end": "logits", "rotation": "written"}, "decode": {"rotation": "written"}}
        graph = Model(Source(write_graph(self.c, form, (20,))))
        self.assertGreater(gap(graph, self.data, [20, 1], self.expected), 1e-4)

    def test_logits_without_correction_in_choice(self):
        self.data["1.expert_bias"] = np.zeros(12, "f4")
        self.rejected()

    def test_logits_with_correction_in_shares(self):
        original = moe_layer.picked

        def wrong(g, scores, numbers):
            correction = next(v for k, v in reversed(g.weights.items()) if k.endswith(".expert_bias"))
            return original(g, g.add(scores, correction), numbers)

        with patch.object(moe_layer, "picked", wrong):
            self.rejected()

    def test_logits_without_factor(self):
        self.c = replace(self.c, mixture=replace(self.c.mixture, total=1.))
        self.rejected()

    def test_logits_without_shared_branch(self):
        self.c = replace(self.c, shared_layers=())
        self.rejected()

    def test_logits_with_other_half_turned(self):
        turn = Call.turn

        def wrong(call, x):
            g = call.g
            if g.shapes[x][-1] != 32:
                return turn(call, x)
            swap = g.integers(np.roll(np.arange(32), 16))
            return g.gather(turn(call, g.gather(x, swap, 3)), swap, 3)

        with patch.object(Call, "turn", wrong):
            self.rejected()

    def test_logits_without_query_bias(self):
        self.data["0.q_bias"] = np.zeros(128, "f4")
        self.rejected()

    def test_logits_without_qk_norms(self):
        self.c = replace(self.c, qk_norm="none")
        self.rejected()

    def test_logits_with_two_experts_exchanged(self):
        pair = np.argsort(self.data["1.expert_bias"])[[-1, 0]]
        for part in ("gate", "up", "down"):
            x = self.data[f"1.expert_{part}_codes"]
            x[:, pair] = x[:, pair[::-1]]
        self.rejected()
