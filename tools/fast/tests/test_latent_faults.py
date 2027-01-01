"""Which checks catch errors in the cache layout, routing and folded projections?"""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.container import Source
from fast.decoder import write_graph
from fast.latent_weights import Projection
from fast.old_graph import Model
from fast.read_hf import read_model
from tests.latent_model import checkpoint
from tests.latent_plain import logits
from tests.test_latent_logits import TOKENS, arrays, gap
from tests.test_original import Folder, run_model


class Faults(Folder):
    def setUp(self):
        super().setUp()
        self.c, self.w = checkpoint(self.folder, "glm4_moe_lite")
        self.original = read_model(self.folder, 128)
        self.values = arrays(self.original, 0)
        self.layout = replace(self.original.config, prefill_input="tokens")

    def test_weights_check_rejects_bad_folds(self):
        broken = {}
        for i in range(2):
            prefix = f"model.layers.{i}.self_attn."
            b = self.w[prefix + "kv_b_proj.weight"].reshape(4, 22, 16)
            q = self.w[prefix + "q_b_proj.weight"].reshape(4, 20, 24)
            if i == 0:
                keys = b[[1, 0, 2, 3], :12]
            else:
                keys = b[:, 12:]
            data = self.values[f"{i}.q"].copy()
            data.reshape(4, 24, 24)[:, :16] = keys.transpose(0, 2, 1) @ q[:, :keys.shape[1]]
            broken[prefix + "q_b_proj.weight"] = data
        broken["model.layers.2.self_attn.kv_a_proj_with_mqa.weight"] = np.roll(self.values["2.kv"], 8, axis=0)
        name = "model.layers.3.self_attn.kv_a_proj_with_mqa.weight"
        broken[name] = self.w[name]
        name = "model.layers.3.self_attn.q_b_proj.weight"
        data = self.values["3.q"].copy()
        data.reshape(4, 24, 24)[:, 16:] = self.w[name].reshape(4, 20, 24)[:, 12:]
        broken[name] = data
        good = Projection.rows

        def wrong(source, start, count):
            if source.name in broken:
                return broken[source.name][start:start+count].copy()
            return good(source, start, count)

        path = self.folder / "wrong.litertlm"
        with patch.object(Projection, "rows", wrong):
            code, result = run_model(self.folder, path, "--bits", 4, "--context", 128, "--threads", 1)
        self.assertEqual(code, 0, result)
        check = compare_with_original(File(path), self.folder, 1)
        self.assertFalse(check.passed)
        for cause, where in [("exchanged key heads", "q of layer 0"), ("value rows for keys", "q of layer 1"),
                             ("rotation first", "kv of layer 2"), ("split pairs", "q of layer 3")]:
            with self.subTest(cause=cause):
                self.assertIn(where, " ".join(check.details["faults"]))

    def difference(self):
        graph = Model(Source(write_graph(self.layout, {"prompt": {"end": "logits"}}, (20,))))
        expected = logits(self.c, self.w, TOKENS)
        return gap(graph, self.values, [20, 1], expected)

    def test_expanded_logits_reject_missing_rank_norm(self):
        with patch("fast.latent.rms_norm", lambda graph, row, gain, config: row):
            self.assertGreater(self.difference(), 1e-4)

    def test_expanded_logits_reject_missing_routed_factor(self):
        self.layout = replace(self.layout, mixture=replace(self.layout.mixture, total=1.))
        self.assertGreater(self.difference(), 1e-4)

    def test_expanded_logits_reject_shared_twice(self):
        self.values["1.down"] *= 2
        self.assertGreater(self.difference(), 1e-4)
