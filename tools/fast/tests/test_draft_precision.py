"""A small difference at the router cut can replace an entire expert."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range as check, drafted, drafter, drafter_weights, pack, read_hf, simulate
from fast.check_file import File
from fast.model_rounding import Rounding
from tests import draft_fixture
from tests.test_drafter import DSPARK, Folder, write_drafter
from tests.test_original import tensors


class Mixed(Folder):
    def setUp(self):
        super().setUp()
        weights = tensors("minicpm5_moe")
        for name, x in weights.items():
            # The second slot goes to expert 2 at full precision. Rounding
            # 5.501 to 5.5 gives it to expert 1 by the tie rule.
            if name.endswith("mlp.gate.weight"):
                x.fill(0)
            elif name.endswith("e_score_correction_bias"):
                x[:] = [5.25, 5., 5.001, 4., 4., 4., 4., 4.]
        source = draft_fixture.original_at(self.folder, "language", "minicpm5_moe", weights)
        old = read_hf.read_model(source, 128)
        c = replace(old.config, prefill_input="tokens", decode_input="tokens")
        settings = DSPARK | dict(vocab_size=c.vocab, target_layer_ids=[1, 3], markov_rank=32)
        folder = write_drafter(self.folder / "draft", settings, c, seed=6, **{"norm.weight": np.full(c.hidden, 4., "f4")})
        d = drafter.read_settings(folder, c)
        form = dict(form="max", decode=dict(products="fp16"), prompt=dict(products="fp16"))
        graph = drafted.write_drafted(c, form, [16], d, 3)
        path = self.folder / "draft.litertlm"
        with ThreadPoolExecutor(1) as pool:
            options = SimpleNamespace(threads=1, bits=4, scales="32", table=8, output_bits=4)
            matrices = Rounding(options, None).plain(old, pool) | old.vectors
            added = drafter_weights.matrices(drafter.Checkpoint(folder, d), pool)
            notes = dict(model_type="tf_lite_prefill_decode", prefer_activation_type="fp32", products="fp16", backend_constraint="gpu")
            pack.write_file(str(path), graph, matrices | drafter_weights.scaled(d, added), [], items=notes)
        self.file = File(path)
        self.tokens = np.random.default_rng(42).integers(c.vocab, size=28)

    def compare(self):
        report = dict(before={"start": 1}, state=1, norms=1)
        return check.compare(self.file, self.tokens, report), report

    def test_tied_experts(self):
        rounded = []
        project = simulate.fully_connected

        def observe(op, x, *more, **product):
            if op.inputs[1].name == "draft.fc":
                rounded.append(np.array_equal(x, simulate.half(x)))
            return project(op, x, *more, **product)

        with patch.object(simulate, "fully_connected", observe):
            line, report = self.compare()
        self.assertTrue(line.passed, (line, report))
        # Each width reads the prompt and three blocks.
        self.assertCountEqual(rounded, [False] * 4 + [True] * 4)
        self.assertLess(report["mean_tv"], .02)
        self.assertEqual(report["verify_starts"], [16, 20, 24])
        self.assertEqual((report["drafts"], report["decoder_bits"]), (9, 32))
        self.assertIn("as the file asks", line.sentence)
        for note in (None, "fp16", "fp16_fp32_accum"):
            with self.subTest(note=note), patch.object(self.file, "activation_note", note):
                line, blind = self.compare()
                self.assertFalse(line.passed)
                self.assertGreater(blind["mean_tv"], .1)
                self.assertEqual(blind["decoder_bits"], 16)

    def test_a_wide_decoder_hides_no_range_failure(self):
        with patch.object(check, "LIMIT", 1):
            line, _ = self.compare()
        self.assertFalse(line.passed)

    def test_broken_draft(self):
        # The draft head stays in 16 bits beside a decoder in 32.
        project = simulate.fully_connected

        def damaged(op, x, *more, **product):
            out = project(op, x, *more, **product)
            if op.inputs[1].name == "head" and x.shape[1] == 3 and np.array_equal(x, simulate.half(x)):
                out = out.copy()
                out[..., 0] += 100
            return out

        with patch.object(simulate, "fully_connected", damaged):
            line, report = self.compare()
        self.assertFalse(line.passed, (line, report))
        self.assertGreater(report["mean_tv"], .5)
