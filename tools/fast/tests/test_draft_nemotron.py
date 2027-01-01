"""The command draft on Nemotron-H files. Run with python -m unittest tests.test_draft_nemotron."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from draft_fixture import DraftCase
from test_drafter import write_drafter
from test_nemotron_experts import make

from fast import check_draft_source, draft_experts, graph, read_lm
from fast.check_conditions import _open
from fast.check_file import File
from fast.errors import Differs
from fast.moe import MOE


def dspark(folder, c, taps, **more):
    settings = dict(
        architectures=["Qwen3DSparkModel"], model_type="qwen3", hidden_size=c.hidden, intermediate_size=96, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, vocab_size=c.vocab, num_hidden_layers=2, layer_types=["full_attention"] * 2, rms_norm_eps=1e-6,
        rope_theta=10000., block_size=5, markov_rank=16, markov_head_type="vanilla", hidden_act="silu",
        dflash_config=dict(mask_token_id=7, target_layer_ids=taps)) | more
    return write_drafter(folder, settings, c)


class Nemotron(DraftCase):
    def draft(self, *forms):
        source = self.work / "language"
        source.mkdir()
        make(source)
        old = self.build(source, "base.litertlm", "--bits", 4, "--prompt-lengths", "16", *(x for form in forms for x in ("--form", form)), context=256)
        base = read_lm.read(old)
        d = dspark(self.work / "draft", base.config, [1, 7])
        new, report, _ = self.write(old, d, "--drafts", 4, "--no-gpu")
        self.assertEqual(report["drafts"]["for_each_pass"], 4)
        self.assertEqual([x["passed"] for x in report["test"]["checks"]], [True, True, True, None, None])
        self.assertEqual(check_draft_source.compare_weights(File(old), File(new), base), len(base.matrices))
        self.assertIsNone(File(new).mamba_fault())  # `test` looks here first, and a file with drafts has queues beside its states
        return new

    def test_experts(self):
        new = self.draft()
        for name, kind, at in (("verify", "mr", 5), ("decode", "mc", 1)):
            file = File(new)
            inputs = file.decoder.ports(name)[0]
            first, last = (inputs[f"kv_cache_{kind}_{i}"] for i in sorted(int(n[12:]) for n in inputs if n.startswith(f"kv_cache_{kind}_"))[:: 1][:2])
            op = next(op for op in file.decoder.subgraph(name).operators if op.inputs is not None and len(op.inputs) > at and op.inputs[at] == first)
            op.inputs = op.inputs.copy()
            op.inputs[at] = last
            with self.subTest(name=name, kind=kind):
                self.assertIn("for its own state", file.mamba_fault())

    def test_factor_inside_moe(self):
        """steps.short folds the factor on the shares into the last input of moe in decode only."""
        new = self.draft("products.fp16", "steps.short", "mamba_input.joined")
        model = _open(File(new))
        last = {}
        for name in ("decode", "verify"):
            op = next(op for op in model.signature(name).graph.operators if op.kind == MOE)
            last[name] = float(op.inputs[-1].values().flat[0])
        self.assertEqual(last["decode"], 2.5 * last["verify"])
        base = read_lm.read(self.work / "base.litertlm").config
        values = lambda t: np.zeros(t.shape)
        # The finished file leaves out the prefix of the names.
        names = patch.object(graph, "WEIGHT", "")
        names.start()
        self.addCleanup(names.stop)
        draft_experts.choices(model, base, values)
        op = next(op for op in model.signature("verify").graph.operators if op.kind == MOE)
        t = op.inputs[-1]
        wrong = t.values() * 1.25
        with patch.object(type(t), "values", lambda self, old=type(t).values: wrong if self is t else old(self)):
            with self.assertRaisesRegex(Differs, "choices or shares"):
                draft_experts.choices(model, base, values)


if __name__ == "__main__":
    unittest.main()
