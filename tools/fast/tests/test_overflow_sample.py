"""A routed sum can overflow even with finite individual down projections."""
import numpy as np

from bailing_compare import prepare
from test_expert_checks import byte_tokenizer
from test_original import Folder, run_model, write_original
from fast import read_hf
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_half import OutOfRange, for_cpu
from fast.check_logits import Program, Question, Text, ask
from fast.check_product_range import Ranges


class Sum(Folder):
    def test_one_token(self):
        prepare(self.folder)
        with np.load(self.folder / "original.npz") as parts:
            weights = dict(parts)
        rng = np.random.default_rng(99)
        for k in ("lm_head.weight", "model.embed_tokens.weight"):
            weights[k] = rng.normal(0, .1, (259, 64)).astype("f4")
        # Make one direction rare and give it all the energy of one embedding.
        token = 256
        embed = weights["model.embed_tokens.weight"]
        embed[token] = 0
        embed[token, 0] = 32
        layer = "model.layers.3."
        weights[layer + "post_attention_layernorm.weight"][:] = 1
        up = weights[layer + "mlp.experts.gate_up_proj"]
        down = weights[layer + "mlp.experts.down_proj"]
        up[:, [0, 32]] = 0
        up[:, [0, 32], 0] = 1.25
        down[:, :, 0] = 0
        down[:, 0, 0] = 320
        write_original(self.folder, "bailing_hybrid", weights, vocab_size=259, pad_token_id=1)
        byte_tokenizer(self.folder / "tokenizer.json")
        original = read_hf.read_model(self.folder, 256)
        ranges = Ranges(original)
        next_scores(original, [token], 1, ranges)
        line = ranges.line()
        self.assertFalse(line.passed)
        self.assertLess(ranges.maxima["routed down"]["inside"], 65504)
        self.assertGreater(ranges.maxima["routed down"]["write"], 65504)

        path = self.folder / "sum.litertlm"
        code, told = run_model(self.folder, path, "--threads", 1, "--context", 256, "--prompt-lengths", 16,
                               "--bits", 8, "--form", "products.fp16")
        self.assertEqual(code, 0, told)
        program = Program(for_cpu(File(path)).decoder, "decode")
        text = Text(np.array([token]))
        with self.assertRaisesRegex(OutOfRange, "sum of the experts"):
            ask([Question(program, 0)], text, 1, lambda *args: None)

        ordinary = Ranges(original)
        next_scores(original, list(range(216)), 1, ordinary)
        self.assertTrue(ordinary.line().passed)
        ordinary.read(for_cpu(File(path)), 1)
        result = ordinary.line()
        self.assertFalse(result.passed)
        self.assertEqual(result.details["isolated"]["token"], token)
        self.assertIn("sum of the experts", result.details["isolated"]["product"])
        self.assertGreater(result.details["isolated"]["bounds"][3], 65504)
