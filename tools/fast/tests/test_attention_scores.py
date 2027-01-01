"""The rounding allowance belongs to the model, whichever attention reads a prompt."""
import argparse
import json
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import Folder, run_model, tensors, write_original

from fast import model, read_hf, reference
from fast.check_advice import advised
from fast.check_file import File, Line
from fast.check_logits import LIMIT
from fast.check_model import AgainstTheOriginal
from fast.check_short import low_scores
from fast.plans import plan_for


def biased(folder):
    """Only <|end|> uses column zero. Its first query points against the key
    bias in a slowly turning pair. Nearby slots have nearly equal scores."""
    w = tensors("qwen2")
    embed = w["model.embed_tokens.weight"]
    embed[:, 0], embed[2, 0] = 0, 1
    prefix = "model.layers.0.self_attn."
    for part in ("q", "k"):
        w[prefix + part + "_proj.weight"][:16] = 0
        w[prefix + part + "_proj.bias"][:16] = 0
    w[prefix + "q_proj.weight"][7, 0] = -78
    w[prefix + "k_proj.bias"][7] = 128
    write_original(folder, "qwen2", w)


class AttentionScores(Folder):
    def write(self, name, *options):
        path = self.folder / (name + ".litertlm")
        report = path.with_suffix(".json")
        code, text = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 64, "--prompt-lengths", 32,
                               "--json", report, *options)
        self.assertEqual(code, 0, text)
        return path, json.loads(report.read_text()), text

    def test_same_limit_and_one_writing(self):
        biased(self.folder)
        original = read_hf.read_model(self.folder, 64)
        proofs = []
        prove = model.Plan.prove

        def record(plan):
            proofs.append(plan.form["prompt"]["attention"])
            return prove(plan)

        with patch.object(model.Plan, "prove", record):
            chosen, report, text = self.write("chosen")
        self.assertEqual(proofs, ["one_operator", "two_products"])
        self.assertEqual(text.count("what      "), 1)
        self.assertEqual(text.count("form      "), 1)
        self.assertIn("attention.two_products", next(line for line in text.splitlines() if line.startswith("form ")))
        self.assertNotIn("asked for: attention.two_products", " ".join(report["reasons"]))
        self.assertNotIn("first_round", report)
        self.assertEqual(report["form"]["prompt"]["attention"], "two_products")
        self.assertIn("'<|end|>'", report["attention_choice"])
        self.assertEqual(text.count(report["attention_choice"]), 1)
        forced, other, _ = self.write("forced", "--form", "prompt:attention.one_operator")
        self.assertEqual(other["form"]["prompt"]["attention"], "one_operator")
        preview = plan_for(forced, preview=True)
        self.assertEqual(preview.form, report["form"])
        self.assertIn(report["attention_choice"], preview.facts())
        limits = []
        for path in (chosen, forced):
            with self.subTest(path=path):
                check = AgainstTheOriginal(File(path), original, 1)
                line, control = check.run()
                self.assertTrue(line.passed, line)
                self.assertTrue(control.passed, control)
                self.assertGreater(control.details["largest_difference"], line.details["limit"])
                self.assertEqual(control.details["factor"], 1.01)
                self.assertLess(check.lowest, -10000)
                self.assertEqual(line.details["limit"], -check.lowest * 2**-24)
                limits.append(line.details["limit"])
                mask = low_scores(check, alone=True)
                self.assertEqual(mask.passed, path == chosen, mask)
                if path == forced:
                    self.assertIn("'<|end|>'", mask.sentence)
        self.assertEqual(*limits)

    def test_harmless_scores_leave_the_file_alone(self):
        write_original(self.folder, "qwen2")
        path, report, _ = self.write("ordinary")
        self.assertEqual(report["form"]["prompt"]["attention"], "one_operator")
        self.assertNotIn("attention_choice", report)
        with patch.object(model.attention_scores, "candidate", return_value=False):
            before, _, _ = self.write("without_probe")
        self.assertEqual(path.read_bytes(), before.read_bytes())

    def test_sink_participates_in_the_row_maximum(self):
        c = read_hf.read_model(write_original(self.folder, "flint"), 256).config
        shapes = {k: shape if len(shape) == 2 else (1, *shape) for k, shape in read_hf.shapes(c).items() if len(shape) <= 2}
        weights = model.Weights(shapes)
        sinks = weights.made["0.sinks"] = np.arange(c.heads) - 3.
        # With zero queries, a visible key scores zero. The first row sees only the sink.
        best = []
        places = np.arange(2)
        list(reference.decoder(c, weights, np.zeros((2, c.hidden)), places, places, np.tri(2, k=-1, dtype="?"),
                               None, None, layers=range(1), on_best=best.append))
        self.assertEqual(len(best), 1)
        np.testing.assert_array_equal(best[0][..., 0], np.stack([sinks, np.maximum(sinks, 0.)], axis=1))

    def test_small_scores_still_refuse_a_small_error(self):
        write_original(self.folder, "qwen2")
        path, report, _ = self.write("ordinary", "--form", "prompt:attention.two_products")
        self.assertNotIn("attention_choice", report)
        check = AgainstTheOriginal(File(path), read_hf.read_model(self.folder, 64), 1)
        measure = check._measure

        def wrong(q, name, before, after):
            if name == "kv_cache_v_0" and not q.start and q.count > 1:
                after[0].flat[0] += np.abs(check.text.cache[name]).max() * 1.4e-4
            measure(q, name, before, after)

        with patch.object(check, "_measure", wrong):
            line, _ = check.run()
        self.assertFalse(line.passed, line)
        self.assertEqual(line.details["limit"], LIMIT)
        self.assertAlmostEqual(line.details["largest_difference"], 1.4e-4, delta=1e-6)
        self.assertIn("rounding width", line.sentence)

    def test_retry_preserves_options(self):
        parser = argparse.ArgumentParser()
        model.add_model_command(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["model", "M", "N", "--bits", "4", "--no-gpu", "--threads", "4", "--scales", "64",
                                  "--context", "512", "--template", "my template", "--prompt-lengths", "64,16",
                                  "--form", "decode:attention.two_products", "--json", "old.json", "--pictures", "--picture-cells", "phone,computer",
                                  "--no-draft-file"])
        given = vars(args).copy()
        args.report = {"changed": False}  # what the running command keeps for itself
        line = Line(False, "wrong", {"faults": [{"part": "prompt"}]})
        now = advised("limits", line, model=True, options=model.retry_options(args)).details["now"]
        retry = parser.parse_args(shlex.split(now.split("uv run fast.py ")[1]))
        self.assertEqual(vars(retry), given | dict(model="MODEL", new=Path("RETRY.litertlm"), json=Path("RETRY.json"),
                                                        form=[*args.form, "prompt:attention.two_products"]))

    def test_retry_preserves_picture_grid(self):
        parser = argparse.ArgumentParser()
        model.add_model_command(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["model", "M", "N", "--bits", "4", "--pictures", "--picture-grid", "2x3"])
        line = Line(False, "wrong", {"faults": [{"part": "decode"}]})
        now = advised("limits", line, model=True, options=model.retry_options(args)).details["now"]
        retry = parser.parse_args(shlex.split(now.split("uv run fast.py ")[1]))
        self.assertEqual(retry.picture_grid, (2, 3))
        self.assertEqual(retry.form, ["decode:attention.two_products"])
