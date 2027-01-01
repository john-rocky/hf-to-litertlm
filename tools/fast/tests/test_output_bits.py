"""Choose between two real roundings of a miniature checkpoint."""
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from measure_output import packed_scores
from fast import check_agreement, cpu_budget, model, model_rounding, origin, output_bits, read_hf, read_lm, tiles
from fast.check_product_range import Ranges
from fast.container import Container
from fast.quantize import rounded
from fast.reading import numbers_of
from tests.test_original import Folder, run_model, tensors, write_original


class Output(Folder):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.object(origin, "tool", return_value=origin.tool()))

    def setUp(self):
        super().setUp()
        self.tokens = np.random.default_rng(42).integers(3, 118, 216).tolist()
        self.enterContext(patch.object(model, "LENGTHS", (16,)))
        self.enterContext(patch.object(model, "prove_graph", return_value=0))

        def template(folder, config, source, chat, kind, passage):
            if passage is not None:
                passage.extend(self.tokens)
            return "checked", True, None

        self.enterContext(patch.object(model, "check_template", template))

    def make(self, tied, large=False, kind="llama"):
        weights = tensors(kind)
        if tied:
            del weights["lm_head.weight"]
        if large:
            weights["model.embed_tokens.weight" if tied else "lm_head.weight"][-8:] *= 150
        write_original(self.folder, kind, weights, tie_word_embeddings=tied)

    def write(self, name, *words):
        path = self.folder / (name + ".litertlm")
        report = path.with_suffix(".json")
        code, self.said = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 256, "--json", report, *words)
        self.assertEqual(code, 0, self.said)
        self.details = json.loads(report.read_text())
        self.assertTrue(self.details["same_weights"]["same"])
        return path

    def test_choice_and_bytes(self):
        for tied in (False, True):
            for large in (False, True):
                with self.subTest(tied=tied, large=large):
                    self.make(tied, large)
                    tag = f"{tied}{large}"
                    bits = 8 if large else 4
                    auto = self.write(tag)
                    result = self.details["output_choice"]
                    self.assertEqual(result["bits"], bits, result)
                    self.assertEqual(self.details["output_bits"], bits)
                    self.assertEqual(result["threshold"], .15)
                    self.assertAlmostEqual(result["kl_saved"], result["4"]["kl"] - result["8"]["kl"])
                    self.assertEqual(self.details["coverage"]["output_choice"], result)
                    self.assertIn("output choice", self.details["coverage"]["ran"])
                    self.assertIn(f"Mean KL over {result['positions']} predictions", self.said)
                    self.assertIn("output_choice", self.details["cpu_memory"]["stages"])
                    self.assertEqual(result["tied"], tied)
                    self.assertEqual(self.details["table_shared"], tied and large)
                    self.assertEqual(result["file_bytes_delta"], (0 if tied else 8704) - 4608)
                    self.assertEqual(result["4"]["bytes_per_token"], 4608)
                    self.assertIn(f"change {result['4']['changed']} of {result['positions']}", self.said)
                    self.assertIn(f"--output-bits {bits}", Container(auto).system["made_with"])
                    with patch.object(output_bits, "next_scores", side_effect=AssertionError):
                        fixed = self.write(tag + "fixed", "--output-bits", bits)
                        self.assertEqual(auto.read_bytes(), fixed.read_bytes())
                        other = self.write(tag + "other", "--output-bits", 12 - bits)
                        self.assertEqual(read_lm.read(other).matrices["head"].bits, 12 - bits)
                        self.assertNotIn("output_choice", self.details)
                        self.assertNotIn("output_choice", self.details["cpu_memory"]["stages"])

    def test_four_bit_files(self):
        for kind in ("mistral", "ministral", "ministral3", "qwen2", "qwen3", "granite", "olmo2", "olmo3", "smollm3", "phi3", "lfm2", "mixtral"):
            with self.subTest(kind=kind):
                self.make(False, kind=kind)
                auto = self.write(kind)
                self.assertEqual(self.details["output_choice"]["bits"], 4)
                fixed = self.write(kind + "fixed", "--output-bits", 4)
                self.assertEqual(auto.read_bytes(), fixed.read_bytes())

    def test_attention_reads_final_table(self):
        self.make(True, True, "qwen2")
        with (patch.object(model.attention_scores, "warning", return_value="low score") as warning,
              patch.object(output_bits, "next_scores", wraps=check_agreement.next_scores) as read):
            self.write("attention")
        read.assert_called_once()
        warning.assert_called_once()
        matrices = warning.call_args.args[1]
        self.assertIs(matrices["embed"], matrices["head"])
        self.assertEqual(matrices["embed"].bits, 8)
        self.assertEqual(self.details["form"]["prompt"]["attention"], "two_products")
        self.assertEqual(self.details["attention_choice"], "low score")

    def test_experts_and_family_default(self):
        self.make(False, kind="minicpm5_moe")
        self.write("experts")
        self.assertEqual(self.details["output_choice"]["bits"], 4)
        self.assertIn("experts", self.details)
        self.make(True, kind="qwen3_5_text")
        with patch.object(output_bits, "next_scores", side_effect=AssertionError):
            path = self.write("family")
            self.assertEqual(read_lm.read(path).matrices["head"].bits, 8)
            self.assertTrue(self.details["table_shared"])
            self.write("manual", "--output-bits", 4)
            self.assertFalse(self.details["table_shared"])

    def test_text_shares_reading(self):
        self.make(True)
        pieces = [[1, *np.roll(self.tokens, i)[:63].tolist()] for i in range(4)]
        with patch.object(model, "text_pieces", return_value=pieces), patch.object(output_bits, "next_scores", side_effect=AssertionError):
            auto = self.write("text", "--rounding", "text")
            self.assertTrue(self.details["output_choice"]["captured"])
            self.assertTrue(self.details["table_shared"])
            fixed = self.write("text4", "--rounding", "text", "--output-bits", 4)
            self.assertEqual(auto.read_bytes(), fixed.read_bytes())

    def test_table_options(self):
        self.make(True, True)
        with patch.object(output_bits, "next_scores", side_effect=AssertionError):
            self.write("tied", "--table", 4)
            self.assertTrue(self.details["table_shared"])
            self.assertEqual(self.details["table"], 4)
            self.assertNotIn("output_choice", self.details)
        self.make(False)
        pieces = [[1, *np.roll(self.tokens, i)[:63].tolist()] for i in range(4)]
        with patch.object(model, "text_pieces", return_value=pieces):
            self.write("row", "--rounding", "text", "--output-scales", "row")
        self.assertEqual(self.details["table"], 8)
        self.assertEqual(self.details["output_choice"]["bits"], 4)

    def test_long_outputs_share_reading(self):
        self.make(False)
        with (patch.object(model.long_outputs, "starts", return_value=[self.tokens[:64]]),
              patch.object(output_bits, "next_scores", side_effect=AssertionError)):
            self.write("long", "--long-outputs", 8)
        result = self.details["output_choice"]
        self.assertTrue(result["captured"])
        self.assertEqual(result["positions"], 63)

    def test_calibration_and_long_outputs_share_tokens(self):
        self.make(False)
        talks = [self.tokens for _ in range(64)]
        with (patch.object(model_rounding, "tokens_of", return_value=talks) as cut,
              patch.object(model.long_outputs, "tokens_of", side_effect=AssertionError),
              patch.object(output_bits, "next_scores", side_effect=AssertionError),
              patch("fast.text_inputs.LONG", 32), patch("fast.text_inputs.PIECES", 24)):
            self.write("both", "--rounding", "text", "--long-outputs", 8)
        cut.assert_called_once()
        self.assertEqual(self.details["output_choice"]["positions"], 31)
        self.assertTrue(self.details["output_choice"]["captured"])

    def test_agreement_reuses_original(self):
        self.make(False)
        plan = SimpleNamespace(original=read_hf.read_model(self.folder, 256), reader=None, passage=self.tokens,
                               sections=[], form={"decode": {}})
        args = SimpleNamespace(threads=1, no_test=False, rounding="plain", table=8, output_bits=4)
        with ThreadPoolExecutor(1) as pool:
            matrices = dict(rounded(plan.original.weights, 4, pool))
            output_bits.Trial(None).choose(args, plan, matrices, pool, {})
        picks = check_agreement.next_scores(plan.original, self.tokens, 1).argmax(1)
        np.testing.assert_array_equal(args.agreement.winners, picks)
        vocab = SimpleNamespace(beginning=[], text=str, special={})
        found = dict(tokens=self.tokens, places=list(range(24, 217, 2)), picks=list(map(str, picks[23::2])))
        with (patch.object(check_agreement, "asked", return_value=found), patch.object(check_agreement, "File"),
              patch.object(check_agreement, "Vocabulary", return_value=vocab), patch.object(check_agreement, "next_scores", side_effect=AssertionError)):
            line = check_agreement.compare_agreement(None, plan.original, 1, prior=args.agreement)
        self.assertEqual(line.details["same"], 97)
        self.assertFalse(args.agreement.matches(plan.original, self.tokens[::-1], None))
        self.assertFalse(args.agreement.matches(plan.original, self.tokens, Ranges(plan.original)))

    def test_tile_limits_and_ties(self):
        self.make(False)
        original = read_hf.read_model(self.folder)
        plan = cpu_budget.Plan(original.config, [16], auto_output=True, checking=False)
        small = tiles.Tiles(1024, 2)
        self.assertLess(plan.peaks(small)["output_choice"], plan.peaks(tiles.Tiles(workers=2))["output_choice"])
        w = original.weights["head"]
        rows = np.zeros(w.shape, "f4")
        rows[[25, 115]] = 5
        x = np.ones((13, w.shape[1]), "f4")
        targets = np.arange(11)
        with ThreadPoolExecutor(2) as pool, patch.object(w, "rows", side_effect=lambda i, n: rows[i:i + n]) as read:
            four, eight = [dict(rounded({"head": w}, 4, pool, output=b))["head"] for b in (4, 8)]
            current = tiles.current.set(small)
            try:
                metrics, ids = output_bits.compare(w, x, 2., targets, four, eight, pool)
            finally:
                tiles.current.reset(current)
            np.testing.assert_array_equal(ids, np.full(len(x), 25))
            self.assertLessEqual(max(call.args[1] for call in read.call_args_list), small.rows(w.shape[1]))
            self.assertEqual(metrics["positions"], len(targets))
            for matrix in (four, eight):
                self.assertEqual(metrics[str(matrix.bits)]["changed"], 0)
                with patch.object(matrix, "find_scales", side_effect=AssertionError):
                    matrix.codes(0, 10)

    def test_strict_threshold(self):
        self.make(False)
        original = read_hf.read_model(self.folder)
        plan = SimpleNamespace(original=original, reader=None)
        with ThreadPoolExecutor(1) as pool:
            for gain, bits in ((.15, 4), (np.nextafter(.15, 1.), 8)):
                args = SimpleNamespace(no_test=True, rounding="text", output_bits=4, table=8,
                                       origin={"made_with": "model --bits 4 --output-bits 4 --table 8"})
                trial = output_bits.Trial([self.tokens])
                trial.capture(np.zeros((128, original.config.hidden), "f4"))
                metrics = {"4": {"kl": gain, "changed": 0}, "8": {"kl": 0., "changed": 0}}
                matrices = dict(rounded(original.weights, 4, pool))
                with patch.object(output_bits, "compare", return_value=(metrics, None)):
                    trial.choose(args, plan, matrices, pool, {})
                self.assertEqual(matrices["head"].bits, bits)

    def test_mixed_agreement_needs_the_same_probes(self):
        self.make(False)
        original = read_hf.read_model(self.folder)
        plan = SimpleNamespace(original=original, reader=None, passage=self.tokens,
                               sections=[], form={"decode": {"products": "fp16"}})
        args = SimpleNamespace(threads=1, no_test=False, rounding="plain", table=8, output_bits=4)
        with ThreadPoolExecutor(1) as pool:
            matrices = dict(rounded(original.weights, 4, pool))
            output_bits.Trial(None).choose(args, plan, matrices, pool, {})
        prior = args.agreement
        fresh = Ranges(original)
        self.assertFalse(prior.matches(original, self.tokens[:-1], fresh))
        self.assertFalse(prior.matches(original, self.tokens, Ranges(original, kimi="only")))
        self.assertFalse(fresh.maxima)
        self.assertTrue(prior.matches(original, self.tokens, fresh))
        self.assertEqual(fresh.tokens, len(self.tokens))
        self.assertTrue(fresh.maxima)
        self.assertIsNone(fresh.isolated)

    def test_streaming_against_packed_rows(self):
        self.make(False)
        original = read_hf.read_model(self.folder)
        w = original.weights["head"]
        x = np.random.default_rng(1).normal(0, 3, (31, w.shape[1])).astype("f4")
        targets = np.asarray(self.tokens[:31])
        with ThreadPoolExecutor(1) as pool, patch.object(output_bits, "RUN", 7*w.shape[1]):
            four, eight = [dict(rounded(original.weights, 4, pool, output=b))["head"] for b in (4, 8)]
            found, ids = output_bits.compare(w, x, .5, targets, four, eight, pool)

            def logp(rows):
                y = (x @ rows.T * .5).astype("f8")
                return y - np.log(np.exp(y).sum(1, keepdims=True))

            reference = logp(w.rows(0, w.shape[0]))
            np.testing.assert_array_equal(ids, reference.argmax(1))
            token = tiles.current.set(tiles.Tiles(2048, 1))
            try:
                counts, losses, means = packed_scores(x, targets, w, (four, eight), .5)
            finally:
                tiles.current.reset(token)
            for i, matrix in enumerate((four, eight)):
                other = logp(numbers_of(matrix, 0, w.shape[0]))
                metrics = found[str(matrix.bits)]
                self.assertEqual(metrics["changed"], np.count_nonzero(ids != other.argmax(1)))
                delta = reference - other
                self.assertAlmostEqual(metrics["loss_rise"], delta[np.arange(len(x)), targets].mean(), places=5)
                self.assertAlmostEqual(metrics["kl"], (np.exp(reference)*delta).sum(1).mean(), places=6)
                self.assertEqual(metrics["changed"], counts[i].sum())
                self.assertAlmostEqual(metrics["loss_rise"], losses[i].mean(), places=5)
                self.assertAlmostEqual(metrics["kl"], means[i].mean(), places=6)
