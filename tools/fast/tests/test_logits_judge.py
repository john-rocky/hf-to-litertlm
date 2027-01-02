"""Disputed logits on small rounded models and faults in the CPU execution of their graphs."""
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import test_nemotron_experts as nemotron
from test_original import tensors, write_original

from fast import check_experts, check_logits, check_model, decoder, forms, metadata, model, pack, read_hf
from fast.check_file import File
from fast.check_judge import DRAWS, FACTOR, distances, judge
from fast.check_logits import LIMIT, Question, Text
from fast.check_model import AgainstTheOriginal, Wide
from fast.grouped_experts import fixed_shares
from fast.product_places import product_rows
from fast.record import Mixture

# Two channels of the final norm and their ratio at the first token before rescaling.
PAIRS = {
    "llama": (61, 43, -1.2514082),
    "nemotron_h": (49, 45, 1.6358954),
    "qwen3_5_moe_text": (61, 36, 1.7185774),
    "dory2": (34, 49, -1.0318547),
}


def cancel(weights, kind):
    """Each score multiplies a small difference by a random weight. The two inputs lose digits in the subtraction."""
    i, j, ratio = PAIRS[kind]
    head = weights["lm_head.weight"]
    scale = head[:, 0].copy()
    head[:] = 0
    head[:, i], head[:, j] = scale, -scale
    name = next(key for key in ("model.norm.weight", "model.norm_f.weight", "backbone.norm_f.weight") if key in weights)
    gain = weights[name]
    offset = int(kind == "qwen3_5_moe_text")
    gain[j] = (gain[j] + offset) * (ratio + .006) - offset


def example(folder, kind, noisy=True, slots=64):
    if kind == "nemotron_h":
        weights = nemotron.make(folder, "M*EME")
        config = (folder / "config.json").read_bytes()
    else:
        weights = tensors(kind)
    if noisy == "router":
        # Cancel one channel of the residual before the first router. Give the other channels small gains.
        weights["backbone.layers.1.mixer.o_proj.weight"][53] *= np.float32(1.6696929) + .0002
        gain = weights["backbone.layers.2.norm.weight"]
        gain[:] = .00005
        gain[53] = 1.
    elif noisy:
        cancel(weights, kind)
    write_original(folder, "llama" if kind == "nemotron_h" else kind, weights)
    if kind == "nemotron_h":
        (folder / "config.json").write_bytes(config)
    original = read_hf.read_model(folder, slots)
    c = original.config
    if c.mixture:
        c = forms.pack_dense(replace(c, mixture=replace(c.mixture, bits=4, block=32)))
        original = replace(original, config=c)
    form = {"form": "max", "prompt": {"input": "tokens", "end": "logits"}, "decode": {"input": "tokens"}}
    settings = SimpleNamespace(threads=1, bits=4, table=8, scales="32", output_bits=8)
    items = dict(model_type="tf_lite_prefill_decode", prefer_activation_type="fp32")
    if c.blocks:
        items["nemotron_h"] = "".join(c.blocks)
    if c.parts:
        items["model_passes"] = str(c.passes)
    path = folder / "model.litertlm"
    with ThreadPoolExecutor(1) as pool:
        matrices = model.Rounding(settings, None).plain(original, pool) | original.vectors
        sections, _, _ = metadata.describe(folder, c)
        pack.write_file(path, decoder.write_graph(c, form, (8,)), matrices, sections, items=items, runtime=forms.EXPERT_RUNTIME)
    return File(path), original


def keep_runners(program):
    """Keep the small graph's compiled operators across cases. Run them on fresh inputs each time."""
    runners = {}
    run = program.run

    def kept(depth, values, threads):
        program.ready = runners.get(depth, (None, None))
        result = run(depth, values, threads)
        runners[depth] = program.ready
        return result

    program.run = kept


def cases(file, original):
    check = AgainstTheOriginal(file, original, 1)
    for program in set(check.programs[check.new].values()):
        keep_runners(program)
    while True:
        for limits in check.limits.values():
            limits.lowest.clear()
            limits.faults.clear()
        yield check


def rounding(check, kind, seed=None):
    """Perturb the two terms of a score or the product before a residual addition."""
    rng = np.random.default_rng(int(os.environ.get("LOGITS_SEED", "0")) if seed is None else seed)
    target = "1.o" if kind == "router" else "head"
    parts = product_rows(check.new.decoder, check.original, check.original.config)
    table, first = next((stack[0], at) for name, stack, at, _ in parts if name == target)
    multiply = check_logits.multiply
    sign = rng.choice([-1, 1])

    def rounded(matrix, x, pool, router=False):
        if matrix.identity != table.identity:
            return multiply(matrix, x, pool, router)
        if kind == "router":
            y = multiply(matrix, x, pool, router)
            y[:, first + 53] *= 1 + sign * rng.uniform(2.e-6, 2.5e-6)
            return y
        i, j, _ = PAIRS[kind]
        x = x.copy()
        x[:, i] *= 1 + sign * rng.uniform(1.6e-6, 2.e-6)
        x[:, j] *= 1 - sign * rng.uniform(1.6e-6, 2.e-6)
        return multiply(matrix, x, pool, router)

    return patch.object(check_logits, "multiply", rounded)


def plant(check, fault, factor=1.001):
    """Change only the graph's reading. The reference and the replay still see the file."""
    c = check.original.config
    programs = check.programs[check.new]
    layer = next(i for i in range(c.layers) if f"kv_cache_v_{i}" in programs["decode"].outputs)
    if fault in ("matrix", "scale"):
        key = f"{layer}." + ("qkv" if c.parts else "v")
        table, first = next((stack[0], at) for name, stack, at, _ in product_rows(check.new.decoder, check.original, c) if name == key)
        if c.parts:
            first += (c.heads + c.kv_heads) * c.head_dim
        changes = ExitStack()
        for program in set(programs.values()):
            for products in program.products.values():
                for job in products:
                    if job.key == table.identity:
                        matrix = copy(job.matrix)
                        matrix.scales = matrix.scales.copy()
                        if fault == "matrix":
                            matrix.scales *= factor
                        else:
                            matrix.scales[first] = matrix.scales[first + 1]
                        changes.enter_context(patch.object(job, "matrix", matrix))
        return changes
    if fault == "tokens":
        read = Text.of

        def swapped(text, q):
            ids = read(text, q)
            if q.count > 1:
                ids[[0, 1]] = ids[[1, 0]]
            return ids

        return patch.object(Text, "of", swapped)
    if fault == "slot":
        measure = check._measure

        def misplaced(q, name, before, after):
            if name == f"kv_cache_v_{layer}" and q.count > 1 and not q.start:
                after[1] = after[0]
                after[0] = before[0]
            measure(q, name, before, after)

        return patch.object(check, "_measure", misplaced)
    if fault == "mask":
        allowed = Text.may_look

        def future(text, q, slots):
            a = allowed(text, q, slots)
            if q.start == 32 and q.count == 1:
                a[0, 33] = True
            return a

        return patch.object(Text, "may_look", future)
    if fault == "expert":
        table = check_model.tables_by_layer(check.new.decoder, "decode")[c.expert_layers[0]]["down"]
        unpack = check_experts.unpack

        def exchange(codes, scales, e, x):
            if codes.ctypes.data == table.codes.ctypes.data and e < 2:
                e = 1 - e
            return unpack(codes, scales, e, x)

        return patch.object(check_experts, "unpack", exchange)
    raise ValueError(fault)


class Models(unittest.TestCase):
    def test_noise_and_faults(self):
        for kind in PAIRS:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                file, original = example(Path(folder), kind)
                checks = cases(file, original)
                check = next(checks)
                with rounding(check, kind), patch.object(check, "_decode", wraps=check._decode) as reads:
                    line, control = check.run()
                self.assertEqual([call.args[-1] for call in reads.call_args_list], [False, True])
                self.assertGreater(line.details["largest_difference"], LIMIT)
                self.assertEqual(line.details["limit"], LIMIT)
                self.assertTrue(line.passed, line)
                self.assertIn("digits", line.sentence)
                self.assertTrue(control.passed, control)
                self.assertFalse(control.details["judge"][-1]["passed"])
                self.assertEqual(control.details["factor"], 1.01)
                json.dumps((line, control), allow_nan=False)
                self.assertIn(("scores", 0), [(r["name"], r["token"]) for r in line.details["judge"]])
                for row in line.details["judge"]:
                    self.assertGreaterEqual(row["width"], row["plain_to_64"])
                    self.assertLessEqual(row["graph_to_64"], FACTOR * row["width"])
                faults = ["matrix", "scale", "tokens", "slot", "mask"]
                if original.config.mixture:
                    faults.append("expert")
                for fault in faults:
                    check = next(checks)
                    with self.subTest(fault=fault), plant(check, fault), rounding(check, kind):
                        line, _ = check.run()
                        self.assertFalse(line.passed, line)
                        row = line.details["judge"][-1]
                        self.assertGreater(row["difference"], LIMIT)
                        self.assertGreaterEqual(row["graph_to_64"], LIMIT)
                        self.assertGreater(row["graph_to_64"], FACTOR * row["width"])
                        self.assertIn("Against 64 bits", line.sentence)
                        self.assertIn(row["reason"], line.sentence)
                        if fault == "expert":
                            self.assertIn("expert result", line.sentence)

    def test_clean_path(self):
        with tempfile.TemporaryDirectory() as folder:
            file, original = example(Path(folder), "nemotron_h", noisy=False)
            check = AgainstTheOriginal(file, original, 1)
            line, control = check.run()
            self.assertTrue(line.passed and control.passed)
            self.assertNotIn("judge", line.details)
            self.assertFalse(control.details["judge"][-1]["passed"])
            self.assertIn("a fault begins at 0.0001", line.sentence)

    def test_router_noise_then_a_fault(self):
        with tempfile.TemporaryDirectory() as folder:
            file, original = example(Path(folder), "nemotron_h", noisy="router")
            check = AgainstTheOriginal(file, original, 1)
            # The control first crosses the limit at the next convolution. Stop before the second mixture.
            with rounding(check, "router"), patch.object(Wide, "_mix", autospec=True, side_effect=Wide._mix) as mix:
                line, control = check.run()
            self.assertEqual([call.args[1] for call in mix.call_args_list], ["2"])
            self.assertTrue(line.passed and control.passed, line)
            self.assertEqual(line.details["judge"][0]["name"], "router_2")
            check = AgainstTheOriginal(file, original, 1)
            measure = check._measure

            def changed(q, name, before, after):
                if name == "kv_cache_mr_3" and q.count > 1:
                    after *= 1.01
                measure(q, name, before, after)

            with rounding(check, "router"), patch.object(check, "_measure", changed):
                line, _ = check.run()
            self.assertFalse(line.passed)
            self.assertEqual([row["passed"] for row in line.details["judge"]], [True, False])
            self.assertIn("cache differs from layer 3", line.sentence)

    def test_distant_state(self):
        with tempfile.TemporaryDirectory() as folder:
            file, original = example(Path(folder), "dory2", noisy=False, slots=512)
            check = AgainstTheOriginal(file, original, 1)
            measure = check._measure

            def changed(q, name, before, after):
                if q.start == check.last and name == "kv_cache_mr_4":
                    after *= 1.01
                measure(q, name, before, after)

            with patch.object(check, "_measure", changed):
                line, _ = check.run()
            self.assertLess(check.size, check.last)
            self.assertFalse(line.passed)
            row = line.details["judge"][-1]
            self.assertEqual(row["token"], 511)
            self.assertLess(row["plain_to_64"], LIMIT)
            self.assertGreater(row["graph_to_64"], .009)

    def test_control_off(self):
        with tempfile.TemporaryDirectory() as folder:
            file, original = example(Path(folder), "llama")
            check = AgainstTheOriginal(file, original, 1)
            # Keep the usual limit even when disabling the control leaves only rounding noise.
            with rounding(check, "llama"), patch.object(check_logits, "WRONG", 1.), patch.object(check, "_limit", return_value=(LIMIT, "")):
                line, control = check.run()
            self.assertTrue(line.passed)
            self.assertIn("judge", line.details)
            self.assertFalse(control.passed)

    def test_stop_at_first_router(self):
        with tempfile.TemporaryDirectory() as folder:
            file, original = example(Path(folder), "nemotron_h")
            check = AgainstTheOriginal(file, original, 1)
            with plant(check, "mask"), patch.object(Wide, "_mix", side_effect=AssertionError):
                line, _ = check.run()
            self.assertFalse(line.passed)
            self.assertIn("the router input differs in layer 2 at token 32", line.sentence)


class Decisions(unittest.TestCase):
    def test_control_alone_triggers_the_judge(self):
        program = SimpleNamespace(reference=True, signature="decode", slots=4)
        q, wrong = Question(program, 0), Question(program, 0, wrong=True)
        q.compare("scores", np.array([1.], "f4"), np.array([1.], "f4"))
        wrong.compare("scores", np.array([1.], "f4"), np.array([1. + 2 * LIMIT], "f4"))
        check = check_logits.Comparison.__new__(check_logits.Comparison)
        check.old = check.new = "file"
        check.size = 1
        check.last, check.exchanged, check.layer = 3, 0, 0
        check.reach = check.slots = {"file": 4}
        check.programs = {"file": {"decode": SimpleNamespace(inputs={})}}
        check.places, check.counts = [(0, "prefill_1")], {"file": {"prefill_1": 1}}
        check.programs = {"file": {"decode": SimpleNamespace(inputs={})}}
        check.questions, check.wrong, check.prompt_fallback, check.score_fallback = [q], wrong, False, False
        config = SimpleNamespace(layers=0, conv_length=0)
        numbers = SimpleNamespace(original=SimpleNamespace(config=config))
        replay = np.ones((DRAWS + 1, 1, 1))
        replay[1] += LIMIT
        with patch.object(check, "_branches", return_value=nullcontext()), patch.object(check, "_read"), patch.object(check, "_compare"), \
                patch.object(check, "_limit", return_value=(LIMIT, "")), \
                patch.object(check, "_judge", side_effect=lambda limit: judge(check, limit, numbers, iter([replay]), [0])) as decide:
            line, control = check.run()
        self.assertTrue(line.passed)
        self.assertFalse(control.passed)
        decide.assert_called_once_with(LIMIT)
        self.assertTrue(control.details["judge"][0]["passed"])

    def test_reversed_ranking(self):
        # The wide logits prefer 2 and 3. The first reading chose 1 and 0.
        scores = np.array([[.2, .3, .9, .8]])
        order = np.array([[1, 0]])
        for method in ("chosen", "all", "sigmoid"):
            m = Mixture(4, 2, 32, method)
            actual = fixed_shares(scores, order, m, None, False)
            if method == "sigmoid":
                expected = 1 / (1 + np.exp(-scores[:, [1, 0]]))
            else:
                total = np.exp(scores[:, :2] if method == "chosen" else scores).sum()
                expected = np.exp(scores[:, [1, 0]]) / total
            np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_untouched_slots_and_nonfinite_values(self):
        program = SimpleNamespace(signature="decode", slots=4, reference=True)
        q, wrong = Question(program, 0), Question(program, 0, wrong=True)
        check = SimpleNamespace(questions=[q], wrong=wrong, size=1)
        config = SimpleNamespace(layers=1, conv_layers=(), expert_layers=(), conv_length=0)
        numbers = SimpleNamespace(original=SimpleNamespace(config=config))
        before = np.ones((4, 1, 1), "f4")
        check.text = SimpleNamespace(cache={"kv_cache_k_0": before})
        for index, value in ((1, 1.00001), (0, np.nan), (0, np.inf), (0, 0.)):
            after = before.copy()
            after[index] = value
            AgainstTheOriginal._measure(check, q, "kv_cache_k_0", before, after)
            self.assertEqual(q.gaps["kv_cache_k_0"], np.inf)
            result = judge(check, LIMIT, numbers, iter(()), [])
            self.assertTrue(result.hard)
            self.assertTrue(AgainstTheOriginal._judge(check, LIMIT).hard)

    def test_steps_of_an_8_bit_cache(self):
        """A few values at a tie may take the next step. A wrong scale, a wrong row and a jump may not."""
        rows = np.random.default_rng(7).integers(-90, 90, (4, 2, 64), "i1")
        other = rows.copy()
        other.flat[::50] += 1  # 2 %
        self.assertTrue(check_logits.same_steps(rows, rows) and check_logits.same_steps(rows, other))
        jump = rows.copy()
        jump[1, 1, 3] += 2
        for wrong in (rows + 1, jump, np.roll(rows, 1, 0), np.rint(rows * 1.01).astype("i1")):
            self.assertFalse(check_logits.same_steps(rows, wrong))

    def test_blocks(self):
        x = np.arange(30, dtype="f8").reshape(3, 10)
        matrix = np.random.default_rng(0).normal(size=(789, 10)).astype("f4")
        blocks = []

        def read(a, b):
            blocks.append(b - a)
            return matrix[a:b]

        y = check_model.wide_product(x, len(matrix), read)
        self.assertLessEqual(max(blocks), 256)
        np.testing.assert_allclose(y, x @ matrix.astype("f8").T, atol=1e-12)
        inputs = np.repeat(x[None], DRAWS + 1, axis=0)
        blocks.clear()
        sample = check_model.wide_product(inputs, len(matrix), read, random=np.random.default_rng(10))
        self.assertEqual(sum(blocks), len(matrix))
        np.testing.assert_allclose(sample[0], y, atol=1e-12)
        self.assertEqual(len(np.unique(sample[:, 0, 0])), DRAWS + 1)
        with ThreadPoolExecutor(2) as pool:
            again = check_model.wide_product(inputs, len(matrix), read, pool, np.random.default_rng(10))
        np.testing.assert_array_equal(sample, again)

    def test_cancelled_dot_product(self):
        # The exact result vanishes. The partial sums still have a scale.
        x = np.ones((DRAWS + 1, 1, 64))
        matrix = np.tile([1., -1.], (2048, 32))
        sample = check_model.wide_product(x, len(matrix), lambda a, b: matrix[a:b], random=np.random.default_rng(3))
        np.testing.assert_array_equal(sample[0], 0.)
        expected = 2**-24 * np.sqrt((65 / 6 + 1) * 64 / 3)
        self.assertAlmostEqual(sample[1:].std() / expected, 1., delta=.05)

    def test_boundary_and_other_tokens(self):
        q = Question(SimpleNamespace(signature="prefill", reference=True, slots=20), 3, 2)
        plain = np.array([[1.], [1.]], "f4")
        graph = np.array([[1. + FACTOR / 8192], [1.001]], "f4")
        q.compare("mixture_0", plain, graph)
        exact = np.ones_like(plain, dtype="f8")
        draws = np.repeat(exact[None], DRAWS, axis=0)
        draws[-1, 0, 0] += 1 / 8192
        a, b = distances(q, "mixture_0", exact, LIMIT, draws)
        self.assertEqual(a["graph_to_64"], FACTOR * a["width"])
        self.assertEqual(a["plain_to_64"], 0)
        self.assertTrue(a["passed"])
        self.assertFalse(b["passed"])
        self.assertEqual(b["token"], 4)

    def test_wrong_winner(self):
        q = Question(SimpleNamespace(signature="decode", reference=True, slots=4), 0)
        q.compare("scores", np.array([10, 9.95, 0], "f4"), np.array([10, 11.8, .2], "f4"))
        row, = distances(q, "scores", np.array([10, 9.95, .2]), 1e-4)
        self.assertFalse(row["passed"])
        self.assertIn("20 times", row["reason"])

    def test_maximum_distance(self):
        q = Question(SimpleNamespace(signature="decode", reference=True, slots=4), 0)
        limit = 2**-14
        for multiple in (20, 21):
            q.compare("scores", np.array([1., 0.]), np.array([1. + multiple * limit, .01]))
            row, = distances(q, "scores", np.array([1., .01]), limit)
            self.assertEqual(row["passed"], multiple == 20)

    def test_near_exact_value(self):
        q = Question(SimpleNamespace(signature="decode", reference=True, slots=4), 0)
        limit = 2**-12
        plain = np.array([1.], "f4")
        q.compare("scores", plain, plain + limit)
        row, = distances(q, "scores", np.array([1. + limit / 64]), limit)
        self.assertTrue(row["passed"])
        self.assertGreater(row["graph_to_64"], FACTOR * row["width"])
        row, = distances(q, "scores", plain.astype("f8"), limit)
        self.assertFalse(row["passed"])
        self.assertIn("rounding", row["reason"])

    def test_control_noise_alone_proves_nothing(self):
        program = SimpleNamespace(reference=True, signature="decode", slots=4)
        q, wrong = Question(program, 0), Question(program, 0, wrong=True)
        for question in (q, wrong):
            question.compare("scores", np.array([1.], "f4"), np.array([1.001], "f4"))
        check = SimpleNamespace(questions=[q], wrong=wrong, size=1)
        config = SimpleNamespace(layers=0, conv_length=0)
        numbers = SimpleNamespace(original=SimpleNamespace(config=config))
        values = np.ones((DRAWS + 1, 1, 1))
        values[1] += .0003
        result = judge(check, LIMIT, numbers, iter([values]), [0])
        self.assertIsNone(result.fault)
        self.assertFalse(result.control)
        self.assertTrue(result.bent[0]["passed"])
        values[1] = np.inf
        result = judge(check, LIMIT, numbers, iter([values]), [0])
        self.assertIsNotNone(result.fault)


class VeryLowScores(unittest.TestCase):
    def test_limit_below_the_digits(self):
        """Phi-2 has scores down to -134,000. Two right graphs agree far better than that promises, and the planted fault has to count."""
        def limit(gap, bent, digits):
            stand_in = SimpleNamespace(questions=[SimpleNamespace(gaps={"scores": gap})], wrong=SimpleNamespace(gaps={"scores": bent}), _digits=lambda: digits)
            return check_logits.Comparison._limit(stand_in)[0]

        self.assertEqual(limit(2.7e-4, 4.7e-3, 8e-3), 4.7e-3 / 2)
        self.assertEqual(limit(2.4e-3, 4.7e-3, 8e-3), 8e-3)  # they do not agree well enough to lower it
        self.assertEqual(limit(2.7e-4, 9e-3, 8e-3), 8e-3)  # the fault is noticed as it is
        self.assertEqual(limit(1e-7, 1.5e-6, 1e-9), check_logits.LIMIT)  # no more than rounding
