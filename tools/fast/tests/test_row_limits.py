"""One input direction dominates. The large weights of row 5 see almost none of it."""
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from fast import by_inputs, check_expert_weights, check_rounding, expert_inputs, row_limits
from fast.check_file import Matrix
from fast.check_limits import CUT_METAL, HIDE_OTHERS, LIMIT, METAL, NEAR, OTHERS, compare_limits
from tests.test_text_rounding import Given


def stored(codes, scales, block):
    m = Matrix.__new__(Matrix)
    m.bits, m.block, m.bias = 4, block, None
    m.rows, m.columns = len(codes), 2 * codes.shape[1]
    m.codes, m.raw_scales, m.scales = codes, scales, scales.astype("f4")
    return m


def compare(parts, matrix):
    originals = [(name, check_rounding.Tensor(w, "F32", w.shape, 1), None) for name, w in parts.items()]
    return check_rounding._compare("decode", originals, [matrix], SimpleNamespace(map=map), True)[:2]


def scores(*faults):
    """Limits with these faults of a prompt: (path, limit, text, token, its score, the difference that it makes)."""
    found = {}
    for path, limit, text, token, score, *difference in faults:
        fault = dict(path=path, part="prompt", layer=0, limit=limit, text=text, token=token, lowest_score=score)
        found[path, "prompt", text, 0, token] = fault | (dict(difference=difference[0]) if difference else {})
    return SimpleNamespace(lowest={(OTHERS, "prompt"): -11000.}, faults=found)


class SameFaults(unittest.TestCase):
    def test_rounding_at_the_limit(self):
        old = OTHERS, HIDE_OTHERS, "vocabulary", 5, -11000.
        for new, passed in (((*old[:3], 9, HIDE_OTHERS + NEAR - .1), True), ((*old[:3], 9, HIDE_OTHERS + NEAR - 2), False),
                            ((METAL, CUT_METAL, "vocabulary", 9, CUT_METAL - .1), False),
                            ((*old[:2], "ordinary", 9, -9990., 1.2 * LIMIT), True), ((*old[:2], "ordinary", 9, -9990., 3 * LIMIT), False)):
            with self.subTest(new=new):
                self.assertIs(compare_limits(scores(old), scores(old, new)).passed, passed)
                self.assertFalse(compare_limits(scores(), scores(new)).passed)
        cut = METAL, CUT_METAL, "vocabulary"
        self.assertTrue(compare_limits(scores((*cut, 5, -9500.)), scores((*cut, 5, -9500.), (*cut, 9, CUT_METAL - .1))).passed)


class Limits(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(42)
        self.x = random.normal(size=(64, 128)).astype("f4") * 1e-4
        self.x[:, 0] *= 100000
        self.h = self.x.T @ self.x
        w = self.w = random.uniform(-1, 1, (64, 128)).astype("f4")
        w[:, 0] = 1
        w[5] = 0
        w[5, :2] = .049, .875
        w[5, 2:32] = .784

    def before(self, block):
        q, s = by_inputs.search_rows(self.w, by_inputs.Inputs(self.h, block, .1))
        return stored(row_limits.pack(q), s.astype("f2" if block else "f4"), block)

    def verify(self, before, after):
        part = {"q": self.w}
        self.assertIn("1 of 64 rows", compare(part, before)[0])
        fault, worst = compare(part, after)
        self.assertIsNone(fault)
        self.assertLessEqual(worst, .9 * check_rounding.FURTHER)
        other = np.arange(len(self.w)) != 5
        for key in ("codes", "raw_scales"):
            self.assertEqual(getattr(before, key)[other].tobytes(), getattr(after, key)[other].tobytes())
        target = self.w[5:6]
        plain, _ = check_rounding.plain(target, after.block)
        loss = lambda y: np.square((y - target) @ self.x.T).sum()
        self.assertLessEqual(loss(after.floats(5, 6)), loss(plain))

    def test_row_and_blocks(self):
        for block in (0, 32):
            with self.subTest(block=block):
                inputs = by_inputs.Inputs(self.h, block, .1)
                result = by_inputs.round_matrix(Given(self.w), inputs, SimpleNamespace(map=map), batch=17)
                self.verify(self.before(block), stored(*result, block))

    def test_joined(self):
        good = self.w[:5]
        for names in ("q k v", "gate up"):
            parts = dict.fromkeys(names.split(), good)
            parts[names.split()[1]] = self.w
            taken = []
            group = by_inputs.round_group(list(map(Given, parts.values())), by_inputs.Inputs(self.h, 0, .1), SimpleNamespace(map=map), taken=taken)
            codes, scales, _ = zip(*group)
            self.assertEqual(taken, [int(w is self.w) for w in parts.values()])
            self.verify(self.before(0), stored(codes[1], scales[1], 0))
            joined = stored(np.concatenate(codes), np.concatenate(scales), 0)
            self.assertIsNone(compare(parts, joined)[0])
            joined.codes[10] = self.before(0).codes[5]
            joined.scales[10] = self.before(0).scales[5]
            self.assertIn(names.split()[1] + " is not", compare(parts, joined)[0])

    def test_one_run_above_the_mean(self):
        self.w[5, 2:32] = .525
        before = self.before(0)
        fault, worst = compare({"q": self.w}, before)
        self.assertIsNone(fault)
        self.assertGreater(worst, check_rounding.WHOLE)
        q, s = by_inputs.round_matrix(Given(self.w), by_inputs.Inputs(self.h, 0, .1), SimpleNamespace(map=map), batch=3)
        self.assertEqual((q.tobytes(), s.tobytes()), (before.codes.tobytes(), before.raw_scales.tobytes()))

    def test_matrix_mean(self):
        self.w[:32] = self.w[5].copy()
        self.w[:32, 2:32] = .525
        before = self.before(0)
        self.assertIn("in the mean", compare({"q": self.w}, before)[0])
        results = []
        for batch in (16, 64):
            inputs = by_inputs.Inputs(self.h, 0, .1)
            q, s = by_inputs.round_matrix(Given(self.w), inputs, SimpleNamespace(map=map), batch=batch)
            self.assertIsNone(compare({"q": self.w}, stored(q, s, 0))[0])
            self.assertTrue(0 < np.count_nonzero((q != before.codes.view("u1")).any(1)) < 32)
            results.append((q.tobytes(), s.tobytes()))
        self.assertEqual(*results)

    def test_expert(self):
        self.w[5, 32:] = .875
        inputs = expert_inputs.factor(self.h, 0)
        q, s = by_inputs.search_rows(self.w, inputs)
        t = check_expert_weights.Table.__new__(check_expert_weights.Table)
        t.width = t.block = self.w.shape[1]
        t.codes, t.scales, t.bits = row_limits.pack(q)[:, None], s[:, None], 4
        self.assertIn("far off", check_expert_weights._text_matrix(self.w, t, 0)[0])
        taken = []
        codes, scales = expert_inputs.pack(self.w, inputs, "up", 0, taken=taken)
        self.assertEqual(taken, [1])
        t.codes, t.scales = codes[:, None], scales[:, None]
        self.assertIsNone(check_expert_weights._text_matrix(self.w, t, 0)[0])

    @unittest.skipUnless(find_spec("torch"), "needs PyTorch")
    def test_tensors(self):
        import torch
        from fast import tensor_rounding

        for block in (0, 32):
            inputs = tensor_rounding.Inputs(torch.from_numpy(self.h), block, .1)
            w = torch.from_numpy(self.w)
            q, s = tensor_rounding.search_rows(w, inputs)
            before = stored(row_limits.pack(q.numpy()), s.numpy().astype("f2" if block else "f4"), block)
            self.verify(before, stored(*tensor_rounding.packed(w, inputs, "q"), block))

    @unittest.skipUnless(find_spec("torch"), "needs PyTorch")
    def test_joined_experts(self):
        import torch
        from unittest.mock import patch
        from fast import tensor_experts

        self.w[5, 32:] = .875
        names = ["2.expert_" + part for part in expert_inputs.PARTS]
        bank = SimpleNamespace(each=self.w.shape, experts=2)
        mixture = SimpleNamespace(gate=True, experts=2, padded=2, inside=0)
        clean = self.w.copy()
        clean[5] = 0
        matrix = lambda name, e: torch.from_numpy(self.w if name == names[1] and e == 1 else clean)
        experts = SimpleNamespace(mixture=mixture, names=names, banks=[bank] * 3, x=None, layer=2, matrix=matrix)
        tables = {}
        saved = SimpleNamespace(taken={}, write=tables.__setitem__)
        h = torch.from_numpy(self.h)
        with patch.object(tensor_experts, "statistics", return_value=(h, h)):
            tensor_experts.rounded(experts, h, 0, {}, saved, 45, 2, False, lambda _: None)
        self.assertEqual(saved.taken, {"2.expert_up expert 1": 1})
        expected = expert_inputs.pack(self.w, expert_inputs.factor(self.h, 0), "up", 0)
        for suffix, values in zip(("_codes", "_scales"), expected):
            self.assertEqual(tables[names[1] + suffix][11].tobytes(), values[5].tobytes())

    def test_command_and_damaged_file(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fast import model
        from fast.check_file import File
        from fast.product_places import stored_by_place
        from tests.test_original import run_model, tensors, write_original

        weights = {k: v for k, v in tensors("llama").items() if "layers." not in k or "layers.0." in k}
        for name, w in weights.items():
            if name == "model.embed_tokens.weight":
                w[:, 0], w[:, 1:] = 1, w[:, 1:] * .0001
            elif w.ndim == 2:
                w.fill(0)
        q = weights["model.layers.0.self_attn.q_proj.weight"]
        q[:] = self.w[:, :64]
        weights["model.embed_tokens.weight"] = np.tile(weights["model.embed_tokens.weight"], (16, 1))
        head = weights["lm_head.weight"] = np.random.default_rng(42).uniform(-1, 1, (2048, 64)).astype("f4")
        head[:, 0] = 1
        pieces = [list(range(3, 103))] * 10
        with (tempfile.TemporaryDirectory() as place, patch.object(model, "text_pieces", return_value=pieces),
              patch.object(model, "check_template", return_value=("", True, None)), patch.object(model, "prove_graph", return_value=0)):
            folder = write_original(Path(place), "llama", weights, num_hidden_layers=1, vocab_size=2048)
            for tag, options in [("cpu", [])] + ([("tensor", ["--torch-cpu"])] if find_spec("torch") else []):
                path, report = folder / f"{tag}.litertlm", folder / f"{tag}.json"
                status, told = run_model(folder, path, "--threads", 1, "--context", 256, "--bits", 4, "--rounding", "text",
                                         "--scales", "row", "--output-bits", 4, "--device", "cpu", "--json", report, *options)
                self.assertEqual(status, 0, told)
                self.assertEqual(json.loads(report.read_text())["rows_taken_back"], 1, told)
                self.assertEqual(told.count("1 row for plain rounding (first in 0.q)"), 1, told)
                file = File(path)
                line = check_rounding.compare_with_original(file, folder, 1)
                self.assertTrue(line.passed, line.sentence)
                matrix, = stored_by_place(file.decoder, "decode")[1, 4]
                data = bytearray(file.bytes)
                codes = np.frombuffer(data, "u1", matrix.codes.size, matrix.codes.ctypes.data - file.bytes.ctypes.data).reshape(matrix.codes.shape)
                codes[1000] = codes[1001]
                damaged = folder / f"{tag}-wrong.litertlm"
                damaged.write_bytes(data)
                line = check_rounding.compare_with_original(File(damaged), folder, 1)
                self.assertFalse(line.passed)
                self.assertIn("1 of 2,048 rows", line.sentence)
