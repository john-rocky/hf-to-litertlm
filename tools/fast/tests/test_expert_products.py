"""Check text-rounded expert tables against a small checkpoint and deliberately damaged copies."""
import re
import tempfile
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import by_inputs, check_expert_weights, check_original, check_products, check_rounding, check_texts, decoder, expert_inputs, metadata, pack, read_hf, read_lm
from fast.check_file import File, tables
from fast.check_run import look_up
from fast.check_text import ordinary_tokens
from fast.reference import ACTIVATIONS, before_a_text, decoder as decode
from tests.test_expert_checks import Array, CONTEXT, FORM, H, N, PARTS, byte_tokenizer
from tests.test_expert_weights import KIND, cli
from tests.test_original import LAYERS, tensors, write_original


def checkpoint(folder):
    rng = np.random.default_rng(123)
    data = tensors(KIND)
    # Some columns carry much more of the input than others. A reversed calibration sees different products.
    embed = rng.normal(size=(259, 6)) @ rng.normal(size=(6, H))
    embed[:, H // 2:] *= .08
    embed[:, 0] = 5
    data["model.embed_tokens.weight"] = (embed * .1).astype("f4")
    data["lm_head.weight"] = rng.normal(0, .06, (259, H)).astype("f4")
    for name, x in data.items():
        if name.endswith(("out_proj.weight", "o_proj.weight", "down_proj.weight")):
            x *= .02
    for i in range(LAYERS):
        p = f"model.layers.{i}.mlp."
        router = data[p + "gate.weight"]
        router[:, 0] = -2
        router[:2, 0] = [2, 1]
        for part, shape in (("gate_up", (N, H * 2, H)), ("down", (N, H, H))):
            bank = rng.normal(0, .025, shape).astype("f4")
            bank[2] = 0
            bank[4] = bank[3]
            bank[5, 0] = bank[5, 1] * 1.001
            bank[6, :, 3:] = 0
            bank[7, 0, 4] = 2
            data[p + "experts." + part + "_proj"] = bank
    write_original(folder, KIND, data, vocab_size=259, moe_intermediate_size=H)
    byte_tokenizer(folder / "tokenizer.json")
    path = folder / "plain.litertlm"
    made = cli("model", folder, path, "--rounding", "plain", "--bits", 4, "--scales", 32, "--context", CONTEXT, "--threads", 2, "--no-test", "--no-gpu")
    if made.returncode:
        raise AssertionError(made.stdout + made.stderr)
    return path, read_hf.read_model(folder, CONTEXT)


def calibration(author, tokens):
    """Collect statistics on the original path, independently of the product check."""
    c, weights = author.config, author.weights
    sums = {}

    def experts(prefix, x):
        x = x.astype("f4")
        scores = x @ weight(prefix + "router").numbers.T
        order = np.argsort(-scores, kind="stable")[:, :c.mixture.chosen]
        prob = np.exp(scores - scores.max(1, keepdims=True))
        taken = np.take_along_axis(prob, order, axis=1)
        shares = taken / taken.sum(1, keepdims=True)
        result = np.zeros_like(x)
        for e in range(N):
            rows, places = np.nonzero(order == e)
            z = x[rows]
            gate, up, down = [weights[prefix + part].expert(e) for part in PARTS]
            hidden = ACTIVATIONS[c.activation](z @ gate.T) * (z @ up.T)
            result[rows] += (hidden @ down.T) * shares[rows, places, None]
            front, behind = expert_inputs.statistics(x, x.T @ x, gate, up, c.activation, rows, shares[rows, places])
            sums[prefix + "gate", e] = sums[prefix + "up", e] = front
            sums[prefix + "down", e] = behind
        return result

    def weight(name):
        if name.endswith(".moe"):
            return lambda x: experts(name[:-3] + "expert_", x)
        if name in author.vectors:
            return np.frombuffer(author.vectors[name].codes(0, 1), "<f4")
        return check_texts.Held(weights[name].rows(0, weights[name].shape[0]))

    n, places = len(tokens), np.arange(len(tokens))
    empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")
    steps = decode(c, weight, weight("embed").numbers[tokens], places, places, np.tri(n, dtype="?"), lambda i, q: empty.copy(),
                   lambda i: empty.copy(), history=before_a_text(c))
    for _ in steps:
        pass
    return sums


def rounded(x, h, block):
    inputs = by_inputs.Inputs(h, block, .1)
    with patch.object(by_inputs, "ROWS", H):
        codes, scales = by_inputs.round_rows(x, inputs)
    scales = np.maximum(scales, 2.**-14).astype("<f2")
    if not block:
        w = x[:, inputs.order].T[:, None]
        chosen, _ = by_inputs.try_scales(w, np.zeros_like(w), inputs.root, scales.T.astype("f4"), step=32)
        codes[:, inputs.order] = chosen[:, 0].T
    return (codes[:, ::2] & 15) | (codes[:, 1::2] << 4), scales


def fitted(path, plain, author, sums, block):
    matrices = read_lm.read(plain).matrices
    matrices.update(author.vectors)
    for i in author.config.expert_layers:
        matrices[f"{i}.expert_router"].inside = False
    c = replace(author.config, mixture=replace(author.config.mixture, bits=4, block=block), prefill_input="tokens")
    for layer in c.expert_layers:
        for part in PARTS:
            name = f"{layer}.expert_{part}"
            bank = author.weights[name]
            pairs = [rounded(bank.expert(e), sums[name, e], block) for e in range(N)]
            for kind, bits, arrays in zip(("codes", "scales"), (4, 16), zip(*pairs)):
                data = np.stack(arrays, 1)
                shape = (H, N, 1, H if bits == 4 else data.shape[-1])
                matrices[name + "_" + kind] = Array(data.reshape(H * N, -1), path, bits, shape)
    graph = decoder.write_graph(c, FORM, lengths=(64, 16, 1))
    sections = metadata.describe(path.parent, c)[0]
    pack.write_file(path, graph, matrices, sections, items={"model_type": "tf_lite_prefill_decode", "model_rounding": "text"})
    return path


def damage(path, source, fault, author, sums):
    matrices = read_lm.read(source).matrices
    data = bytearray(source.read_bytes())

    def pair(part, layer=0):
        for kind, dtype in (("codes", "i1"), ("scales", "<f2")):
            matrix = matrices[f"{layer}.expert_{part}_{kind}"]
            size = int(np.prod(matrix.shape)) // (2 if kind == "codes" else 1)
            yield np.frombuffer(data, dtype, size, matrix.at).reshape(H, N, -1)

    codes, scales = pair("gate")
    if fault in ("one table", "all tables"):
        for part in PARTS if fault == "all tables" else ("up",):
            for a in pair(part):
                a[:, [0, 1]] = a[:, [1, 0]]
    elif fault == "rows":
        for a in pair("down"):
            a[[3, 4], 0] = a[[4, 3], 0]
    elif fault == "gate and up":
        for a, b in zip(pair("gate"), pair("up")):
            a[:], b[:] = b.copy(), a.copy()
    elif fault == "layer":
        for part in PARTS:
            for a, b in zip(pair(part), pair(part, 1)):
                a[:] = b
    elif fault == "other scale":
        row = scales[:, 0, 0]
        row[row.argmin()] = row.max()
    elif fault == "twice":
        scales[3, 1, 0] *= 2
    elif fault == "shift":
        row = codes[5, 0]
        row[:] = (row << 4) | (np.roll(row.view("u1"), 1) >> 4)
    elif fault == "zero":
        for part in PARTS:
            next(pair(part))[:, 5] = 0
    elif fault == "reversed":
        for part in PARTS:
            name = "0.expert_" + part
            x, h = author.weights[name].expert(0), sums[name, 0]
            q, s = pair(part)
            q[:, 0], s[:, 0] = rounded(x, h[::-1, ::-1], 32 if s.shape[-1] > 1 else 0)
    else:
        raise AssertionError(fault)
    path.write_bytes(data)
    return path


class ExpertProducts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.plain, cls.author = checkpoint(cls.folder)
        cls.chat = metadata.describe(cls.folder, cls.author.config)[2]
        cls.sums = calibration(cls.author, ordinary_tokens(File(cls.plain), check_products.TOKENS))
        cls.files = {b: fitted(cls.folder / f"right{b}.litertlm", cls.plain, cls.author, cls.sums, b) for b in (32, 0)}

    def test_plain_sentences(self):
        # The sentences for this checkpoint with the released CPU runtime.
        expected = {
            "weights": "every number of the original is in the file, in its place: 45 matrices with 605,568 numbers, none further off than 0.501 steps of its"
                       " scale, but for 0.74% that a scale of 4 bits cuts off, including 12 expert tables (allowed: 0.501 scale steps, plain rounding error "
                       "with its allowance for clipped or coarse blocks, and 16-bit scales of at least 2^-14); 23 vectors are the same to the last bit",
            "kernels": "8 kinds of operators tell a GPU what their bodies compute on a CPU, largest difference 2.8e-06",
            "logits": "prompt graphs of 64, 16 tokens from the start and behind others, single tokens up to the last slot 111: largest difference 3.4e-06, a"
                       " fault begins at 0.0001",
            "control": "the test must notice a wrong copy: with every second row of one matrix 1 % too large (layer 1, behind the attention) the largest difference is 1.4e-04, and the test "
                       "refuses that",
            "limits": "no operator of the new file goes to a kernel that hides slots with a number",
            "prompts": "the released runtime matched 4 of 4 normalized prompts. The second question with default settings fit. Compatible prefixes in 9 attempted "
                       "thought cases. This check rendered prompts. No thought was generated or removed.",
            "agreement": "stripped next-token text agrees with the original at 37 of 40 places of an English text",
            "sums": "the original gets 0 of 120 short sums right, the file lost 0 and won 0. Fewer than 30 right in the original, too few to judge the file",
            "answers": "0 of 3 small tasks are right on a CPU; no prompt was found that makes the runtime call prefill_64 on a CPU, so this line does not "
                       "speak for it; 4 left out, because the file has no room for them; no fault by itself, look whether the original does better: 'The "
                       "capital of France is' gives '>wu8�u8�'; 'One, two, three, four, five, six,' gives '�u8ϐ�7�'; 'The opposite of hot is' gives '>wu8ϐ�7'",
        }
        lines = dict(check_original.checks(self.plain, self.chat, self.author, 1))
        self.assertEqual(list(lines), list(expected))
        # The last digits of a difference, and what a model of random numbers says, are not the same on every processor.
        steady = lambda name, text: text.split(" gives '")[0] if name == "answers" else re.sub(r"\d\.\de-\d\d", "#", text)
        for name, line in lines.items():
            self.assertTrue(line.passed, line)
            self.assertEqual(steady(name, line.sentence), steady(name, expected[name]))

    def test_right_files_and_threads(self):
        for block, path in self.files.items():
            with self.subTest(block=block):
                lines = dict(check_original.checks(path, self.chat, self.author, 1, by_text=True))
                self.assertEqual(list(lines), "weights kernels logits control limits prompts agreement products texts sums answers".split())
                for name, line in lines.items():
                    self.assertTrue(line.passed, (name, line))
                rows = lines["weights"].details["expert_rows"]
                self.assertEqual(set(rows), set(PARTS))
                for part in PARTS:
                    stats = rows[part]
                    self.assertLessEqual(stats["mean"], stats["p99_99"])
                    self.assertLessEqual(stats["p99_99"], stats["max"])
                self.assertGreater(sum(part["looked_at"] for part in rows.values()), 0)
                self.assertGreater(lines["texts"].details["texts"], 1)
                for i in range(LAYERS):
                    found = lines["products"].details["experts"][f"{i}.experts"]
                    self.assertEqual((found["reached"], found["total"]), (2, N))
                    self.assertLess(found["times_plain"], .5)
                self.assertEqual(lines, dict(check_original.checks(path, self.chat, self.author, 4, by_text=True)))
                self.assertFalse(check_rounding.compare_with_original(File(path), self.folder, 1, by_text=False).passed)

    def test_weights_detect_the_damage(self):
        for fault in ("one table", "all tables", "rows", "gate and up", "layer", "other scale", "twice", "shift", "zero"):
            with self.subTest(fault=fault):
                path = damage(self.folder / "wrong.litertlm", self.files[32], fault, self.author, self.sums)
                line = check_rounding.compare_with_original(File(path), self.folder, 4)
                self.assertFalse(line.passed, line)
                self.assertIn("expert", line.sentence)

    def test_only_products_detect_reversed_inputs(self):
        path = damage(self.folder / "wrong.litertlm", self.files[0], "reversed", self.author, self.sums)
        lines = dict(check_original.checks(path, self.chat, self.author, 4, by_text=True))
        self.assertEqual([name for name, line in lines.items() if not line.passed], ["products"], lines)
        self.assertIn("experts of layer 0", lines["products"].sentence)

    def test_each_reader_uses_its_own_router_once_for_all_texts(self):
        # Give the file different choices. Products must still use the original choices.
        source = self.files[0]
        data = bytearray(source.read_bytes())
        at = read_lm.read(source).matrices["0.expert_router"].at
        router = np.frombuffer(data, "i1", N * H, at).reshape(N, H)
        router[[0, 1, 2, 3]] = router[[2, 3, 0, 1]]
        path = self.folder / "router.litertlm"
        path.write_bytes(data)
        file = File(path)
        products = check_products.Products(file, self.author)
        collected = []
        table = products.tables[0]["gate"]
        read = table.floats

        def observe(e):
            collected.append(e)
            return read(e)

        texts = [ordinary_tokens(file, n) for n in (25, 30, 50)]
        embed = tables(file)[0]
        with patch.object(table, "floats", observe), ThreadPoolExecutor(4) as pool:
            products.read(4)
            self.assertCountEqual(collected, range(N))
            np.testing.assert_array_equal(np.flatnonzero(products.reached["0.experts"]), [0, 1])
            collected.clear()
            check_texts.chances(self.author, lambda name: products.rows(name, 0, self.author.weights[name].shape[0]),
                                lambda tokens: look_up(embed, np.array(tokens)), texts, pool, lambda _: None, products)
            self.assertCountEqual(collected, [2, 3])


class CloseRows(unittest.TestCase):
    def compare(self, other, step):
        # The error stays below both limits. Only the comparison with another row can find the exchange.
        x = np.full((2, 8, H), 7, "<f2")
        x[other][:16 // step**2] -= step
        y = x.astype("i1")
        y[0, 0, :16 // step**2] -= step
        table = check_expert_weights.Table.__new__(check_expert_weights.Table)
        table.codes = ((y[:, :, ::2] & 15) | (y[:, :, 1::2] << 4)).transpose(1, 0, 2)
        table.scales = np.ones((8, 2, 1), "<f2")
        table.width, table.block, table.bits = H, H, 4
        readings = {e: check_expert_weights.CheckpointMatrix("source", x[e].nbytes * e, "F16", 8, H) for e in range(2)}
        with ThreadPoolExecutor(2) as pool:
            files = {"source": BytesIO(x.tobytes())}
            _, wrong = check_expert_weights._text_part(SimpleNamespace(map=None), files, readings, "up", [("decode", 0, table)], pool, 2, defaultdict(list))
        return wrong

    def test_a_doubled_scale_hidden_in_a_long_row(self):
        x = np.ones((8, 2048), "f4")
        x[:, ::32] = 7
        table = check_expert_weights.Table.__new__(check_expert_weights.Table)
        table.codes = ((x[:, ::2].astype("i1") & 15) | (x[:, 1::2].astype("i1") << 4))[:, None]
        table.scales = np.ones((8, 1, 64), "<f2")
        table.scales[0, 0, 4] = 2
        table.width, table.block, table.bits = 2048, 32, 4
        fault, ratios, _ = check_expert_weights._text_matrix(x, table, 0)
        self.assertLess(ratios.max(), check_expert_weights.LOOK)
        self.assertIn("row 0, block 4", fault)

    def test_a_close_exchange(self):
        self.assertIn("nearer to row 1", self.compare((0, 1), 2)[0])
        self.assertIn("nearer to expert 1", self.compare((1, 0), 2)[0])
        self.assertFalse(self.compare((1, 0), 1))


if __name__ == "__main__":
    unittest.main()
