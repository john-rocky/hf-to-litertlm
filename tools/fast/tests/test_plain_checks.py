"""Check text rounding and finished files for experts with a single input projection."""
import hashlib
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import product
from unittest.mock import patch

import numpy as np

from fast import by_inputs, check_original, check_products, check_rounding, decoder, expert_inputs, forms, grouped_experts, metadata, model, pack, quantize, read_hf
from fast.check import tell_lines
from fast.check_agreement import next_scores
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File, Line
from fast.check_model import AgainstTheOriginal
from fast.check_text import ordinary_tokens
from fast.check_texts import Held
from fast.errors import Refused
from fast.expert_weights import Bank, Tables
from fast.grouped_experts import choice
from fast.mixtures import UngatedConfig
from fast.record import Mixture
from fast.text_inputs import Sum
from tests.test_expert_checks import FORM, ROLES, byte_tokenizer
from tests.test_original import Folder, write_original

N, K, F, H = 4, 2, 64, 64
MIX = Mixture(N, K, F, "sigmoid", bits=4, block=32, gate=False, bias=True, total=2.5)


def checkpoint(folder, m=MIX, alter=None):
    c = UngatedConfig(layers=2, hidden=H, heads=4, kv_heads=2, head_dim=16, ffn=96, vocab=259, cache=128, theta=1e4, norm_eps=1e-6,
                      expert_layers=(0, 1), mixture=m, prefill_input="tokens")
    rng = np.random.default_rng(312)
    roles = {role: key + ".weight" for key, role in ROLES.items()}
    roles.update(expert_up="mlp.experts.up_proj", expert_down="mlp.experts.down_proj", expert_bias="mlp.gate.e_score_correction_bias")
    names = dict(embed="model.embed_tokens.weight", norm="model.norm.weight", head="lm_head.weight")
    sizes = read_hf.shapes(c)
    data = {}
    for name, shape in sizes.items():
        layer, _, part = name.rpartition(".")
        if layer:
            names[name] = f"model.layers.{layer}." + roles[part]
        value = rng.normal(1 if part.endswith("norm") else 0, .04, shape)
        if part == "embed":
            value = rng.normal(size=(c.vocab, 6)) @ rng.normal(size=(6, H)) * .05
            value[:, H // 2:] *= .1
        if part == "expert_up":
            value[0, 0] *= .01
        if part == "expert_down":
            value *= .2
        if part == "expert_bias":
            value *= 3
        if alter:
            alter(name, value)
        data[names[name]] = value.astype("<f4")
    write_original(folder, "llama", data, vocab_size=c.vocab, num_hidden_layers=c.layers, num_experts=N, num_experts_per_tok=K, moe_intermediate_size=F,
                   mlp_hidden_act="relu2", norm_topk_prob=bool(m.total), routed_scaling_factor=m.total or 1.)
    byte_tokenizer(folder / "tokenizer.json")
    tensors = read_hf.read_tensors(folder)
    weights, vectors = {}, {}
    for name, key in names.items():
        path, dtype, shape, start = tensors[key]
        if len(shape) == 3:
            weights[name] = Bank(read_hf.Weight(path, key, dtype, shape[1:], start + e * data[key][e].nbytes) for e in range(N))
        elif len(shape) == 2 or name.endswith("expert_bias"):
            weights[name] = read_hf.Weight(path, key, dtype, (1, N) if len(shape) == 1 else shape, start)
        else:
            vectors[name] = read_hf.Vector(read_hf.Weight(path, key, dtype, shape, start))
    return read_hf.Original("llama", c, weights, vectors, [], folder)


def write(path, author, text, threads=1):
    c = author.config
    scales = "32" if c.mixture.block else "row"
    with ThreadPoolExecutor(threads) as pool:
        if text:
            pieces = np.random.default_rng(52).integers(3, 259, (8, 64))
            pieces[:, 0] = 1
            matrices = by_inputs.rounded_by_inputs(author, pieces, pool, path.parent, lambda _: None, scales, threads=threads)
        else:
            tables = Tables(c.mixture, pool, threads)
            dense = {k: v for k, v in author.weights.items() if not isinstance(v, Bank) and not k.endswith("expert_bias")}
            matrices = dict(quantize.rounded(dense, 4, pool, scales=scales))
            for name, w in author.weights.items():
                if isinstance(w, Bank):
                    matrices.update(tables.tables(name, w))
                elif name.endswith("expert_bias"):
                    matrices[name] = quantize.Kept(w)
        graph = decoder.write_graph(c, FORM, lengths=(64, 16, 1))
        sections, _, chat = metadata.describe(path.parent, c)
        items = {"model_type": "tf_lite_prefill_decode", "model_rounding": "text" if text else "plain"}
        pack.write_file(path, graph, matrices | author.vectors, sections, items=items, runtime=forms.EXPERT_RUNTIME)
    return chat


def lines(path, chat, author, text, threads):
    # The subprocess has no reader yet for this model type. Give the real graph checks the same Original here.
    def run(module, path, *args):
        output = StringIO()
        with redirect_stdout(output):
            tell_lines(lambda: AgainstTheOriginal(File(path), author, threads), alone=True)
        for line in output.getvalue().splitlines():
            if line.startswith("["):
                name, *fields = json.loads(line)
                yield name, Line(*fields)

    with patch.object(check_original, "run_lines", run):
        return dict(check_original.checks(path, chat, author, threads, text))


def apart(found):
    """The lines without the sizes of the control's differences, and these sizes. On an Apple M4 Max they can change a little with the number of threads."""
    line = found["control"]
    judge = [dict(j) for j in line.details["judge"]]
    sizes = [line.details["largest_difference"], *(j.pop(k) for j in judge for k in ("difference", "graph_to_64"))]
    details = {k: v for k, v in line.details.items() if k != "largest_difference"} | {"judge": judge}
    return found | {"control": line._replace(details=details)}, sizes


class Checks(Folder):
    def test_expert_errors(self):
        for block in (0, 32):
            author = checkpoint(self.folder, replace(MIX, block=block))
            errors = []
            for text in (False, True):
                path = self.folder / f"error{block}-{text}.litertlm"
                write(path, author, text)
                file = File(path)
                check = check_products.Products(file, author)
                next_scores(author, ordinary_tokens(file, 120), 1, check)
                errors.append([np.sqrt(check.sums[f"{i}.experts"][0].sum()) for i in author.config.expert_layers])
            for fitted, plain in zip(errors[1], errors[0]):
                self.assertLess(fitted, .75 * plain)

    def test_int8(self):
        author = checkpoint(self.folder, replace(MIX, bits=8))
        path = self.folder / "eight.litertlm"
        write(path, author, False)
        weights = check_rounding.compare_with_original(File(path), self.folder, 1)
        self.assertTrue(weights.passed, weights)

    def test_files(self):
        for block, bias, total in product((0, 32), (False, True), (0., 2.5)):
            m = replace(MIX, block=block, bias=bias, total=total)
            author = checkpoint(self.folder, m)
            for text in (False, True):
                with self.subTest(m=m, text=text):
                    path = self.folder / f"{block}-{bias}-{total}-{text}.litertlm"
                    chat = write(path, author, text)
                    file = File(path)
                    weights = check_rounding.compare_with_original(file, self.folder, 1)
                    self.assertTrue(weights.passed, weights)
                    self.assertEqual(weights.details["expert_matrices"], 4)
                    if text:
                        self.assertEqual(set(weights.details["expert_rows"]), {"up", "down"})
                    if bias != bool(block) or bool(total) != bias:
                        continue
                    checked = lines(path, chat, author, text, 1)
                    expected = "weights kernels logits control limits prompts agreement products " + ("texts " if text else "") + "sums answers"
                    self.assertEqual(list(checked), expected.split(), checked)
                    for name, line in checked.items():
                        self.assertTrue(line.passed, (name, line))
                    self.assertGreaterEqual(checked["agreement"].details["places"], 30)
                    self.assertTrue(checked["answers"].details["tasks"])
                    if text:
                        self.assertGreater(checked["texts"].details["texts"], 1)
                        for result in checked["products"].details["experts"].values():
                            self.assertLess(result["times_plain"], .75**2)
                    other = path.with_suffix(".four.litertlm")
                    write(other, author, text, 4)
                    self.assertEqual(other.read_bytes(), path.read_bytes())
                    (one, sizes), (four, others) = apart(checked), apart(lines(other, chat, author, text, 4))
                    self.assertEqual(one, four)
                    np.testing.assert_allclose(sizes, others, rtol=1e-2)

    def test_weights(self):
        author = checkpoint(self.folder)
        for text in (True, False):
            path = self.folder / f"{text}.litertlm"
            write(path, author, text)
            file = File(path)
            banks = tables_by_layer(file.decoder, "decode")

            def view(x):
                offset = x.ctypes.data - file.bytes.ctypes.data
                return np.frombuffer(data, x.dtype, x.size, offset).reshape(x.shape)

            for fault in ("half", "exchanged scales", "bias", "up", "both", "row"):
                with self.subTest(text=text, fault=fault):
                    data = bytearray(file.bytes)
                    gate, up, down = (banks[0][part] for part in ("gate", "up", "down"))
                    g, u = view(gate.scales), view(up.scales)
                    if fault == "half":
                        g[2, 0, 1] /= 2
                    elif fault == "exchanged scales":
                        g[:], u[:] = u.copy(), g.copy()
                    elif fault == "bias":
                        view(up.bias)[:] = banks[1]["up"].bias
                    else:
                        arrays = [view(up.codes), g, u]
                        if fault == "both":
                            arrays += [view(down.codes), view(down.scales)]
                        for a in arrays:
                            if fault == "row":
                                a[4, 2] = a[3, 2]
                            else:
                                a[:, [1, 2]] = a[:, [2, 1]]
                    wrong = self.folder / "wrong.litertlm"
                    wrong.write_bytes(data)
                    line = check_rounding.compare_with_original(File(wrong), self.folder, 4)
                    self.assertFalse(line.passed, line)
                    self.assertIn("bias" if fault == "bias" else "expert up" if fault in ("half", "exchanged scales") else "expert", line.sentence)

    def test_products(self):
        # The two experts use opposite halves of the channels. Only the even channels of the second lie on the plain grid.
        def distinct(name, w):
            if name == "0.expert_up":
                w[1] = w[1, :1]
                w[1, ::2] *= .15
                w[2, 1::2] *= .15
                w[2] = np.rint(w[2] * 55).clip(-6, 6) / 64
                w[2, ::2, 0] = 7 / 64
                w[2, 1::2] *= .01
            if name == "0.expert_down":
                w[[0, 1, 3]] *= .05
                w[2] = np.round(w[2] * 256).clip(-5, 5)
                w[2, :, 1::2] += .42
                w[2, :, 1] = 7
                w[2] /= 256

        author = checkpoint(self.folder, replace(MIX, block=0), distinct)
        sums, down = [], expert_inputs.round_down

        def misplaced(job, measure=False):
            weight, place, block = job
            sums.append(place)
            if len(sums) == 3:
                job = weight, sums[1], block
            return down(job, measure)

        def products(tag):
            path = self.folder / f"{tag}.litertlm"
            write(path, author, True)
            file = File(path)
            weights = check_rounding.compare_with_original(file, self.folder, 1)
            self.assertTrue(weights.passed, weights)
            check = check_products.Products(file, author)
            next_scores(author, ordinary_tokens(file, 120), 1, check)
            return check.line()

        self.assertTrue(products("right").passed)
        with patch.object(expert_inputs, "round_down", misplaced):
            line = products("wrong")
        self.assertFalse(line.passed, line)
        self.assertEqual(line.details["worst"], "0.experts")


    def test_gated_file(self):
        from tests.test_expert_inputs import checkpoint as gated, ordered
        from tests.test_original import run_model

        gated(self.folder, alter=ordered)
        pieces = np.random.default_rng(117).integers(3, 98, (9, 256))[:2, :32]
        pieces[:, 0] = 1
        path = self.folder / "gated.litertlm"
        # The digest of the Python sources is left out, so that the bytes stay the same. The first two pages hold the notes and the chat template, which can grow.
        with patch.object(model, "of_a_model", return_value={}), patch.object(model, "text_pieces", return_value=pieces.tolist()):
            status, told = run_model(self.folder, path, "--context", 256, "--threads", 1, "--bits", 4, "--rounding", "text", "--scales", 32, "--form", "gate.one_row", "--prompt-lengths", "128,64,16")
        self.assertEqual(status, 0, told)
        self.assertEqual(hashlib.sha256(path.read_bytes()[32768:]).hexdigest(), "b3548fc1c71c6667b082bdfe21b461cda76f5c91122724818e8ca5fa2d2d8542")
        file = File(path)
        self.assertEqual(check_rounding.compare_with_original(file, self.folder, 1).sentence,
                         "45 matrices with 392,192 numbers have the rows of the original in their places; those that a text rounded have up to 2.6 times the squared "
                         "error of plain rounding, including 12 expert tables with 16-bit scales of at least 2^-14; 23 vectors are the same to the last bit")
        check = check_products.Products(file, read_hf.read_model(self.folder))
        check.read(1)
        self.assertEqual(check.line().sentence,
                         "with the inputs of random tokens the products of 45 matrices are at most 1.0 times as far off (squared) as with plain rounding; "
                         "the text helped the matrices 'o' least: at least half of them are 0.71 times as far off or more; "
                         "each of the 32 experts answered at least 32 inputs of its layer")


def independently(pieces, router, bias, total, up, down):
    """One token at a time, in double precision, including clipping and the sample for down."""
    common, prior = np.zeros((H, H)), np.zeros((N, F, F))
    own, behind = np.zeros((N, H, H)), np.zeros_like(prior)
    mass, counts = np.zeros(N), np.zeros(N)
    indices, shares, answers = [], [], []
    n = pieces.size // H
    sample = set(np.linspace(0, n - 1, min(n, 2048), dtype=int))
    for piece in pieces.astype("f8"):
        sizes = np.sqrt(np.square(piece).mean(1))
        median = np.median(sizes)
        for i, x in enumerate(piece):
            scale = 32 * (median / sizes[i])**2 if i == 0 else min(1, 3 * median / sizes[i])**2
            common += scale * np.outer(x, x)
            p = 1 / (1 + np.exp(-(router @ x)))
            best = sorted(range(N), key=lambda e: -(p[e] + bias[e]))[:K]
            part = p[best]
            if total:
                part *= total / sum(part)
            hidden = np.maximum(up @ x, 0)**2
            if len(answers) in sample:
                for e in range(N):
                    prior[e] += np.outer(hidden[e], hidden[e])
            y = np.zeros(H)
            for e, share in zip(best, part):
                y += share * (down[e] @ hidden[e])
                counts[e] += 1
                mass[e] += share**2
                own[e] += share**2 * np.outer(x, x)
                behind[e] += share**2 * np.outer(hidden[e], hidden[e])
            indices.append(best)
            shares.append(part)
            answers.append(y)

    def mix(e, a, b):
        if not counts[e]:
            return b
        return (counts[e] * a + 4096 * b * (a.trace() / b.trace())) / (mass[e] * (counts[e] + 4096))

    sums = [(mix(e, own[e], common), mix(e, behind[e], prior[e])) for e in range(N)]
    return indices, shares, answers, sums


class Inputs(Folder):
    def test_scales_before_rounding(self):
        w = np.linspace(-.004, .004, H, dtype="f4")[None]
        for block, silent in product((0, 32), (False, True)):
            h = np.zeros((H, H), "f4") if silent else np.eye(H, dtype="f4")
            inputs = expert_inputs.factor(h, block, True)
            codes, scales = expert_inputs.pack(w, inputs, "up", block, True)
            expected = [1024, 1136] if block else [1136 if silent else 1112]
            np.testing.assert_array_equal(scales.astype("f4") * 2**21, [expected])
            wide = np.stack(((codes << 4) >> 4, codes >> 4), -1).reshape(w.shape)
            steps = np.repeat(scales.astype("f4"), block or H, axis=1)
            np.testing.assert_array_equal(wide, np.rint(w / steps).clip(-8, 7))
            codes, scales = expert_inputs.pack(w / 4, inputs, "up", block, True)
            np.testing.assert_array_equal(scales, 2**-11)
            wide = np.stack(((codes << 4) >> 4, codes >> 4), -1).reshape(w.shape)
            np.testing.assert_array_equal(wide, np.rint(w * 512))
            with self.assertRaises(Refused):
                expert_inputs.pack(w * 1e8, inputs, "up", block, True)

    def test_order(self):
        author = checkpoint(self.folder)
        seen, read = [], read_hf.Weight.rows
        expected = []
        for name, bank in author.weights.items():
            if isinstance(bank, Bank):
                # The forward pass reads the matrices in checkpoint order, even if expert numbers run backwards.
                # Rounding starts with the busiest expert.
                bank.weights = bank.weights[::-1]
                bank.order.reverse()
                expected.extend([w.offset for w in reversed(bank.weights)] * 2)

        def record(weight, start, count):
            if ".experts." in weight.name:
                seen.append(weight.offset)
                self.assertEqual((start, count), (0, weight.shape[0]))
            return read(weight, start, count)

        with patch.object(read_hf.Weight, "rows", record):
            write(self.folder / "order.litertlm", author, True, 4)
        self.assertCountEqual(seen, expected)
        for bank in author.weights.values():
            if isinstance(bank, Bank):
                offsets = sorted(w.offset for w in bank.weights)
                reads = [offset for offset in seen if offset in offsets]
                self.assertEqual(reads[:len(offsets)], offsets)
                self.assertCountEqual(reads[len(offsets):], offsets)

    def test_sums_and_shares(self):
        pieces = np.random.default_rng(17).normal(size=(9, 240, H)).astype("f4")
        pieces[:, 0] = pieces[0, 0]
        pieces[:, 8] *= 12
        common = Sum(H)
        for piece in pieces:
            common.add(piece)
        x = pieces.reshape(-1, H)
        for total in (0., 2.5):
            m = replace(MIX, total=total)
            author = checkpoint(self.folder, m)
            router, bias, up, down = (author.weights["0.expert_" + part] for part in ("router", "bias", "up", "down"))
            router, bias = router.rows(0, N), bias.rows(0, 1)[0]
            u, d = (np.stack([bank.expert(e) for e in range(N)]).astype("f8") for bank in (up, down))
            ids, shares, answers, sums = independently(pieces, router, bias, total, u, d)
            scores = x.astype("f8") @ router.T
            order, actual = choice(scores, m, bias)
            np.testing.assert_array_equal(order, ids)
            np.testing.assert_allclose(actual, shares, atol=1e-12)
            layer = expert_inputs.Layer(author, 0, pieces, None)
            pending = [layer.ask(i, Held(router), piece) for i, piece in enumerate(pieces)]
            np.testing.assert_array_equal(layer.order, ids)
            np.testing.assert_allclose(layer.shares, shares, atol=1e-6)
            with ThreadPoolExecutor(4) as pool:
                layer.answer(pool, 4)
            np.testing.assert_allclose(np.concatenate([get() for get in pending]), answers, atol=2e-6, rtol=2e-5)
            for e in range(N):
                found = expert_inputs.statistics(x, common.whole(), None, up.expert(e), "relu2", *layer.selected[e])
                for got, expected in zip(found, sums[e]):
                    self.assertLess(np.linalg.norm(got - expected), 2e-6 * np.linalg.norm(expected))

    def test_bias_in_shares(self):
        scores = np.random.default_rng(15).normal(size=(21, N))
        bias = np.array([.3, .05, 0, .2])
        p = 1 / (1 + np.exp(-scores))
        ids = [sorted(range(N), key=lambda e: -(row[e] + bias[e]))[:K] for row in p]
        expected = [MIX.total * row[best] / sum(row[best]) for row, best in zip(p, ids)]

        def faulty(scores, m, bias, stored=False):
            order, _ = choice(scores, m, bias, stored)
            wrong = np.take_along_axis(1 / (1 + np.exp(-scores)) + bias, order, 1)
            return order, m.total * wrong / wrong.sum(1, keepdims=True)

        def check():
            order, shares = grouped_experts.choice(scores, MIX, bias)
            np.testing.assert_array_equal(order, ids)
            np.testing.assert_allclose(shares, expected, atol=1e-12)

        check()
        author = checkpoint(self.folder)
        path = self.folder / "bias.litertlm"
        write(path, author, False)
        with patch.object(grouped_experts, "choice", faulty), self.assertRaises(AssertionError):
            check()
        with patch.object(grouped_experts, "choice", faulty):
            logits, _ = AgainstTheOriginal(File(path), author, 1).run()
        self.assertFalse(logits.passed, logits)


if __name__ == "__main__":
    unittest.main()
