"""Small checkpoints with more experts than the passage can exercise."""
import json
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import copy
from dataclasses import replace
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from flatbuffers import flexbuffers

import tiny_file
from fast import by_inputs, check_experts, check_half, check_products, expert_inputs, model, read_hf, read_lm
from fast import check_original, check_rounding
from fast.check import test_report
from fast.check_agreement import next_scores
from fast.check_file import TYPE, File, Graph, Line
from fast.cache_layout import slots_first
from fast.check_logits import Program, Question, Text, ask
from fast.check_model import AgainstTheOriginal
from fast.check_original import checks, range_lines
from fast.check_product_range import Ranges
from fast.check_rounding import compare_with_original
from fast.errors import Refused
from fast.forms import pack_dense
from test_experts import Decoder
from test_nemotron_experts import make
from test_original import Folder, run_model, tensors, write_original


def write(folder, bits, *args):
    path = folder / f"model{bits}.litertlm"
    pieces = np.random.default_rng(42).integers(3, 128, (16, 128))
    pieces[:, 0] = 0
    with patch.object(model, "text_pieces", return_value=pieces.tolist()):
        code, log = run_model(folder, path, "--bits", bits, "--threads", 1, "--context", 256, *args)
    if code:
        raise AssertionError(log)
    return path, read_hf.read_model(folder, 256)


class EveryExpert(Folder):
    def test_rare(self):
        kind = "minicpm5_moe"
        weights = tensors(kind)
        rng = np.random.default_rng(5)
        for k, w in list(weights.items()):
            if k.endswith("mlp.gate.weight"):
                weights[k] = rng.normal(0, .1, (160, 64)).astype("f4")
            if k.endswith("e_score_correction_bias"):
                weights[k] = rng.normal(0, .1, 160).astype("f4")
            if ".experts.0." in k:
                for e in range(160):
                    weights[k.replace(".0.", f".{e}.")] = rng.normal(0, .1, w.shape).astype("f4")
        write_original(self.folder, kind, weights, n_routed_experts=160, num_experts_per_tok=16)
        path, author = write(self.folder, 4, "--rounding", "text", "--scales", "row")
        matrices = read_lm.read(path).matrices
        tokens = rng.integers(0, 128, 216).tolist()

        def read(source):
            products = check_products.Products(File(source), author)
            ranges = Ranges(author, products)
            scores = next_scores(author, tokens, 2, ranges)
            return products, ranges.line(), scores

        right, measured, scores = read(path)
        self.assertTrue(right.line().passed, right.line())
        alone = Ranges(author)
        np.testing.assert_array_equal(next_scores(author, tokens, 1, alone), scores)
        self.assertEqual(alone.line(), measured)
        chosen = check_products.Products(File(path), author)
        with patch.object(check_products, "additional", return_value=np.empty(0, dtype=int)):
            np.testing.assert_array_equal(next_scores(author, tokens, 1, chosen), scores)
        for name, count in chosen.reached.items():
            np.testing.assert_array_equal(right.reached[name], count)
            np.testing.assert_array_equal(right.sums[name], chosen.sums[name])
        counts = right.reached["2.experts"]
        expert = int(np.argsort(counts)[80])
        self.assertTrue(0 < counts[expert] < 32)
        for part, factor in (("down", .8), ("down", 1.15), ("up", .8), ("all", .8)):
            with self.subTest(part=part, factor=factor):
                data = bytearray(path.read_bytes())
                for layer in author.config.expert_layers if part == "all" else (2,):
                    role = "down" if part == "all" else part
                    matrix = matrices[f"{layer}.expert_{role}_scales"]
                    array = np.frombuffer(data, "<f2", int(np.prod(matrix.shape)), matrix.at).reshape(-1, 160)
                    array[:, right.reached[f"{layer}.experts"] < 32 if part == "all" else expert] *= factor
                wrong = self.folder / "wrong.litertlm"
                wrong.write_bytes(data)
                result = read(wrong)[0].line()
                self.assertFalse(result.passed, result)
                self.assertIn("expert " if part == "all" else f"expert {expert} of layer 2", result.sentence)
                self.assertIn("as long", result.sentence)
                self.assertIn(f"the numbers of its matrix {part.replace('all', 'down')} are", result.sentence)
        summary = right.line().details["expert_summary"]
        self.assertEqual(summary["judged"], 480)
        self.assertEqual([len(summary[key]) for key in ("ratio", "gain", "row")], [4, 5, 3])
        self.assertEqual(summary["rows_above"]["12"], 0)

    def test_never_chosen(self):
        weights = make(self.folder, "ME")
        config = json.loads((self.folder / "config.json").read_text())
        config.update(n_routed_experts=64, num_experts_per_tok=6)
        prefix = "backbone.layers.1.mixer."
        rng = np.random.default_rng(7)
        weights[prefix + "gate.weight"] = rng.normal(0, .05, (64, 64)).astype("f4")
        bias = weights[prefix + "gate.e_score_correction_bias"] = np.zeros(64, "f4")
        bias[13] = -2
        for e in range(8, 64):
            for part in ("up", "down"):
                name = f"{part}_proj.weight"
                shape = weights[prefix + "experts.0." + name].shape
                weights[prefix + f"experts.{e}." + name] = rng.normal(0, .045, shape).astype("f4")
        for changed in (False, True):
            if changed:
                weights[prefix + "experts.13.up_proj.weight"] *= .01
                weights[prefix + "experts.13.down_proj.weight"] *= 10000
            write_original(self.folder, "llama", weights)
            (self.folder / "config.json").write_text(json.dumps(config))
            path, author = write(self.folder, 8)
            p = check_products.Products(File(path), author, activation_only=True)
            next_scores(author, list(range(96)), 2, p)
            self.assertEqual(p.reached["1.experts"][13], 0)
            line = p.line()
            self.assertEqual(line.passed, not changed, line)
            if changed:
                self.assertIn("expert 13 of layer 1", line.sentence)
            else:
                path.unlink()

    def test_small_products(self):
        make(self.folder, "ME")
        for loss in (.0009, .001, .007, .01, .077):
            with self.subTest(loss=loss):
                ranges = Ranges(read_hf.read_model(self.folder))
                ranges.record("shared up", read=np.ones(1))
                ranges.losses["shared layer 1"] = [(loss**2, 1.)]
                ranges.coverage[1] = dict(total=192, reached=151, tried=121)
                line = ranges.line()
                self.assertEqual(line.passed, loss <= .01)
                if loss > .01:
                    self.assertIn("change by 7.7 %", line.sentence)
                    self.assertEqual(line.details["now"], "rebuild without --form products.fp16")
                warnings = [item for name, item in range_lines(line) if name == "look at"]
                self.assertEqual(len(warnings), int(.001 <= loss <= .01))
                if warnings:
                    self.assertIn("turn small products of the shared part of layer 1 into 0", warnings[0].sentence)
                    self.assertNotIn("turn small products", line.sentence)
                self.assertIn("41 of 192 experts were not chosen; these and 80 seldom chosen ones", line.sentence)

    def test_supplement(self):
        scores = np.zeros(48, "f4")
        scores[[0, 7, 40]] = [5, 6, 9]
        own = np.arange(2, 32)
        np.testing.assert_array_equal(check_products.additional(scores, own), [40, 0])
        np.testing.assert_array_equal(check_products.additional(scores[:8], [0, 1]), [7, 2, 3, 4, 5, 6])
        self.assertEqual(len(check_products.additional(scores, np.arange(32))), 0)

    def test_blocks_and_nearly_silent_expert(self):
        kind = "minicpm5_moe"
        weights = {}
        rng = np.random.default_rng(16)
        for k, w in tensors(kind).items():
            if ".layers." in k and ".layers.1." not in k:
                continue
            shape = tuple(128 if d == 64 or "experts." in k and d == 32 else d for d in w.shape)
            x = rng.normal(1. if w.ndim == 1 else 0., .05, shape).astype("f4")
            if ".experts.6.down_proj" in k:
                x *= 1e-10
            weights[k.replace(".layers.1.", ".layers.0.")] = x
        write_original(self.folder, kind, weights, hidden_size=128, moe_intermediate_size=128,
                       num_hidden_layers=1, first_k_dense_replace=0)
        for block in (32, 128):
            with self.subTest(block=block):
                path, author = write(self.folder, 4, "--rounding", "text", "--scales", block)
                p = check_products.Products(File(path), author)
                self.assertEqual(p.tables[0]["down"].block, block)
                p.read(1)
                line = p.line()
                self.assertTrue(line.passed, line)
                self.assertIn("each of the 8 experts answered at least 32 inputs", line.sentence)
                self.assertIn("random tokens", line.sentence)
                path.unlink()

    def test_text_rounding(self):
        for kind in ("nemotron_h", "qwen3_5_moe_text", "lfm2_moe"):
            with self.subTest(kind=kind):
                if kind == "nemotron_h":
                    make(self.folder, "ME")
                else:
                    write_original(self.folder, kind)
                path, author = write(self.folder, 4, "--rounding", "text", "--scales", 32)
                products = check_products.Products(File(path), author)
                products.read(1)
                line = products.line()
                self.assertTrue(line.passed, line)
                self.assertEqual(line.details["expert_summary"]["judged"], len(author.config.expert_layers) * 8)
                path.unlink()

    def test_activation_floor(self):
        counts = np.array([32, 96, 64])
        samples = np.array([[1.e-7, 0, 0], [1.e-9, 96., 64.]])
        activation = check_products.Activation()
        activation.record(1, np.zeros((2, 3)), samples, counts)
        line = activation.line()
        self.assertTrue(line.passed, line)
        self.assertAlmostEqual(line.details["activation_experts"][1]["error"], np.sqrt(1.e-7 / .0032))
        aggregate = np.array([[1., 0, 0], [32., 0, 0]])
        activation.record(1, aggregate, samples, counts)
        self.assertFalse(activation.line().passed)

    def test_ratio_without_gain_error(self):
        samples = check_products.Samples(4, 1, 2, 32)
        y = np.ones((32, 2))
        p = y + [.1, -.1]
        f = y + [.16, -.16]
        samples.record(0, y, p, f, y, np.ones((2, 1)) * .01)
        stats, why = samples.report([0])
        self.assertAlmostEqual(stats["ratio"]["value"], 2.56)
        self.assertAlmostEqual(stats["gain"]["value"], 1.)
        self.assertAlmostEqual(stats["row"]["value"], 2.56)
        self.assertIn("expert 0 of layer 4 has 2.56 times the squared error", why)

    def test_short_answers(self):
        """A fit shortens the answers, and a few loud inputs can shorten them more. Then the stored numbers show whether a scale is wrong."""
        y = np.ones((32, 4))
        p = y * np.where(np.arange(32) % 2, 1.1, .9)[:, None]
        for gain, length, passed in ((.95, 1., True), (.87, .97, True), (.87, .8, False), (1.13, 1.12, False), (.87, np.nan, False)):
            with self.subTest(gain=gain, length=length):
                samples = check_products.Samples(4, 1, 4, 32)
                samples.record(0, y, p, gain * y, y, np.full((4, 1), .3))
                asked = []
                stats, why = samples.report([3], lambda e: asked.append(e) or ("down", length))
                self.assertEqual(asked, [0] if abs(gain - 1) > .1 else [])
                self.assertEqual(why is None, passed, why)
                if not passed:
                    self.assertIn(f"expert 0 of layer 4 gives answers {gain:.2f} times as long as the original's (allowed: 0.90 to 1.10), "
                                  f"and the numbers of its matrix down are {length:.2f} times as long", why)
                # Without the numbers the answers alone decide.
                self.assertEqual(samples.report([3])[1] is None, abs(gain - 1) <= .1)

    def test_lost_rows(self):
        kind = "minicpm5_moe"
        weights = tensors(kind)
        for part in ("down", "gate", "up"):
            w = weights[f"model.layers.1.mlp.experts.1.{part}_proj.weight"]
            w[6] *= .0003
            w[7] *= .02
        write_original(self.folder, kind, weights)
        path, _ = write(self.folder, 4, "--rounding", "text", "--scales", "row")
        matrices = read_lm.read(path).matrices
        for part in ("down", "gate", "up"):
            matrix = matrices[f"1.expert_{part}_codes"]
            data = bytearray(path.read_bytes())
            codes = np.frombuffer(data, "i1", int(np.prod(matrix.shape)) // 2, matrix.at).reshape(64 if part == "down" else 32, 8, -1)
            for row in (6, 7):
                with self.subTest(part=part, row=row):
                    codes[row, 1] = 0
                    wrong = self.folder / "erased.litertlm"
                    wrong.write_bytes(data)
                    line = compare_with_original(File(wrong), self.folder, 1)
                    self.assertEqual(line.passed, row == 6, line)
                    if row == 7:
                        self.assertIn(f"expert 1 {part} of layer 1 has lost row 7", line.sentence)

    def test_one_number_is_reported(self):
        samples = check_products.Samples(4, 1, 128, 32)
        y = np.ones((32, 128))
        f = y.copy()
        f[:, 7] += .13
        samples.record(0, y, y + .01, f, y, np.full((128, 1), .001))
        stats, why = samples.report([1])
        self.assertIsNone(why)
        self.assertEqual(stats["row"]["index"], 7)
        self.assertAlmostEqual(stats["row"]["value"], 169.)
        self.assertEqual(check_products.summary([samples])["rows_above"], {"3": 1, "6": 1, "12": 1})

    def test_activation_limits(self):
        for layer, expert, passed in ((.0044, .0275, True), (.01, .05, True), (.0101, .02, False), (.002, .0501, False)):
            activation = check_products.Activation()
            activation.record(2, np.array([[layer**2], [1.]]), np.array([[expert**2], [1.]]), np.array([32]))
            line = activation.line()
            self.assertEqual(line.passed, passed, line)
            self.assertIn(f"{100 * layer:.2f} % for the routed experts of layer 2", line.sentence)
            self.assertIn(f"{100 * expert:.2f} % for expert 0 of layer 2", line.sentence)

    def expert_file(self, linked):
        sizes = tiny_file.SIZES | dict(layers=4, hidden=64, first=True, blocks=linked)
        m = tiny_file._Model(tiny_file._random_weights(sizes, 8, np.random.default_rng(0)))
        Decoder(m, sizes, None).build("decode")
        file = SimpleNamespace(map=m.serialize(), sections=[], blocks="", activation_note="fp32", half_products=False)
        file.decoder = Graph(file, None, "", 0, len(file.map))
        return file

    def test_expert_range(self):
        graph = self.expert_file(True).decoder
        sub = graph.subgraph("decode")
        op = next(o for o in sub.operators if check_experts.is_moe(graph, o))
        program = SimpleNamespace(graph=graph, sub=sub)
        values = np.full((1, 1, 64), 1000., "f4"), np.zeros((1, 1, 2), "f4"), np.array([[[0, 1]]], "i4")
        have = dict(zip(op.inputs[:3], values))
        np.testing.assert_array_equal(check_experts.compute(program, op, have, 1), 0.)
        program.check_range = check_half.finite_product
        with self.assertRaisesRegex(check_half.OutOfRange, "product in expert"):
            check_experts.compute(program, op, have, 1)

    def test_expert_scale_storage(self):
        for linked in (False, True):
            file = self.expert_file(linked)
            self.assertIsNone(check_half.fault(file))
            sub = file.decoder.subgraph("decode")
            for op in sub.operators:
                if check_experts.is_moe(file.decoder, op):
                    check_experts.constants(file.decoder, sub, op)
                    for i in op.inputs[4:9:2]:
                        tensor = sub.tensors[i]
                        buffer = file.decoder.model.buffers[tensor.buffer]
                        buffer.data = buffer.data.view("<f4").astype("<f2").view("u1")
                        tensor.type = TYPE.FLOAT16
                    check_experts.constants(file.decoder, sub, op)
            self.assertIsNone(check_half.fault(file))
            sub.tensors[sub.outputs[0]].type = TYPE.FLOAT16
            self.assertFalse(check_half.fault(file).passed)

    def test_failed_rounding(self):
        write_original(self.folder, "minicpm5_moe")
        original = read_hf.read_model(self.folder)
        waiting, readers = Event(), []
        permits, real_ahead = expert_inputs.LAYERS, by_inputs.ahead

        class Reading(by_inputs.Reading):
            def __iter__(self):
                readers.append(current_thread())
                for layer in range(permits + 1):
                    if not self.room.acquire(timeout=5):
                        raise TimeoutError("The failed worker kept its place.")
                    yield layer, "experts", ()

        def ahead(reader):
            with closing(real_ahead(reader)) as ready:
                for _ in range(permits):
                    yield next(ready)
                waiting.set()
                yield from ready

        def fail(*args):
            self.assertTrue(waiting.wait(5))
            raise OSError("disk full")

        with patch.object(by_inputs, "Reading", Reading), patch.object(by_inputs, "ahead", ahead), ThreadPoolExecutor(2) as pool:
            with patch.object(expert_inputs, "rounded", fail), self.assertRaisesRegex(OSError, "disk full"):
                by_inputs.rounded_by_inputs(original, [[1]], pool, self.folder, lambda _: None, threads=2)
        self.assertFalse(readers[0].is_alive())

    def test_cache_as_wide_as_a_head(self):
        weights = make(self.folder, "E*")
        settings = json.loads((self.folder / "config.json").read_text())
        for part in "qkvo":
            key = f"backbone.layers.1.mixer.{part}_proj.weight"
            weights[key] = np.tile(weights[key], (1, 8) if part == "o" else (8, 1))
        write_original(self.folder, "llama", weights)
        (self.folder / "config.json").write_text(json.dumps(settings | dict(head_dim=128)))
        path = self.folder / "wide.litertlm"
        code, log = run_model(self.folder, path, "--bits", 8, "--threads", 1, "--context", 128)
        self.assertEqual(code, 0, log)
        check = AgainstTheOriginal(File(path), read_hf.read_model(self.folder, 128), 1)
        for line in check.run():
            self.assertTrue(line.passed, line)
        with self.assertRaises(Refused):
            slots_first(np.zeros((1, 2, 128, 128)), 128, "unknown")
        program = check.programs[check.new]["decode"]
        run = program.run
        key = program.outputs["kv_cache_v_1"]

        def transposed(*args):
            out = run(*args)
            if key in out:
                out[key] = out[key].swapaxes(2, 3)
            return out

        with patch.object(program, "run", transposed):
            self.assertFalse(check.run()[0].passed)

    def test_rounded_range(self):
        weights = make(self.folder, "E*")
        config = self.folder / "config.json"
        before = config.read_bytes()
        weights["backbone.embeddings.weight"][:] = 1
        weights["backbone.layers.0.norm.weight"][:] = 32
        shared = "backbone.layers.0.mixer.shared_experts."
        # The positive terms round up, the negative ones to zero. The square overflows even though down ignores it.
        row = weights[shared + "up_proj.weight"][0]
        row[:32], row[32:], row[0] = .03, -.029, 7.5
        weights[shared + "down_proj.weight"][:, 0] = 0
        for key, w in weights.items():
            if ".0.mixer." in key and "proj.weight" in key and key != shared + "up_proj.weight":
                w *= .001
        write_original(self.folder, "llama", weights)
        config.write_bytes(before)
        original = read_hf.read_model(self.folder, 128)
        ranges = Ranges(original)
        next_scores(original, list(range(64)), 1, ranges)
        self.assertTrue(ranges.line().passed)
        for mixed in (False, True):
            path = self.folder / f"rounded{mixed}.litertlm"
            extra = ("--form", "products.fp16") if mixed else ()
            code, log = run_model(self.folder, path, "--bits", 8, "--threads", 1, "--context", 128, *extra)
            self.assertEqual(code, 0, log)
            if mixed:
                lines = dict(checks(path, None, original, 1))
                self.assertTrue(lines["weights"].passed, lines)
                self.assertFalse(lines["range"].passed)
                self.assertIn("shared down", lines["range"].sentence)
                self.assertIn("rebuild without --form products.fp16", lines["range"].sentence)
            else:
                for line in AgainstTheOriginal(File(path), original, 1).run():
                    self.assertTrue(line.passed, line)

    def test_range_excludes_control(self):
        program = SimpleNamespace(sub=SimpleNamespace(half_products={1}), graph=SimpleNamespace(file=SimpleNamespace(blocks="")))
        question = SimpleNamespace(wrong=False, program=program, values={0: np.ones(1)})
        product = SimpleNamespace(source=0, target=1, matrix=SimpleNamespace(label="weight:0.up"))
        check_half.check_product(question, product, np.array([65505.]))
        for source, target in ((1., 65520.), (65520., 1.), (1., np.nan)):
            question.values[0][:] = source
            question.wrong = False
            with self.assertRaises(check_half.OutOfRange):
                check_half.check_product(question, product, np.array([target]))
            question.wrong = True
            check_half.check_product(question, product, np.array([target]))

    def test_scale_floor_round_trip(self):
        kind = "minicpm5_moe"
        weights = tensors(kind)
        down = weights["model.layers.1.mlp.experts.1.down_proj.weight"]
        down[:] = 1e-10
        write_original(self.folder, kind, weights)
        path, _ = write(self.folder, 4, "--rounding", "text", "--scales", 32)
        line = compare_with_original(File(path), self.folder, 1)
        self.assertTrue(line.passed, line)

    def test_plain_lost_rows(self):
        kind = "minicpm5_moe"
        weights = tensors(kind)
        down = weights["model.layers.1.mlp.experts.1.down_proj.weight"]
        down.fill((.5 + 2**-11) * 2**-14)
        down[0] = -2**-15
        down[1:7] = .01
        write_original(self.folder, kind, weights)
        for bits in (4, 8):
            path, _ = write(self.folder, bits, "--rounding", "plain")
            self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)
            matrix = read_lm.read(path).matrices["1.expert_down_codes"]
            data = bytearray(path.read_bytes())
            codes = np.frombuffer(data, "i1", int(np.prod(matrix.shape)) * bits // 8, matrix.at).reshape(64, 8, -1)
            self.assertTrue(codes[7, 1].any())
            codes[7, 1] = 0
            path.write_bytes(data)
            with patch.object(check_rounding, "ROWS", 8):
                line = compare_with_original(File(path), self.folder, 1)
            self.assertFalse(line.passed, line)
            self.assertIn("expert 1 down of layer 1 has lost row 7", line.sentence)

    def test_wide_checkpoint_scales(self):
        write_original(self.folder, "minicpm5_moe")
        for bits, args in ((8, ()), (4, ("--rounding", "text"))):
            path, _ = write(self.folder, bits, *args)
            file = File(path)
            graph = file.decoder
            codes = []
            for sub in graph.model.subgraphs:
                for op in sub.operators:
                    if check_experts.is_moe(graph, op):
                        for i, j in zip(op.inputs[3:9:2], op.inputs[4:9:2]):
                            codes.append(sub.tensors[i])
                            scale = sub.tensors[j]
                            buffer = copy(graph.model.buffers[0])
                            buffer.data = graph.stored(scale).view("<f2").astype("<f4").view("u1")
                            scale.externalBuffer, scale.type, scale.buffer = 0, TYPE.FLOAT32, len(graph.model.buffers)
                            graph.model.buffers.append(buffer)
            self.assertIsNone(check_half.fault(file))
            for linked in (True, False):
                if not linked:
                    for code in codes:
                        code.quantization = None
                line = compare_with_original(file, self.folder, 1)
                self.assertTrue(line.passed, line)
                self.assertIn("32-bit scales", line.sentence)
                if linked:
                    codes[0].quantization.details.scales = -1
                    self.assertFalse(compare_with_original(file, self.folder, 1).passed)

    def test_coefficient_and_running_sum(self):
        graph = self.expert_file(True).decoder
        sub = graph.subgraph("decode")
        op = next(o for o in sub.operators if check_experts.is_moe(graph, o))
        attrs, arrays = check_experts.constants(graph, sub, op)
        attrs["num_active_experts"] = 3
        op.customOptions = np.frombuffer(flexbuffers.Dumps(attrs), "u1")
        for i, a in zip(op.inputs[3:], arrays):
            tensor = sub.tensors[i]
            if tensor.type == TYPE.INT8:
                data = np.zeros_like(a)
                data[0, :3, 0, 0] = [100, -100, 100] if i == op.inputs[7] else 20
            else:
                if i != op.inputs[-1]:
                    tensor.type = TYPE.FLOAT16
                data = np.ones(a.shape, "f2" if tensor.type == TYPE.FLOAT16 else "f4")
            graph.model.buffers[tensor.buffer].data = data.ravel().view("u1")
        program = SimpleNamespace(graph=graph, sub=sub, check_range=check_half.finite_product)
        x, weights, ids = np.zeros((1, 1, 64), "f4"), np.ones((1, 1, 3), "f4"), np.array([[[0, 1, 2]]], "i4")
        have = dict(zip(op.inputs[:3], (x, weights, ids)))
        weights[0, 0, 0] = 70000
        np.testing.assert_array_equal(check_experts.compute(program, op, have, 2), 0.)
        weights.fill(1)
        x[0, 0, 0] = 1
        self.assertEqual(check_experts.compute(program, op, have, 2)[0, 0, 0], 40000)
        ids[0, 0] = [0, 2, 1]
        self.assertEqual(check_experts.compute(program, op, have, 2)[0, 0, 0], 40000)
        weights[0, 0] = [2, 1, 2]
        self.assertEqual(check_experts.compute(program, op, have, 2)[0, 0, 0], 40000)
        weights[0, 0] = [1, 1, 0]
        with self.assertRaisesRegex(check_half.OutOfRange, "sum"):
            check_experts.compute(program, op, have, 2)

    def test_range_batches(self):
        rows = np.zeros((1, 4096, 256), "f4")
        tracemalloc.start()
        try:
            check_half.finite_product("input", rows)
            self.assertLess(tracemalloc.get_traced_memory()[1], 1 << 20)
        finally:
            tracemalloc.stop()
        rows[0, -1, -1] = 65520
        with self.assertRaises(check_half.OutOfRange):
            check_half.finite_product("input", rows)

    def test_routed_range_and_control(self):
        write_original(self.folder, "minicpm5_moe")
        full, mixed = (self.folder / f"{name}.litertlm" for name in ("full", "mixed"))
        for path, args in ((full, ()), (mixed, ("--form", "products.fp16"))):
            code, log = run_model(self.folder, path, "--bits", 8, "--threads", 1, "--context", 128, *args)
            self.assertEqual(code, 0, log)
            matrices = read_lm.read(path).matrices
            data = bytearray(path.read_bytes())
            for part in ("gate", "up"):
                matrix = matrices[f"1.expert_{part}_scales"]
                np.frombuffer(data, "<f2", int(np.prod(matrix.shape)), matrix.at).fill(2)
            path.write_bytes(data)
        program = Program(check_half.for_cpu(File(mixed)).decoder, "decode")
        for wrong in (True, False):
            trial = Question(program, 0, wrong=wrong)
            if wrong:
                ask([trial], Text([7]), 1, on_cache=lambda *_: None)
                self.assertTrue(np.isfinite(trial.answers["logits"]).all())
            else:
                with self.assertRaisesRegex(check_half.OutOfRange, "product in expert"):
                    ask([trial], Text([7]), 1, on_cache=lambda *_: None)
        for old, new in ((mixed, full), (full, mixed)):
            report = test_report(old, new, threads=1, no_gpu=True, tell=lambda _: None)
            last = report["checks"][-1]
            self.assertEqual(last["name"], "range", report)
            self.assertIn("product in expert", last["sentence"])
            self.assertEqual(report["finished"], old == full)
            self.assertIn("old file" if old == mixed else "new file", last["sentence"])
            self.assertEqual("rebuild" in last["sentence"], new == mixed)
            self.assertEqual("do not use" in report["verdict"], new == mixed)

    def test_packed_worker_before_reader(self):
        original = read_hf.read_model(write_original(self.folder, "minicpm5_moe"))
        original = replace(original, config=pack_dense(original.config))
        waiting, readers = Event(), []

        class Reading(by_inputs.Reading):
            def __iter__(self):
                readers.append(current_thread())
                for layer in original.config.expert_layers:
                    self.room.acquire()
                    for group in ("gate up", "down", "experts"):
                        yield layer, group, ()
                if not self.room.acquire(timeout=5):
                    raise TimeoutError("The failed worker kept its place.")
                raise OSError("opening inputs.3")

        real_ahead = by_inputs.ahead

        def ahead(reader):
            with closing(real_ahead(reader)) as ready:
                for _ in range(3 * expert_inputs.LAYERS):
                    yield next(ready)
                waiting.set()
                yield from ready

        def fail(name):
            self.assertIn("gate up", name)
            self.assertTrue(waiting.wait(5))
            raise OSError("disk full")

        with patch.object(by_inputs, "Reading", Reading), patch.object(by_inputs, "ahead", ahead), ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(OSError, "disk full"):
                by_inputs.rounded_by_inputs(original, [[1]], pool, self.folder, fail, threads=2)
        self.assertFalse(readers[0].is_alive())

    def test_one_range_verdict(self):
        write_original(self.folder, "minicpm5_moe")
        path, author = write(self.folder, 8, "--form", "products.fp16")
        ok, bad = Line(True, "fits"), Line(False, "overflow")
        for graph, reading in (([("control", ok), ("range", bad)], ok), ([("control", bad)], bad), ([("control", ok), ("limits", ok)], ok)):
            stream = iter([("kernels", ok), ("logits", ok), *graph])
            with patch.object(check_original, "run_lines", return_value=stream), patch.object(check_original, "judge_answers", return_value=ok), \
                    patch.object(check_original, "_read", return_value=[("range", reading)]):
                lines = list(checks(path, None, author, 1))
            self.assertEqual([line.passed for name, line in lines if name == "range"], [graph[-1][0] == "limits"])
            if not reading.passed:
                self.assertNotIn("control", dict(lines))
