"""The three readings of a real graph, and the first bad result of one of them."""
import io
import json
import runpy
import sys
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

import tiny_file
from test_file import Folder
from test_precision import changed, small

from fast import check_logits, precision, sixteen, sixteen_product, sixteen_read
from fast.check_file import File
from fast.check_run import Program
from fast.container import Container
from fast.errors import Refused
from fast.plans import graph_plan, plan_for


def command(*args, errors=False):
    """Reuse the loaded runtime and the compiled half loop between small command tests."""
    path = Path(__file__).resolve().parents[1] / "fast.py"
    stream = io.StringIO()
    err = io.StringIO() if args[0] == "sixteen" and not errors else stream
    with patch.object(sys, "argv", [str(path), *map(str, args)]), patch("fast.interrupted.listen"), redirect_stdout(stream), redirect_stderr(err):
        code = runpy.run_path(str(path))["main"]()
    return code, stream.getvalue()


def cpu(path, ids):
    """LiteRT between float32 products, carrying each new cache row to the next call."""
    graph = File(path).decoder
    program = Program(graph, "decode", 80)
    text = check_logits.Text(np.asarray(ids, "i4"))
    questions = [check_logits.Question(program, i, writes=True) for i in range(len(ids) - 1)]
    keep = lambda q, name, old, new: check_logits._keep_rows(q, name, new, text)
    check_logits.ask(questions, text, 1, keep)
    return np.stack([q.answers["logits"] for q in questions])


class Scores(sixteen.Walk):
    def scores(self, xs):
        return (yield xs, (xs[1][0].rows,))[0]


class Sixteen(Folder):
    def test_fused_logits_activation(self):
        source = self.folder / "source.litertlm"
        original = tiny_file._random_weights

        def weights(*args):
            data = original(*args)
            data["head"] = tuple(a[:2] for a in data["head"])
            return data

        def activate(model, kind):
            if not kind.endswith("prefill_decode"):
                return False
            sig = next(s for s in model.signatureDefs if s.signatureKey == b"decode")
            model.subgraphs[sig.subgraphIndex].operators[-1].builtinOptions.fusedActivationFunction = tiny_file.tfl.ActivationFunctionType.RELU6
            return True

        with patch.object(tiny_file, "_random_weights", weights):
            tiny_file.write_tiny_file(source, cache=32, prompts=(4,), layers=1)
        changed(source, self.old, activate)
        line = sixteen.check(Container(self.old), 1, pieces={"a": [0, 1, 0]})
        self.assertIsNone(line.passed)
        self.assertRegex(line.sentence, "FULLY_CONNECTED.*fused activation")

    def test_square_builtin_value_cache(self):
        ids = [11, 48, 96, 8, 4]
        for like_keys in (False, True):
            with self.subTest(values_like_keys=like_keys), ThreadPoolExecutor(1) as pool:
                tiny_file.write_tiny_file(self.old, cache=16, prompts=(4,), layers=1, values_like_keys=like_keys)
                tiny_file.write_tiny_file(self.new, cache=80, prompts=(4,), layers=1, values_like_keys=like_keys)
                c = Container(self.old)
                call = sixteen.decoder(c).signature("decode")
                found = Scores(call, {"test": ids}, pool, c).run()
                expected = cpu(self.new, ids)
                self.assertLess(np.abs(found - expected).max() / np.abs(expected).max(), 1e-4)

    def test_square_runtime_value_cache(self):
        tiny_file.write_tiny_file(self.old, cache=16, prompts=(4,), layers=1)
        tiny_file.write_tiny_file(self.new, cache=80, prompts=(4,), layers=1)
        c = Container(self.old)
        call = sixteen.decoder(c).signature("decode")
        key, value = [op for op in call.graph.operators if op.kind == "BATCH_MATMUL"]
        for op, is_src in ((key, False), (value, True)):
            op.kind, op.attributes = "odml.runtime_bmm", dict(is_src=is_src)
            op.options, op.body = None, 0
            op.inputs.append(call.inputs["input_pos"])
        ids = [11, 48, 96, 8, 4]
        with ThreadPoolExecutor(1) as pool:
            found = Scores(call, {"test": ids}, pool, c).run()
            expected = cpu(self.new, ids)
            self.assertLess(np.abs(found - expected).max() / np.abs(expected).max(), 1e-4)
            del value.attributes["is_src"]
            with self.assertRaisesRegex(Refused, "cache product"):
                Scores(call, {"test": ids}, pool, c).run()

    def test_decode_ports_required(self):
        tiny_file.write_tiny_file(self.old, cache=32, prompts=(4,), layers=1)
        for port in ("decode", "mask"):
            def remove(model, kind):
                if not kind.endswith("prefill_decode"):
                    return False
                sig = next(s for s in model.signatureDefs if s.signatureKey == b"decode")
                if port == "decode":
                    model.signatureDefs.remove(sig)
                else:
                    sig.inputs = [p for p in sig.inputs if p.name != b"mask"]
                return True

            path = self.folder / f"no-{port}.litertlm"
            changed(self.old, path, remove)
            for options in ((), ("--graph-only",), ("--ablate",), ("--pieces", "pieces.json", "--reading", self.report)):
                with self.subTest(port=port, options=options):
                    code, words = command("sixteen", path, *options, errors=True)
                    self.assertEqual(code, 3, words)
                    self.assertIn(port, words)

    def test_unaligned_projection_blocks(self):
        w = sixteen.Weight.__new__(sixteen.Weight)
        w.rows, w.columns, w.bits = 2, 12, 8
        w.codes = np.ones((2, 12), "u1")
        w.scales = np.ones((2, 2), "f4")
        with ThreadPoolExecutor(1) as pool, self.assertRaisesRegex(Refused, "block.*multiple of four"):
            sixteen_product.project([np.ones((1, 12), "f4")] * 3, w, pool)

    def test_constant_half_rounding(self):
        original = tiny_file._Decoder.norm

        def norm(decoder, x, name):
            y = original(decoder, x, name)
            if name != "norm":
                return y
            g = decoder.g
            zero = g.mul(y, g.floats(0., []))
            return g.plus(y, g.mul(zero, g.floats(number, [])))

        with patch.object(tiny_file._Decoder, "norm", norm):
            for number, path in ((65519., self.old), (65520., self.new)):
                tiny_file.write_tiny_file(path, cache=32, prompts=(4,), layers=1)
        good, bad = [sixteen.check(Container(path), 1, pieces={"a": [11, 48, 96, 8, 4]}) for path in (self.old, self.new)]
        self.assertTrue(good.passed, good)
        self.assertEqual(bad.details["failure"]["value"], 65520.)
        self.assertIn("constant outside 16 bits", bad.sentence)

    def test_open_piece_limit(self):
        tiny_file.write_tiny_file(self.old, cache=521, asked=512, prompts=(4,), layers=1)
        source = self.folder / "pieces.json"
        source.write_text(json.dumps([dict(id="p", kind="test", given="a", rest="bc")]))
        with patch.object(sixteen_read, "in_own_process", return_value=([[False, [1] * 512, [2]]], None)):
            code, words = command("sixteen", self.old, "--pieces", source, "--reading", self.report, "--threads", 1, errors=True)
        self.assertEqual(code, 2, words)
        self.assertIn("at most 512 tokens", words)
        self.assertFalse(self.report.exists())

    def test_reading_file_replaced(self):
        for seed, path in enumerate((self.old, self.new)):
            tiny_file.write_tiny_file(path, seed=seed, cache=32, prompts=(4,), layers=1)
        source = self.folder / "pieces.json"
        source.write_text(json.dumps([dict(id="p", kind="test", given="a", rest="bc")]))
        digest = sixteen_read.digest_of

        def replace(path):
            self.new.replace(path)
            return digest(path)

        with (patch.object(sixteen_read, "in_own_process", return_value=([[False, [1, 2], [3, 4]]], None)),
              patch.object(sixteen_read, "digest_of", replace)):
            code, words = command("sixteen", self.old, "--pieces", source, "--reading", self.report, "--threads", 1, errors=True)
        self.assertEqual(code, 3, words)
        self.assertIn("Run it again", words)
        self.assertFalse(self.report.exists())

    def test_cpu(self):
        ids = [11, 48, 96, 8, 4]
        for bits, vectors in [(4, False), (8, True)]:
            source = self.folder / f"{bits}.litertlm"
            tiny_file.write_tiny_file(source, bits, vectors=vectors, cache=80, prompts=(4,), layers=1)
            target = self.folder / f"{bits}-new.litertlm"
            plan_for(source).write(target)
            for path in (source, target):
                with self.subTest(file=path), ThreadPoolExecutor(1) as pool:
                    c = Container(path)
                    call = sixteen.decoder(c).signature("decode")
                    found = Scores(call, {"test": ids}, pool, c).run()
                    expected = cpu(path, ids)
                    self.assertLess(np.abs(found - expected).max() / np.abs(expected).max(), 1e-4)
                    logs, kl, different = sixteen.Walk(call, {"test": ids}, pool, c).run()
                    logz = np.log(np.exp(found.astype("f8")).sum(1))
                    np.testing.assert_allclose(logs[0], found[np.arange(4), ids[1:]] - logz, atol=1e-5)
                    self.assertLess(kl.max(), .001)

    def test_scale(self):
        with patch.dict(tiny_file.SIZES, layers=1):
            small(self.old, 4, power=2)
        line = sixteen.check(Container(self.old), 1)
        self.assertIs(line.passed, False)
        self.assertIn("weight scale", line.sentence)
        changed(self.old, self.new, lambda *_: False, True)
        plan = plan_for(self.new, [precision.FORM])
        lifted = sixteen.check(plan.old.container, 1, plan)
        self.assertIn("16 bits  ok", sixteen.words(lifted))
        with patch("fast.rewrite.prove_graph", side_effect=AssertionError):
            preview = sixteen.proposed(self.new, 1)
        self.assertEqual(preview.details["columns"], lifted.details["columns"])

    def test_norm(self):
        original = tiny_file._random_weights
        epsilon = 1e-6

        def weights(*args):
            data = original(*args)
            data["embed"][1][:] *= 4096
            return data

        def norm(decoder, x, name):
            g = decoder.g
            shape = g.shapes[x]
            squares = g.mul(x, x)
            mean = g.add(tiny_file.OP.MEAN, [squares, g.ints(2)], [1, shape[1], 1], options="ReducerOptions", keepDims=True)
            inv = g.add(tiny_file.OP.RSQRT, [g.plus(mean, g.floats(epsilon, []))], [1, shape[1], 1])
            return g.mul(g.mul(x, inv), g.floats(decoder.model.weights[name], [shape[2]]))

        with patch.object(tiny_file, "_random_weights", weights):
            tiny_file.write_tiny_file(self.old, cache=64, prompts=(4,), layers=1)
            with patch.object(tiny_file._Decoder, "norm", norm):
                tiny_file.write_tiny_file(self.new, cache=64, prompts=(4,), layers=1)
        good, bad = [sixteen.check(Container(path), 1) for path in (self.old, self.new)]
        self.assertTrue(good.passed, good)
        self.assertFalse(bad.passed)
        self.assertIn("MUL in layer 0", bad.sentence)
        self.assertGreater(bad.details["failure"]["value"], 65504)
        epsilon = 1e-10
        with patch.object(tiny_file._Decoder, "norm", norm):
            path = self.folder / "epsilon.litertlm"
            tiny_file.write_tiny_file(path, cache=64, prompts=(4,), layers=1)
        self.assertIn("epsilon rounds to zero at ADD", sixteen.check(Container(path), 1).sentence)

    def test_log(self):
        original = tiny_file._Decoder.norm

        def norm(decoder, x, name):
            y = original(decoder, x, name)
            if name != "norm":
                return y
            g = decoder.g
            if sigmoid:
                z = g.add(tiny_file.OP.LOGISTIC, [g.plus(y, g.floats(-25., []))], g.shapes[y])
                return g.add(tiny_file.OP.LOG, [z], g.shapes[y])
            z = g.plus(g.mul(y, g.floats(1e-4, [])), g.floats(1., []))
            return g.mul(g.add(tiny_file.OP.LOG, [z], g.shapes[y]), g.floats(1e4, []))

        with patch.object(tiny_file._Decoder, "norm", norm):
            for sigmoid, path in [(True, self.old), (False, self.new)]:
                tiny_file.write_tiny_file(path, cache=64, prompts=(4,), layers=1)
        self.assertIn("rounded to zero before LOG at LOGISTIC", sixteen.check(Container(self.old), 1).sentence)
        line = sixteen.check(Container(self.new), 1)
        self.assertIs(line.passed, False)
        self.assertGreater(line.details["mean_kl"], sixteen.LIMITS["mean_kl"])
        self.assertNotIn("failure", line.details)

    def test_no_write(self):
        source = self.folder / "large.litertlm"
        tiny_file.write_tiny_file(source, cache=64, prompts=(4,), layers=1)

        def large(model, _):
            for sub in model.subgraphs:
                for t in sub.tensors:
                    if t.name == b"embed":
                        t.quantization.scale = np.full_like(t.quantization.scale, 50000)
            return True

        changed(source, self.old, large, True)
        code, words = command("file", self.old, self.new, "--json", self.report, "--threads", 1, "--form", precision.FORM, "--no-test")
        report = json.loads(self.report.read_text())
        self.assertEqual(code, 3, words)
        self.assertFalse(self.new.exists())
        self.assertIs(report["sixteen"]["passed"], False)
        self.assertIn("EMBEDDING_LOOKUP", words)
        code, words = command("sixteen", self.old, "--json", "--threads", 1)
        self.assertEqual(code, 0, words)
        self.assertIs(json.loads(words)["passed"], False)
        self.assertIn("planned", json.loads(words))

    def test_unknown_and_position(self):
        tiny_file.write_tiny_file(self.old, cache=2080, prompts=(4,), layers=1)
        c = Container(self.old)
        line = sixteen.check(c, 1)
        self.assertIn("CAST", line.sentence)
        self.assertEqual(line.details["failure"]["value"], 2049)
        graph = sixteen.decoder(c)
        graph.signature("decode").graph.operators[0].kind = "UNFAMILIAR"
        with patch.object(sixteen, "decoder", return_value=graph):
            line = sixteen.check(c, 1)
        self.assertIsNone(line.passed)
        self.assertIn("UNFAMILIAR", line.sentence)

    def test_history(self):
        from test_recurrent import Linear

        with patch.object(tiny_file, "_Decoder", Linear):
            tiny_file.write_tiny_file(self.old, layers=3, hidden=64, cache=80, prompts=(5,), fault="", damage="", prefix="l", key=128)
        plan_for(self.old, ["linear_attention.block"]).write(self.new)
        c = Container(self.new)
        ids = [11, 48, 96, 8, 4]
        with ThreadPoolExecutor(1) as pool:
            call = sixteen.decoder(c).signature("decode")
            walk = Scores(call, {"a": ids, "b": ids}, pool, c)
            logits = walk.run()
            self.assertIn("odml.gated_delta_block", walk.peaks)
            np.testing.assert_allclose(logits[:4], logits[4:], atol=1e-5)
            self.same_parts(c, pool)
            expected = cpu(self.new, ids)
            self.assertLess(np.abs(logits[:4] - expected).max() / np.abs(expected).max(), 1e-4)

    def same_parts(self, container, pool, plan=None):
        call = sixteen.decoder(container, plan).signature("decode")
        ids = [33, 71, 2, 92]
        pieces = {"a": [15, 2], "b": ids}

        def run(parts, size):
            with np.errstate(all="ignore"):
                walk = sixteen.Walk(call, parts, pool, container)
                if size == 4:
                    walk.compact.clear()
                return walk.run(size)

        together = run(pieces, 4)
        for full, cut, alone in zip(together, run(pieces, 2), run({"b": ids}, 3)):
            np.testing.assert_allclose(full, cut, rtol=0, atol=1e-6)
            np.testing.assert_allclose(full[:, 1:], alone, rtol=0, atol=1e-6)

    def test_parts(self):
        import test_convolutions
        import test_experts
        import test_mamba

        with ThreadPoolExecutor(1) as pool:
            tiny_file.write_tiny_file(self.old, cache=512, prompts=(4,), between="norm", layers=2)
            self.same_parts(Container(self.old), pool)
            experts = self.folder / "experts.litertlm"
            test_experts.write(experts, first=True, offset=True, cache=64)
            self.same_parts(Container(experts), pool)
            for name, decoder, settings, forms in [
                ("conv", test_convolutions.Mixed, dict(form="mask", wrong=""), []),
                ("mamba", test_mamba.Mamba, dict(fault="", parallel=False, gain=True), ["mamba.step"]),
            ]:
                with self.subTest(name=name), patch.object(tiny_file, "_Decoder", decoder):
                    path = self.folder / f"{name}.litertlm"
                    tiny_file.write_tiny_file(path, layers=3, hidden=64, cache=64, prompts=(4,), damage="", **settings)
                    container = Container(path)
                    self.same_parts(container, pool)
                    plan = graph_plan(path, forms, None, None, False, False, False, for_check=True)
                    self.same_parts(container, pool, plan)
                    if forms:
                        line = sixteen.check(container, 1, plan)
                        self.assertFalse(line.passed)
                        self.assertIn("constant outside 16 bits", line.sentence)

    def test_product(self):
        rng = np.random.default_rng(411)
        x = rng.normal(size=(11, 128)).astype("f2")
        w = rng.normal(size=(19, 128)).astype("f2")
        w[:, 2] = 2**-23
        matrix = SimpleNamespace(rows=len(w), columns=128, bits=16, scales=None, codes=w.view("u1"), floats=lambda i, j: w[i:j].astype("f4"))
        for count in (1, 4):
            expected = np.zeros((count, len(x), len(w)), "f2")
            mixed = np.zeros_like(expected, "f4")
            for start in range(0, 128, 4):
                lane = start // 4 % count
                group = np.zeros_like(expected[0])
                for i in range(start, start + 4):
                    term = x[:, i, None] * w[:, i]
                    expected[lane] += term
                    group += term
                mixed[lane] += group
            with patch.object(sixteen_product, "lanes", return_value=count), ThreadPoolExecutor(1) as pool:
                found = sixteen_product.project([x.astype("f4")] * 3, matrix, pool)
            while count > 1:
                count //= 2
                for sums in (expected, mixed):
                    sums[:count] += sums[count:count*2]
            for i, sums in enumerate((expected, mixed), 1):
                np.testing.assert_array_equal(found[i].astype("f2").view("u2"), sums[0].astype("f2").view("u2"))

    def test_packed(self):
        rng = np.random.default_rng(42)
        x = sixteen.half(rng.normal(size=(3, 10, 128)))
        for bits in (4, 8):
            w = sixteen.Weight.__new__(sixteen.Weight)
            w.rows, w.columns, w.bits = 15, 128, bits
            w.codes = rng.integers(0, 256, (15, 16 * bits), "u1")
            w.scales = rng.uniform(1e-6, .003, (15, 8)).astype("f4")
            for coarse in (True, False):
                with ThreadPoolExecutor(1) as pool, patch.object(sixteen_product, "lanes", return_value=4):
                    result = sixteen_product.project(x, w, pool, coarse)
                    with patch.object(sixteen_product, "native", return_value=None):
                        expected = sixteen_product.project(x, w, pool, coarse)
                np.testing.assert_array_equal(result[1:], expected[1:])
                np.testing.assert_allclose(result[0], expected[0], atol=2e-6)

    def test_reading(self):
        tiny_file.write_tiny_file(self.old, cache=64, prompts=(4,), layers=1)
        source = self.folder / "pieces.json"
        source.write_text(json.dumps([dict(id="p", kind="test", given="a", rest="bc")]))
        with patch("fast.sixteen_read.in_own_process", return_value=([[False, [1, 2], [3, 4]]], None)):
            code, words = command("sixteen", self.old, "--pieces", source, "--reading", self.report, "--threads", 1)
        self.assertEqual(code, 0, words)
        result = json.loads(self.report.read_text())
        self.assertEqual(list(result), list(sixteen.MODES))
        c = Container(self.old)
        with ThreadPoolExecutor(1) as pool:
            logs = sixteen.Walk(sixteen.decoder(c).signature("decode"), {"p": [1, 2, 3, 4]}, pool, c).run()[0]
        for col, mode in enumerate(sixteen.MODES):
            row = result[mode]["pieces"][0]
            self.assertEqual(row["front"][0], 2)
            np.testing.assert_allclose(row["scores"], logs[col, 1:], atol=5e-6)

    def test_int8_cache_refusal(self):
        from test_file import fast
        from test_original import run_model, write_original

        write_original(self.folder, "llama")
        code, text = run_model(self.folder, self.old, "--bits", 4, "--context", 256, "--kv-cache", "int8", "--threads", 1)
        self.assertEqual(code, 0, text)
        self.assertTrue(File(self.old).kv_scales)
        for options in ((), ("--graph-only",), ("--ablate",)):
            with self.subTest(options=options):
                code, text = fast("sixteen", self.old, *options)
                self.assertEqual((code, text.strip()), (3, "The 16-bit check cannot simulate keys and values stored in 8 bits."))
        self.assertIn("8-bit cache", fast("sixteen", "--help")[1])

    def test_tune_after_activation_edit(self):
        from test_file import fast

        source = self.folder / "source.litertlm"
        tiny_file.write_tiny_file(source, 4, cache=64, prompts=(4,), layers=1)
        changed(source, self.old, lambda *_: False, True)
        code, text = command("file", self.old, self.new, "--form", precision.FORM, "--threads", 1, "--no-test")
        self.assertEqual(code, 1, text)
        edited = self.new.with_suffix(".unchecked.litertlm")
        self.assertEqual(File(edited).activation_note, "fp16")
        code, text = fast("tune", edited, self.new, "--original", self.folder)
        self.assertEqual((code, text.strip()), (3, "Tune the original 4-bit file before changing its activation precision."))
        self.assertFalse(self.new.exists())

    def test_small_scales_are_counted(self):
        codes, scales = np.ones((1100, 8), "i1"), np.full((1100, 2), 2.**-10, "f4")
        scales[[3, 700, 1099], 1] = 2.**-15, 2.**-20, 2.**-16
        scales[4], codes[4] = 2.**-15, 0  # nothing to raise in a row of zeros
        found = {}
        walk = SimpleNamespace(coarse=True, where=dict(operator=sixteen.LOOKUP, layer=0), both=found.setdefault)
        sixteen.Weight.expert(walk, codes, scales, 8, 8)
        fault = found["failure"]
        self.assertEqual([fault[k] for k in ("row", "block", "rows", "of", "value")], [3, 1, 3, 1100, 2.**-15])
        self.assertEqual(sixteen.failure(fault), "weight scale below 2^-14, which a GPU raises, in 3 of 1,100 rows of the weights "
                                                 "at EMBEDDING_LOOKUP in layer 0 (row 3: 3.05e-05)")

    def test_next_step_of_a_file_in_16_bits(self):
        report = dict(passed=False, details=dict(recommended="fp32"))
        self.assertIn("Keep fp32", precision.next_step(report, "fp32"))
        for current in "fp16", "fp16_fp32_accum":
            self.assertIn("A GPU runs this file in 16 bits.", precision.next_step(report, current))

    def test_long_context_precision(self):
        from test_original import run_model, write_original
        from fast.errors import Refused

        write_original(self.folder, "llama")
        for slots, path in ((4096, self.old), (4100, self.new)):
            code, text = run_model(self.folder, path, "--bits", 4, "--context", slots, "--threads", 1)
            self.assertEqual(code, 0, text)
            box = Container(path)
            note = File(path).activation_note
            self.assertEqual(note, None if slots == 4096 else "fp16_fp32_accum")
            with ThreadPoolExecutor(1) as pool:
                walk = sixteen.Walk(sixteen.decoder(box).signature("decode"), {"p": [1, 2, 3]}, pool, box)
                logs, kl, changed_tokens = walk.run()
                kl[:] = 0.
                changed_tokens[:] = False
                line = sixteen.judge(walk, logs, kl, changed_tokens)
                self.assertTrue(line.passed, line.sentence)
                self.assertEqual(line.details["recommended"], note or "fp16")
                if slots > 4096:
                    self.assertIn("Keep fp16_fp32_accum", precision.next_step(line._asdict(), note))
                    kl[1] = 1.
                    line = sixteen.judge(walk, logs, kl, changed_tokens)
                    self.assertFalse(line.passed)
                    self.assertEqual(line.details["recommended"], "fp32")
        full = self.folder / "full.litertlm"
        changed(self.new, full, lambda *_: False, True)
        with self.assertRaisesRegex(Refused, "sums in 32 bits"):
            plan_for(full, [precision.FORM])

    def test_requested_column(self):
        tiny_file.write_tiny_file(self.old, cache=64, prompts=(4,), layers=1)
        c = Container(self.old)
        with ThreadPoolExecutor(1) as pool:
            walk = sixteen.Walk(sixteen.decoder(c).signature("decode"), {"p": [1, 2, 3]}, pool, c)
            logs, kl, changed = walk.run()
            kl[0] = 1.
            kl[1] = 0.
            changed[:] = False
            line = sixteen.judge(walk, logs, kl, changed)
            self.assertEqual(line.details["recommended"], "fp16_fp32_accum")
            for i, mode in enumerate(sixteen.MODES[1:]):
                self.assertEqual(sixteen.judge(walk, logs, kl, changed, mode).passed, bool(i))

    def test_no_simulation_with_no_test(self):
        source = self.folder / "before.litertlm"
        tiny_file.write_tiny_file(source, cache=64, prompts=(4,), layers=1)
        changed(source, self.old, lambda *_: False, True)
        for form in (precision.FORM, precision.ACCUM):
            new = self.folder / f"{form}.litertlm"
            report = new.with_suffix(".json")
            with self.subTest(form=form), patch.object(sixteen, "check", return_value=sixteen.Line(False, "Range fault.")) as simulation:
                code, words = command("file", self.old, new, "--json", report, "--threads", 1, "--form", form, "--no-test")
                simulation.assert_not_called()
                unchecked = new.with_suffix(".unchecked.litertlm")
                self.assertEqual((code, new.exists(), unchecked.exists()), (1, False, True), words)
                result = json.loads(report.read_text())
                self.assertEqual((result["exit"], result["test"], result["output"]["path"]), (1, "not run", str(unchecked)))
                self.assertTrue(result["same_weights"]["same"])
                self.assertIn("GPU verification is incomplete", result["why_not"])
                self.assertNotIn("sixteen", result)

    def test_candidate(self):
        source = self.folder / "before.litertlm"
        tiny_file.write_tiny_file(source, cache=64, prompts=(4,), layers=1)
        changed(source, self.old, lambda *_: False, True)
        line = sixteen.Line(False, "KL too large", {"mean_kl": .002})
        with patch.object(sixteen, "check", return_value=line):
            code, words = command("file", self.old, self.new, "--json", self.report, "--threads", 1,
                                  "--form", precision.FORM, "--no-gpu")
        self.assertEqual(code, 1, words)
        report = json.loads(self.report.read_text())
        self.assertFalse(self.new.exists())
        self.assertTrue(self.new.with_suffix(".failed.litertlm").exists())
        self.assertEqual(report["why_not"], line.sentence)
        self.assertTrue(report["same_weights"]["same"])
        self.assertTrue(report["output"]["path"].endswith(".failed.litertlm"))
        self.assertIs(report["test"]["passed"], False)
        self.assertEqual(report["test"]["exit"], 1)
        self.assertIn(line.sentence, report["test"]["verdict"])
        self.assertIn(line.sentence, words.strip().splitlines()[-1])

    def test_failed_scores_after_passing_checks(self):
        source = self.folder / "before.litertlm"
        tiny_file.write_tiny_file(source, cache=64, prompts=(4,), layers=1)
        changed(source, self.old, lambda *_: False, True)
        line = sixteen.Line(False, "KL too large", {"mean_kl": .002})
        result = dict(exit=0, finished=True, passed=True, checks=[], verdict="Passed.")
        with patch.object(sixteen, "check", return_value=line), patch("fast.check.test_report", return_value=result):
            code, words = command("file", self.old, self.new, "--json", self.report, "--threads", 1, "--form", precision.FORM, "--no-gpu")
        report = json.loads(self.report.read_text())
        self.assertEqual(code, 1, words)
        self.assertIs(report["test"]["passed"], False)
        self.assertEqual(report["test"]["new"], report["output"]["path"])
        self.assertIn(".failed.litertlm", words.strip().splitlines()[-1])

    def test_saturated_decay(self):
        tiny_file.write_tiny_file(self.old, cache=64, prompts=(4,), layers=1)
        call = sixteen.decoder(Container(self.old)).signature("decode")
        walk = sixteen.Walk(call, {"p": [1, 2, 3]}, None)
        walk.where = dict(operator="EXP", layer=0)
        x = np.array([1., 24535338.], "f4").reshape(2, 1, 1, 1)
        with np.errstate(over="ignore"):
            rounded = walk.check(x, 1)
        self.assertNotIn("failure", walk.details)
        decay = -np.log(1 + rounded)
        walk.decay([np.full_like(x, -50), decay, decay])
        self.assertNotIn("failure", walk.details)
        walk.decay([np.full_like(x, -.7), decay, decay])
        self.assertAlmostEqual(walk.details["failure"]["retained"], np.exp(-.7), places=6)

    def test_cache_sums(self):
        rng = np.random.default_rng(42)
        for width, n in [(5, 11), (137, 8)]:
            x, w = [sixteen.half(rng.normal(size=(2, rows, width))) for rows in (4, n)]
            for column in (1, 2):
                result = sixteen_product.dot(x, w, column, 8)
                with patch.object(sixteen_product, "native", return_value=None):
                    expected = sixteen_product.dot(x, w, column, 8)
                np.testing.assert_array_equal(result, expected)

    def test_running_sum_and_gate(self):
        from fast.sixteen_ops import Kernels

        walk = Kernels()
        walk.coarse, walk.n = True, 1
        op = SimpleNamespace(kind="CUMSUM", outputs=[SimpleNamespace(shape=(3,))], option=lambda *_: False, attributes={}, added=False)
        x = np.array([[2048., 1., -2048.]], "f4")
        y, = walk.compute(op, [x, np.array(0)], 2)
        self.assertEqual(y[0, -1], 0.)
        op.kind = "odml.swiglu"
        with np.errstate(over="ignore"):
            y, = walk.compute(op, [np.full_like(x, -12.), x], 1)
        self.assertEqual(y[0, 0], 0.)

    def test_rounding_inside(self):
        from fast.sixteen_ops import Kernels, rotate, softmax

        rng = np.random.default_rng(411)
        x = sixteen.half(rng.normal(size=(2, 1, 1, 1, 8)))
        gain = sixteen.half(rng.normal(size=8))
        walk = Kernels()
        walk.coarse, walk.n = True, 2
        op = SimpleNamespace(kind="odml.rms_norm", outputs=[SimpleNamespace(shape=x.shape[1:])],
                             attributes=dict(epsilon=1e-5), added=False, body=None)
        unit = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
        norm, = walk.compute(op, [x, gain], 1)
        np.testing.assert_array_equal(norm, sixteen.half(unit) * gain)
        positions = np.array([53, 2051], "i4")
        a = dict(max_timescale=10000., proportion=.5)
        turned, = rotate("odml.rope", a, 1, x, positions)
        angle = positions[:, None].astype("f4") * np.array([1., .1, 0., 0.], "f4")
        cos, sin = (f(angle).astype("f2").reshape(2, 1, 1, 1, 4) for f in (np.cos, np.sin))
        left, right = np.split(x.astype("f2"), 2, -1)
        expected = np.concatenate([left*cos-right*sin, right*cos+left*sin], -1)
        np.testing.assert_array_equal(sixteen.half(turned), expected)
        shifted = x - x.max(-1, keepdims=True)
        inv = (1 / np.exp(shifted).sum(-1, keepdims=True)).astype("f2")
        np.testing.assert_array_equal(sixteen.half(softmax(x, True)), np.exp(sixteen.half(shifted)).astype("f2") * inv)

    def test_projection_width(self):
        self.assertEqual(sixteen_product.lanes(131072, 4), 4)
        self.assertEqual(sixteen_product.lanes(4096, 4), 16)
        self.assertEqual(sixteen_product.lanes(3072, 8), 32)
