"""One power for the GPU table, with a processor lookup still supplying prompts."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import tiny_file
from test_draft_kinds import arguments
from test_drafter import DSPARK, write_drafter
from test_original import tensors, write_original
from test_precision import changed, small
from test_sixteen import cpu as cpu_logits
from test_tied_table import packed_weights, tied
from fast import check_drafts, check_logits, drafting, embedder, lift, media, metadata, pack, prompt_lengths, quantize, read_hf, sixteen, sixteen_graph, text_inputs, table_lift
from fast.check_file import File, tables
from fast.check_rounding import compare_with_original
from fast.check_weights import compare_weights
from fast.container import Container
from fast.decoder import write_graph
from fast.errors import Refused
from fast.find_model import find_model
from fast.plans import plan_for
from fast.read_lm import read
from fast.rewrite import Rewrite
from fast.stored import StoredMatrix


def make(path, bits=8, *, vectors=True, gain=1, tied=False, fault=None, minimum=1e-8, fine=False):
    generate = tiny_file._random_weights

    def weights(*args):
        data = generate(*args)
        codes, scales = data["embed"]
        scales[:] = scales / 4 if fine else (scales / 4).astype("f2")  # the scales of a real file are no halves
        codes[0], scales[0] = 0, 7.9e-12
        scales[1], scales[2], scales[3] = minimum, np.float16(6e-5), 2.**-17
        codes[1, :3] = 1, -2, 127
        if bits == 4:
            codes = np.clip(codes, -8, 7)
            scales = np.repeat(scales.astype("f2"), 4, axis=1)
            scales[1] = [0, 2.**-24, 2.**-16, 2.**-10]
            codes[1, :32] = 0
            codes[1, 17] = -8
        if fault == "round":
            codes[10, 0], scales[10] = 9, .0008
        if fault == "double":
            # The raised scale is exactly representable. The product rounds twice on its way back to a subnormal.
            codes[1], scales[1] = 9, 1025 * 2.**-28
        if fault == "empty":
            scales[1, 0] = 65504
        if fault == "high":
            codes[10, -1], scales[10] = -128, .0625
        if fault == "nibble":
            codes[10, -1], scales[10, -1] = -8, 8
        data["embed"] = codes, scales
        if tied:
            data["head"] = data["embed"]
        return data

    class Decoder(tiny_file._Decoder):
        def port(self, name, *args):
            x = super().port(name, *args)
            return self.g.mul(x, self.g.floats(gain, [])) if name == "embeddings" and gain != 1 else x

    with patch.object(tiny_file, "_random_weights", weights), patch.object(tiny_file, "_Decoder", Decoder):
        tiny_file.write_tiny_file(path, bits, vectors=vectors, prompts=(16, 4), cache=128, hidden=64)


def int8_blocks(path):
    """A processor lookup with two INT8 blocks per row, which LiteRT refuses."""
    generate, matrix = tiny_file._random_weights, tiny_file._Graph.matrix

    def weights(*args):
        data = generate(*args)
        codes, scales = data["embed"]
        scales = np.repeat(scales.astype("f2"), 2, axis=1)
        scales[[1, 7, 65], 0] = [2.**-24, 2.**-17, 2.**-16]
        data["embed"] = codes, scales
        return data

    def blocks(g, name):
        i = matrix(g, name)
        if name == "embed":
            t = g.sub.tensors[i]
            t.type = tiny_file.TYPE.INT8
            t.buffer = g.model.buffer(g.model.weights[name][0].tobytes())
        return i

    with patch.object(tiny_file, "_random_weights", weights), patch.object(tiny_file._Graph, "matrix", blocks):
        tiny_file.write_tiny_file(path, vectors=True, prompts=(8,), hidden=64, cache=128)


def lookup(file, signature="decode"):
    graph = file.decoder
    sub = graph.subgraph(signature)
    i = next(i for i, op in enumerate(sub.operators) if graph.name(op) == lift.LOOKUP and sub.tensors[op.inputs[1]].name == b"embed")
    return graph.matrix(sub, sub.operators[i]), sub, i


def floor(path):
    call = sixteen.decoder(Container(path)).signature("decode")
    op = next(o for o in call.graph.operators if o.kind == lift.LOOKUP and o.inputs[1].name == "embed")
    found = {}
    walk = SimpleNamespace(coarse=True, where=dict(operator=lift.LOOKUP, layer=0), both=found.setdefault)
    return sixteen.Weight(StoredMatrix(call.graph, op.inputs[1]), walk), found.get("failure")


class TokenLift(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.old, self.new, self.other = (self.folder / f"{n}.litertlm" for n in ("old", "new", "other"))

    def write(self, bits=8, **options):
        make(self.old, bits, **options)
        plan = plan_for(self.old, [embedder.FORM])
        plan.write(self.new)
        return plan

    def check_file(self, bits, power):
        plan = self.write(bits)
        self.assertIn(f"2^{power}", "\n".join(plan.words(plan.report(), True)))
        self.assertTrue(plan.compare(self.new)["same"])
        a, b = File(self.old), File(self.new)
        comparison = compare_weights(a, b, 1)
        self.assertTrue(comparison.passed, comparison)
        stored, _, _ = lookup(b)
        plain, = tables(a)
        self.assertEqual(stored.bits, bits)
        np.testing.assert_array_equal(plain.codes, stored.codes)
        np.testing.assert_array_equal(plain.scales * 2**power, stored.scales)
        self.assertEqual(read(self.new).config.token_lift, (power, False))
        self.assertTrue(Rewrite(self.new).stays)
        sections = lambda file: [file.bytes[i:j].tobytes() for _, name, i, j in file.sections if name == embedder.EMBEDDER]
        self.assertEqual(sections(a), sections(b))
        cpu = plain.floats(0, plain.rows)
        np.testing.assert_array_equal(stored.floats(0, stored.rows) * 2.**-power, cpu)
        weight, failure = floor(self.new)
        self.assertIsNone(failure)
        gpu = weight.raised.floats(0, stored.rows).astype("f2").astype("f4")
        np.testing.assert_array_equal((gpu * 2.**-power).astype("f2"), cpu.astype("f2"))
        make(self.other, bits, vectors=False)
        self.assertEqual(floor(self.other)[1]["reason"], "weight scale below 2^-14")
        findings = lambda path: {x["kind"]: x["status"] for x in sixteen_graph.report(Container(path))["findings"]}
        self.assertIn("lookup scale", findings(self.other))
        self.assertNotIn("lookup scale", findings(self.new))
        self.assertEqual(findings(self.new)["scales"], "lift present")
        for path, expected in ((self.other, False), (self.new, True)):
            line = sixteen.check(Container(path), 1)
            self.assertIs(line.passed, expected, line.sentence)
            if not expected:
                self.assertIn("weight scale below 2^-14", line.sentence)
        logits, control = check_logits.Comparison(a, b, 1).run()
        self.assertTrue(logits.passed and control.passed, (logits, control))
        self.assertLess(logits.details["largest_difference"], 1e-5)  # zero on some processors
        ids = [1, 2, 3, 101, 0, 45]
        np.testing.assert_allclose(cpu_logits(self.old, ids), cpu_logits(self.new, ids), rtol=0, atol=1e-5)

    def test_rows(self):
        self.check_file(8, 13)

    def test_blocks(self):
        self.check_file(4, 10)

    def test_int8_blocks(self):
        from fast.check_conditions import compare_conditions

        int8_blocks(self.old)
        self.assertIn("EMBEDDING_LOOKUP", compare_conditions(None, File(self.old)).sentence)
        with self.assertRaisesRegex(Refused, "one scale per INT8 row"):
            Rewrite(self.old, [embedder.FORM])

    def test_external_table_against_checkpoint(self):
        # Media models lend the decoder their codes. The two graphs must still have distinct scales.
        data = tensors("llama")
        x = data["model.embed_tokens.weight"]
        x[:] = np.clip(np.round(x * 450), -127, 127)
        x[:, 0] = 127
        x *= 2.**-10
        x[0] = 0
        x[1] *= 2.**-14
        write_original(self.folder, "llama", data, tie_word_embeddings=False)
        original = read_hf.read_model(self.folder, 128)
        c = replace(original.config, prefill_input="embeddings", decode_input="embeddings", places=(2, 1, 1), turned=8)
        with ThreadPoolExecutor(1) as pool:
            matrices = dict(quantize.rounded(original.weights, 8, pool)) | original.vectors
            matrices["embed"] = quantize.Rounded(original.weights["embed"], 8, pool)
            token = pack.Binder(media.token_graph(c), matrices)
            items = dict(model_type="tf_lite_prefill_decode")
            parts = pack.file_parts(write_graph(c, "max", (16, 4)), matrices, metadata.describe(self.folder, c)[0], items, None, {}, None, pack.OLDEST_RUNTIME)
            notes = dict(model_type=embedder.EMBEDDER)
            parts += [("TFLiteModel", notes, token.graph), ("TFLiteWeights", notes, token.weights.pieces)]
            pack.write_sections(self.old, parts)
        plan = Rewrite(self.old, [embedder.FORM])
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        model = read(self.new)
        self.assertEqual(model.matrices["embed"].at, embedder.table_of(model.container, c, padding=4).at)
        for path in (self.old, self.new):
            line = compare_with_original(File(path), self.folder, 1)
            self.assertTrue(line.passed, line.sentence)

    def test_limit_and_empty_block(self):
        for options, power in ((dict(minimum=2.**-28), 14), (dict(bits=4, fault="empty"), 10)):
            with self.subTest(power=power):
                plan = self.write(**options)
                self.assertTrue(plan.compare(self.new)["same"])
                self.assertEqual(read(self.new).config.token_lift, (power, False))
                self.new.unlink()

    def test_plain_bytes(self):
        # Complete Rewrite.write outputs from the untouched writer, with no command metadata.
        before = {
            "plain": "458ed469538b99a198e989bb3c829c8123412017b9bfed1f29676e285b4ac1c8",
            "tied": "c1532ed5e9f00adf6dc9d67f582dd57bcbf14fe4f45b628c744d2260774b752c",
            "empty": "488b1ce70a159bc9f17f1bb7fee0fe02a9e126bf37f96120051696c812ae81fe",
            "blocks": "e0707295307c489bda777470406ddbc0070bcc6196ec053863e791a6a5af6dea",
        }
        for kind, digest in before.items():
            lengths = patch.dict(prompt_lengths.LENGTHS, {64: range(33, 65), 16: range(9, 33)})  # with the graph for 16 tokens that it had
            with self.subTest(kind=kind), patch.dict("os.environ", SOURCE_DATE_EPOCH=""), lengths:
                if kind == "empty":
                    small(self.old, 4, vectors=True, zero_only=True)
                elif kind == "tied":
                    with tied():
                        tiny_file.write_tiny_file(self.old, vectors=True, prompts=(4,), cache=64)
                elif kind == "blocks":
                    with tied(other_blocks=True), packed_weights():
                        tiny_file.write_tiny_file(self.old, 4, vectors=True, prompts=(4,), cache=64)
                else:
                    tiny_file.write_tiny_file(self.old, vectors=True, prompts=(4,), cache=64)
                plan = Rewrite(self.old, [embedder.FORM])
                self.assertEqual(plan.write(self.folder / f"{kind}.litertlm")["sha256"], digest)

    def test_embedding_gain(self):
        for minimum, fold in ((2.**-24, True), (1e-8, False)):
            with self.subTest(fold=fold):
                plan = self.write(gain=2, minimum=minimum)
                self.assertTrue(plan.compare(self.new)["same"])
                model = read(self.new)
                self.assertEqual((model.config.embed_scale, model.config.token_lift[1]), (2, fold))
                model.prove()
                graph = File(self.new).decoder
                _, sub, i = lookup(graph.file)
                factor = graph.constant(sub.tensors[sub.operators[i+1].inputs[1]]).item()
                self.assertEqual(factor, (2 if fold else 1) * 2.**-model.config.token_lift[0])
                self.new.unlink()

    def test_scales_that_are_no_halves(self):
        for fault in (None, "round", "double"):
            with self.subTest(fault=fault):
                plan = self.write(fine=True, fault=fault)
                self.assertTrue(plan.compare(self.new)["same"])
                self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)
                line = sixteen.check(Container(self.new), 1)
                self.assertTrue(line.passed, line.sentence)
                (table, _, _), power = lookup(File(self.new)), read(self.new).config.token_lift[0]
                x, s = table.codes.astype("f4"), table.scales.astype("f4").reshape(-1, 1)
                self.assertTrue((s != s.astype("f2")).any())
                with np.errstate(over="ignore"):
                    got = ((x * s.astype("f2").astype("f4")).astype("f2").astype("f4") * 2.**-power).astype("f2")
                true = s * 2.**-power
                plain = (x * true.astype("f2").astype("f4")).astype("f2")
                kept = (true >= lift.LINE).ravel()
                self.assertGreater((~kept).sum(), 2)
                np.testing.assert_array_equal(got[kept], plain[kept])
                want = x[~kept].astype("f8") * true[~kept]
                self.assertTrue((np.abs(got[~kept] - want) <= 2.**-10 * np.abs(want) + 2.**-24).all())
                self.new.unlink()

    def test_a_coarser_raised_scale_is_refused(self):
        rounded = table_lift.half
        coarse = lambda v: np.ldexp(np.round(np.ldexp(np.float32(v), 8 - np.frexp(np.float32(v))[1])), np.frexp(np.float32(v))[1] - 8) if v.shape[-1] == 1 else rounded(v)
        with patch.object(table_lift, "half", coarse), self.assertRaisesRegex(Refused, "two roundings"):
            self.write(fine=True, fault="double")

    def test_refusals(self):
        for options, message in ((dict(minimum=2.**-29), "2\\^-28"),
                                 (dict(fault="high"), "65,504"), (dict(bits=4, fault="nibble"), "65,504")):
            with self.subTest(options=options), self.assertRaisesRegex(Refused, message):
                self.write(**options)

    def test_shared_buffer(self):
        for bits in (4, 8):
            for deduplicate in (True, False):
                with self.subTest(bits=bits, deduplicate=deduplicate), packed_weights(deduplicate=deduplicate):
                    with self.assertRaisesRegex(Refused, "share a buffer"):
                        self.write(bits, tied=True)

    def broken(self, fault):
        plan = self.write(gain=2, minimum=2.**-24) if fault == "gain" else self.write()

        def change(model, name):
            if not name.endswith("prefill_decode"):
                return False
            sub = model.subgraphs[next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey == b"decode")]
            i = next(i for i, op in enumerate(sub.operators) if model.operatorCodes[op.opcodeIndex].builtinCode == tiny_file.OP.EMBEDDING_LOOKUP
                     and sub.tensors[op.inputs[1]].name == b"embed")
            op, mul = sub.operators[i:i+2]
            if fault == "missing":
                op.outputs = mul.outputs
                del sub.operators[i+1]
            elif fault in ("factor", "gain"):
                factor = sub.tensors[mul.inputs[1]]
                if fault == "gain":
                    # The scalar and its label agree with each other, but disagree with the vector prompts.
                    sub.tensors[op.outputs[0]].name = b"token_lift_10_4.0"
                wrong = 4 * 2.**-10 if fault == "gain" else 2.**-12
                model.buffers[factor.buffer].data = np.array([wrong], "<f4").view("u1")
            else:
                q = sub.tensors[op.inputs[1]].quantization
                q.scale = q.scale.copy()
                q.scale[-1] *= 2
            return True

        changed(self.new, self.other, change)
        with self.assertRaises(Refused):
            plan.compare(self.other)
        self.assertFalse(compare_weights(File(self.old), File(self.other), 1).passed)
        self.assertIs(sixteen.check(Container(self.other), 1).passed, False)

    def test_wrong_factor(self):
        self.broken("factor")

    def test_missing_factor(self):
        self.broken("missing")

    def test_wrong_folded_gain(self):
        self.broken("gain")

    def test_one_wrong_row(self):
        self.broken("row")

    def test_draft(self):
        self.write()
        folder = write_drafter(self.folder / "draft", DSPARK)
        args = arguments(self.new, folder, self.other, "--drafts", "3", "--no-gpu")
        both = drafting.Both(args, find_model(str(folder)))
        both.prove()
        self.assertEqual(both.drafter.table_scale, 1)
        with ThreadPoolExecutor(1) as pool, patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
            both.read_weights(pool)
        both.write(self.other)
        file = File(self.other)
        _, sub, _ = lookup(file, "verify")
        ops = [i for i, o in enumerate(sub.operators) if file.decoder.name(o) == lift.LOOKUP and sub.tensors[o.inputs[1]].name == b"embed"]
        self.assertEqual(len(ops), 2)
        for i in ops:
            self.assertEqual(file.decoder.name(sub.operators[i+1]), "MUL")
            self.assertEqual(file.decoder.constant(sub.tensors[sub.operators[i+1].inputs[1]]).item(), 2.**-13)
        lines = list(islice(check_drafts.lines(both, self.other, args), 3))
        self.assertEqual([name for name, result in lines if result.passed], ["graphs", "numbers", "range"], lines)

        def drop(model, name):
            if not name.endswith("prefill_decode"):
                return False
            verify = model.subgraphs[next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey == b"verify")]
            i = ops[1]
            verify.operators[i].outputs = verify.operators[i+1].outputs
            del verify.operators[i+1]
            return True

        wrong = self.folder / "verify.litertlm"
        changed(self.other, wrong, drop)
        with self.assertRaisesRegex(Refused, "multiplication"):
            tables(File(wrong))


if __name__ == "__main__":
    unittest.main()
