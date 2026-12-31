"""Small scales in a table and in products, through both writers and the checks on the finished file."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_file import fast
from test_inplace import OddDecoder, no_angles, weights_inside
from test_original import write_original

from fast import check, lift, precision
from fast.check_file import File, TYPE
from fast.check_inplace import compare_graphs
from fast.check_lift import Restored
from fast.check_logits import LIMIT
from fast.check_weights import compare_weights
from fast.container import Container
from fast.errors import Refused
from fast.inplace import find_decoder, plan_edits, plan_of_pair
from fast.pack import oldest_runtime, packed, with_oldest_runtime, write_sections
from fast.plans import plan_for
from fast.read_lm import read


def changed(source, target, change, note=False):
    """Plant a fault in one graph only, and give the file fresh hashes."""
    c = Container(source)
    parts = []
    for s in c.sections:
        data, notes = c.data(s), dict(s.items)
        if s.kind == "TFLiteModel":
            model = tiny_file.tfl.ModelT.InitFromPackedBuf(data, 0)
            if change(model, s.model_type):
                data = packed(model, b"TFL3")
            if note and s.model_type.endswith("prefill_decode"):
                notes[precision.NOTE] = note if isinstance(note, str) else "fp32"
        parts.append((s.number, notes, lambda data=data: [data]))
    write_sections(target, parts, c.system, c.version)


def small(path, bits=8, vectors=False, power=17, decoder=tiny_file._Decoder, zero_only=False, packed_table=False, tied=False):
    generate = tiny_file._random_weights

    def weights(*args):
        data = generate(*args)
        codes, scales = data["embed"]
        scales[:] /= 4
        codes[1], scales[1] = 0, 2.0**-50
        if not zero_only:
            scales[0] = 2.0**(-14 - power)
            data["0.q"][1][2, 0] = 2.0**-16
        if packed_table:
            codes[0] = 0
            codes[0, 1] = -8  # the only nonzero code lies in the high nibble
            scales[1] = 2.0**-22
            data["embed"] = np.clip(codes, -8, 7), np.repeat(scales.astype("<f2"), 3, axis=1)
        if tied:
            data["head"] = data["embed"]
        return data

    with patch.object(tiny_file, "_random_weights", weights), patch.object(tiny_file, "_Decoder", decoder):
        tiny_file.write_tiny_file(path, bits, vectors=vectors, prompts=(16, 4), cache=64)


def first(model, kind, graph=0):
    sub = model.subgraphs[graph]
    return next(op for op in sub.operators if model.operatorCodes[op.opcodeIndex].builtinCode == kind)


class Precision(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source, self.old, self.new, self.wrong = [Path(folder.name) / f"{n}.litertlm" for n in ("source", "old", "new", "wrong")]

    def test_constant_half_rounding_boundary(self):
        for sign in (-1, 1):
            self.assertFalse(precision._too_large(np.float32(sign * 65519)))
            self.assertTrue(precision._too_large(np.float32(sign * 65520)))

    def test_existing_token_table_in_half_precision(self):
        generate = tiny_file._random_weights

        def weights(*args):
            data = generate(*args)
            codes, scales = data["embed"]
            codes[13], scales[13] = 109, 600
            codes[13, -1] = code
            return data

        for code in (109, 127):
            with self.subTest(code=code), patch.object(tiny_file, "_random_weights", weights):
                tiny_file.write_tiny_file(self.source, cache=64, prompts=(16, 4))
                old, ready = (self.old.with_name(f"{name}{code}.litertlm") for name in ("old", "ready"))
                changed(self.source, old, lambda *_: False, True)
                plan_for(old).write(ready)
                for path, in_place in ((old, False), (ready, True)):
                    with self.subTest(in_place=in_place):
                        if code == 109:
                            plan = plan_for(path, [precision.FORM], in_place=in_place)
                            self.assertEqual(plan.report()["rewrite"], "in_place" if in_place else "whole")
                        else:
                            with self.assertRaisesRegex(Refused, "token vector.*16 bits"):
                                plan_for(path, [precision.FORM], in_place=in_place)

    def test_product_bits(self):
        """Let the CPU delegate run the complete product, including its own rounding of the input."""

        def run(data, x):
            cpu = Interpreter(model_content=data, num_threads=1)
            cpu.allocate_tensors()
            self.assertIn("DELEGATE", [op["op_name"] for op in cpu._get_ops_details()])
            return cpu.get_signature_runner("run")(x=x)["y"]

        for bits in (8, 4):
            for k in (1, 4):
                with self.subTest(bits=bits, k=k):
                    rng = np.random.default_rng(57)
                    limit = 2**(bits - 1)
                    codes = rng.integers(-limit, limit, (32, 128), dtype="i1")
                    scales = rng.uniform(.001, .01, (32, 1 if bits == 8 else 4)).astype("f4" if bits == 8 else "f2")
                    scales[0, 0] = 2.0**(-14 - k)
                    model = tiny_file._Model({"w": (codes, scales)})
                    g = tiny_file._Graph(model, "run")
                    x = g.input([7, 128])
                    g.sign("run", {"x": x}, {"y": g.product(x, "w")})
                    before = model.serialize()
                    graph = lift.assembled([before], {})
                    plan = lift.Lifts(graph)
                    self.assertEqual(list(plan.changes.values()), [k])
                    after = b"".join(plan.write())
                    compare_graphs(graph, Restored(lift.assembled([after], {})).tables(), {})
                    data = rng.normal(size=(7, 128)).astype("f4")
                    a, b = run(before, data), run(after, data)
                    self.assertEqual(a.tobytes(), b.tobytes(), np.abs(a - b).max())

    def test_shared_input(self):
        weights = tiny_file._random_weights(tiny_file.SIZES, 8, np.random.default_rng(7))
        for name, k in (("0.q", 1), ("0.k", 1), ("0.v", 2)):
            weights[name][1][0] = 2.0**(-14 - k)
        model = tiny_file._Model(weights)
        g = tiny_file._Graph(model, "run")
        x = g.input([1, 48])
        g.sign("run", {"x": x}, {n: g.product(x, n) for n in ("0.q", "0.k", "0.v", "1.q")})
        old = lift.assembled([model.serialize()], {})
        plan = lift.Lifts(old)
        self.assertEqual(plan.count("run"), {"MUL": 2})
        graph = lift.assembled(plan.write(), {})
        sub = lift.read_tables(graph).subgraphs[0]
        a, q, key, b, v, plain = sub.operators
        self.assertEqual((a.inputs[0], b.inputs[0], plain.inputs[0]), (x, x, x))
        self.assertEqual((q.inputs[0], key.inputs[0], v.inputs[0]), (a.outputs[0], a.outputs[0], b.outputs[0]))
        compare_graphs(old, Restored(graph).tables(), {})

    def test_selected_rows(self):
        codes, scales = np.ones((64, 32), "i1"), np.full((64, 1), .01, "f4")
        scales[1], scales[4], scales[55] = 2.0**-15, 2.0**-30, 300
        codes[[4, 10, 38]] = 0
        scales[38] = 40000  # It would overflow if the tool raised the scale of this empty row.
        model = tiny_file._Model({"w": (codes, scales)})
        g = tiny_file._Graph(model, "run")
        x = g.input([1, 32])
        g.sign("run", {"x": x}, {"y": g.product(x, "w")})
        for kind in (TYPE.INT8, TYPE.INT4):
            i = g.tensor([4, 4], kind, data=bytes(16 if kind == TYPE.INT8 else 8))
            g.sub.tensors[i].quantization = tiny_file.tfl.QuantizationParametersT()
        graph = lift.assembled([model.serialize()], {})
        buffer = g.sub.tensors[g.sub.operators[0].inputs[1]].buffer
        p = graph.inside[buffer]
        with patch.object(graph.source, "read", wraps=graph.source.read) as read:
            plan = lift.Lifts(graph)
            size = plan.size
        self.assertEqual(plan.rows, 1)
        self.assertEqual([(at - p.at, n) for (at, n), _ in read.call_args_list if p.at <= at < p.at + p.count],
                         [(32, 32), (4 * 32, 32), (38 * 32, 32), (55 * 32, 32)])
        pieces = plan.write()
        self.assertEqual(size, sum(map(len, pieces)))
        compare_graphs(graph, Restored(lift.assembled(pieces, {})).tables(), {})
        codes[55, -1] = -128
        model.schema.buffers[buffer].data = codes.view("u1").ravel()
        with self.assertRaisesRegex(Refused, "range of 16 bits"):
            lift.Lifts(lift.assembled([model.serialize()], {}))

    def test_again(self):
        small(self.source)
        changed(self.source, self.old, lambda *_: False, True)
        plan = plan_for(self.old, [precision.FORM])
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        data = self.new.read_bytes()
        for args in (("look", self.new), ("file", self.new, self.wrong, "--no-test")):
            for forms in ((), ("--form", precision.FORM)):
                code, words = fast(*args, *forms)
                self.assertEqual(code, 3, words)
                self.assertIn("already asks for 16-bit floats", words)
                self.assertEqual(self.new.read_bytes(), data)
                self.assertFalse(self.wrong.exists())

    def test_accumulation_with_small_scales(self):
        small(self.source, 4, vectors=True)
        changed(self.source, self.old, lambda *_: False, "fp32")
        half = plan_for(self.old, [precision.FORM])
        half.write(self.new)
        runtime = "0.21.0"
        for note in ("fp32", "fp16", None):
            with self.subTest(note=note):
                if note != "fp32":
                    self.old.unlink()
                    changed(self.source, self.old, lambda *_: False, note)
                plan = plan_for(self.old, [precision.ACCUM])
                self.assertTrue(plan.lifts)
                self.assertEqual(plan.report()["meant_for"]["oldest_runtime"], runtime)
                self.assertEqual("the file asks a GPU for 32-bit floats" in plan.report()["slow"], note == "fp32")
                plan.write(self.wrong)
                self.assertTrue(plan.compare(self.wrong)["lifted"])
                a, b = Container(self.new), Container(self.wrong)
                self.assertEqual(find_decoder(b).items[precision.NOTE], "fp16_fp32_accum")
                self.assertEqual(oldest_runtime(b), runtime)
                for x, y in zip(a.sections, b.sections, strict=True):
                    self.assertEqual((x.kind, x.model_type), (y.kind, y.model_type))
                    self.assertEqual(with_oldest_runtime(x.number, a.data(x), runtime), b.data(y))
                if note != "fp32":
                    code, words = fast("look", self.old, "--form", precision.ACCUM)
                    self.assertEqual(code, 0, words)
                    self.assertIn("sums in matrix products go from 16 to 32 bits, which can be slower and more exact", words)
                self.wrong.unlink()

    def test_retest_needs_gpu(self):
        import subprocess

        tiny_file.write_tiny_file(self.source)
        changed(self.source, self.old, lambda *_: False, "fp32")
        for form in (precision.FORM, precision.ACCUM):
            with self.subTest(form=form):
                new = self.new.with_name(form + ".litertlm")
                plan_for(self.old, [form]).write(new)
                done = subprocess.run([sys.executable, HERE.parent / "fast.py", "test", self.old, new, "--threads", "1", "--no-gpu", "--json"], capture_output=True, text=True)
                self.assertEqual(done.returncode, 1, done.stderr)
                report = json.loads(done.stdout)
                self.assertEqual(report["checks"][0]["name"], "weights")
                self.assertEqual(report | check.GPU_PENDING, report)

    def test_variable_context_in_half_precision(self):
        tiny_file.write_tiny_file(self.source, cache=4099)
        changed(self.source, self.old, lambda *_: False, True)
        code, words = fast("file", self.old, self.new, "--form", precision.FORM, "--no-test", "--threads", 1)
        self.assertEqual(code, 1, words)
        self.assertTrue(self.new.with_suffix(".unchecked.litertlm").exists(), words)

    def test_model_with_a_long_context(self):
        """Behind more than 4,096 tokens a GPU adds up in 32 bits, and only there: the note costs older versions of the runtime."""
        original = self.new.with_name("original")
        original.mkdir()
        write_original(original, "llama")
        report = self.new.with_suffix(".json")
        note = "fp16_fp32_accum"
        for context, more, wanted, runtime in ((4096, (), None, "0.20.0"), (4100, (), note, "0.21.0"), (8192, (), note, "0.21.0"), (8192, ("--path", "cpu"), None, "0.20.0")):
            with self.subTest(context=context, more=more):
                code, words = fast("model", original, self.new, "--bits", 4, "--context", context, "--no-test", "--json", report, *more)
                self.assertEqual(code, 0, words)
                box = Container(self.new)
                self.assertEqual(find_decoder(box).items.get(precision.NOTE), wanted)
                self.assertEqual(oldest_runtime(box), runtime)
                self.assertEqual(json.loads(report.read_text())["meant_for"]["oldest_runtime"], runtime)
                self.assertEqual("asks a GPU for sums in 32 bits" in words, bool(wanted), words)
                self.assertEqual(read(self.new).config.cache, context)
                self.new.unlink()
                report.unlink()
        code, words = fast("model", original, self.new, "--bits", 4, "--context", 8192, "--runtime", "0.20.1", "--no-test")
        self.assertEqual(code, 2, words)
        self.assertIn("--context 4096, or --path cpu", words)
        code, words = fast("model", original, self.new, "--bits", 4, "--context", 8192, "--form", precision.ACCUM, "--no-test")
        self.assertEqual(code, 2, words)
        self.assertIn("model asks for them itself", words)
        self.assertEqual(list(self.new.parent.glob("*.litertlm")), [])

    def test_accumulation_with_cpu_checks(self):
        small(self.source, 4, vectors=True)
        changed(self.source, self.old, lambda *_: False, "fp32")
        report = self.new.with_suffix(".json")
        code, words = fast("file", self.old, self.new, "--form", precision.ACCUM, "--threads", 1, "--json", report)
        unchecked = self.new.with_suffix(".unchecked.litertlm")
        self.assertEqual((code, unchecked.exists(), self.new.exists()), (1, True, False), words)
        self.assertIn("unchecked GPU verification is incomplete", words)
        self.assertIn("--gpu", words)
        report = json.loads(report.read_text())
        self.assertEqual(report["meant_for"]["oldest_runtime"], "0.21.0")
        self.assertEqual([line["name"] for line in report["test"]["checks"]], ["weights", "kernels", "logits", "control", "limits", "opens", "answers"])
        self.assertEqual([report["test"][k] for k in ("needs_gpu", "passed", "finished", "exit")], [True, False, False, 1], words)
        code, words = fast("test", self.old, unchecked, "--threads", 1)
        self.assertEqual(code, 1, words)
        self.assertIn("CPU checks cannot verify this edit on a GPU", words)
        self.assertIn("--gpu", words)
        changed(unchecked, self.wrong, lambda *_: False, "bad_precision")
        code, words = fast("test", self.old, self.wrong, "--threads", 1)
        self.assertEqual(code, 1, words)
        self.assertIn("bad_precision", words)

    def test_the_name_while_only_a_gpu_can_tell(self):
        """All checks on a CPU pass, so the new file has not failed. It waits for a GPU, and its name says that."""
        tiny_file.write_tiny_file(self.source, cache=2048, prompts=(256, 16))
        plain, fp32 = self.old, self.old.with_name("fast.litertlm")
        changed(self.source, plain, lambda *_: False, "fp32")
        code, words = fast("file", plain, fp32, "--threads", 2, "--no-gpu")
        self.assertEqual(code, 0, words)
        for old, edited in ((plain, False), (fp32, True)):  # the second pair differs in this one edit, and has checks of its own
            with self.subTest(edited=edited):
                new = self.new.with_name(f"new{edited}.litertlm")
                unchecked, report = new.with_suffix(".unchecked.litertlm"), new.with_suffix(".json")
                code, words = fast("file", old, new, "--form", precision.FORM, "--threads", 2, "--no-gpu", "--json", report)
                self.assertEqual((code, unchecked.exists(), new.with_suffix(".failed.litertlm").exists()), (1, True, False), words)
                report = json.loads(report.read_text())
                self.assertEqual((report["output"]["path"], report["test"].get("needs_gpu", False), report["test"]["finished"]), (str(unchecked), True, False))
                self.assertTrue(all(line["passed"] is not False for line in report["test"]["checks"]), words)
                self.assertIn("GPU verification is incomplete", report["why_not"])
                self.assertEqual(words.count("On the target GPU, run"), 1, words)
                self.assertIn(f"test {old} {unchecked} --gpu", words)

    def test_accumulation_keeps_existing_lifts(self):
        small(self.source)
        changed(self.source, self.old, lambda *_: False, "fp32")
        half = plan_for(self.old, [precision.FORM])
        self.assertTrue(half.lifts)
        half.write(self.new)
        mixed = plan_for(self.new, [precision.ACCUM])
        self.assertEqual(mixed.report()["rewrite"], "in_place")
        self.assertFalse(mixed.plan.lifts)
        mixed.write(self.wrong)
        self.assertTrue(mixed.compare(self.wrong)["same"])
        self.assertTrue(plan_of_pair(self.new, self.wrong).check(self.wrong)["passed"])
        a, b = Container(self.new), Container(self.wrong)
        self.assertEqual(a.data(find_decoder(a)), b.data(find_decoder(b)))

    def test_draft_names_raised_scales(self):
        """`draft` cannot read factors yet. It says what to do instead, and only for a file that has them."""
        from fast.rewrite import Rewrite

        small(self.source)
        changed(self.source, self.old, lambda *_: False, "fp32")
        plan_for(self.old, [precision.FORM]).write(self.new)
        with self.assertRaisesRegex(Refused, "raised the small scales.*with the command model"), lift.named_as_the_reason(Container(self.new)):
            Rewrite(self.new, (), anyway=True)
        with self.assertRaisesRegex(Refused, "another reason"), lift.named_as_the_reason(Container(self.old)):
            raise Refused("another reason")

    def test_lifted_by_one_of_two_programs(self):
        """Two programs wrote two files of one model, and one of them lifted small scales: the weights are the same. A factor that nothing undoes, and another code, are found."""
        small(self.source)
        changed(self.source, self.old, lambda *_: False, "fp32")
        half = plan_for(self.old, [precision.FORM])
        self.assertTrue(half.lifts)
        half.write(self.new)
        old, new = File(self.old), File(self.new)
        for pair in ((old, new), (new, old), (new, new)):
            line = compare_weights(*pair, 1, related=False)
            self.assertTrue(line.passed, line.sentence)

        def factor(model, _):
            t = next((t for sub in model.subgraphs for t in sub.tensors if (t.name or b"").startswith(lift.PREFIX + b"factor")), None)
            if t is not None:
                model.buffers[t.buffer].data = (np.array(model.buffers[t.buffer].data, "u1").view("<f4") * 2).view("u1")
            return t is not None

        changed(self.new, self.wrong, factor)
        self.assertFalse(compare_weights(old, File(self.wrong), 1, related=False).passed)
        data = bytearray(self.old.read_bytes())
        data[next(m.at for m in read(self.old).matrices.values() if m.bits == 8)] ^= 1
        self.wrong.write_bytes(data)
        self.assertFalse(compare_weights(File(self.wrong), new, 1, related=False).passed)

    def test_accumulation_refusals(self):
        tiny_file.write_tiny_file(self.source)
        form = ("--form", precision.ACCUM)
        for flag in ((), ("--in-place",)):
            for more, words in ((["--form", precision.FORM], "Choose only one"), (["--runtime", "0.20.0"], "requires LiteRT-LM 0.21.0")):
                with self.subTest(flag=flag, more=more):
                    code, text = fast("look", self.source, *form, *flag, *more)
                    self.assertEqual(code, 2, text)
                    self.assertIn(words, text)
            for note, words in (("fp16_fp32_accum", "already asks for fp16_fp32_accum"), ("fp32_fp16", "a mixture of 16 and 32 bits")):
                with self.subTest(flag=flag, note=note):
                    self.old.unlink(missing_ok=True)
                    changed(self.source, self.old, lambda *_: False, note)
                    code, text = fast("look", self.old, *form, *flag)
                    self.assertEqual(code, 3, text)
                    self.assertIn(words, text)

    def test_table_for_a_gpu_in_16_bits(self):
        """A file that computes in 16 bits already: its table may not move from the processor to the GPU while it has such a row."""
        for note, zero_only, passes in (("fp16", False, False), (False, False, False), ("fp16", True, True), ("fp32", False, True)):
            with self.subTest(note=note, zero_only=zero_only):
                for path in (self.source, self.old):
                    path.unlink(missing_ok=True)
                small(self.source, 4, vectors=True, zero_only=zero_only)
                changed(self.source, self.old, lambda *_: False, note)
                code, words = fast("look", self.old, "--form", "input.tokens")
                self.assertEqual((code, "1 row with nonzero codes and a scale below the GPU rewrite's 2^-14 cutoff" in words), (0, False) if passes else (3, True), words)

    def test_whole(self):
        """One low block in q lifts all of qkv. The CPU table stays as it is."""
        small(self.source, 4, vectors=True)
        changed(self.source, self.old, lambda *_: False, True)
        plan = plan_for(self.old, [precision.FORM])
        self.assertIn("1 row of the decoder's matrices has", " ".join(plan.report()["facts"]))
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        a, b = File(self.old), File(self.new)

        def table_section(file):
            return [file.bytes[start:end].tobytes() for _, name, start, end in file.sections if name == "tf_lite_embedder"]

        self.assertEqual(table_section(a), table_section(b))
        for file in (a, b):
            graph = file.helpers[0]
            table = graph.matrix(graph.subgraph("decode_embedder"), first(graph.model, tiny_file.OP.EMBEDDING_LOOKUP))
            self.assertEqual(table.scales[1, 0], 2.0**-50)
            self.assertEqual(table.scales[0, 0], 2.0**-31)
        graph = b.decoder
        sub = graph.subgraph("decode")
        qkv = next(t for t in sub.tensors if t.name == b"0.qkv")
        self.assertEqual(qkv.type, TYPE.INT4)
        scales = graph.constant(sub.tensors[qkv.quantization.details.scales])
        old = a.decoder
        tensors = {t.name: t for t in old.subgraph("decode").tensors}
        before = np.concatenate([old.constant(tensors[n]) for n in (b"0.q_scales", b"0.k_scales", b"0.v_scales")])
        np.testing.assert_array_equal(scales, 4 * before)
        report = check.test_report(self.old, self.new, threads=1, tell=lambda _: None, no_gpu=True)
        self.assertEqual(report | check.GPU_PENDING, report)
        self.assertTrue(all(line["passed"] is not False for line in report["checks"]), report)
        self.assertEqual(next(x for x in report["checks"] if x["name"] == "logits")["limit"], LIMIT)

        def other_table(model, name):
            if name.endswith("embedder"):
                model.description = b"changed"
                return True

        changed(self.new, self.wrong, other_table)
        self.assertFalse(compare_weights(a, File(self.wrong), 1).passed)
        self.wrong.unlink()

        def one_block(model, name):
            if name.endswith("prefill_decode"):
                sub = model.subgraphs[0]
                t = next(t for t in sub.tensors if t.name == b"0.qkv")
                b = model.buffers[sub.tensors[t.quantization.details.scales].buffer]
                b.data = b.data.copy()
                b.data.view("<f2")[-1] *= 2
                return True

        changed(self.new, self.wrong, one_block)
        self.assertFalse(compare_weights(a, File(self.wrong), 1).passed)

    def test_in_place(self):
        """A prompt cut and an inline table, with a second lookup in another signature."""
        small(self.source, decoder=OddDecoder)
        weights_inside(self.source, self.old, no_angles, {precision.NOTE: "fp32"})
        plan = plan_edits(Container(self.old), [precision.FORM])
        write_sections(self.new, [(k, n, lambda d=d: d if isinstance(d, list) else [d]) for k, n, d in plan.sections], plan.container.system)
        self.assertTrue(plan_of_pair(self.old, self.new).check(self.new)["passed"])
        self.assertIn("2 rows of the decoder", " ".join(plan.facts))
        graph = File(self.new).decoder
        sub = graph.subgraph("decode")
        i = next(i for i, op in enumerate(sub.operators) if graph.name(op) == lift.LOOKUP)
        table = graph.matrix(sub, sub.operators[i])
        self.assertEqual((table.scales[0, 0], table.scales[1, 0]), (2.0**-14, 2.0**-50))
        self.assertEqual([graph.name(op) for op in sub.operators[i + 1:i + 4]], ["MUL", "MINIMUM", "MUL"])

        def plant(model, name):
            sub = model.subgraphs[0]
            table = first(model, tiny_file.OP.EMBEDDING_LOOKUP)
            index = sub.operators.index(table)
            if fault == "MINIMUM":
                op = first(model, tiny_file.OP.MINIMUM)
                model.buffers[sub.tensors[op.inputs[1]].buffer].data = np.array([0.125], "<f4").view("u1")
            elif fault == "power":
                factor = sub.tensors[sub.operators[index + 1].inputs[1]]
                model.buffers[factor.buffer].data = np.array([2.0**-7], "<f4").view("u1")
            elif fault == "missing":
                del sub.operators[index + 1]
            elif fault == "code":
                buffer = model.buffers[sub.tensors[table.inputs[1]].buffer]
                buffer.data = buffer.data.copy()
                buffer.data[-1] ^= 1
            else:
                tensor = next(t for t in sub.tensors if t.name == b"0.k")
                tensor.quantization.scale = tensor.quantization.scale.copy()
                tensor.quantization.scale[-1] *= 2
            return True

        for fault in ("power", "missing", "one row", "code", "MINIMUM"):
            with self.subTest(fault):
                changed(self.new, self.wrong, plant)
                with self.assertRaises(Refused):
                    plan.check(self.wrong)
                self.wrong.unlink()

        def product_fault(model, name):
            sub = model.subgraphs[0]
            product = first(model, tiny_file.OP.FULLY_CONNECTED)
            index = sub.operators.index(product)
            mul = sub.operators[index - 1]
            self.assertEqual(model.operatorCodes[mul.opcodeIndex].builtinCode, tiny_file.OP.MUL)
            self.assertEqual(mul.outputs[0], product.inputs[0])
            if fault == "missing":
                del sub.operators[index - 1]
            elif fault == "power":
                model.buffers[sub.tensors[mul.inputs[1]].buffer].data = np.array([0.5], "<f4").view("u1")
            elif fault == "unlifted":
                other = next(op for op in sub.operators[index + 1:] if op.opcodeIndex == product.opcodeIndex)
                other.inputs = other.inputs.copy()
                other.inputs[0] = mul.outputs[0]
            elif fault == "reader":
                other = next(op for op in sub.operators[index + 1:] if op.opcodeIndex != product.opcodeIndex)
                other.inputs = other.inputs.copy()
                other.inputs[0] = mul.outputs[0]
            elif fault == "input":
                x = mul.inputs[0]
                shape = sub.tensors[x].shape
                other = next(i for i, t in enumerate(sub.tensors) if i != x and t.type == TYPE.FLOAT32 and np.array_equal(t.shape, shape))
                mul.inputs = np.array([other, mul.inputs[1]], "<i4")
            else:
                sub.operators[index - 1:index + 1] = [product, mul]
                product.inputs = np.array([mul.inputs[0], *product.inputs[1:]], "<i4")
                product.outputs, mul.outputs = mul.outputs, product.outputs
                sub.tensors[product.outputs[0]].shape = sub.tensors[mul.outputs[0]].shape
                mul.inputs = np.array([product.outputs[0], mul.inputs[1]], "<i4")
            return True

        for fault in ("missing", "power", "unlifted", "reader", "input", "behind"):
            with self.subTest(product=fault):
                changed(self.new, self.wrong, product_fault)
                with self.assertRaises(Refused):
                    plan.check(self.wrong)
                self.wrong.unlink()

    def test_packed_lookup(self):
        small(self.source, power=3, packed_table=True)
        weights_inside(self.source, self.old, no_angles, {precision.NOTE: "fp32"})
        plan = plan_edits(Container(self.old), [precision.FORM])
        write_sections(self.new, [(k, n, lambda d=d: d if isinstance(d, list) else [d]) for k, n, d in plan.sections], plan.container.system)
        self.assertTrue(plan.check(self.new)["passed"])
        graph = File(self.new).decoder
        sub = graph.subgraph("decode")
        op = next(op for op in sub.operators if graph.name(op) == "EMBEDDING_LOOKUP")
        table = graph.matrix(sub, op)
        self.assertEqual((table.bits, table.scales[0, 0], table.scales[1, 0]), (4, 2.0**-14, 2.0**-19))
        self.assertEqual(table.codes[0, 0], 128)

    def test_tied(self):
        small(self.source, power=2, vectors=True, tied=True)
        changed(self.source, self.old, lambda *_: False, True)
        # Only the product runs in the decoder until the lookup moves there too.
        plan = plan_for(self.old, [precision.FORM])
        plan.write(self.wrong)
        self.assertTrue(plan.compare(self.wrong)["same"])
        self.assertTrue(compare_weights(File(self.old), File(self.wrong), 1).passed)
        with self.assertRaisesRegex(Refused, "Two kinds"):
            plan_for(self.old, [precision.FORM, "input.tokens"])
        self.assertFalse(self.new.exists())

    def test_zero_only(self):
        small(self.source, zero_only=True)
        weights_inside(self.source, self.old, no_angles, {precision.NOTE: "fp32"})
        plan = plan_edits(Container(self.old), [precision.FORM])
        self.assertIn("0 rows of the decoder", " ".join(plan.facts))
        self.assertEqual(plan.sections[-1][2], plan.container.data(find_decoder(plan.container)))

    def test_no_lift(self):
        """With only a low zero row, the header is the sole difference between the two whole rewrites."""
        small(self.source, zero_only=True)
        changed(self.source, self.old, lambda *_: False, True)
        plan_for(self.old).write(self.new)
        plan_for(self.old, [precision.FORM]).write(self.wrong)
        a, b = Container(self.new), Container(self.wrong)
        self.assertEqual(len(a.sections), len(b.sections))
        for x, y in zip(a.sections, b.sections):
            self.assertEqual((x.kind, x.model_type, bytes(a.data(x))), (y.kind, y.model_type, bytes(b.data(y))))

    def test_refused(self):
        small(self.source, power=2)

        def unsafe(model):
            no_angles(model)
            sub = model.subgraphs[0]
            product = first(model, tiny_file.OP.FULLY_CONNECTED)
            table = first(model, tiny_file.OP.EMBEDDING_LOOKUP)
            if fault == "tied":
                product.inputs = np.array([product.inputs[0], table.inputs[1], -1], "<i4")
            elif fault in ("unbounded", "fifth", "sixth"):
                t = sub.tensors[product.inputs[1]]
                t.quantization.scale = t.quantization.scale.copy()
                t.quantization.scale[2] = 2.0**(-19 if fault == "fifth" else -20 if fault == "sixth" else -29)
            elif fault == "activation":
                product.builtinOptions.fusedActivationFunction = 1
            elif fault == "bias":
                product.inputs = np.array([*product.inputs[:2], 0], "<i4")
            else:
                t = sub.tensors[table.inputs[1]]
                t.quantization.scale = t.quantization.scale.copy()
                t.quantization.scale[2] = 40000

        for fault in ("tied", "activation", "bias", "range", "unbounded", "fifth", "sixth"):
            with self.subTest(fault):
                weights_inside(self.source, self.old, unsafe, {precision.NOTE: "fp32"})
                with self.assertRaises(Refused):
                    plan_edits(Container(self.old), [precision.FORM])


if __name__ == "__main__":
    unittest.main()
