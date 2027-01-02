"""Decoders with FLOAT16 products and FLOAT32 state."""
import subprocess
import sys
import unittest
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_minicpm5_moe import SETTINGS
from test_nemotron import checkpoint, settings
from test_nemotron_experts import EXPERTS, PATTERN, make, proof
from test_original import Folder, write_original
from fast import decoder, forms, half_products, read_hf, simulate
from fast.check_agreement import next_scores
from fast.check_conditions import compare_conditions
from fast.check_file import File, OPERATORS
from fast.check_half import cpu_path
from fast.check_product_range import Ranges
from fast.check_rounding import compare_with_original
from fast.graph import tfl
from fast.hf_config import to_config
from fast.pack import packed

BOTH = {"form": "max", "prompt": {"products": "fp16"}, "decode": {"products": "fp16"}}
HALF, FULL = tfl.TensorType.FLOAT16, tfl.TensorType.FLOAT32
CPU = "--threads", "1", "--no-gpu"


def command(*args):
    done = subprocess.run([sys.executable, HERE.parent / "fast.py", *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if done.returncode:
        raise AssertionError(done.stdout)
    return done.stdout


def model(folder, name, bits, *extra):
    path = folder / (name + ".litertlm")
    log = command("model", folder, path, "--bits", str(bits), "--context", "256", "--form", "products.fp16", *CPU, *extra)
    return path, log


def kind(model, op):
    code = model.operatorCodes[op.opcodeIndex]
    return "moe" if code.customCode == b"moe" else OPERATORS[code.builtinCode]


class Graphs(unittest.TestCase):
    def test_only_casts(self):
        for pattern in (PATTERN, "M-*-", "EMEE", "E*E"):
            c = to_config(settings(pattern) | (EXPERTS if "E" in pattern else {}), 256)
            for base in ("plain", "max"):
                with self.subTest(pattern=pattern, base=base):
                    def build(form):
                        return tfl.ModelT.InitFromPackedBuf(decoder.write_graph(c, form, (16, 1)), 0)

                    plain, mixed = build(base), build(dict(BOTH, form=base))
                    for a, b in zip(plain.subgraphs, mixed.subgraphs, strict=True):
                        self.compare(plain, mixed, a, b)

    def test_swiglu_boundaries(self):
        c = to_config(SETTINGS, 256)
        for config in (c, forms.pack_dense(c)):
            for base in ("plain", "max"):
                with self.subTest(base=base, packed=config.mixture.inside):
                    plain, mixed = (tfl.ModelT.InitFromPackedBuf(decoder.write_graph(config, form, (16, 1)), 0)
                                    for form in (base, dict(BOTH, form=base)))
                    for a, b in zip(plain.subgraphs, mixed.subgraphs, strict=True):
                        self.compare(plain, mixed, a, b)

    def compare(self, plain, mixed, a, b):
        # The writer appends its temporary tensors. Undo only the two new edges per product.
        n = len(a.tensors)
        for left, right in zip(a.tensors, b.tensors[:n], strict=True):
            self.assertEqual(packed(left), packed(right))
        self.assertTrue(all(t.type == HALF for t in b.tensors[n:]))
        casts = [op for op in b.operators if kind(mixed, op) == "CAST" and max(op.inputs[0], op.outputs[0]) >= n]
        edges = {op.inputs[0]: op.outputs[0] for op in casts}
        self.assertEqual(len(edges), len(casts))
        self.assertEqual(len(casts), len(b.tensors) - n)
        used = set()
        for left, right in zip(a.operators, (o for o in b.operators if o not in casts), strict=True):
            tag = kind(plain, left)
            self.assertEqual(tag, kind(mixed, right))
            right.opcodeIndex = left.opcodeIndex
            right.inputs, right.outputs = right.inputs.copy(), right.outputs.copy()
            if tag == "moe" or tag == "FULLY_CONNECTED" and a.tensors[left.inputs[1]].name.endswith(
                    (b".gate", b".gu", b".up", b".down", b".z", b".channels", b".dt", b".qkv", b".q", b".k", b".v", b".o")):
                x, y = left.inputs[0], right.outputs[0]
                self.assertEqual((edges[x], edges[y]), (right.inputs[0], left.outputs[0]))
                self.assertGreaterEqual(min(edges[x], y), n)
                used.update((x, y))
                right.inputs[0], right.outputs[0] = x, edges[y]
            self.assertEqual(packed(left), packed(right))
        self.assertEqual(used, edges.keys())

    def test_proof(self):
        for pattern in ("M-*-", PATTERN, "EE-M*E-", "EMEE"):
            c = to_config(settings(pattern) | (EXPERTS if "E" in pattern else {}), 256)
            self.check_proofs(c)

    def test_swiglu_proofs(self):
        self.check_proofs(to_config(SETTINGS, 256))

    def check_proofs(self, c):
        types, copies = set(), set()
        original = simulate.run

        def run(graph, *args, **kwargs):
            watch = args[3] if len(args) > 3 else None
            if watch:
                def observe(t, value):
                    seen = copies if graph.model.copy_casts else types
                    seen.add((t.type, value.dtype.name))
                    watch(t, value)
                args = (*args[:3], observe, *args[4:])
            return original(graph, *args, **kwargs)

        with patch("fast.prove.run", run):
            gap = proof(c, BOTH, (16, 1))
        self.assertGreater(gap, 1e-5)
        self.assertLess(gap, half_products.LIMIT)
        self.assertIn(("FLOAT16", "float64"), copies)
        self.assertIn(("FLOAT32", "float64"), copies)
        self.assertIn(("FLOAT16", "float16"), types)
        self.assertIn(("FLOAT32", "float32"), types)
        self.assertNotIn(("FLOAT32", "float64"), types)

    def test_refusals(self):
        c = to_config(settings(), 256)
        for config, path, name, why in ((c, "cpu", "products.fp16", "GPU"), (c, None, "prompt:products.fp16", "together"),
                                        (SimpleNamespace(blocks=(), heads=4, kv_heads=2, cache=256), None, "products.fp16", "32-bit")):
            with self.assertRaisesRegex(forms.LedgerError, why):
                forms.asked_for(name, forms.load()["forms"], config, 4, [path or "webgpu"], "0.21.0")

    def test_block(self):
        """Behind the norm of a block with experts: where the casts stand, and which products have 16 bits."""
        c = to_config(settings("EM") | EXPERTS, 256)
        data = decoder.write_graph(c, BOTH, (16,))
        ours = tfl.ModelT.InitFromPackedBuf(data, 0)
        for t, sub in zip((16, 1), ours.subgraphs):
            names = [kind(ours, o) for o in sub.operators]
            start = names.index("odml.rms_norm") if "odml.rms_norm" in names else next(
                i for i, op in enumerate(sub.operators) if op.builtinOptions2 and op.builtinOptions2.name == b"odml.rms_norm")
            block = sub.operators[start + 1:names.index("moe") + 3]
            picked = "CAST RESHAPE SUB ABS SUB RELU RESHAPE MUL SUM" if t > 1 else "RESHAPE GATHER"
            self.assertEqual(" ".join(kind(ours, o) for o in block),
                             "CAST FULLY_CONNECTED CAST SQUARE CAST FULLY_CONNECTED CAST FULLY_CONNECTED LOGISTIC ADD TOPK_V2 "
                             + ("RESHAPE " if t == 1 else "") + picked + " RESHAPE SUM ADD DIV MUL moe CAST ADD")
            products = [op for op in block if kind(ours, op) in ("FULLY_CONNECTED", "moe")]
            self.assertEqual(products[0].builtinOptions.fusedActivationFunction, 1)
            self.assertEqual(products[0].inputs[0], products[-1].inputs[0])
            self.assertEqual([(kind(ours, op), sub.tensors[op.inputs[0]].type, sub.tensors[op.outputs[0]].type)
                              for op in products],
                             [("FULLY_CONNECTED", HALF, HALF)] * 2 + [("FULLY_CONNECTED", FULL, FULL), ("moe", HALF, HALF)])


class Commands(Folder):
    def test_room_for_both_copies(self):
        from fast.report import needs
        from fast.text_original import TextOriginal

        section = SimpleNamespace(items={"products": "fp16"})
        container = SimpleNamespace(source=SimpleNamespace(size=100), sections=[section])
        old = SimpleNamespace(section=section, container=container, matrices={})
        plan = SimpleNamespace(old=old, own_memory=lambda: 1, output_bytes=lambda: 120)
        self.assertEqual(needs(plan)["with_test"]["temporary_disk_bytes"], 220)
        text = SimpleNamespace(container=container, changes=["template"], output_bytes=plan.output_bytes,
                               source=SimpleNamespace(as_dict=dict), kind="generic", config=SimpleNamespace(cache=128),
                               runtime="0.21.0", notes=[], sentence="ok")
        self.assertEqual(TextOriginal.report(text)["needs"]["with_test"]["temporary_disk_bytes"], 220)
        section.items.clear()
        self.assertEqual(needs(plan)["with_test"]["temporary_disk_bytes"], 120)

    def test_wrapped_disk_error(self):
        from fast.errors import Unusable
        from fast.new_file import named_by_result, waiting_name
        from fast.plans import test_written

        file = SimpleNamespace(sections=(), mamba_fault=lambda: None, activation_note="fp32", half_products=True, casts_in_place=False, only_on_a_gpu=True, passes=None,
                               decoder=SimpleNamespace(signatures={}))
        new, output, report = self.folder / "out.litertlm", {}, {}
        waiting = Path(waiting_name(new))
        waiting.touch()
        error = Unusable("cpu.litertlm can not be written: [Errno 28] No space left on device")
        with (patch("fast.check_file.File", return_value=file), patch("fast.check._lines", side_effect=error),
              named_by_result(new, output)):
            output["passed"] = test_written("old", waiting, new, False, 1, report, no_gpu=True)
        self.assertFalse(report["test"]["finished"])
        self.assertIn("disk is full", report["test"]["verdict"])
        self.assertTrue(waiting.exists())

    def test_short_gpu_answer_for_text(self):
        from contextlib import nullcontext
        from fast.check import test_report
        from fast.check_file import Line
        from fast.check_opens import Probe, _line

        file = SimpleNamespace(sections=(), path="file", decoder=SimpleNamespace(slots=lambda: 256, signatures={}), mamba_fault=lambda: None,
                               activation_note="fp32", half_products=True, only_on_a_gpu=True, passes=None)
        for software in (False, True):
            opened = _line(Probe(True, "answered", {"software": software}), None, True)
            with (patch("fast.check_file.File", return_value=file), patch("fast.check_opens.check_opens", return_value=opened),
                  patch("fast.check_half.cpu_path", side_effect=lambda f: nullcontext("copy")),
                  patch("fast.check_answers.compare_answers", return_value=Line(True, "CPU ok", {"gpu": False}))):
                result = test_report("old", "new", answers_only=True, output_name="out")
            self.assertEqual((result["finished"], result["passed"]), (not software, not software))
            self.assertEqual("short prompt" in result["verdict"], not software)


    def test_roundings(self):
        for experts in (True, False):
            make(self.folder)
            if not experts:
                path = self.folder / "tokenizer.json"
                tokenizer = path.read_bytes()
                checkpoint(self.folder)
                path.write_bytes(tokenizer)
            text = ("--rounding", "text", "--text", self.folder / "text.json", "--scales", "row")
            for bits, args in ((8, ()), (4, ()), (4, text)):
                with self.subTest(experts=experts, bits=bits, text=bool(args)):
                    path, log = model(self.folder, f"{experts}-{bits}-{len(args)}", bits, *args)
                    self.assertIn("range     ok", log)
                    self.assertIn("65,504", log)
                    self.assertIn("answers   ok", log)
                    self.assertTrue(File(path).only_on_a_gpu)
                    if args:
                        self.assertIn("texts     ok", log)
                        self.assertIn("products  ok", log)
                    if bits == 4 and not args and experts:
                        self.assertIn("products.fp16", command("look", path))
                        self.assertIn("range     ok", command("test", self.folder, path, *CPU))
                        other = self.folder / "other.litertlm"
                        command("file", path, other, "--form", "decode:attention.two_products", *CPU)
                        self.assertTrue(File(other).half_products)

    def test_selected_experts(self):
        make(self.folder)
        original = read_hf.read_model(self.folder, 256)
        ranges = Ranges(original)
        reads, expert = {}, read_hf.Bank.expert

        def count(bank, e):
            reads.setdefault(bank, []).append(e)
            return expert(bank, e)

        with patch.object(read_hf.Bank, "expert", count):
            next_scores(original, [1], 1, ranges)
        self.assertEqual(len(reads), 2 * PATTERN.count("E"))
        sample = ranges.line().details
        self.assertEqual(sample["tokens"], 1)
        self.assertEqual(sample["unchosen"], (original.config.mixture.experts - 3) * PATTERN.count("E"))
        for choices in reads.values():
            self.assertEqual(len(choices), 3)
            self.assertEqual(len(set(choices)), 3)
        self.assertEqual(set(ranges.maxima), {"Mamba in", "Mamba out", "dense up", "dense down", "shared up", "shared down",
                                               "q", "k", "v", "o", "routed up", "routed product", "routed down"})

    def test_range(self):
        weights = make(self.folder)
        name = "backbone.layers.1.mixer.shared_experts.up_proj.weight"
        weights[name] *= 3000
        config = self.folder / "config.json"
        before = config.read_bytes()
        write_original(self.folder, "llama", weights)
        config.write_bytes(before)
        original = read_hf.read_model(self.folder, 256)
        ranges = Ranges(original)
        next_scores(original, list(range(64)), 1, ranges)
        line = ranges.line()
        self.assertFalse(line.passed)
        self.assertGreater(line.details["maxima"]["shared down"]["read"], 65504)
        self.assertIn("shared down", line.sentence)
        out = self.folder / "overflow.litertlm"
        done = subprocess.run([sys.executable, HERE.parent / "fast.py", "model", self.folder, out, "--bits", "8",
                               "--context", "256", "--form", "products.fp16", *CPU],
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("range     FAILED", done.stdout)
        self.assertIn("shared down", done.stdout)
        for peak, passed, warning in ((16375, True, False), (16376, True, True), (65504, True, True), (65505, False, False)):
            ranges.maxima = {"o": {"write": peak}}
            self.assertEqual((ranges.line().passed, ranges.line().details["warning"]), (passed, warning))

    def test_faults(self):
        make(self.folder)
        path, _ = model(self.folder, "faults", 4, "--no-test")
        for issue in ("router", "full", "missing", "duplicate", "state", "scale", "backend"):
            with self.subTest(issue=issue):
                file = File(path)
                g = file.decoder
                s = g.subgraph("decode")
                products = {s.tensors[o.inputs[1]].name: o for o in s.operators if g.name(o) == "FULLY_CONNECTED"}
                up = products[b"1.up"]
                if issue == "router":
                    products[b"weight:1.expert_router"].inputs = [up.inputs[0], *products[b"weight:1.expert_router"].inputs[1:]]
                elif issue == "full":
                    down = products[b"1.down"]
                    front = next(o for o in s.operators if down.inputs[0] in o.outputs)
                    back = next(o for o in s.operators if down.outputs[0] in o.inputs)
                    s.operators.remove(front)
                    s.operators.remove(back)
                    for i in (down.inputs[0], down.outputs[0]):
                        s.tensors[i].type = FULL
                    down.inputs = [front.inputs[0], *down.inputs[1:]]
                    down.outputs = [back.outputs[0]]
                elif issue in ("missing", "duplicate"):
                    back = next(o for o in s.operators if up.outputs[0] in o.inputs)
                    if issue == "missing":
                        s.operators.remove(back)
                    else:
                        moe = next(o for o in s.operators if kind(g.model, o) == "moe")
                        front = copy(next(o for o in s.operators if up.inputs[0] in o.outputs))
                        front.outputs = [len(s.tensors)]
                        s.tensors.append(copy(s.tensors[up.inputs[0]]))
                        s.operators.insert(s.operators.index(moe), front)
                        moe.inputs = [front.outputs[0], *moe.inputs[1:]]
                elif issue == "state":
                    s.tensors[g.ports("decode")[1]["kv_cache_mr_0"]].type = HALF
                elif issue == "backend":
                    file.only_on_a_gpu = False
                else:
                    moe = next(o for o in s.operators if kind(g.model, o) == "moe")
                    table = g.stored(s.tensors[moe.inputs[4]])
                    offset = table.ctypes.data - file.bytes.ctypes.data
                    with path.open("r+b") as stream:
                        stream.seek(offset)
                        stream.write((table.view("<f2")[:1] * 2).tobytes())
                weight = compare_with_original(file, self.folder, 1)
                self.assertFalse(weight.passed, weight)
                if issue == "scale":
                    self.assertIn("1024", weight.sentence)
                else:
                    self.assertFalse(compare_conditions(None, file).passed)
        with cpu_path(File(path)) as temp:
            self.assertFalse(File(temp).only_on_a_gpu)
        self.assertFalse(temp.exists())
