"""Small ranges, including empty rows, and signals that need a real walk."""
from pathlib import Path
import io
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import tiny_file
from fast import precision, sixteen_graph
from fast.container import Container, Source
from fast.old_graph import Model
from fast.plans import plan_for
from test_precision import changed, small
from test_sixteen import command


class Graph(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source, self.old, self.new = (Path(folder.name) / f"{n}.litertlm" for n in ("source", "old", "new"))

    def test_unknown_operator_is_incomplete(self):
        tiny_file.write_tiny_file(self.source, cache=32, prompts=(4,), layers=1)

        def unknown(model, kind):
            if not kind.endswith("prefill_decode"):
                return False
            code = next(c for c in model.operatorCodes if c.builtinCode == tiny_file.OP.COS)
            code.builtinCode = code.deprecatedBuiltinCode = tiny_file.OP.CEIL
            return True

        changed(self.source, self.old, unknown)
        result = sixteen_graph.report(Container(self.old))
        self.assertTrue(any("CEIL" in reason for reason in result["incomplete"]), result["incomplete"])

    def test_scales(self):
        small(self.source, power=2)
        changed(self.source, self.old, lambda *_: False, True)
        result = sixteen_graph.report(Container(self.old))
        found = {f["kind"]: f for f in result["findings"]}
        self.assertEqual(found["lookup scale"]["row"], 0)
        self.assertEqual(found["product scale"]["power"], 2)
        self.assertEqual(found["positions"]["first_lost"], 2049)
        self.assertIn("angles", found)
        plan_for(self.old, [precision.FORM]).write(self.new)
        report = sixteen_graph.report(Container(self.new))
        self.assertIn("lift present", [f["status"] for f in report["findings"]])
        self.assertIn("protected", [f["status"] for f in report["findings"]])
        self.assertFalse(any(f["kind"].endswith(" scale") for f in report["findings"]))

    def test_zero(self):
        small(self.old, zero_only=True)
        result = sixteen_graph.report(Container(self.old))
        self.assertFalse(any(f["kind"].endswith(" scale") for f in result["findings"]))
        code, text = command("sixteen", "--graph-only", self.old)
        self.assertEqual(code, 0)
        self.assertIn("next", text)

    def test_ranges(self):
        data = bytes((sixteen_graph.EXTRA + 2) * Source.BLOCK)
        budget = sixteen_graph.Budget(Source(data))
        self.assertIsNone(budget.read(Source.BLOCK, len(data) - Source.BLOCK, weight=True))
        self.assertEqual(budget.bytes(), Source.BLOCK)

    def test_remote(self):
        small(self.old, power=5)
        data = self.old.read_bytes() + bytes(3 * Source.BLOCK)
        address = "https://example.invalid/tiny.litertlm"
        seen = set()

        def part(request, **kwargs):
            first, last = map(int, request.get_header("Range")[6:].split("-"))
            self.assertNotIn(first, seen)
            seen.add(first)
            reply = io.BytesIO(data[first:last+1])
            reply.status, reply.geturl = 206, lambda: address
            reply.headers = {"Content-Range": f"bytes {first}-{last}/{len(data)}"}
            return reply

        with patch("fast.container.urllib.request.urlopen", part):
            result = sixteen_graph.report(Container(address))
        product = next(x for x in result["findings"] if x["kind"] == "product scale")
        self.assertEqual(product["action"], "lift product")
        self.assertEqual(next(x for x in result["findings"] if x["kind"] == "lookup scale")["power"], 5)
        self.assertEqual(result["range_bytes"], len(seen) * Source.BLOCK)
        self.assertLess(result["range_bytes"], len(data) - Source.BLOCK)

    def test_decay(self):
        m = tiny_file._Model({})
        g = tiny_file._Graph(m, "decode")
        x = g.input([1])
        a = g.add(tiny_file.OP.EXP, [x], [1])
        b = g.plus(a, g.floats(1., []))
        g.add(tiny_file.OP.LOG, [b], [1])
        zero = g.plus(x, g.floats(1.e-10, []))
        g.add(tiny_file.OP.RSQRT, [zero], [1])
        large = g.mul(x, g.floats(1.e9, []))
        g.sign("decode", {"x": x}, {"y": large})
        budget = sixteen_graph.Budget(Source(m.serialize()))
        call = Model(budget).signature("decode")
        ops = call.graph.operators
        ops.append(SimpleNamespace(kind="gated_delta_update", inputs=[None]*4 + [ops[2].outputs[0]], added=False, outputs=[]))
        ops.append(SimpleNamespace(kind="odml.gated_delta_block", inputs=[], added=False, at=10, outputs=[]))
        scan = sixteen_graph.Scan(budget)
        scan.signature(call)
        self.assertEqual({key[0] for key in scan.found}, {"decay", "epsilon", "constant"})
        self.assertIn(("decay", "risk"), scan.found)
        self.assertIn(("decay", "protected"), scan.found)
