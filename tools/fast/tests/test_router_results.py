"""Unused top scores may leave the public signature. The routing computation must agree."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tiny_file
from test_experts import write
from fast.errors import Refused
from fast.plans import Whole
from fast.read_lm import read


class RouterResults(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.old = Path(temp.name, "old.litertlm")

    def make(self, output=0, **options):
        sign = tiny_file._Graph.sign

        def expose(g, name, inputs, outputs):
            for i, op in enumerate(g.sub.operators):
                if len(op.outputs) == 2 and g.sub.tensors[op.outputs[1]].type == tiny_file.TYPE.INT32:
                    outputs[f"unnamed_output_{i}"] = op.outputs[output]
            sign(g, name, inputs, outputs)

        with patch.object(tiny_file._Graph, "sign", expose):
            write(self.old, first=True, offset=True, **options)

    def test_only_scores(self):
        self.make()
        plan = Whole(self.old)
        new = self.old.with_name("new.litertlm")
        plan.write(new)
        self.assertTrue(plan.compare(new)["same"])
        again = read(new)
        self.assertFalse(any(n.startswith("unnamed_output_") for n in again.decode.outputs))
        again.prove()
        self.make(output=1)
        with self.assertRaisesRegex(Refused, "unnamed_output"):
            read(self.old)

    def test_changed_router(self):
        self.make(fault="numbers")
        with self.assertRaises(Refused):
            read(self.old).prove()
