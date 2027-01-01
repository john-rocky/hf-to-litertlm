"""Linear attention with a token mask shared by the convolution and the update."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import tiny_file
from skeleton import build
from test_file import fast
from test_sliced_filter import Sliced
from tiny_file import OP, TYPE

from fast.container import Container
from fast.errors import Refused
from fast.plans import plan_for
from fast.read_lm import read


class TokenBlocks(Sliced):
    def build(self, signature):
        """Some faults send the tokens through a list of token numbers before the table. It names the token 66 for 65."""
        fault = self.s["fault"] if self.s["damage"] == signature else ""
        if not fault.startswith("map"):
            return super().build(signature)
        numbers, kind = np.arange(258, dtype="<i4"), fault[3:]
        numbers[65] += kind != "right"

        class Graph(tiny_file._Graph):
            def look_up(self, tokens, count, width):
                if kind == "computed":
                    table = self.add(OP.CAST, [self.floats(numbers, [258])], [258], TYPE.INT32, "CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32)
                else:
                    table = self.tensor([258, 1] if kind == "columns" else [258], TYPE.INT32, data=numbers.tobytes())
                if kind == "reshaped":
                    table = self.reshape(table, 258, 1)
                more = [1] * (kind in ("columns", "reshaped"))
                return super().look_up(self.add(OP.GATHER, [table, tokens], [1, count, *more], TYPE.INT32, "GatherOptions"), count, width)

        with patch.object(tiny_file, "_Graph", Graph):
            super().build(signature)

    def flags(self):
        g, t = self.g, self.t
        mask = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.ints(256 if self.fault == "pad" else 257)], [1, t], TYPE.BOOL)
        flags = g.add(OP.CAST, [mask], [1, t], options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32)
        total = g.add(OP.SUM, [flags, g.ints(1)], [1], options="ReducerOptions")
        count = g.add(OP.CAST, [total], [1], TYPE.INT32, "CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32)
        if t == 1:
            product, floats = g.product, g.floats
            row = g.reshape(flags, 1, 1, 1)

            def projected(x, name, *args):
                y = product(x, name, *args)
                return g.mul(y, row) if name.endswith(".x") and self.fault != "unmasked" else y

            g.product = projected
            g.floats = lambda x, shape: flags if shape == [1, 1] and np.isscalar(x) and x == 1 else floats(x, shape)
        return flags, count

    def attention(self, x, layer):
        y = super().attention(x, layer)
        if layer == 2 and self.fault.isdigit():  # this layer has no linear block
            g, t = self.g, self.t
            real = g.add(OP.NOT_EQUAL, [self.inputs["tokens"], g.ints(int(self.fault))], [1, t], TYPE.BOOL)
            y = g.mul(y, g.reshape(g.add(OP.CAST, [real], [1, t], options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32), 1, t, 1))
        if layer == 2 and self.fault.startswith("list"):  # a number for each token, 0 for the token 65
            g, t, numbers = self.g, self.t, np.ones(258, "f4")
            numbers[65] = 0
            shape = [258, 1, 1][: int(self.fault[4:])]
            y = g.mul(y, g.reshape(g.add(OP.GATHER, [g.floats(numbers, shape), self.inputs["tokens"]], [1, t, *shape[1:]], options="GatherOptions"), 1, t, 1))
        return y

    def counted(self, b, *args):
        floats = b.floats

        def numbers(x, shape):
            if self.fault == "short" and shape == [1, self.t]:
                x = np.arange(1, self.t + 1)
                x[-1] -= 1
            return floats(x, shape)

        b.floats = numbers
        return super().counted(b, *args)


class Masked(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.old = Path(temp.name, "old.litertlm")

    def write(self, fault="", damage="prefill_5"):
        original = Path.write_text

        def settings(path, text, *args, **kwargs):
            if path.name == "settings.pbtext" and fault != "undeclared":
                token = 256 if fault == "declared" else 257
                text += f"pad_token {{ token_ids {{ ids: {token} }} }}\n"
            return original(path, text, *args, **kwargs)

        with patch.object(tiny_file, "_Decoder", TokenBlocks), patch.object(Path, "write_text", settings):
            tiny_file.write_tiny_file(self.old, layers=3, hidden=64, cache=67, prompts=(5, 1), prefix="", key=128,
                                      custom=True, fault=fault, damage="decode" if fault == "unmasked" else damage)

    def test_round_trip(self):
        self.write()
        new = self.old.with_name("new.litertlm")
        plan = plan_for(self.old)
        self.assertEqual(plan.report()["rewrite"], "whole")
        plan.write(new)
        self.assertTrue(plan.compare(new)["same"])
        read(new).prove()

    def test_whole_command(self):
        """With all checks: the convolution alone reads the rows with the flag, and the check of its state asks for them."""
        self.write()
        new = self.old.with_name("new.litertlm")
        code, said = fast("file", self.old, new, "--threads", "1")
        self.assertEqual(code, 0, said)
        self.assertRegex(said, r"(?m)^logits +ok")
        self.assertNotIn("names no padding token", said)
        code, said = fast("test", self.old, new, "--threads", "1")
        self.assertEqual(code, 0, said)

    def test_no_token_named(self):
        self.write("undeclared")
        said = " ".join(plan_for(self.old).report()["facts"])
        self.assertIn("treats token 257 as padding", said)
        self.assertIn("names no padding token", said)

    def test_other_masks_by_token(self):
        """The proof draws its tokens at random, so it would hardly meet the one that such a graph treats in another way."""
        for damage in ("decode", "prefill_5"):
            for token, reason in (("65", r"tells other tokens apart than its padding token \(257\)"), ("257", r"for the padding token \(257\) outside its linear attention"),
                                  *((f"list{axes}", r"tells other tokens apart than its padding token \(257\) by their number \(GATHER\)") for axes in (1, 2, 3))):
                with self.subTest(damage=damage, token=token):
                    self.write(token, damage)
                    if (damage, token) == ("decode", "list2"):
                        reason = "two weights that could be embed"  # the reader of the weights meets it first
                    with self.assertRaisesRegex(Refused, reason):
                        plan_for(self.old)

    def test_other_numbers_for_the_tokens(self):
        """Only a constant list with one axis can be read. Any other could name another token, and nothing would show it."""
        for damage in ("decode", "prefill_5"):
            for kind, reason in (("one", "changes token numbers before"), ("computed", r"by their number \(GATHER\)"), ("reshaped", r"by their number \(GATHER\)"),
                                 ("columns", "two weights that could be embed" if damage == "decode" else r"by their number \(GATHER\)")):
                with self.subTest(damage=damage, kind=kind):
                    self.write("map" + kind, damage)
                    with self.assertRaisesRegex(Refused, reason):
                        plan_for(self.old)
            with self.subTest(damage=damage, kind="right"):
                self.write("mapright", damage)
                self.assertEqual(plan_for(self.old).report()["rewrite"], "whole")

    def test_draft(self):
        from composite_draft import make
        from draft_fixture import draft
        from fast.check_file import File

        self.write()
        model = make(self.old, self.old.parent / "draft")
        new = self.old.with_name("combined.litertlm")
        result = draft(self.old.parent, self.old, model, new, "--no-test")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("names no padding token", result.stdout)
        graph = File(new).decoder
        self.assertIn("verify", graph.signatures)
        self.assertEqual(graph.slots(), 64)
        self.write("undeclared")
        result = draft(self.old.parent, self.old, model, new.with_name("undeclared.litertlm"), "--no-test")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("look at   The old linear attention graph treats token 257 as padding", result.stdout)
        self.assertIn("names no padding token", result.stdout)

    def test_faults(self):
        for fault, reason in (("declared", "pad_token 256, but the graph masks token 257"), ("pad", "padding token"), ("short", "count real tokens"), ("unmasked", "two states"),
                              ("mode", "token-by-token"), ("sign", "minus the exponential")):
            with self.subTest(fault=fault):
                self.write(fault)
                with self.assertRaisesRegex(Refused, reason):
                    read(self.old).prove()

    def test_sparse_copy(self):
        self.write()
        source = Container(self.old)
        sections = []
        for i, s in enumerate(source.sections):
            data = bytes(source.data(s))
            self.old.with_suffix(f".{i}.{s.kind}").write_bytes(data)
            sections.append(dict(number=i, begin=s.begin, size=len(data), kind=s.kind, kept=len(data), notes=s.items))
        start = (source.source.size + 16383) // 16384 * 16384
        sections.append(dict(number=len(sections), kind="TFLiteWeights", begin=start, kept=0, size=1 << 26, notes={}))
        manifest = self.old.with_suffix(".json")
        manifest.write_text(json.dumps(dict(system=source.system, sections=sections)))
        target = self.old.with_name("copy.litertlm")
        made = build(manifest, target)
        made.check_hashes()
        self.assertEqual(target.stat().st_size, start + (1 << 26))
        self.assertLess(target.stat().st_blocks * 512, start + (1 << 20))
        self.assertEqual(bytes(made.data(made.sections[-2])), bytes(source.data(source.sections[-1])))
        read(target).prove()
