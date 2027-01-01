"""Write small hybrid decoders from checkpoints and check the rows of the gates in the finished files."""
import hashlib
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_original, forms, metadata, model, read_hf
from fast.check_file import File, matrices
from fast.check_logits import Question, Text, _keep_rows, ask
from fast.check_rounding import compare_with_original
from fast.check_run import Program
from fast.container import Container
from fast.errors import Refused
from fast.plans import plan_for
from tests import test_dense_checks as dense
from tests.test_original import Folder, run_model, write_original

JOIN = "gates.joined"
ALL = JOIN, "experts.by_rank", "router.with_gate", "experts.with_dense"
DENSE, EXPERTS = "qwen3_5_text", "qwen3_5_moe_text"


def scores(file):
    text = Text(np.arange(1, 24, dtype="i4"))
    decode = Program(file.decoder, "decode")
    rows = []
    for start in [0, *range(16, len(text.tokens))]:
        p = decode if start else Program(file.decoder, "prefill_16")
        q = Question(p, start, p.count, writes=True)
        ask([q], text, 1, lambda q, name, before, after: _keep_rows(q, name, after, text))
        if start:
            rows.append(q.answers["logits"])
    return np.stack(rows)


def products(file, signature="decode"):
    return {m.label: m for _, m in matrices(file.decoder, signature)}


def graph_and_weights(file):
    c = Container(file.path)
    return hashlib.sha256(b"".join(bytes(c.data(s)) for s in c.sections if s.kind in ("TFLiteModel", "TFLiteWeights"))).hexdigest()


class Joined(Folder):
    def make(self, tag, bits, switches, *args):
        path = self.folder / (tag + ".litertlm")
        options = [word for name in switches for word in ("--form", name)]
        # The tool digest in the provenance changes with every edit.
        with patch("fast.model.of_a_model", return_value={}):
            code, text = run_model(self.folder, path, "--threads", 1, "--bits", bits, "--context", 112, *options, *args)
        self.assertEqual(code, 0, text)
        file = File(path)
        line = compare_with_original(file, self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        for signature in file.decoder.signatures:
            tables = products(file, signature)
            for i in range(3):
                if JOIN in switches:
                    m = tables[f"{i}.zba"]
                    self.assertEqual((m.bits, m.rows, m.columns), (bits, 68, 64))
                    self.assertTrue(tables.keys().isdisjoint(f"{i}.{key}" for key in ("z", "ba", "b", "a")))
                else:
                    self.assertEqual((tables[f"{i}.z"].bits, tables[f"{i}.ba"].bits), (bits, 32))
        return file

    def paired(self, kind, digest):
        write_original(self.folder, kind)
        plain = self.make("plain", 8, ())
        self.assertEqual(graph_and_weights(plain), digest)
        joined = self.make("joined", 8, [JOIN])
        before, after = scores(plain), scores(joined)
        print(kind, "largest score change", np.max(abs(before - after)))
        # Isolate the effect of rounding b and a by putting those numbers into the old float product.
        control = File(plain.path)
        control.bytes = control.bytes.copy()
        apart, together = products(control), products(joined)
        for i in range(3):
            z, ba, zba = apart[f"{i}.z"], apart[f"{i}.ba"], together[f"{i}.zba"]
            np.testing.assert_array_equal(z.floats(0, 64), zba.floats(0, 64))
            ba.codes.view("<f4")[:] = zba.floats(64, 68)
        np.testing.assert_allclose(scores(control), after, atol=1e-4, rtol=1e-4)
        return joined

    def test_dense(self):
        file = self.paired(DENSE, "7f94dd15390f27c8b98be0925b2abebe9bce31a0f791b97344cfaf9f9d62ad25")
        self.check_look(file)
        for fault, role in (("exchange", "b"), ("z", "b"), ("layer", "z")):
            with self.subTest(fault=fault):
                wrong = File(file.path)
                wrong.bytes = wrong.bytes.copy()
                graph = wrong.decoder
                # Move the scales along with the codes, in every signature.
                arrays = []
                for signature in graph.signatures:
                    tensors = {t.name: t for t in graph.subgraph(signature).tensors}
                    rows = [tensors[f"{i}.zba".encode()] for i in (0, 1)]
                    if not arrays:
                        arrays.append([graph.stored(t).reshape(t.shape) for t in rows])
                    for t in rows:
                        t.quantization.scale = t.quantization.scale.copy()
                    arrays.append([t.quantization.scale for t in rows])
                for first, second in arrays:
                    if fault == "exchange":
                        first[64:68] = first[[66, 67, 64, 65]]
                    elif fault == "z":
                        first[64] = first[0]
                    else:
                        first[:] = second
                line = compare_with_original(wrong, self.folder, 1)
                self.assertFalse(line.passed)
                self.assertIn(f"{role} of layer 0", line.sentence)
                print(fault, line.sentence)

    def test_experts(self):
        self.check_look(self.paired(EXPERTS, "b12224224c2164b61b81577091ed39e3b0911f0756c8522f885abdcac2fdbcf1"))

    def check_look(self, file):
        plan = plan_for(str(file.path), preview=True)
        report = plan.report()
        self.assertIn(JOIN, " ".join(plan.words(report)))
        for place in ("prompt", "decode"):
            self.assertEqual(report["form_before"][place]["gates"], "joined")

    def test_four_bits(self):
        for kind, digest in ((DENSE, "875736e67988b3950992a54f22c5e1cb2683179f97cbd5e48f986599e8a75984"),
                             (EXPERTS, "3ad48827a2e450acebc9aa033a1d68a21168a2788114ccf3f4535344d21f5373")):
            with self.subTest(kind=kind):
                write_original(self.folder, kind)
                plain = self.make(kind, 4, ())
                self.assertEqual(graph_and_weights(plain), digest)
                file = self.make(kind + "_joined", 4, [JOIN], "--scales", 64 if kind == DENSE else 32)
                # One block fills a row of the dense model: such a matrix is stored with one scale a row.
                self.assertEqual(products(file)["0.zba"].block, 0 if kind == DENSE else 32)

    def test_all_by_text(self):
        def checkpoint(*args, **kwargs):
            return write_original(*args, **kwargs, num_experts_per_tok=8)

        with patch.object(dense, "write_original", checkpoint):
            author = dense.checkpoint(self.folder, 2)
        with patch.object(model, "text_pieces", return_value=dense.sample()):
            file = self.make("all", 4, ALL, "--scales", 32, "--rounding", "text")
        self.assertEqual(products(file)["0.zba"].block, 32)
        chat = metadata.describe(self.folder, author.config)[2]
        lines = dict(check_original.checks(file.path, chat, author, 1, True))
        self.assertEqual(list(lines), "weights kernels logits control limits prompts agreement products texts sums answers".split())
        for name, line in lines.items():
            self.assertTrue(line.passed, (name, line.sentence))
        self.assertTrue({"z", "b", "a"} <= lines["products"].details["middle"].keys())

    def test_refusals(self):
        with self.assertRaisesRegex(Refused, "original weights"):
            plan_for("unused", [JOIN])
        for kind, reason in (("llama", "linear attention"), (DENSE, "different input")):
            write_original(self.folder, kind)
            c = read_hf.read_settings(self.folder, 112)[2]
            if c.linear_heads:
                with self.assertRaisesRegex(forms.LedgerError, "all graphs"):
                    forms.choose(c, kind, 4, switches=["prompt:" + JOIN])
                c = replace(c, z_gain=True)
            with self.assertRaisesRegex(forms.LedgerError, reason):
                forms.choose(c, kind, 4, switches=[JOIN])
