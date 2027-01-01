"""Write small scales with file, then exercise the actual packed operators of draft."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

from fast import check_drafts, drafting, lift, pack, precision, simulate
from fast.check_conditions import _open
from fast.check_file import File
from fast.check_logits import LIMIT
from fast.container import Container
from fast.draft_range import Product
from fast.find_model import find_model
from fast.plans import plan_for
from fast.stored import StoredMatrix
from tests import draft_fixture as fixture, test_draft_kinds as kinds
from tests.test_dflash2 import SMALL
from tests.test_precision import changed


def tiny_scales(source, target, head):
    """Edit the scales in place so the addresses of expert banks stay valid."""
    file, box = File(source), Container(source)
    data = bytearray(file.map)
    powers = {b"0.qkv": 16, b"0.o": 18, b"embed": 16, b"head": head}
    graphs = [file.decoder, *(g for g in file.helpers if g.model_type == "tf_lite_embedder")]
    for graph in graphs:
        for sub in graph.model.subgraphs:
            for t in sub.tensors:
                if t.name not in powers:
                    continue
                q = t.quantization
                values = graph.constant(sub.tensors[q.details.scales]) if q.details else q.scale
                at = values.ctypes.data - file.bytes.ctypes.data
                data[at:at + values.itemsize] = np.array([2.**-powers[t.name]], values.dtype).tobytes()
    parts = []
    for section in box.sections:
        notes = dict(section.items)
        if section.kind == "TFLiteModel" and section.model_type.endswith("prefill_decode"):
            notes[precision.NOTE] = "fp32"
        parts.append((section.number, notes, lambda s=section: [data[s.begin:s.end]]))
    pack.write_sections(target, parts, box.system, box.version)


def logits(model, signature, token, half):
    call = model.signature(signature)
    graph = call.graph
    n, slots = call.inputs["tokens"].shape[-1], call.inputs["mask"].shape[-1]
    inputs = dict(tokens=np.arange(token, token + n, dtype="i4"), input_pos=np.arange(n, dtype="i4"),
                  mask=np.tri(n, slots, dtype="?"), param_tensor=np.array([0, n, n, 0, 0, 0, 0], "i4"))
    given = {t: inputs[k].reshape(t.shape) if k in inputs else np.zeros(t.shape, "f4") for k, t in call.inputs.items()}

    class Rows(Product):
        def times(self, x):
            # Use the same summation order for each row in verify as for one
            # token in decode, even when BLAS chooses a different batch kernel.
            return np.concatenate([Product.times(self, row[None, :]) for row in x])

    def weight(t):
        if t.type in ("INT4", "INT8") and t.place:
            return Rows(StoredMatrix(graph, t))

    out = simulate.run(graph, [given[t] for t in graph.inputs], weight, single=True, half_width=half)
    return out[graph.outputs.index(call.outputs["logits"])][0, 0]


class Lifted(fixture.DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        model = fixture.original_at(cls.folder, "language")
        base, full, half = [cls.folder / (name + ".litertlm") for name in ("base", "full", "half")]
        made = fixture.model(cls.folder, model, base, "--bits", 8, "--prompt-lengths", 16)
        if made.returncode:
            raise RuntimeError(made.stdout + made.stderr)
        tiny_scales(base, full, 19)
        made = fixture.command(cls.folder, "file", full, half, "--form", precision.FORM, "--threads", 1, "--no-test")
        cls.old = cls.folder / "half.unchecked.litertlm"
        if made.returncode != 1 or not cls.old.exists():
            raise RuntimeError(made.stdout + made.stderr)
        cls.new = cls.folder / "copy.litertlm"
        cls.args = kinds.arguments(cls.old, "copy", cls.new, "--no-test")
        cls.both = drafting.Both(cls.args, None)
        cls.both.read_weights(None)
        cls.both.prove()
        cls.both.write(cls.new)

    def test_copy(self):
        for _, line in islice(check_drafts.lines(self.both, self.new, self.args), 3):
            self.assertTrue(line.passed, line)
        old, new = File(self.old), File(self.new)
        self.assertEqual(old.activation_note, new.activation_note)
        old, new = _open(old), _open(new)
        for token in (0, 27):
            for half in (False, True):
                expected = logits(old, "decode", token, half)
                np.testing.assert_array_equal(logits(new, "decode", token, half), expected)
                scores = logits(new, "verify", token, half)
                self.assertLessEqual(np.max(abs(expected - scores)), LIMIT * np.max(abs(expected)))
        answers = []
        for path, mode in ((self.old, "off"), (self.new, "off"), (self.new, "on")):
            rows, problem, _ = check_drafts.ask(path, "cpu", 1, mode)
            self.assertIsNone(problem)
            answers.append([row["tokens"] for row in rows])
        self.assertTrue(any(answers[0]))
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(answers[0], answers[2])

    def fault(self, damage, check="graphs"):
        def alter(model, kind):
            if not kind.endswith("prefill_decode"):
                return False
            sub = next(g for g in model.subgraphs if g.name == b"verify")
            op = next(o for o in sub.operators if len(o.inputs) >= 2 and sub.tensors[o.inputs[1]].name == b"0.qkv")
            step = next(s for s in sub.operators if op.inputs[0] in s.outputs)
            self.assertTrue(sub.tensors[step.inputs[1]].name.startswith(lift.PREFIX))
            damage(model, sub, step)
            return True

        wrong = self.work / "wrong.litertlm"
        changed(self.new, wrong, alter)
        lines = list(islice(check_drafts.lines(self.both, wrong, self.args), 2))
        self.assertEqual(lines[-1][0], check, lines)
        self.assertFalse(lines[-1][1].passed, lines)
        self.assertIn("scale", lines[-1][1].sentence)

    def test_wrong_factor(self):
        def wrong(model, sub, step):
            # Still a power of two. Only comparing recovered scales can detect it.
            buffer = model.buffers[sub.tensors[step.inputs[1]].buffer]
            buffer.data = np.array([.125], "<f4").view("u1")
        self.fault(wrong, "numbers")

    def test_missing_factor(self):
        self.fault(lambda model, sub, step: sub.operators.remove(step))

    def test_factor_twice(self):
        def twice(model, sub, step):
            extra = copy.deepcopy(step)
            extra.outputs[0] = len(sub.tensors)
            temp = copy.copy(sub.tensors[step.outputs[0]])
            temp.name = lift.PREFIX + b"result_duplicate"
            sub.tensors.append(temp)
            step.inputs = step.inputs.copy()
            step.inputs[0] = extra.outputs[0]
            sub.operators.insert(sub.operators.index(step), extra)
        self.fault(twice)

    def test_shared_head(self):
        for kind in ("dspark", "dflash", "dflash2"):
            with self.subTest(kind=kind):
                if kind == "dflash2":
                    draft = fixture.write_drafter(self.work / kind, SMALL | dict(vocab_size=128), fixture.LANGUAGE)
                else:
                    draft = fixture.drafter_at(self.work, kind, kind)
                self.check_draft(self.old, draft, kind)

    def check_draft(self, old, source, kind):
        new = self.work / f"{kind}.litertlm"
        a = kinds.arguments(old, source, new, "--no-gpu")
        both = drafting.Both(a, find_model(str(source)))
        with ThreadPoolExecutor(1) as pool:
            both.read_weights(pool)
            both.prove()
            both.write(new)
            for _, line in islice(check_drafts.lines(both, new, a), 3):
                self.assertTrue(line.passed, line)
        self.assertEqual(File(new).activation_note, File(old).activation_note)
        self.assertEqual(both.range["decoder_bits"], 16)
        self.assertIn(both.report()["scales"], "\n".join(both.words(True)))
        return new

    def test_blocks_and_experts(self):
        source = fixture.original_at(self.work, "moe", "qwen3_moe")
        base = self.build(source, "base.litertlm", "--bits", 4, "--prompt-lengths", 16)
        full, old = self.work / "full.litertlm", self.work / "old.litertlm"
        tiny_scales(base, full, 16)
        plan_for(full, [precision.ACCUM]).write(old)
        self.assertEqual(File(old).activation_note, "fp16_fp32_accum")
        draft = fixture.write_drafter(self.work / "draft", SMALL | dict(vocab_size=128), fixture.LANGUAGE)
        self.check_draft(old, draft, "dflash2")

    def test_look_ahead(self):
        kinds.checkpoint(self.work)
        # One reciprocal per row of the head, also used to look up selected words.
        base = kinds.old_file(self.work, output_bits=8)
        full, old = self.work / "full.litertlm", self.work / "half.litertlm"
        tiny_scales(base, full, 19)
        plan_for(full, [precision.FORM]).write(old)
        self.check_draft(old, self.work, "look_ahead")

    def test_external_table(self):
        from tests.test_picture_drafts import qwen

        def table(path):
            file = File(path)
            return [file.bytes[start:end].tobytes() for _, name, start, end in file.sections if name == "tf_lite_embedder"]

        source = self.work / "qwen"
        source.mkdir()
        qwen(source)
        base = self.build(source, "base.litertlm", "--bits", 4, "--output-bits", 4, "--table", 8,
                          "--pictures", "--picture-cells", 12, "--prompt-lengths", 16)
        full, old = self.work / "full.litertlm", self.work / "half.litertlm"
        tiny_scales(base, full, 16)
        plan_for(full, [precision.FORM]).write(old)
        new = self.check_draft(old, source, "look_ahead")
        self.assertTrue(table(full))
        self.assertEqual(table(full), table(old))
        self.assertEqual(table(old), table(new))

    def test_reports(self):
        result, report, done = self.write(self.old, "copy", "--no-test", "--why")
        self.assertEqual(result.read_bytes(), self.new.read_bytes())
        self.assertIn(report["scales"], done.stdout)
        for path in (self.old, result):
            look = fixture.command(self.work, "look", path, "--why", "--json")
            self.ended(look, 0 if path == result else 3)
            said = json.loads(look.stdout)["scales"]
            if path == result:
                self.assertEqual(said, report["scales"])
            else:
                self.assertIn("Draft takes this file. File cannot rewrite it.", said)
                self.assertEqual(json.loads(look.stdout)["exit"], 3)
                plain = fixture.command(self.work, "look", path, "--why")
                self.ended(plain, 3)
                self.assertIn(said, plain.stdout)
