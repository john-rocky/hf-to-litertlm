"""Ranking constants, including the group mask and both sides of the cutoff."""
import json
import subprocess
import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import bias_proof, expert_bias, precision
from fast.check_conditions import _open
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.check_weights import compare_weights
from fast.container import Container
from fast.errors import Refused
from fast.expert_bias import FORM
from fast.inplace import plan_edits
from fast.plans import plan_for
from tests import choice_model, latent_model
from tests.test_original import Folder, run_model, tensors, write_original


def change(file, path, transform, mixing=False):
    """Edit the rows in a small fixture. Keep all other numbers in place."""
    from fast.pack import write_sections

    container = Container(file.path)
    data = bytearray(file.map)
    seen = set()
    model = _open(file)
    for name in model.signature_names:
        graph = model.signature(name).graph
        for choice in bias_proof.choices(graph):
            t = choice.correction
            at, size, _ = t.place
            if at not in seen:
                data[at:at + size] = transform(t.values().flatten()).tobytes()
                seen.add(at)
            if mixing and name == "decode":
                # Gather the corrected scores as weights too.
                reshape = next(o for o in graph.operators if o.kind == "RESHAPE" and o.inputs[0] is choice.uncorrected)
                sig = model.table.tables(7)[model.signature_names.index(name)]
                first, _ = model.table.tables(2)[sig.number(4, "I")].tables(3)[reshape.at].vector(1)
                data[first:first+4] = int(choice.scores.index).to_bytes(4, "little")
    parts = [(s.number, s.items, lambda s=s: [data[s.begin:s.end]]) for s in container.sections]
    write_sections(path, parts, container.system, container.version)
    return File(path)


class Centre(Folder):
    def model(self, base, *forms, kind="minicpm5_moe"):
        weights = tensors(kind)
        rng = np.random.default_rng(10)
        rows = []
        for name, row in weights.items():
            if name.endswith(("correction_bias", ".expert_bias")):
                row[:] = base + rng.uniform(-.1, .1, row.size)
                rows.append(row)
        settings = {"n_group": 2, "topk_group": 1} if "kimi_router.reuse" in forms else {}
        write_original(self.folder, kind, weights, **settings)
        self.rows = rows
        return self.build(*forms)

    def build(self, *forms):
        path = self.folder / "model.litertlm"
        code, log = run_model(self.folder, path, "--threads", 1, "--context", 256, "--bits", 4,
                              *(arg for form in forms for arg in ("--form", form)))
        self.assertEqual(code, 0, log)
        result = File(path)
        line = compare_with_original(result, self.folder, 1)
        self.assertTrue(line.passed, line)
        return result

    def test_midpoint(self):
        for base in (255, 66, -255, -66, 256, 1e15):
            values = np.array([base - .08, base + .01, base + .14], "f4")
            out = expert_bias.centred(values)
            self.assertTrue(expert_bias.same(values, out))
            mid = np.float32((float(values.min()) + float(values.max())) / 2)
            np.testing.assert_array_equal(out, values - mid)
        x = np.array([0., 0., 1.], "f4")
        y = np.array([2**100, 2**100, 2**100], "f4")
        self.assertFalse(expert_bias.same(x, y))
        mixed = np.array([1., .25, 2**-65], "f4")
        self.assertTrue(expert_bias.same(mixed, expert_bias.centred(mixed)))

    def test_model_and_file(self):
        plain = self.model(255)
        for t, original in zip(bias_proof.rows(_open(plain))["decode"], self.rows, strict=True):
            self.assertEqual(t.values().tobytes(), original.tobytes())
        plain.path.unlink()
        model = self.model(255, FORM)
        saved = bias_proof.rows(_open(model))["decode"]
        for t, original in zip(saved, self.rows, strict=True):
            np.testing.assert_array_equal(t.values().ravel(), expert_bias.centred(original))
        old = change(model, self.folder / "old.litertlm", lambda row: row + 255)
        path = self.folder / "new.litertlm"
        result = subprocess.run([sys.executable, "-B", "fast.py", "file", old.path, path, "--form", FORM,
                                 "--no-gpu", "--threads", "1"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        new = File(path)
        for signature in new.decoder.signatures:
            self.assertEqual(len(new.decoder.subgraph(signature).operators), len(old.decoder.subgraph(signature).operators))
        for line in (compare_weights(old, new, 1), compare_with_original(new, self.folder, 1)):
            self.assertTrue(line.passed, line)
        for t, before in zip(bias_proof.rows(_open(new))["decode"], bias_proof.rows(_open(old))["decode"], strict=True):
            np.testing.assert_array_equal(t.values(), expert_bias.centred(before.values()))
        for form in precision.NOTES:
            with self.assertRaisesRegex(Refused, "expert|router"):
                plan_for(old.path, [form])
            with self.assertRaisesRegex(Refused, "expert|router"):
                plan_edits(Container(old.path), [form])

    def test_bad_rows(self):
        model = self.model(66, FORM)

        def one(row):
            row[0] = np.nextafter(row[0], np.float32(np.inf))
            return row

        def two(row):
            row[:2] += [1., 2.]
            return row

        for i, transform in enumerate((one, two, lambda row: row + 66)):
            with self.subTest(i=i):
                wrong = change(model, self.folder / f"bad{i}.litertlm", transform, mixing=i == 2)
                for line in (compare_weights(model, wrong, 1), compare_with_original(wrong, self.folder, 1)):
                    self.assertFalse(line.passed, line)
                if i == 2:
                    with self.assertRaises(Refused):
                        plan_for(wrong.path, [FORM])

        # Inspect the graph given to the checker even when its private copy differs from the file.
        other = change(model, self.folder / "shifted.litertlm", lambda row: row + 66)
        sub = other.decoder.subgraph("decode")
        choice = next(bias_proof.choices(sub, other.decoder))
        reshape = next(o for o in sub.operators if other.decoder.name(o) == "RESHAPE" and o.inputs[0] == choice.uncorrected)
        reshape.inputs = reshape.inputs.copy()
        reshape.inputs[0] = choice.scores
        self.assertFalse(compare_weights(model, other, 1).passed)

    def test_small(self):
        model = self.model(0)
        for t, x in zip(bias_proof.rows(_open(model))["decode"], self.rows, strict=True):
            self.assertEqual(t.values().tobytes(), x.tobytes())
        before = self.folder / "before.litertlm"
        with patch.object(expert_bias, "prepare"):
            code, log = run_model(self.folder, before, "--threads", 1, "--context", 256, "--bits", 4)
        self.assertEqual(code, 0, log)
        a, b = Container(before), Container(model.path)
        for left, right in zip(a.sections, b.sections, strict=True):
            self.assertEqual(left.kind, right.kind)
            self.assertEqual(a.data(left), b.data(right))

    def test_direct(self):
        model = self.model(66, FORM, kind="lfm2_moe")
        for t, x in zip(bias_proof.rows(_open(model))["decode"], self.rows, strict=True):
            np.testing.assert_array_equal(t.values().ravel(), expert_bias.centred(x))

    def test_grouped(self):
        for switches in ((), ("kimi_router.reuse",)):
            with self.subTest(switches=switches):
                file = self.model(66, FORM, *switches, kind="bailing_hybrid")
                old = change(file, self.folder / f"old{len(switches)}.litertlm", lambda row: row + 66)
                plan = plan_for(old.path, [FORM])
                target = self.folder / f"new{len(switches)}.litertlm"
                plan.write(target)
                self.assertTrue(plan.compare(target)["same"])
                line = compare_weights(old, File(target), 1)
                self.assertTrue(line.passed, line)
                graph = _open(old).signature("decode").graph
                choice = next(bias_proof.choices(graph))
                mask = next(o for o in graph.operators if o.kind == "SELECT_V2" and o.inputs[2].place
                            and o.inputs[2].values().min() == np.finfo("f4").min)
                with patch.object(mask.inputs[2], "values", return_value=np.array([0.], "f4")):
                    with self.assertRaises(Refused):
                        bias_proof.prove(graph, choice)
                file.path.unlink()

    def large_checkpoint(self, *forms):
        for path in self.folder.glob("*.safetensors"):
            data = bytearray(path.read_bytes())
            start = 8 + int.from_bytes(data[:8], "little")
            for key, entry in json.loads(data[8:start]).items():
                if key.endswith("correction_bias"):
                    begin, end = entry["data_offsets"]
                    np.frombuffer(data, "<f4", (end - begin)//4, start + begin)[:] += 66.
            path.write_bytes(data)
        file = self.build(FORM, *forms)
        rows = bias_proof.rows(_open(file))["decode"]
        self.assertTrue(rows)
        self.assertTrue(all(abs(t.values()).max() < 1 for t in rows))
        old = change(file, self.folder / "before.litertlm", lambda row: row + 66.)
        path = self.folder / "after.litertlm"
        plan = plan_for(old.path, [FORM])
        plan.write(path)
        self.assertTrue(plan.compare(path)["same"])
        for line in (compare_weights(old, File(path), 1), compare_with_original(File(path), self.folder, 1)):
            self.assertTrue(line.passed, line)

    def test_scheduled(self):
        from concurrent.futures import ThreadPoolExecutor
        from fast.check_model import AgainstTheOriginal, Numbers
        from fast.read_hf import read_model
        from tests.test_nemotron_experts import make

        make(self.folder)
        self.large_checkpoint()
        file = File(self.folder / "model.litertlm")
        with ThreadPoolExecutor(1) as pool:
            numbers = Numbers(file, read_model(self.folder, 256), pool, np.arange(2))
            self.assertTrue(numbers.experts)
        for line in AgainstTheOriginal(file, read_model(self.folder, 256), 1).run():
            self.assertTrue(line.passed, line)

    def test_scheduled_rank(self):
        from tests.test_nemotron_experts import EXPERTS, make

        with patch.dict(EXPERTS, num_experts_per_tok=8):
            make(self.folder)
        self.large_checkpoint("experts.by_rank")

    def test_latent(self):
        latent_model.checkpoint(self.folder, "deepseek_v3")
        self.large_checkpoint()

    def test_rank(self):
        c = choice_model.config()
        c = replace(c, mixture=replace(c.mixture, shares="sigmoid", bias=True, total=2.5))
        original = choice_model.matrix

        def matrix(name, value, folder):
            if name.endswith(".expert_bias"):
                value += 255
            return original(name, value, folder)

        with patch.object(choice_model, "matrix", matrix):
            choice_model.write(self.folder, c, {"top.litertlm": [], "rank.litertlm": ["experts.by_rank"]})
        for i, (name, switches) in enumerate((("top", [FORM, "experts.by_rank"]), ("rank", [FORM]))):
            old = self.folder / f"{name}.litertlm"
            plan = plan_for(old, switches)
            new = self.folder / f"new{i}.litertlm"
            plan.write(new)
            self.assertTrue(plan.compare(new)["same"])
            line = compare_weights(File(old), File(new), 1)
            self.assertTrue(line.passed, line)
