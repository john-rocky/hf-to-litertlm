"""Joined gates and a second expert rounding in the same decoder, including the long prompt."""
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import numpy as np

from fast import by_inputs, check, check_sums, check_texts, forms, model
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File, is_moe
from fast.check_logits import Question, Text, _keep_rows, ask
from fast.check_run import Program
from tests import wrong_files
from tests.test_dense_checks import sample
from tests.test_expert_checks import byte_tokenizer
from tests.test_finer_scales import plant
from tests.test_joined_gates import ALL, EXPERTS, products
from tests.test_original import Folder, tensors, write_original

CLI = Path(__file__).resolve().parents[1] / "fast.py"
LONG = 512
LAYERS = 10


def checkpoint(folder):
    rng = np.random.default_rng(432)
    data = tensors(EXPERTS)
    embed = rng.normal(size=(259, 6)) @ rng.normal(size=(6, 64))
    embed[:, 32:] *= .08
    data["model.embed_tokens.weight"] = (.1 * embed).astype("f4")
    data["lm_head.weight"] = rng.normal(0, .05, (259, 64)).astype("f4")
    for i in range(4, LAYERS):
        for name, w in list(data.items()):
            if "layers.3." in name:
                data[name.replace("layers.3.", f"layers.{i}.")] = w.copy()
    for name, w in data.items():
        if name.endswith(("out_proj.weight", "o_proj.weight")):
            w *= .02
    for i in range(LAYERS):
        p = f"model.layers.{i}.mlp."
        for part in ("gate", "up", "down"):
            shape = (64, 128) if part == "down" else (128, 64)
            data[p + "shared_expert." + part + "_proj.weight"] = rng.normal(0, .02, shape).astype("f4")
        front = data[p + "experts.gate_up_proj"] = rng.normal(0, .05, (8, 256, 64)).astype("f4")
        down = data[p + "experts.down_proj"] = rng.normal(0, .015, (8, 64, 128)).astype("f4")
        if i == 1:
            front[2, 0] *= .001
            plant(down[2])
    write_original(folder, EXPERTS, data, shared_expert_intermediate_size=128, vocab_size=259, moe_intermediate_size=128, num_experts_per_tok=8,
                   num_hidden_layers=LAYERS, layer_types=["linear_attention"] * 3 + ["full_attention"] * (LAYERS - 3))
    byte_tokenizer(folder / "tokenizer.json")


def greedy(graph, words=None):
    """The scores behind the long prompt and behind 20 words more: the file's own first choices, or the given ones."""
    text = Text(np.arange(LONG + 21, dtype="i4") % 256 + 3)
    prompt, decode = (Program(graph, name) for name in ("prefill_512", "decode"))
    scores = []
    for start in [0, *range(LONG, LONG + 20)]:
        program = decode if start else prompt
        q = Question(program, start, program.count, writes=True)
        ask([q], text, 1, lambda q, name, before, after: _keep_rows(q, name, after, text))
        if start:
            row = q.answers["logits"].reshape(-1)
            scores.append(row)
            text.tokens[start + 1] = row.argmax() if words is None else words[len(scores) - 1]
    return np.stack(scores)


class Together(Folder):
    def command(self, *args, expected=0):
        with patch.object(sys, "argv", [str(CLI), *map(str, args)]), redirect_stdout(StringIO()) as out:
            a = run_path(str(CLI))["arguments"]().parse_args()
            code = a.run(a)
        self.assertEqual(code, expected, out.getvalue())
        return out.getvalue()

    def write(self, name, switches, test=False):
        path = self.folder / (name + ".litertlm")
        options = [word for form in switches for word in ("--form", form)]
        options.extend(("--json", path.with_suffix(".json")) if test else ("--no-test",))
        with patch.object(model, "text_pieces", return_value=sample()), patch.object(by_inputs, "ROWS", 128), patch.object(model, "LENGTHS", (512, 64, 16)):
            self.command("model", self.folder, path, "--bits", 4, "--rounding", "text", "--context", 544, "--threads", 1, "--no-gpu", *options)
        return File(path)

    def layout(self, file, chain):
        graph = file.decoder
        for name in graph.signatures:
            tables = tables_by_layer(graph, name)
            self.assertEqual(len(tables), LAYERS if "logits" in graph.ports(name)[1] else LAYERS - 1)
            for i, parts in tables.items():
                self.assertEqual(parts["up"].inside, 1)
                self.assertTrue(parts["up"].with_gate)
                for table in parts.values():
                    block = 64 if i == 1 else table.width
                    self.assertEqual((table.block, table.quantization.details.blockSize), (block, block))
                    self.assertEqual(table.scales.shape[-1], table.width // block)
            matrices = products(file, name)
            for i in range(3):
                self.assertEqual(matrices[f"{i}.zba"].rows, 68)
            sub = graph.subgraph(name)
            if chain and name == "prefill_512":
                ops = [o for o in sub.execution if is_moe(graph, o)]
                self.assertEqual(len(ops), len(tables) + 8)
                for i in range(8):
                    np.testing.assert_array_equal(ops[8 + i].inputs[3:], ops[i].inputs[3:])

    def checks(self, report, read):
        self.assertTrue(report["passed"], report["checks"][-1])
        self.assertTrue(all(line["passed"] or line["passed"] is None for line in report["checks"]))
        lines = {line["name"]: line for line in report["checks"]}
        self.assertIn("awake", lines)
        self.assertTrue({"z", "b", "a"} <= lines["products"]["middle"].keys())
        self.assertEqual(lines["sums"]["questions"], 120)
        self.assertLess(lines["sums"]["original"], 30)
        self.assertFalse(lines["sums"]["shown"])
        # The original gets few sums right, so it reads them once more in the other wording, and the file reads that one.
        both = lines["texts"]["texts"] + 120
        self.assertEqual([len(call.args[3]) for call in read.call_args_list], [both, 120, both])
        self.assertEqual([len(call.kwargs["answers"]) for call in read.call_args_list], [120] * 3)

    def damaged(self, file):
        path = self.folder / "wrong.litertlm"
        bad = wrong_files.File(file.path)
        ops = [o for o in bad.graphs["prefill_512"].operators if bad.model.operatorCodes[o.opcodeIndex].customCode == b"moe"]
        ops[8].inputs = ops[8].inputs.copy()
        ops[8].inputs[8] = ops[9].inputs[8]
        bad.write(path)
        result = check.test_report(self.folder, path, threads=1, no_gpu=True, tell=lambda _: None)
        self.assertFalse(result["passed"])
        self.assertEqual(result["checks"][-1]["name"], "awake")
        self.assertIn("own expert tables", result["checks"][-1]["sentence"])

        bad = wrong_files.File(file.path)
        for sub in bad.graphs.values():
            gates = {t.name: i for i, t in enumerate(sub.tensors)}
            for op in sub.operators:
                if len(op.inputs) > 1 and op.inputs[1] == gates[b"0.zba"]:
                    op.inputs = op.inputs.copy()
                    op.inputs[1] = gates[b"1.zba"]
        bad.write(path)
        result = check.test_report(self.folder, path, threads=1, no_gpu=True, tell=lambda _: None)
        self.assertFalse(result["passed"])
        self.assertEqual(result["checks"][-1]["name"], "weights")
        self.assertIn("z of layer 0", result["checks"][-1]["sentence"])

    def commands(self, file):
        seen = json.loads(self.command("look", file.path, "--json"))
        self.assertEqual(seen["experts"]["blocks"], {"1": 64})
        self.assertEqual(seen["form_before"]["prompt"]["gates"], "joined")
        copy = self.folder / "copy.litertlm"
        report = self.folder / "rewrite.json"
        self.command("file", file.path, copy, "--no-test", "--no-gpu", "--json", report)
        self.layout(File(copy), False)
        self.assertLessEqual(copy.stat().st_size, json.loads(report.read_text())["needs"]["output_bytes"])
        replacement = self.folder / "replacement.litertlm"
        self.command("replace", file.path, file.path, replacement)
        self.layout(File(replacement), True)
        pieces, reading = self.folder / "pieces.json", self.folder / "reading.json"
        pieces.write_text(json.dumps([dict(id=str(i), kind="en", given=f"Example {i}", rest=" goes on.") for i in range(20)]))
        self.command("read", file.path, pieces, reading, "--plain", "--threads", 1)
        self.assertIn("CLEAR", self.command("compare", reading, reading))

    def test_together(self):
        checkpoint(self.folder)
        with patch.object(forms, "expert_bytes", return_value=40 << 30):
            file = self.write("all", (*ALL, "experts.awake"))
            with patch.object(check_texts, "chances", wraps=check_texts.chances) as read:
                single = self.write("single", (*ALL, "experts.awake"), test=True)
            self.checks(json.loads((self.folder / "single.json").read_text())["test"], read)
        with (patch.object(check_texts, "chances", wraps=check_texts.chances) as read,
              patch.object(check_sums, "result", wraps=check_sums.result) as sums):
            report = check.test_report(self.folder, file.path, threads=1, no_gpu=True, tell=lambda _: None)
        self.checks(report, read)
        sums.assert_called_once()
        cases, questions, original, written, *options = sums.call_args.args
        self.assertNotEqual(original, written)
        written[:] = original
        self.assertFalse(check_sums.result(cases, questions, original, written, *options).passed)
        reference = greedy(self.write("plain", ()).decoder)
        for name, stored in dict(file=file, single=single).items():
            with self.subTest(file=name):
                self.assertIsNone(stored.activation_note)
                self.layout(stored, True)
                # Both read the same words. Joined gates are rounded anew, so a first choice that leads by less may change.
                actual = greedy(stored.decoder, reference.argmax(1))
                np.testing.assert_allclose(actual, reference, atol=.15, rtol=.01)
                best = np.sort(reference, 1)
                clear = best[:, -1] - best[:, -2] > .3
                self.assertTrue(clear.any())
                np.testing.assert_array_equal(actual.argmax(1)[clear], reference.argmax(1)[clear])
        self.damaged(file)
        self.commands(file)

    def test_reused_sums(self):
        cases = list(check_sums.questions())
        questions = [check_sums.cut(lambda s: list(map(ord, s)), [], talk) for talk in check_sums.talks(None, cases)]
        original = [tokens[a:b] for tokens, a, b in questions]
        file = [row.copy() for row in original]
        self.assertTrue(check_sums.result(cases, questions, original, file).passed)
        file[:] = original
        line = check_sums.result(cases, questions, original, file)
        self.assertFalse(line.passed)
        self.assertIn("reuse", line.sentence)
