"""Small expert checkpoints with a few very large weights. Check the stored blocks, including the dense slots and all prompt graphs."""
import hashlib
import json
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import accounted, by_inputs, check_original, check_written, decoder, expert_inputs, forms, metadata, model, model_rounding, moe_layer, pack, read_hf
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.container import Source
from fast.errors import Refused
from fast.old_graph import Model
from fast.plans import Whole
from fast.replace import write_replacement
from tests import test_dense_checks as dense, test_plain_checks as squared
from tests.test_expert_checks import CONTEXT, FORM, byte_tokenizer
from tests.test_expert_weights import KIND, checkpoint
from tests.test_moe_layer import ATTENTION
from tests.test_original import Folder, run_model, tensors, write_original


def plant(w):
    # Solve for 25 times the RMS after inserting the five weights.
    w[:5, 0] = 0
    w[:5, 0] = 25 * np.sqrt(np.square(w).sum() / (w.size - 625 * 5))


def gated(folder, width=128, layers=(1,), edges=False):
    rng = np.random.default_rng(432)
    data = {k.replace("layers.3.", "layers.2."): w for k, w in tensors(KIND).items() if "layers.2." not in k}
    embed = rng.normal(size=(259, 6)) @ rng.normal(size=(6, 64))
    embed[:, 32:] *= .08
    data["model.embed_tokens.weight"] = (.1 * embed).astype("f4")
    data["lm_head.weight"] = rng.normal(0, .05, (259, 64)).astype("f4")
    for key, x in data.items():
        if key.endswith(("out_proj.weight", "o_proj.weight")):
            x *= .02
    for i in range(3):
        p = f"model.layers.{i}.mlp."
        data[p + "gate.weight"] = data[p + "gate.weight"][:4]
        for part in ("gate", "up", "down"):
            shape = (64, 2 * width) if part == "down" else (2 * width, 64)
            data[p + "shared_expert." + part + "_proj.weight"] = rng.normal(0, .04, shape).astype("f4")
        front = data[p + "experts.gate_up_proj"] = rng.normal(0, .05, (4, 2 * width, 64)).astype("f4")
        down = data[p + "experts.down_proj"] = rng.normal(0, .015, (4, 64, width)).astype("f4")
        if edges:
            # A silent gate leaves down to the plain search. The minimum scale and code 1 give an exact relative error.
            front[2, :width] = 0
            down[2] = 2**-14 / (1.36 if i in layers else 1.34)
        elif i in layers:
            front[2, 0] *= .001
            plant(down[2])
    write_original(folder, KIND, data, shared_expert_intermediate_size=2 * width, vocab_size=259, moe_intermediate_size=width, num_experts=4,
                   num_hidden_layers=3, layer_types=["linear_attention"] * 2 + ["full_attention"])
    byte_tokenizer(folder / "tokenizer.json")
    return read_hf.read_model(folder, CONTEXT)


class Scales(Folder):
    def test_no_finer_block(self):
        gated(self.folder, 80, (1,), edges=True)
        path, report, told = self.write("no_block")
        self.assertNotIn("blocks", report["experts"])
        self.assertEqual(told.count("no finer block"), 1)
        self.assertRegex(told, "layer 2.*expert 2.*0.360.*no finer block")
        self.check_blocks(path, 3, {}, 0)

    def write(self, name, *args):
        path = self.folder / (name + ".litertlm")
        report = path.with_suffix(".json")
        with patch.object(model, "text_pieces", return_value=dense.sample()), patch.object(by_inputs, "ROWS", 128):
            status, text = run_model(self.folder, path, "--threads", 1, "--context", CONTEXT, "--bits", 4, "--rounding", "text", "--json", report, *args)
        self.assertEqual(status, 0, text)
        return path, json.loads(report.read_text()), text

    def check_blocks(self, path, layers, sizes, inside):
        graph = File(path).decoder
        self.assertGreater(len(graph.signatures), 1)
        for signature in graph.signatures:
            tables = tables_by_layer(graph, signature)
            end = layers if signature == "decode" or "logits" in graph.ports(signature)[1] else layers - 1
            self.assertEqual(set(tables), set(range(end)))
            for layer, parts in tables.items():
                self.assertEqual(parts["up"].inside, inside)
                for name, table in parts.items():
                    expected = sizes.get(layer, table.width)
                    self.assertEqual(table.block, expected, (signature, layer, name))
                    self.assertEqual(table.quantization.details.blockSize, expected)
                    self.assertEqual(table.scales.shape, (table.rows, 4 + inside, table.width // expected))

    def test_old_bytes(self):
        # The origin normally includes the command line and a hash of the tool.
        checkpoint(self.folder, f=128, s=128)
        for more in ([], ["--scales", 64]):
            path = self.folder / f"retry{len(more)}.litertlm"
            with (self.subTest(more=more), patch.object(model, "of_a_model", return_value={}),
                  patch.object(model, "text_pieces", return_value=[[3, 4, 7, 8], [3, 6, 8, 5]]), patch.object(model, "prove_graph", return_value=0)):
                def write_one(target):
                    status, told = run_model(self.folder, target, "--threads", 1, "--context", 256, "--bits", 4, "--rounding", "text", *more)
                    self.assertEqual(status, 0, told)
                    return hashlib.sha256(target.read_bytes()).hexdigest()

                actual = write_one(path)

                def without_retry(*args, **words):
                    return by_inputs.rounded_by_inputs(*args, **words | {"blocks": None})

                with patch.object(model_rounding, "rounded_by_inputs", without_retry):
                    self.assertEqual(actual, write_one(self.folder / f"without_retry{len(more)}.litertlm"))

    def test_threshold(self):
        author = gated(self.folder, 96, (0, 2), edges=True)
        path, report, told = self.write("edges")
        self.assertEqual(report["experts"]["blocks"], {"0": 32, "2": 32})
        self.assertEqual(told.count("still has down error 0.360"), 2)
        self.check_blocks(path, 3, {0: 32, 2: 32}, 0)
        for i, parts in tables_by_layer(File(path).decoder, "decode").items():
            w = author.weights[f"{i}.expert_down"].expert(2)
            error = np.linalg.norm(parts["down"].floats(2) - w) / np.linalg.norm(w)
            self.assertAlmostEqual(error, .34 if i == 1 else .36, places=5)

    def test_wrong_layer_and_one_table(self):
        m = replace(ATTENTION.mixture, bits=4, blocks=((1, 64),))
        c = replace(ATTENTION, mixture=m)
        shifted = replace(c, mixture=replace(m, blocks=((2, 64),)))
        wrong = decoder.write_graph(shifted, lengths=(4, 1))
        with self.assertRaisesRegex(Refused, "scales for layer 2"):
            accounted.check(Model(Source(wrong)), config=c)

        write = moe_layer.write

        def change(call, layer, x):
            y = write(call, layer, x)
            if layer == 1 and call.decode:
                # Restore row scales for gate and up only, keeping their quantization links valid.
                tensors, op = call.g.sub.tensors, call.g.sub.operators[-1]
                for i in (3, 5):
                    scales = tensors[op.inputs[i + 1]]
                    scales.shape = [*scales.shape[:-1], 1]
                    code = tensors[op.inputs[i]]
                    q = code.quantization.details
                    q.blockSize, q.blockShape = code.shape[-1], [1, 1, 1, code.shape[-1]]
            return y

        with patch.object(moe_layer, "write", change):
            wrong = decoder.write_graph(c, lengths=(4, 1))
        with self.assertRaisesRegex(Refused, "scales for layer 2 in decode"):
            accounted.check(Model(Source(wrong)), config=c)

    def test_codes_with_the_wrong_scales(self):
        from fast.check_expert_weights import _text_matrix
        from tests.test_calibration import table

        w = np.random.default_rng(59).integers(-7, 8, (16, 128)).astype("f4")
        w[:, :64] /= 64
        w[:, 64:] /= 1024
        h = np.eye(128, dtype="f4")
        row, scales = by_inputs.round_rows(w, expert_inputs.factor(h, 0))
        blocks, _ = by_inputs.round_rows(w, expert_inputs.factor(h, 64))
        self.assertIsNone(_text_matrix(w, table(row[None], scales[None]), 0)[0])
        fault, _, _ = _text_matrix(w, table(blocks[None], scales[None]), 0)
        self.assertIn("far off", fault)

    def test_outlier(self):
        author = gated(self.folder)
        path, report, told = self.write("mixed", "--form", "experts.with_dense")
        self.assertIn("layer 2 takes one scale for 64 weights", told)
        self.assertIn("expert 2", told)
        for details in (report["experts"], report["config"]["mixture"]):
            self.assertEqual(details["block"], 0)
            self.assertEqual(details["blocks"], {"1": 64})
        self.check_blocks(path, 3, {1: 64}, 2)
        chat = metadata.describe(self.folder, author.config)[2]
        lines = dict(check_original.checks(path, chat, author, 1, True))
        self.assertIn("answers", lines)
        for name, line in lines.items():
            self.assertTrue(line.passed, (name, line.sentence))

        plan = Whole(str(path))
        details = plan.report()
        self.assertEqual(details["experts"]["blocks"], {1: 64})
        self.assertIn("layer 2 takes one scale for 64 weights", "\n".join(plan.words(details)))
        copy = self.folder / "copy.litertlm"
        plan.write(str(copy))
        self.assertTrue(plan.compare(str(copy))["same"])
        self.check_blocks(copy, 3, {1: 64}, 2)
        out = self.folder / "replacement.litertlm"
        args = SimpleNamespace(old=str(path), new=str(path), out=str(out))
        self.assertEqual(write_replacement(args, {}), 0)
        self.check_blocks(out, 3, {1: 64}, 2)

        with patch.object(expert_inputs, "relative_error", side_effect=AssertionError):
            fixed, report, _ = self.write("fixed", "--form", "experts.with_dense", "--scales", 64)
        self.assertNotIn("blocks", report["experts"])
        self.check_blocks(fixed, 3, dict.fromkeys(range(3), 64), 2)
        # All slots, including the two dense pieces, must use exactly the same rounding as explicit 64.
        actual, expected = (tables_by_layer(File(p).decoder, "decode")[1] for p in (path, fixed))
        for part in actual:
            np.testing.assert_array_equal(actual[part].codes, expected[part].codes)
            np.testing.assert_array_equal(actual[part].scales, expected[part].scales)

    def test_reads_by_worker(self):
        author = gated(self.folder)
        c = author.config
        author = replace(author, config=replace(c, mixture=replace(c.mixture, bits=4)))
        args = SimpleNamespace(new=self.folder / "result.litertlm", threads=2, scales="row", output_bits=4, table=8, no_test=False)
        rounding = model.Rounding(args, dense.sample())
        with (ThreadPoolExecutor(2) as pool, patch.object(by_inputs, "ROWS", 128),
              patch.object(expert_inputs, "read_expert", wraps=expert_inputs.read_expert) as read):
            rounding.matrices(author, pool)
        self.assertEqual(rounding.blocks, {1: 64})
        expected = {}
        for i in c.expert_layers:
            for part in ("gate", "up", "down"):
                bank = author.weights[f"{i}.expert_{part}"]
                for w in bank.weights:
                    expected[id(w)] = 2 if i == 1 else 1
        self.assertEqual(Counter(id(call.args[0]) for call in read.call_args_list), expected)

    def test_second_attention(self):
        gated(self.folder, layers=(0,))
        test = model.test

        def check(a, path, matrices, chat, original, report, *args, **words):
            self.assertTrue(test(a, path, matrices, chat, original, report, *args, **words))
            if "first_round" in report:
                return True
            report["test"] = {"checks": [{"name": "limits", "passed": False, "faults": [{"part": "prompt"}]}]}
            return False

        with (patch.object(model, "test", check), patch.object(model_rounding, "rounded_by_inputs", wraps=by_inputs.rounded_by_inputs) as rounded,
              patch.object(model, "prove_graph", return_value=0)):
            path, report, told = self.write("again")
        self.assertIn("first_round", report)
        self.assertEqual(rounded.call_count, 1)
        self.assertEqual(report["experts"]["blocks"], {"0": 64})
        self.check_blocks(path, 3, {0: 64}, 0)

    def test_ungated(self):
        def alter(name, w):
            if name == "0.expert_up":
                w[2, 0] *= .001
            if name == "0.expert_down":
                plant(w[2])

        original = squared.checkpoint
        for inside in (0, 2):
            with (self.subTest(inside=inside), patch.object(squared, "F", 128),
                  patch.object(squared, "checkpoint", lambda folder: original(folder, replace(squared.MIX, width=128, block=0), alter))):
                author = dense.ungated(self.folder, 4, not inside)
                path = self.folder / f"ungated{inside}.litertlm"
                m = replace(author.config.mixture, inside=inside)
                author = replace(author, config=replace(author.config, mixture=m))
                args = SimpleNamespace(new=path, threads=1, scales="row", output_bits=4, table=8, no_test=False)
                rounding = model.Rounding(args, dense.sample())
                with ThreadPoolExecutor(1) as pool, patch.object(by_inputs, "ROWS", 128):
                    matrices = rounding.matrices(author, pool) | author.vectors
                    self.assertEqual(rounding.blocks, {0: 64})
                    c = replace(author.config, mixture=replace(m, blocks=tuple(rounding.blocks.items())))
                    sections, _, _ = metadata.describe(self.folder, c)
                    graph = decoder.write_graph(c, FORM, (64, 16, 1))
                    items = {"model_type": "tf_lite_prefill_decode", "model_rounding": "text"}
                    pack.write_file(path, graph, matrices, sections, items=items, runtime=forms.EXPERT_RUNTIME)
                    self.assertTrue(check_written.compare(path, matrices)["same"])
                self.check_blocks(path, 2, {0: 64}, inside)
                line = compare_with_original(File(path), self.folder, 1)
                self.assertTrue(line.passed, line)
                for line in dense.AgainstTheOriginal(File(path), author, 1).run():
                    self.assertTrue(line.passed, line)


if __name__ == "__main__":
    unittest.main()
