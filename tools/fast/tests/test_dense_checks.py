"""Compare finished files with dense pieces against their checkpoints, including faults in later layers and individual pieces."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import by_inputs, check_original, check_products, check_written, decoder, forms, metadata, model, moe_layer, pack, read_hf, read_lm
from fast.check_agreement import next_scores
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.check_rounding import compare_with_original
from fast.check_text import ordinary_tokens
from fast.errors import Refused
from fast.graph import INT32
from fast.text_inputs import Reading
from tests import test_plain_checks as squared
from tests.test_expert_checks import CONTEXT, FORM, H, N, byte_tokenizer
from tests.test_expert_weights import KIND
from tests.test_original import Folder, LAYERS, run_model, tensors, write_original


def sample():
    tokens = np.random.default_rng(149).integers(3, 259, (12, 64))
    tokens[:, 0] = 1
    return tokens.tolist()


def checkpoint(folder, count, shared=True):
    rng = np.random.default_rng(432)
    data = tensors(KIND)
    embed = rng.normal(size=(259, 6)) @ rng.normal(size=(6, H))
    embed[:, H // 2:] *= .08
    data["model.embed_tokens.weight"] = (.1 * embed).astype("f4")
    data["lm_head.weight"] = rng.normal(0, .05, (259, H)).astype("f4")
    width = 32 * count
    for i in range(LAYERS):
        p = f"model.layers.{i}.mlp."
        for part in ("gate", "up", "down"):
            shape = (H, width) if part == "down" else (width, H)
            data[p + "shared_expert." + part + "_proj.weight"] = rng.normal(0, .06, shape).astype("f4")
        data[p + "experts.down_proj"] *= .15
    # Keep the hidden state close to the structured embeddings across all four layers.
    for key, x in data.items():
        if key.endswith(("out_proj.weight", "o_proj.weight")):
            x *= .02
    if not shared:
        data = {k: v for k, v in data.items() if "shared_expert_gate" not in k}
    write_original(folder, KIND, data, shared_expert_intermediate_size=width, vocab_size=259)
    byte_tokenizer(folder / "tokenizer.json")
    if shared:
        return read_hf.read_model(folder, CONTEXT)
    settings, whole, c = read_hf.read_settings(folder, CONTEXT)
    with patch.object(read_hf, "read_settings", return_value=(settings, whole, replace(c, gated_shared=()))):
        return read_hf.read_model(folder, CONTEXT)


def ungated(folder, count, shared):
    # Add the dense weights after the routed matrices so their offsets stay unchanged.
    rng = np.random.default_rng(49)
    width = count * H

    def write(place, kind, data, **settings):
        for i in range(2):
            p = f"model.layers.{i}.mlp.shared_expert"
            for name, shape in ((".up_proj", (width, H)), (".down_proj", (H, width)), ("_gate", (1, H))):
                if shared or name != "_gate":
                    data[p + name + ".weight"] = rng.normal(0, .03, shape).astype("f4")
        return write_original(place, kind, data, **settings)

    with patch.object(squared, "write_original", write):
        author = squared.checkpoint(folder)
    c = replace(author.config, shared_layers=(0, 1), gated_shared=(0, 1) if shared else (), shared_width=width)
    for key, (path, dtype, shape, at) in read_hf.read_tensors(folder).items():
        if "shared_expert" in key:
            role = "shared_gate" if "_gate." in key else key.split(".")[-2].removesuffix("_proj")
            author.weights[key.split(".")[2] + "." + role] = read_hf.Weight(path, key, dtype, shape, at)
    return replace(author, config=c)


def write(path, author, text, block=32, fault=None):
    c = author.config
    m = replace(c.mixture, inside=c.shared_width // c.mixture.width, bits=4, block=block)
    c = replace(c, mixture=m)
    settings = SimpleNamespace(new=path, bits=4, threads=1, scales=str(block) if block else "row", output_bits=4, table=8, no_test=False)
    rounding = model.Rounding(settings, sample() if text else None)
    original = moe_layer.write

    def change(call, layer, x):
        result = original(call, layer, x)
        if not call.decode or layer != 1 or not fault:
            return result
        g = call.g
        shares, op = g.sub.operators[-2:]
        ids = next(step for step in g.sub.operators if op.inputs[2] in step.outputs)
        if fault == "share":
            shares.inputs[-1] = g.number(1., [1, 1, 1])
        elif fault == "numbers":
            ids.inputs[-1] = g.constant([N + 1, N], [1, 1, 2], INT32)
        elif fault == "twice":
            # Keep the routed output intact. Run the very same pieces again with zero routed shares.
            import copy
            other = copy.deepcopy(op)
            other.inputs[1] = g.concat([g.constant([0.] * m.chosen, [1, 1, m.chosen]), *shares.inputs[1:]], 2)
            extra = g.tensor(g.shapes[result])
            other.outputs = [extra]
            g.sub.operators.append(other)
            return g.add(result, extra)
        return result

    with ThreadPoolExecutor(1) as pool, patch.object(moe_layer, "write", change):
        matrices = rounding.matrices(replace(author, config=c), pool) | author.vectors
        sections, _, chat = metadata.describe(path.parent, c)
        graph = decoder.write_graph(c, FORM, (64, 16, 1))
        items = {"model_type": "tf_lite_prefill_decode", "model_rounding": "text" if text else "plain"}
        pack.write_file(path, graph, matrices, sections, items=items, runtime=forms.EXPERT_RUNTIME)
        if not fault:
            result = check_written.compare(path, matrices)
            if not result["same"]:
                raise AssertionError(result)
    return chat


class Dense(Folder):
    def test_command(self):
        author = checkpoint(self.folder, 3)
        errors = []
        for how in ("plain", "text"):
            path = self.folder / (how + ".litertlm")
            events = []
            with (patch.object(model, "text_pieces", return_value=sample()),
                  patch.object(model.progress, "step", side_effect=lambda name, *args: events.append(name)),
                  patch.object(model.progress, "part", side_effect=events.append),
                  patch.object(model.progress, "place", side_effect=lambda *args: events.append(args))):
                status, told = run_model(self.folder, path, "--bits", 4, "--context", CONTEXT, "--threads", 2, "--rounding", how, "--scales", 32, "--form", "experts.with_dense")
            self.assertEqual(status, 0, told)
            start = events.index("finding the scales of the weights")
            end = events.index("reading the numbers again from the new file", start)
            if how == "plain":
                for part in ("gate", "up", "down"):
                    at = events.index("1.expert_" + part, start, end)
                    first, total, unit = events[at + 1]
                    self.assertEqual((first, total % (N + 3), unit), (0, 0, "rows done"))  # the same number of rows for each expert and dense piece
                    self.assertGreater(total, 0)
                    self.assertIn((total, total, "rows done"), events[at + 2:end])
            file = File(path)
            read_lm.read(path).prove()
            chat = metadata.describe(self.folder, author.config)[2]
            lines = dict(check_original.checks(path, chat, author, 1, how == "text"))
            self.assertEqual(list(lines), ("weights kernels logits control limits prompts agreement " + ("products texts " if how == "text" else "") + "sums answers").split())
            for name, line in lines.items():
                self.assertTrue(line.passed, (name, line))
            products = check_products.Products(file, author)
            next_scores(author, ordinary_tokens(file, 100), 1, products)
            errors.append(sum(products.sums[f"{i}.dense"][0].sum() for i in range(LAYERS)))
        self.assertLess(errors[1], errors[0])

    def test_kinds(self):
        for make, count, shared in ((checkpoint, 1, False), (ungated, 2, True), (ungated, 4, False)):
            author = make(self.folder, count, shared)
            for text in (False, True):
                with self.subTest(count=count, text=text):
                    path = self.folder / f"pieces{count}-{text}.litertlm"
                    chat = write(path, author, text, 0 if text else 32)
                    file = File(path)
                    line = compare_with_original(file, self.folder, 1)
                    self.assertTrue(line.passed, line)
                    logits, control = AgainstTheOriginal(file, author, 1).run()
                    self.assertTrue(logits.passed, logits.sentence)
                    self.assertTrue(control.passed, control.sentence)
                    if count == 2 and text:
                        lines = squared.lines(path, chat, author, text, 1)
                        self.assertIn("answers", lines)
                        for name, line in lines.items():
                            self.assertTrue(line.passed, (name, line))

    def test_down_across_pieces(self):
        author = ungated(self.folder, 2, True)
        path = self.folder / "whole.litertlm"
        write(path, author, True, 0)
        with ThreadPoolExecutor(1) as pool:
            sums = {(i, group): total.whole() for i, group, total in Reading(author, sample(), pool, lambda _: None)}
        w = author.weights["0.down"].rows(0, H)
        inputs = by_inputs.Inputs(sums[0, "down"], H, by_inputs.doubt(2 * H, 12 * 64), half=True)
        codes, scales = by_inputs.round_rows(w, inputs)
        expected = codes * np.repeat(scales, H, axis=1)
        table = tables_by_layer(File(path).decoder, "decode")[0]["down"]
        np.testing.assert_array_equal(np.concatenate([table.floats(e) for e in (4, 5)], axis=1), expected)

    def test_bad_tables(self):
        author = checkpoint(self.folder, 2)
        for text in (False, True):
            path = self.folder / f"right{text}.litertlm"
            write(path, author, text)
            file = File(path)
            tables = tables_by_layer(file.decoder, "decode")
            for fault in ("one", "all", "layer", "missing"):
                with self.subTest(fault=fault, text=text):
                    data = bytearray(file.bytes)
                    for part in (("gate", "up", "down") if fault in ("all", "missing") else ("down",)):
                        for key in ("codes", "scales"):
                            a = getattr(tables[1][part], key)
                            view = np.frombuffer(data, a.dtype, a.size, a.ctypes.data - file.bytes.ctypes.data).reshape(a.shape)
                            if fault == "layer":
                                view[:, N] = getattr(tables[0][part], key)[:, N]
                            elif fault == "missing":
                                view[:, N:] = 0
                            else:
                                view[:, [N, N + 1]] = a[:, [N + 1, N]]
                    bad = self.folder / "bad.litertlm"
                    bad.write_bytes(data)
                    line = compare_with_original(File(bad), self.folder, 1)
                    self.assertFalse(line.passed, line)
                    self.assertIn("expert", line.sentence)

    def test_bad_graph(self):
        author = checkpoint(self.folder, 2)
        for fault in ("share", "numbers", "twice"):
            path = self.folder / (fault + ".litertlm")
            write(path, author, False, fault=fault)
            line = compare_with_original(File(path), self.folder, 1)
            self.assertFalse(line.passed, line)
            with self.assertRaises(Refused):
                read_lm.read(path)
