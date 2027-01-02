"""Scheduled decode switches, compared to the plain decoder and the separate dense graph."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import gpu_steps
import test_nemotron_experts as fixture
from fast import accounted, decoder, forms, metadata, model, moe_layer, pack, read_hf, read_lm, text_inputs
from fast.check_expert_weights import tables_by_layer
from fast.check_experts import is_moe
from fast.check_file import File
from fast.check_logits import Question, Text, ask
from fast.check_rounding import compare_with_original
from fast.check_run import Program
from fast.errors import Differs, Refused
from fast.graph import Graph, INT32, OP
from fast.hf_config import to_config
from fast.prompt_lengths import LENGTHS

DENSE, TOKENS, SHORT = ALL = gpu_steps.SWITCHES
LENS = 64, 16, 1


def config(k, pieces, bits=4, schedule=fixture.PATTERN):
    settings = fixture.settings(schedule) | fixture.EXPERTS
    settings.update(num_experts_per_tok=k, moe_shared_expert_intermediate_size=32 * pieces)
    c = to_config(settings, 256)
    return replace(c, prefill_input="tokens", mixture=replace(c.mixture, bits=bits, block=32 if bits == 4 else 0))


def choose(c, switches):
    form, _ = forms.choose(c, "nemotron_h", c.mixture.bits, switches=switches)
    if DENSE in switches:
        c = forms.pack_dense(c)
    return c, form


def sample(rows, width):
    pieces = np.random.default_rng(33).integers(0, 128, size=(rows, width))
    pieces[:, 0] = 1
    return pieces.tolist()


def make(folder, k, pieces, schedule):
    data = fixture.make(folder, schedule)
    tokenizer = (folder / "tokenizer.json").read_bytes()
    settings = json.loads((folder / "config.json").read_text())
    width = 32 * pieces
    for name, w in data.items():
        if ".shared_experts." in name:
            data[name] = w[:width] if ".up_proj." in name else w[:, :width]
    fixture.write_original(folder, "llama", data)
    settings.update(num_experts_per_tok=k, moe_shared_expert_intermediate_size=width)
    (folder / "config.json").write_text(json.dumps(settings))
    (folder / "tokenizer.json").write_bytes(tokenizer)


class Graphs(unittest.TestCase):
    def test_proofs(self):
        for k in (3, 6):
            for pieces in (1, 2, 4):
                for bits in (8, 4):
                    with self.subTest(k=k, pieces=pieces, bits=bits):
                        c, form = choose(config(k, pieces, bits), ALL)
                        form["prompt"]["end"] = "logits"
                        self.assertLess(fixture.proof(c, form, LENS), 1e-11)
        for switches in ((SHORT,), (TOKENS,), (DENSE,)):
            c, form = choose(config(6, 2, schedule="EE-M*E-"), switches)
            self.assertLess(fixture.proof(c, form), 1e-11)
        c, form = choose(config(4, 1), ALL)
        self.assertLess(fixture.proof(replace(c, state_size=16), form), 1e-11)

    def test_cascade(self):
        c = gpu_steps.cascade()
        original = gpu_steps.count(gpu_steps.graph_for(c, ()), c.blocks)
        short = gpu_steps.count(gpu_steps.graph_for(c, ALL), c.blocks)
        self.assertEqual(original["E"]["TOPK copies"], 46)
        self.assertEqual(short["E"]["TOPK copies"], 0)
        self.assertEqual(short["M"]["TRANSPOSE"], 23)
        for block in ("E", "M"):
            self.assertEqual(short[block]["RESHAPE unaligned"], 0)
            self.assertLess(short[block].total(), original[block].total())
        c, form = choose(c, ALL)
        self.assertLess(fixture.proof(c, form, tuple(LENGTHS)), 1e-11)

    def test_tokens(self):
        c = config(3, 4, 8)
        graph = decoder.write_graph(*choose(c, ()), LENS)
        self.assertEqual(hashlib.sha256(graph).hexdigest(), "51520af0d23544588b84b0b72d8a72d308534fb354e34f195800bf724930b992")
        self.assertEqual(decoder.write_graph(*choose(c, (TOKENS,)), LENS), graph)
        outside = replace(c, decode_input="embeddings")
        self.assertEqual(decoder.write_graph(*choose(outside, (TOKENS,)), LENS), graph)
        with self.assertRaises(forms.LedgerError):
            choose(c, ("prompt:steps.short",))

    def test_wrong_row(self):
        op = Graph.op

        def wrong(g, kind, inputs, *args, **kw):
            if kind == OP.EMBEDDING_LOOKUP and g.sub.name == "decode":
                inputs[0] = op(g, OP.MUL, [inputs[0], g.integers([0])], [1], INT32)
            return op(g, kind, inputs, *args, **kw)

        with patch.object(Graph, "op", wrong):
            with self.assertRaisesRegex(Refused, "outside the token lookup"):
                fixture.proof(*choose(config(3, 2), (TOKENS,)))
            with patch.object(accounted, "_token_numbers"), self.assertRaises(Differs):  # the numbers show it too
                fixture.proof(*choose(config(3, 2), (TOKENS,)))

    def test_router_faults(self):
        write = moe_layer.write

        def wrong(call, layer, x):
            y = write(call, layer, x)
            if layer or not call.decode:
                return y
            g = call.g
            moe = g.sub.operators[-1]
            made = {t: o for o in g.sub.operators for t in o.outputs}
            ids, shares = (made[moe.inputs[i]] for i in (2, 1))
            if fault == "share":
                shares.inputs[1] = g.constant([1., .9], [1, 1, 2])
            elif fault == "eight":
                cut = made[ids.inputs[0]]
                ids.inputs[0] = cut.inputs[0]
                g.sub.operators.remove(cut)
            else:
                f = 1/16 if fault == "missing" else 2.5 ** 2 / 16
                moe.inputs[-1] = g.constant([f] * 8 + [1/16, 1/16], [1, 1, 1, 10])
            return y

        for fault in ("share", "eight", "missing", "twice"):
            with self.subTest(fault=fault), patch.object(moe_layer, "write", wrong):
                reason = "dense pieces" if fault == "eight" else "shares|factors"
                with self.assertRaisesRegex(Refused, reason):
                    fixture.proof(*choose(config(6, 2, schedule="EM*"), ALL))


class Files(fixture.Folder):
    def write(self, c, switches, text=False):
        c, form = choose(c, switches)
        form["prompt"]["end"] = "logits"
        path = self.folder / ("-".join(switches) + f"-{c.mixture.bits}-{text}.litertlm")
        original = replace(read_hf.read_model(self.folder, 256), config=c)
        options = SimpleNamespace(new=path, bits=c.mixture.bits, threads=1, scales="32", output_bits=c.mixture.bits,
                                  table=8, no_test=False)
        pieces = sample(12, 64) if text else None
        with ThreadPoolExecutor(1) as pool:
            matrices = model.Rounding(options, pieces).matrices(original, pool) | original.vectors
            items = dict(model_type="tf_lite_prefill_decode", nemotron_h="".join(c.blocks), prefer_activation_type="fp32",
                         model_rounding="text" if text else "plain")
            sections, _, _ = metadata.describe(self.folder, c)
            pack.write_file(path, decoder.write_graph(c, form, LENS), matrices, sections, items=items, runtime=forms.EXPERT_RUNTIME)
        file = File(path)
        line = compare_with_original(file, self.folder, 1)
        self.assertTrue(line.passed, line)
        return file

    def answers(self, file):
        tokens = np.random.default_rng(9).integers(0, 128, 64)
        results = {}
        for name in file.decoder.signatures:
            program = Program(file.decoder, name)
            q = Question(program, 0, program.count)
            ask([q], Text(tokens), 1, on_cache=lambda *args: None)
            results[name] = q.answers["logits"]
        return results

    def products(self, file):
        graph = file.decoder
        sub = graph.subgraph("decode")
        result = {}
        for op in sub.operators:
            if graph.name(op) in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
                m = graph.matrix(sub, op)
                result[m.label] = m.bits, m.codes.tobytes(), None if m.scales is None else m.scales.tobytes()
        return result

    def test_baseline(self):
        for bits, text, k, pieces in ((8, False, 3, 1), (4, False, 6, 2), (4, True, 6, 4)):
            with self.subTest(bits=bits, text=text):
                c = config(k, pieces, bits)
                make(self.folder, k, pieces, fixture.PATTERN)
                base = self.write(c, (), text)
                short = self.write(c, (TOKENS, SHORT), text)
                packed = self.write(c, (DENSE,), text)
                together = self.write(c, ALL, text)
                a, b, d, e = map(self.answers, (base, short, packed, together))
                for name in a:
                    np.testing.assert_array_equal(a[name], b[name])
                    np.testing.assert_array_equal(d[name], e[name])
                    # Packing replaces squared ReLU by the kernel's two-scale GELU approximation.
                    gap = np.max(abs(a[name] - e[name])) / np.max(abs(a[name]))
                    self.assertLess(gap, .002, (name, gap))
                before, after = self.products(base), self.products(together)
                removed = {f"{i}.{role}" for i in c.expert_layers for role in ("up", "down")}
                self.assertEqual(before.keys() - after.keys(), removed)
                for label in after:
                    self.assertEqual(before[label], after[label], label)
                original = tables_by_layer(base.decoder, "decode")
                moved = tables_by_layer(together.decoder, "decode")
                for layer, tables in original.items():
                    for key, table in tables.items():
                        for field in ("codes", "scales"):
                            np.testing.assert_array_equal(getattr(table, field), getattr(moved[layer][key], field)[:, :8])
                if bits == 4 and not text:
                    self.swap(together, moved[1]["down"])
                    self.bad_constants(together)

    def bad_constants(self, file):
        graph = file.decoder
        sub = graph.subgraph("decode")
        op = next(o for o in sub.operators if is_moe(graph, o))
        join = next(o for o in sub.operators if op.inputs[1] in o.outputs)
        for i, value, message in ((join.inputs[-1], .9, "dense piece"), (op.inputs[-1], 1/16, "routing factor"),
                                  (op.inputs[-1], 2.5**2/32, "routing factor")):
            with self.subTest(value=value):
                data = bytearray(file.bytes)
                a = graph.constant(sub.tensors[i])
                changed = np.frombuffer(data, a.dtype, a.size, a.ctypes.data - file.bytes.ctypes.data)
                changed[:8] = value
                bad = self.folder / f"wrong-{value}.litertlm"
                bad.write_bytes(data)
                line = compare_with_original(File(bad), self.folder, 1)
                self.assertFalse(line.passed, line)
                self.assertIn(message, line.sentence)

    def swap(self, file, down):
        data = bytearray(file.bytes)
        for a in (down.codes, down.scales):
            view = np.frombuffer(data, a.dtype, a.size, a.ctypes.data - file.bytes.ctypes.data).reshape(a.shape)
            view[:, [8, 9]] = a[:, [9, 8]]
        bad = self.folder / "wrong.litertlm"
        bad.write_bytes(data)
        line = compare_with_original(File(bad), self.folder, 1)
        self.assertFalse(line.passed, line)
        self.assertIn("expert", line.sentence)

    def test_sums(self):
        make(self.folder, 6, 2, "EM*E")
        original = read_hf.read_model(self.folder, 256)
        pieces = sample(4, 16)

        def sums(author):
            with ThreadPoolExecutor(1) as pool:
                return {(i, group): s.whole() for i, group, s in text_inputs.Reading(author, pieces, pool, lambda _: None)}

        base = sums(original)
        moved = sums(replace(original, config=choose(original.config, ALL)[0]))
        self.assertEqual(base[0, "down"].shape, (64, 64))
        self.assertTrue(base[0, "down"][:32, 32:].any())
        self.assertEqual(base.keys(), moved.keys())
        for key in base:
            np.testing.assert_array_equal(base[key], moved[key])

    def test_commands(self):
        cpu = "--threads", "1", "--no-gpu"
        command = fixture.Models.command
        make(self.folder, 6, 2, "EM*EM-E")
        path = self.folder / "all.litertlm"
        flags = [word for name in ALL for word in ("--form", name)]
        log = command(self, "model", self.folder, path, "--bits", "4", "--context", "256", *cpu, *flags,
                      "--rounding", "text", "--text", self.folder / "text.json")
        for line in ("products  ok", "texts     ok", "answers   ok"):
            self.assertIn(line, log)
        self.assertIn("6 per token", command(self, "look", path))
        self.assertEqual(read_lm.read(path).config.mixture.inside, 2)
        command(self, "test", self.folder, path, *cpu)
        new = self.folder / "copy.litertlm"
        command(self, "file", path, new, "--form", "decode:attention.two_products", "--form", "activations.fp32", *cpu)
        self.assertEqual(read_lm.read(new).config.mixture.inside, 2)

    def test_rewrite(self):
        make(self.folder, 6, 2, fixture.PATTERN)
        path = self.folder / "packed.litertlm"
        fixture.Models.command(self, "model", self.folder, path, "--form", DENSE, "--bits", "8", "--threads", "1", "--context", "256", "--no-test")
        new = self.folder / "short.litertlm"
        fixture.Models.command(self, "file", path, new, "--form", SHORT, "--form", DENSE, "--form", "activations.fp32", "--no-test", "--threads", "1")
        changed = read_lm.read(new)
        part = changed.experts.parts["decode"][1]
        np.testing.assert_array_equal(part.moe.inputs[-1].values().ravel(), [2.5/16] * 8 + [1/16, 1/16])
