"""Measure generated models, pack them, then read the finished graphs and their true weights."""
import hashlib
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range, contract, check_drafts, draft_range, drafter, drafter_weights, metadata, pack, quantize, read_hf, small_table, text_inputs
from fast.check_file import File
from fast.container import Source
from fast.dflash2_settings import with_kernels
from fast.drafted import Drafted
from fast.errors import Differs, Refused, Unusable
from fast.look_ahead import layer
from fast.look_ahead_weights import Rows
from fast.old_graph import Model
from fast.prove_states import look_shapes
from tests.test_dflash2 import C, D, SMALL
from tests.test_drafted import DFLASH, DSPARK, LANGUAGE, made, proved
from tests.test_drafter import DFLASH as FLASH, DSPARK as SPARK, Folder, write_drafter
from tests.test_draft_kinds import checkpoint
from tests.test_look_ahead import C as LOOK
from tests.test_original import write_original


class Graphs(unittest.TestCase):
    def test_graph_bytes(self):
        for c, d, digest in (
            (LANGUAGE, DSPARK, "1e7732c995895b3d3041f6d70837f9c246e3cfe74ca7e2f401ab298e1b5c08eb"),
            (LANGUAGE, DFLASH, "1d344a8de8236d89b38f19004f68df5ad0d2c463f28112681c6466509606ed44"),
            (LOOK, layer(LOOK, False), "6a271424069fc0f3410a6af7be20ba1171a67dddf9da12b7fe1936f6e66bee8e"),
        ):
            self.assertEqual(hashlib.sha256(made(c, d)).hexdigest(), digest)

    def test_look_graphs(self):
        graph = made(LOOK, layer(LOOK, False))
        model = Model(Source(graph))
        for name, count in (("prefill_16", 0), ("decode", 4), ("verify", 4)):
            ops = model.signature(name).graph.operators
            groups = [op.inputs[0].shape for op in ops if op.kind == "ARG_MAX" and len(op.inputs[0].shape) == 3 and op.inputs[0].shape[1] == 512]
            self.assertEqual(groups, [(1, 512, 2)] * count)
            self.assertEqual(sum(op.kind == "EMBEDDING_LOOKUP" and op.inputs[0].shape == (512,) for op in ops), count)

    def test_proof(self):
        for state, norms in ((1, 1), (64, 1), (4096, 256)):
            with self.subTest(state=state):
                graph, _ = proved(C, replace(D, state=state, norms=norms))
                self.assertEqual(contract.broken(Model(Source(graph))), [])

    def test_proof_with_a_part_in_front(self):
        for c, d in (C, D), (LANGUAGE, DSPARK), (LANGUAGE, DFLASH):
            with self.subTest(kind=d.kind):
                graph, _ = proved(c, replace(d, state=1024, inner=16, norms=16 if d.kind == "dflash2" else 1))
                self.assertEqual(contract.broken(Model(Source(graph))), [])
        for wrong in dict(state=16, inner=64), dict(state=16, inner=3):
            with self.assertRaises(ValueError):
                replace(D, **wrong)
        with self.assertRaises(ValueError):
            replace(layer(LOOK, False), state=64, inner=4)

    def test_faults(self):
        d = replace(D, state=4096, norms=256)
        from fast import dflash2
        begin, linear = dflash2.begin, Drafted.linear

        def epsilon(call, x):
            return begin(call, x)[0], d.config

        def start(call, x):
            return x, begin(call, x)[1]

        for fault in (epsilon, start):
            with self.subTest(fault=fault.__name__), patch.object(dflash2, "begin", fault), self.assertRaises(Differs):
                proved(C, d)
        for name, factor in (("d1.o", d.state), ("d0.attention_conv", 1 / d.norms)):
            def wrong(call, x, key, *args):
                y = linear(call, x, key, *args)
                return call.scaled(y, factor) if name == key else y

            with self.subTest(name=name), patch.object(Drafted, "linear", wrong), self.assertRaises(Differs):
                proved(C, d)
        bases = d.bases | {"d0.attention_conv": d.bases["d0.attention_conv"] / d.norms}
        around = dflash2.around

        def fixed(call, *args):
            with patch.object(call, "drafter", replace(d, bases=bases)):
                return around(call, *args)

        with patch.object(dflash2, "around", fixed), self.assertRaises(Differs):
            proved(C, d)


class Models(Folder):
    def setUp(self):
        super().setUp()
        self.pool = ThreadPoolExecutor(1)
        self.addCleanup(self.pool.shutdown)
        self.random = np.random.default_rng(42)

    def language(self, look):
        if look:
            checkpoint(self.folder)
        else:
            write_original(self.folder, "llama")
        original = read_hf.read_model(self.folder, 128)
        c = replace(original.config, prefill_input="tokens", decode_input="tokens")
        matrices = dict(quantize.rounded(original.weights, 8, self.pool)) | original.vectors
        if look:
            for i in c.conv_layers:
                matrices[f"{i}.rate"] = drafter_weights.Numbers(-np.exp(draft_range.numbers_of(matrices[f"{i}.a_log"], 0, 1)))
        old = SimpleNamespace(config=c, matrices=matrices)
        tokens = self.random.integers(0, c.vocab, (1, 512))
        taps = small_table.read_sample(old, tokens, (c.layers - 1,) if look else (0, 1))[2]
        return old, tokens[0], taps

    def draft(self, old, settings):
        if settings is None:
            d = layer(old.config, False)
            weights = {}
            for name, shape in look_shapes(d.config).items():
                if shape[0] == 1:
                    weights[name] = drafter_weights.Numbers(np.ones(shape))
                else:
                    weights[name] = quantize.Rounded(Rows(name, self.random.normal(0, .1, shape)), 8, self.pool)
            return d, weights
        settings = settings | dict(vocab_size=old.config.vocab)
        folder = write_drafter(self.folder / "draft", settings, old.config)
        d = drafter.read_settings(folder, old.config)
        if d.kind == "dflash2":
            d = with_kernels(drafter.Checkpoint(folder, d))
        return d, drafter_weights.matrices(drafter.Checkpoint(folder, d), self.pool)

    def file(self, old, d, added, name):
        path = self.folder / (name + ".litertlm")
        graph = made(old.config, d)
        items = dict(model_type="tf_lite_prefill_decode", model_drafts=d.kind)
        pack.write_file(str(path), graph, old.matrices | added, [], items=items)
        return File(path), graph

    def test_every_calibration_position(self):
        old, tokens, taps = self.language(False)
        for settings in (FLASH, SPARK, SMALL):
            d, added = self.draft(old, settings)
            data = taps[:, old.config.hidden:] if d.taps == (1,) else taps
            expected = {}

            def see(name, x):
                expected[name] = max(expected.get(name, 0), float(np.abs(x).max(initial=0)))
                return x

            with self.subTest(kind=d.kind):
                plain = draft_range.Plainly(d, 4, draft_range.Weights(old.matrices | added, d), see)
                context = plain.context(data)
                ends = np.linspace(1, len(tokens) - 1, 24, dtype=int)
                separate = [plain.block(context[:end], int(tokens[end])) for end in ends]
                self.assertEqual(draft_range.measure(old, d, 4, added, tokens, data), expected)
                scores, words = plain.block(context, tokens[ends], ends)
                np.testing.assert_array_equal(scores, np.stack([s for s, w in separate]))
                np.testing.assert_array_equal(words, np.stack([w for s, w in separate]))

    def test_bad_embedding_only_at_final_position(self):
        old, tokens, taps = self.language(False)
        d, added = self.draft(old, SPARK)
        table = np.ones(old.matrices["embed"].shape, "<f2")
        table[-1, 0] = np.nan
        old.matrices["embed"] = SimpleNamespace(shape=table.shape, bits=16, codes=lambda i, n: table[i:i+n].tobytes())
        tokens[:] = 0
        draft_range.measure(old, d, 4, added, tokens, taps)
        tokens[-1] = len(table) - 1
        with self.assertRaisesRegex(Refused, "non-finite result at embedding"):
            draft_range.measure(old, d, 4, added, tokens, taps)

    def test_last_verify_exceeds_half_limit(self):
        from fast.graph import BOOL, OP

        old, tokens, taps = self.language(False)
        old.config = replace(old.config, cache=8192)
        d, added = self.draft(old, SPARK)
        d, added, _, report = draft_range.prepare(old, d, 4, added, [(tokens, taps)])
        result = Drafted.result

        def late(call, name, value):
            if call.kind == "verify" and name == "activations":
                g = call.g
                first = g.slice(call.input_pos, [0], [1])
                bad = g.op(OP.EQUAL, [first, g.integers([26])], [1], BOOL)
                value = g.add(value, g.multiply(g.cast(bad), g.number(20000)))
            result(call, name, value)

        good, _ = self.file(old, d, added, "good")
        with patch.object(Drafted, "result", late):
            bad, _ = self.file(old, d, added, "bad")
        for file in (good, bad):
            found = report.copy()
            got = check_draft_range.compare(file, tokens, found, threads=2)
            self.assertEqual(got.passed, file is good, got)
            if file is bad:
                self.assertGreaterEqual(found["largest_half"], 20000)

    def test_signed_bytes_and_blocks(self):
        for bits in (2, 4, 8):
            values = np.arange(256, dtype="u1")
            for block in (0, 32):
                shape = 4, 512 // bits
                scales = np.linspace(0, .2, 4 * (shape[1] // block if block else 1), dtype="<f2" if block else "<f4")
                m = SimpleNamespace(shape=shape, bits=bits, scale_bits=scales.itemsize * 8,
                                    codes=lambda i, n: memoryview(values), scales=lambda i, n: memoryview(scales))
                half = 1 << (bits - 1)
                raw = [((byte >> shift) + half) % (2 * half) - half for byte in values.tolist() for shift in range(0, 8, bits)]
                for least in (0., 2**-14):
                    want = np.array(raw, "f4").reshape(len(scales), -1) * np.maximum(scales.astype("f4"), least)[:, None]
                    np.testing.assert_array_equal(draft_range.numbers_of(m, 0, 4, least), want.reshape(shape))

    def trial(self, settings, tiny=False):
        old, tokens, taps = self.language(settings is None)
        d, added = self.draft(old, settings)
        if d.taps == (1,):
            taps = taps[:, old.config.hidden:]
        data = [(tokens, taps)]
        plain, _, _, _ = draft_range.prepare(old, d, 4, added, data)
        self.assertEqual((plain.state, plain.norms), (1, 1))
        for name, matrix in added.items():
            if name.endswith((".o", ".down")):
                values = self.random.uniform(-280000, 280000, matrix.shape).astype("f4")
                if tiny:  # a tenth of the rows allows the scales a divisor of 4 and no more
                    count = -(-len(values) // 10)
                    values[:count] *= 5 * 7 * 2**-14 / np.abs(values[:count]).max()
                added[name] = quantize.Rounded(Rows(name, values), 4, self.pool, matrix.block, "error")
        chosen, small, _, report = draft_range.prepare(old, d, 4, added, data)
        self.assertGreater(max(x for k, x in report["before"].items() if k.endswith(".output")), 200000)
        self.assertGreater(chosen.state, 1)
        self.assertEqual(chosen.inner, chosen.state // 4 if tiny else 1)
        self.assertFalse(report["warnings"])
        peak = max(report["before"].values())
        self.assertLess(peak / chosen.state, draft_range.TARGET)
        self.assertGreaterEqual(peak / (chosen.state // 4), draft_range.TARGET)
        file, graph = self.file(old, chosen, small, "safe")
        line = check_draft_range.compare(file, tokens, report)
        self.assertTrue(line.passed, line)
        if d.kind == "dflash2":
            self.assertGreater(report["sample_state_sum"], 65504)
            self.assertGreater(report["largest_norm_sum"], 65504)
            self.assertIn("need 32 bits", line.sentence)
        self.assertEqual(report["same"], report["drafts"])
        bad, _ = self.file(old, d, added, "large")
        forced = report | dict(state=1, norms=1)
        line = check_draft_range.compare(bad, tokens, forced)
        self.assertFalse(line.passed)
        self.assertIn("non-finite", line.sentence)
        if d.kind == "dspark" and not tiny:
            wrong = small | {"d0.o": drafter_weights.Scaled(small["d0.o"], 1 / chosen.state)}
            damaged, _ = self.file(old, chosen, wrong, "twice")
            line = check_drafts.compare_numbers(damaged, graph, old.matrices | small)
            self.assertFalse(line.passed)
            self.assertIn("scales", line.sentence)

    def test_prompt_selection(self):
        old, _, _ = self.language(False)
        old.config = replace(old.config, cache=1024)
        d, added = self.draft(old, SPARK)
        for lengths, prompt in (((8,), 8), ((4, 8), 8), ((512,), 512), ((8, 512), 512), ((512, 16), 16)):
            with self.subTest(lengths=lengths):
                self.assertEqual(draft_range.prompt_length(lengths, 1024, 5), prompt)
                sample = self.random.integers(0, old.config.vocab, (1, 527))
                with patch.object(small_table, "sample", side_effect=lambda old, pieces, length: sample[:, :length]):
                    chosen, small, tokens, report = draft_range.prepare(old, d, 4, added, [], lengths)
                self.assertEqual(len(tokens), max(512, prompt + 15))
                path = self.folder / f"{lengths}.litertlm"
                graph = made(old.config, chosen, prompts=lengths)
                pack.write_file(str(path), graph, old.matrices | small, [], items=dict(model_type="tf_lite_prefill_decode"))
                file = File(path)
                line = check_draft_range.compare(file, tokens, report)
                self.assertTrue(line.passed, line)
                self.assertEqual(report["drafts"], 12)
                self.assertFalse(check_draft_range.compare(file, tokens[:8], report).details["finished"])
        self.assertEqual(draft_range.prompt_length([512], 512, 5), 0)
        with patch.object(check_draft_range, "_open", side_effect=Unusable("unavailable")):
            self.assertFalse(check_draft_range.compare(file, tokens, report).details["finished"])

    def test_dspark_in_front(self):
        self.trial(SPARK, tiny=True)

    def test_dflash_in_front(self):
        self.trial(FLASH, tiny=True)

    def test_second_in_front(self):
        self.trial(SMALL, tiny=True)

    def test_dspark(self):
        self.trial(SPARK)

    def test_dflash(self):
        self.trial(FLASH)

    def test_second(self):
        self.trial(SMALL)

    def test_look(self):
        self.trial(None)

    def test_scale_limit(self):
        weight = Rows("o", np.full((2, 32), 7 * np.finfo("f2").tiny * 16))
        matrix = quantize.Rounded(weight, 4, self.pool, 32, "error")
        matrices = dict.fromkeys(drafter_weights.multipliers(DSPARK), matrix)
        d, report = draft_range.choose(DSPARK, matrices, {"d0.output": 230000})
        self.assertEqual(d.state, 16)
        self.assertIn("limited", report["warnings"][0])
        small = drafter_weights.scaled(d, matrices)["d0.o"]
        self.assertEqual(small.codes(0, 2), matrix.codes(0, 2))
        np.testing.assert_array_equal(np.frombuffer(small.scales(0, 2), "<f2"), np.finfo("f2").tiny)

    def test_large_product(self):
        weight = Rows("o", np.full((2, 32), 7 * 2**-14 * 64, "f4"))
        matrices = dict.fromkeys(drafter_weights.multipliers(DSPARK), quantize.Rounded(weight, 4, self.pool, 32, "error"))
        for peaks, state, inner, warned in (
            ({"d0.output": 4.4e6, "d0.product": 48105}, 1024, 16, False),
            ({"d0.output": 4.4e6, "d0.product": 9}, 1024, 16, False),
            ({"d0.output": 4.4e6, "d0.product": 0}, 1024, 16, False),
            ({"d0.output": 400000, "d0.product": 9000}, 64, 1, True),
            ({"d0.output": 400000, "d0.product": 48105}, 1024, 16, False),
            ({"d0.output": 1e6, "d0.product": 9000}, 64, 1, True),
            ({"d0.output": 4e8, "d0.product": 9000}, 4096, 64, True),
            ({"d0.output": 400000, "d0.product": 4e8}, 4096, 64, True),
        ):
            with self.subTest(peaks):
                d, report = draft_range.choose(DSPARK, matrices, peaks)
                self.assertEqual((d.state, d.inner, "inner" in report, bool(report["warnings"])), (state, inner, inner != 1, warned), report["warnings"])
                if peaks["d0.product"] == 9000 and inner == 1:
                    self.assertIn("d0.product still reaches 9,000 in the sample", report["warnings"])

    def test_share_divisor(self):
        weight = Rows("o", np.ones((2, 32), "f4") * 7)
        m = quantize.Rounded(weight, 4, self.pool, 32, "error")
        for model in (DSPARK, DFLASH, D):
            with self.subTest(kind=model.kind):
                matrices = dict.fromkeys(drafter_weights.multipliers(model), m)
                d, report = draft_range.choose(model, matrices, {"d0.output": 1e7, "d0.product": 100000})
                self.assertEqual((d.state, d.inner, report["warnings"]), (4096, 16, []))
                d, report = draft_range.choose(model, matrices, {"d0.output": 400000, "d0.product": 8191})
                self.assertEqual((d.state, d.inner, report["warnings"]), (64, 1, []))

    def test_lifted_peak(self):
        old, tokens, taps = self.language(False)
        d, added = self.draft(old, SMALL)
        lifts = np.full(taps.shape[1], 8., "f4")
        added["draft.lifts"] = drafter_weights.Numbers(lifts)
        taps[0, 0] = 9000
        peaks = draft_range.measure(old, replace(d, lifts=lifts), 4, added, tokens, taps)
        self.assertEqual(peaks["draft.lifted"], 72000)
        _, report = draft_range.choose(d, added, peaks)
        self.assertIn("draft.lifted still reaches 72,000 in the sample", report["warnings"])

    def test_round_again(self):
        floor = 2**-14
        for bits, block in ((8, 0), (4, 0), (4, 32)):
            values = np.zeros((2, 64), "f4")
            values[0, :32] = floor * 6
            values[0, 32:] = floor * 16
            rows = Rows("tiny", values)
            raw = quantize.Rounded(rows, bits, self.pool, block, "error")
            raised = quantize.Rounded(rows, bits, self.pool, block, "error", least=4 * floor)
            scaled = drafter_weights.Scaled(raw, 1 / 4)
            self.assertNotEqual(raw.codes(0, 2), raised.codes(0, 2))
            self.assertEqual(scaled.codes(0, 2), raised.codes(0, 2))
            np.testing.assert_array_equal(draft_range.numbers_of(scaled, 0, 2), np.rint(values / (4 * floor)) * floor)
            np.testing.assert_array_equal(np.frombuffer(scaled.scales(0, 2), "<f2" if block else "<f4"), floor)

    def test_five_percent(self):
        floor = 2**-14
        for n, state, norms in ((20, 64, 1), (19, 16, 64)):
            values = np.zeros((40, 32), "f4")
            values[:n] = 7 * floor * 64
            values[0] /= 4
            m = quantize.Rounded(Rows("o", values), 4, self.pool, 32)
            matrices = dict.fromkeys(drafter_weights.multipliers(D), m)
            values = values.copy()
            values[0] = 127 * floor / 64
            matrices["d0.attention_conv"] = quantize.Rounded(Rows("conv", values), 8, self.pool)
            d, _ = draft_range.choose(D, matrices, {"output": 230000})
            self.assertEqual((d.state, d.norms), (state, norms))
        values[1] = 127 * 2000
        matrices["d0.attention_conv"] = quantize.Rounded(Rows("conv", values), 8, self.pool)
        d, report = draft_range.choose(D, matrices, {})
        self.assertEqual(d.norms, 16)
        self.assertIn("d0.attention_conv", " ".join(report["warnings"]))

    def test_unscaled_draft_weights(self):
        old, _, _ = self.language(False)
        for settings in (SPARK, FLASH, SMALL):
            d, added = self.draft(old, settings)
            for name, matrix in added.items():
                if isinstance(matrix, quantize.Rounded) and name not in drafter_weights.multipliers(d):
                    self.assertEqual(matrix.least, 2**-14, name)
        values = np.zeros((20, 32), "f4")
        values[:2] = .001
        added["draft.fc"] = quantize.Rounded(Rows("fc", values), 8, self.pool, least=2**-14)
        _, report = draft_range.choose(d, added, {})
        self.assertIn("draft.fc", " ".join(report["warnings"]))

    def test_balance(self):
        for right, factor in ((256, 64), (4, 16)):
            a = Rows("inner", np.array([[127 * 2**-18, 0], [0, 0]], "f4"))
            b = Rows("outer", np.array([[7 * right * 2**-12, 0]], "f4"))
            inner = quantize.Rounded(a, 8, self.pool)
            outer = quantize.Rounded(b, 4, self.pool)
            first, second = small_table.balance(inner, outer)
            self.assertEqual(first.factor, factor)
            self.assertEqual(first.codes(0, 2), inner.codes(0, 2))
            self.assertEqual(second.codes(0, 1), outer.codes(0, 1))
            product = lambda x, y: draft_range.numbers_of(x, 0, 2).T @ draft_range.numbers_of(y, 0, 1).T
            np.testing.assert_array_equal(product(first, second), product(inner, outer))

    def tiny_scales(self, look):
        old, tokens, taps = self.language(look)
        d, added = self.draft(old, None if look else SMALL)
        if look:
            name = "look.small_in"
            values = self.random.normal(0, .0004, added[name].shape)
            values[::2] *= 12
            added[name] = quantize.Rounded(Rows(name, values), 8, self.pool)
            outer = self.random.normal(0, .2, added["look.small_out"].shape)
            added["look.small_out"] = quantize.Rounded(Rows("outer", outer), 4, self.pool)
        else:
            name = "d0.attention_conv"
            values = self.random.normal(0, .00004, added[name].shape)
            added[name] = quantize.Rounded(Rows(name, values), 8, self.pool)
            added["d0.in_norm"] = drafter_weights.Numbers(np.full(d.config.hidden, 32))
        unsafe = added.copy()
        bad, graph = self.file(old, d, added, "bad")
        if look:
            added[name], added["look.small_out"] = small_table.balance(added[name], added["look.small_out"])
        chosen, small, _, report = draft_range.prepare(old, d, 4, added, [(tokens, taps)])
        good, safe_graph = self.file(old, chosen, small, "good")
        if look:
            self.assertEqual(small[name].factor, 64)
        else:
            self.assertEqual(chosen.norms, 256)
        for file, proved, matrices in ((bad, graph, unsafe), (good, safe_graph, small)):
            with self.subTest(file=file.path):
                line = check_draft_range.compare(file, tokens, report)
                numbers = check_drafts.compare_numbers(file, proved, old.matrices | matrices)
                self.assertEqual(line.passed, file is good, line)
                self.assertEqual(numbers.passed, file is good, numbers)
                if file is bad:
                    self.assertIn(name, numbers.sentence)
                    self.assertIn("256 nonzero" if look else "16 nonzero", numbers.sentence)
                else:
                    self.assertEqual(report["same"], report["drafts"])

    def test_language_scale_notice(self):
        old, tokens, taps = self.language(False)
        d, added = self.draft(old, FLASH)
        values = np.zeros(old.matrices["embed"].shape, "f4")
        values[0] = .001
        old.matrices["embed"] = quantize.Rounded(Rows("embed", values), 8, self.pool)
        added = drafter_weights.scaled(d, added)
        file, graph = self.file(old, d, added, "language")
        line = check_drafts.compare_numbers(file, graph, old.matrices | added)
        self.assertTrue(line.passed, line)
        self.assertIn("embed has 1 nonzero", line.sentence)

    def test_template_without_answers(self):
        """Older files can hold a template that stops at an answer. A user of draft learns how to renew it."""
        about = metadata.LlmMetadata(jinja_prompt_template="{% if messages | length > 1 %}{{ raise_exception('no answers') }}{% endif %}{{ messages[0].content }}")
        data = {"LlmMetadataProto": about.SerializeToString(), "HF_Tokenizer_Zlib": b""}
        old = SimpleNamespace(config=None, container=SimpleNamespace(sections=[SimpleNamespace(kind=kind) for kind in data], data=lambda s: data[s.kind]))
        with self.assertRaisesRegex(Unusable, "--form text.original --original MODEL"):
            small_table.sample(old)

    def test_talks_of_the_sample(self):
        """Pin both the fit and the single piece used for other drafters."""
        words = "\n".join(words for talk in text_inputs.read_talks(small_table.SAMPLE) for words in talk)
        self.assertEqual(hashlib.sha256(words.encode()).hexdigest(), "654d7a167dfa2dd6fd2e035ddf74abf4f3b3d23cad7ea72384a13e118df8d6b6")
        talks = text_inputs.read_talks(None)
        words = "\n".join(words for place in small_table.TALKS for words in talks[place])
        self.assertEqual(hashlib.sha256(words.encode()).hexdigest(), "e4b89fb2ccf46eaa74dff67286a022e149b7c659b0eedbda162b4ca90f4b006a")

    def test_pieces_side_by_side(self):
        """A pool changes the time of the reading and none of its numbers."""
        old, _, _ = self.language(True)
        tokens, taps = self.random.integers(0, old.config.vocab, (3, 64)), (0, old.config.layers - 1)
        alone = small_table.read_sample(old, tokens, taps)
        with ThreadPoolExecutor(3) as pool:
            together = small_table.read_sample(old, tokens, taps, pool)
        for one, other in zip(alone, together):
            np.testing.assert_array_equal(np.asarray(one), np.asarray(other))

    def test_tiny_table(self):
        self.tiny_scales(True)

    def test_tiny_convolution(self):
        self.tiny_scales(False)

    def test_strips(self):
        # The runtime check must split even a single projection without changing a row.
        rows = Rows("head", np.ones((1025, 1024), "f4"))
        matrix = quantize.Rounded(rows, 4, self.pool, 32)
        matrix.scales(0, 0)
        sizes = []
        with ThreadPoolExecutor(12) as pool:
            product = draft_range.Product(matrix, lambda w: sizes.append(w.nbytes), pool)
            out = product.times(np.ones((5, 1024), "f4"))
        self.assertGreater(len(sizes), 1)
        self.assertLessEqual(max(sizes), quantize.RUN * 4)
        np.testing.assert_array_equal(out, np.ones((5, 1024), "f4") @ draft_range.numbers_of(matrix, 0, 1025).T)

    def test_large_gain(self):
        old, tokens, taps = self.language(False)
        d, added = self.draft(old, SMALL)
        added["d0.in_norm"] = drafter_weights.Numbers(np.full(d.config.hidden, 30000))
        for role in ("q", "k", "v", "attention_conv"):
            name = "d0." + role
            values = self.random.normal(0, .00001, added[name].shape)
            added[name] = quantize.Rounded(Rows(name, values), 8, self.pool)
        chosen, small, _, report = draft_range.prepare(old, d, 4, added, [(tokens, taps)])
        self.assertGreater(chosen.norms, 1)
        file, _ = self.file(old, chosen, small, "gain")
        line = check_draft_range.compare(file, tokens, report)
        self.assertTrue(line.passed, line)


class StoredWords(unittest.TestCase):
    def test_template_marks(self):
        from fast import chat_template, metadata

        for role in ("user", "model", "system"):
            for side in ("prefix", "suffix"):
                for mark in ("{{", "{%", "{#"):
                    meta = metadata.LlmMetadata()
                    meta.prompt_templates.user.prefix = "U>"
                    setattr(getattr(meta.prompt_templates, role), side, "before " + mark)
                    self.assertEqual(chat_template.stored(meta), "")
                    meta.jinja_prompt_template = "its own"
                    self.assertEqual(chat_template.stored(meta), "its own")

    def test_user_suffix(self):
        from fast import chat_template, metadata

        meta = metadata.LlmMetadata()
        meta.prompt_templates.user.suffix = "!"
        meta.prompt_templates.model.prefix = "A>"
        talk = [dict(role="user", content="q")]
        self.assertEqual(chat_template.render(chat_template.stored(meta), talk, add_generation_prompt=True), "q!A>")

    def test_a_chat_without_a_template(self):
        """The words in front of and behind a message give the same text as the runtime, with quotes, braces and line breaks in them."""
        from fast import chat_template, metadata, small_table

        meta = metadata.LlmMetadata()
        for role, prefix, suffix in (("user", '<"user{">\n', "</u>\n"), ("model", "<m>\n", "</m>\n"), ("system", "<s>é", "")):
            getattr(meta.prompt_templates, role).prefix, getattr(meta.prompt_templates, role).suffix = prefix, suffix
        talk = [{"role": "system", "content": "Be short."}, {"role": "user", "content": "A {b}?"}, {"role": "assistant", "content": "C."}]
        want = '<s>éBe short.<"user{">\nA {b}?</u>\n<m>\nC.</m>\n'
        for shape in (list, chat_template.parts):
            self.assertEqual(chat_template.render(chat_template.stored(meta), shape(talk)), want)
            self.assertEqual(chat_template.render(chat_template.stored(meta), shape(talk), add_generation_prompt=True), want + "<m>\n")
        self.assertTrue(all(text.startswith('<"user{">') or text.startswith("<s>") for text in small_table.conversations(meta, 1)))
        meta.jinja_prompt_template = "its own"
        self.assertEqual(chat_template.stored(meta), "its own")
        self.assertFalse(chat_template.stored(metadata.LlmMetadata()))


if __name__ == "__main__":
    unittest.main()
