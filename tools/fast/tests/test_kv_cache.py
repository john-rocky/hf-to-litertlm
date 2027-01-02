"""The cache in bytes, from an original through the decoder and both sides of each composite."""
import importlib.util
import sys
import tempfile
import unittest
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import run_model, write_original

from fast import check_model, contract, find_model, hf_config, kv_balance, kv_cache, model, text_inputs
from fast.check_cache import Writes
from fast.check_file import File
from fast.check_judge import DRAWS, hard_fault
from fast.check_kernels import compare_kernels
from fast.check_logits import LIMIT, Question
from fast.check_model import AgainstTheOriginal
from fast.check_rounding import compare_with_original
from fast.container import Source
from fast.decoder import write_graph
from fast.errors import Refused, Unusable
from fast.graph import single
from fast.old_graph import Model
from fast.prove import Weights
from fast.prove_new import prove_graph
from fast.quantize import LARGEST_BLOCK_SCALE, LEAST_BLOCK_SCALE, Rounded
from fast.read_hf import read_model, read_settings, shapes
from fast.read_lm import read
from fast.record import Config, NemotronConfig
from fast.reference import turn
from fast.simulate import run


class Fold(unittest.TestCase):
    def setUp(self):
        self.c = Config(1, 64, 8, 2, 16, 96, 128, 1280, 10000., 1e-6)
        self.random = np.random.default_rng(413)

    def cache_write(self, writes, plain, graph, *, start=0, byte=None):
        names = {3: "kv_cache_k_0", 4: "kv_cache_v_0"}
        step = SimpleNamespace(quantization=SimpleNamespace(scale=[1.]))
        program = SimpleNamespace(signature="prefill_2", slots=4, reference=True, input_names=names,
                                  sub=SimpleNamespace(tensors={5: step, 6: step}))
        op = SimpleNamespace(inputs=[0, 1, 2, 3, 4], outputs=[5, 6])
        q = Question(program, start, graph.shape[1])
        writes.remember(0, plain, plain)
        out = np.zeros((1, 1, 4, 1), "i1")
        out[0, :, start:start + q.count] = kv_cache.codes(graph, 1.) if byte is None else byte
        writes.compare(q, op, {0: graph[None], 1: graph[None]}, [out, out.swapaxes(2, 3).copy()])
        return q, out

    def test_nonfinite_input_to_zero_cache_write(self):
        plain = np.array([[[0.]]], "f4")
        with np.errstate(invalid="ignore"):
            q, _ = self.cache_write(Writes(1), plain, np.full_like(plain, np.nan), byte=0)
        self.assertEqual(q.gaps["before_kv_cache_k_0"], np.inf)
        self.assertTrue(hard_fault(SimpleNamespace(questions=[q]), LIMIT).hard)

    def test_rounding_before_cache_write(self):
        for base in (1., 0.):
            with self.subTest(base=base):
                writes = Writes(3)
                plain = np.full((1, 3, 1), base, "f4")
                graph = plain[:, 1:].copy()
                graph[:, 1] += 1.1 * LIMIT
                q, out = self.cache_write(writes, plain, graph, start=1)
                wrong = Question(q.program, 0, wrong=True)
                wrong.gaps["scores"] = 0.
                positions = np.arange(3)
                config = SimpleNamespace(layers=1, conv_layers=(), expert_layers=(), conv_length=0, kv_scales=((1., 1.),))
                numbers = SimpleNamespace(original=SimpleNamespace(config=config))
                check = SimpleNamespace(questions=[q], wrong=wrong, size=3, threads=1, orders={}, new=None,
                                        text=SimpleNamespace(writes=writes), original=numbers.original)
                check._positions = lambda: (positions, [])
                exact = plain.astype("f8")
                observed = True

                def decode(numbers, positions, wide, observe=None):
                    self.assertTrue(wide)
                    draws = np.repeat(exact[None], DRAWS + 1, axis=0)
                    if observe and observed:
                        fixed = observe(0, draws, draws)
                        np.testing.assert_array_equal(fixed[0], np.broadcast_to(base, draws.shape))
                    yield draws, draws
                    yield np.empty((DRAWS + 1, 0, 1))

                check._decode = decode
                with mock.patch.object(check_model, "Wide", return_value=numbers):
                    exact[0, 2, 0] = base + LIMIT * .2
                    decision = AgainstTheOriginal._judge(check, LIMIT)
                    self.assertIsNone(decision.fault)
                    self.assertEqual({row["token"] for row in decision.rows}, {2})
                    exact[0, 2, 0] = base
                    exact[0, 1, 0] = base + .001
                    self.assertIsNotNone(AgainstTheOriginal._judge(check, LIMIT).fault)
                    exact[0, 2, 0] = np.nan
                    self.assertIsNotNone(AgainstTheOriginal._judge(check, LIMIT).fault)
                    observed = False
                    self.assertIsNotNone(AgainstTheOriginal._judge(check, LIMIT).fault)

                with self.assertRaisesRegex(ValueError, "wrote a wrong byte"):
                    self.cache_write(writes, plain, graph, start=1, byte=-3)
                before = np.zeros((4, 1, 1), "i1")
                check.text.cache = {"kv_cache_k_0": np.moveaxis(out[0], 1, 0)}
                after = check.text.cache["kv_cache_k_0"].copy()
                after[-1] = -3
                AgainstTheOriginal._measure(check, q, "kv_cache_k_0", before, after)
                self.assertTrue(hard_fault(check, LIMIT).hard)

    def test_pairs_and_shared_heads(self):
        """Check the products with rotation, including MiniCPM5's 32 queries on four keys."""
        for norm, heads, keys in (("none", 32, 4), ("none", 8, 2), ("whole", 8, 2), ("before", 8, 2), ("after", 8, 2)):
            with self.subTest(norm=norm, heads=heads):
                c = replace(self.c, heads=heads, kv_heads=keys, qk_norm=norm, turned=8)
                q, k = [self.random.normal(size=(n, 6, 16)).astype("f4") for n in (heads, keys)]
                k[0, :, 3] *= 100
                steps = {p: np.full((len(x)*16, 2), .02, "f4") for p, x in zip("qk", (q, k))}
                peaks = np.abs(k).max(1)
                before = peaks.copy()
                n = kv_balance.factors(c, 0, peaks, steps)
                np.testing.assert_array_equal(peaks, before)
                self.assertLess(n[0, 3], -16)
                self.assertEqual(n[0, 3], n[0, 7])
                self.assertEqual(len(n), 1 if norm in ("before", "after") else keys)
                dk = kv_cache.quarters(n)
                gains = kv_balance.changes(c, n)
                self.assertEqual(set(gains), {"q", "k"} if norm == "none" else {"qn", "kn"})
                angle = self.random.normal(size=(6, 4)).astype("f4")
                rotate = lambda x: turn(x, np.cos(angle), np.sin(angle))
                score = lambda q, k: rotate(q) @ np.repeat(rotate(k), heads // keys, 0).swapaxes(-1, -2)
                old = score(q, k)
                new = score(q * gains["q" if norm == "none" else "qn"].reshape(-1, 1, 16), k * dk[:, None])
                if norm == "none":  # whole powers of two
                    self.assertFalse(np.any(n % 4))
                    np.testing.assert_array_equal(old, new)
                else:
                    self.assertTrue(np.any(n % 4))
                    np.testing.assert_allclose(old, new, rtol=0, atol=1.e-6 * np.abs(old).max())
                # A single coarse scale used to erase ordinary channels.
                x = k * dk[:, None]
                restored = kv_cache.rounded(x, np.abs(x).max() * 1.1 / 127) / dk[:, None]
                self.assertLess(np.linalg.norm(restored - k) / np.linalg.norm(k), .03)

    def test_quarters_are_the_same_everywhere(self):
        n = np.arange(-56, 57)
        np.testing.assert_allclose(kv_cache.quarters(n), 2. ** (n / 4), rtol=1.e-7)
        self.assertEqual([x.hex() for x in kv_cache.quarters([-3, 0, 1, 2, 7]).tolist()], ["0x1.306fe00000000p-1", "0x1.0000000000000p+0", "0x1.306fe00000000p+0", "0x1.6a09e60000000p+0", "0x1.ae89fa0000000p+1"])
        self.assertEqual(kv_cache.quarters(n).dtype, np.float32)

    def test_channels_without_a_peak(self):
        self.assertFalse(kv_balance.powers(np.zeros((1, 4))).any())
        np.testing.assert_array_equal(kv_balance.powers(np.array([[0, 1., 2., 2.4]]), 4), [[0, 4, 0, -1]])
        with self.assertRaises(Unusable):
            kv_balance.powers(np.array([[1., np.inf]]))

    def test_scale_limits_include_both_halves_and_all_queries(self):
        peaks = np.ones((2, 16), "f4")
        peaks[0, :3] = 100
        s = {p: np.full((n, 2), .02, "f4") for p, n in zip("qk", (128, 32))}
        s["k"][8, 0] = LEAST_BLOCK_SCALE
        s["q"][3*16+1, 1] = LARGEST_BLOCK_SCALE
        k = kv_balance.factors(self.c, 0, peaks, s)
        np.testing.assert_array_equal(k[0, :2], 0)
        self.assertLess(k[0, 2], 0)

    def test_codes_do_not_move(self):
        values = self.random.normal(size=(32, 64)).astype("f4")
        source = mock.Mock(shape=values.shape, rows=lambda start, count: values[start:start+count])
        with ThreadPoolExecutor(1) as pool:
            for bits, block in ((4, 32), (8, 0)):
                m = Rounded(source, bits, pool, block)
                d = np.exp2(np.arange(32, dtype="f4") % 5 - 2)
                scaled = kv_balance.Rows(m, d)
                self.assertEqual(scaled.codes(2, 17), m.codes(2, 17))
                steps = lambda w: np.frombuffer(w.scales(2, 17), "f2" if block else "f4").reshape(17, -1)
                np.testing.assert_array_equal(steps(m) * d[2:19, None], steps(scaled))

    def test_six_layers_without_a_key_norm(self):
        # MiniCPM5-2B head counts and width, with just two blocks of inputs per row.
        c = replace(self.c, layers=6, heads=32, kv_heads=4, head_dim=64, qk_norm="none")
        with ThreadPoolExecutor(1) as pool:
            for i in range(c.layers):
                matrices = {}
                for part, heads in zip("qk", (32, 4)):
                    x = self.random.normal(size=(64*heads, 64)).astype("f4")
                    source = mock.Mock(shape=x.shape, rows=lambda start, count, x=x: x[start:start+count])
                    matrix = matrices[part] = Rounded(source, 4, pool, 32)
                    matrix.scales(0, 0)
                seen = self.random.uniform(.1, 1, (4, 64))
                seen[2, i] *= 100
                steps = {p: m.found for p, m in matrices.items()}
                n = kv_balance.factors(c, i, seen, steps)
                change = kv_balance.changes(c, n)
                self.assertLess(n[2, i], 0)
                np.testing.assert_array_equal(change["q"].reshape(4, 8, 64) * kv_cache.quarters(n)[:, None, :], 1)
                for part in "qk":
                    m = matrices[part]
                    folded = kv_balance.Rows(m, change[part])
                    count = m.shape[0]
                    self.assertEqual(folded.codes(0, count), m.codes(0, count))
                    values = np.frombuffer(folded.scales(0, count), "f2").reshape(count, -1)
                    np.testing.assert_array_equal(values, m.found * change[part][:, None])

    def test_clipping_and_offset(self):
        from fast.check_cache import Clipping
        a = np.array([-1000, -128, -127.6, -1.5, 0, 2.5, 127.4, 128], "f4")
        expected = [-128, -128, -128, -2, 0, 2, 127, 127]
        np.testing.assert_array_equal(kv_cache.codes(a, 1), expected)
        np.testing.assert_array_equal(kv_cache.rounded(a, 1), expected)
        clip = Clipping([(1., 2.)])
        clip.observe(0, a, a)
        self.assertEqual(clip.counts["keys"], {"clipped": 2, "total": len(a)})
        self.assertEqual(clip.counts["values"]["clipped"], 1)

    def test_prompt_and_decode_write_the_same_bytes(self):
        c = replace(self.c, kv_scales=((single(.04), single(.02)),))
        model = Model(Source(write_graph(c, "max", (1024,))))
        self.assertFalse(contract.broken(model))
        x = self.random.normal(size=(2, 1, 2, 1024, 16)).astype("f4") * 3

        def update(signature, start, rows, caches):
            op = next(o for o in model.signature(signature).graph.operators if o.kind == kv_cache.WRITE)
            body = model.graph(op.body)
            end = start + rows.shape[3]
            inputs = [*rows, np.array([start, end, end, 0, 0, 0, 0]).reshape(body.inputs[2].shape),
                      *caches, np.array([0, 0, start, 0]), np.array([0, 0, 0, start])]
            return run(body, inputs, lambda _: None)

        old = [np.full(shape, 37, "i1") for shape in ((1, 2, c.cache, 16), (1, 2, 16, c.cache))]
        prompt = update("prefill_1024", 0, x, [a.copy() for a in old])
        decode = update("decode", 1023, x[:, :, :, -1:], [a.copy() for a in old])
        for i, step in enumerate(c.kv_scales[0]):
            rows, last = (a[i].swapaxes(-2, -1) if i else a[i] for a in (prompt, decode))
            np.testing.assert_array_equal(rows[:, :, :1024], kv_cache.codes(x[i], step))
            np.testing.assert_array_equal(rows[:, :, 1023:], last[:, :, 1023:])
            np.testing.assert_array_equal(last[:, :, :1023], 37)
            np.testing.assert_array_equal(rows[:, :, 1024:], 37)

    def test_batched_decoder_keeps_bytes(self):
        from fast.plain_decoder import Batch, sizes
        c = replace(self.c, kv_scales=((single(.04), single(.02)),))
        batch = Batch(mock.Mock(c=c), 1, 4)
        batch.active = slice(None)
        q = np.ones((8, 1, 16))
        k, v = self.random.normal(size=(2, 2, 1, 16))
        batch.start, batch.end, batch.tokens = 0, 1, 1
        y = batch.attend(0, q, k, v)
        self.assertEqual(batch.context[0].dtype, np.int8)
        self.assertEqual(batch.context[0].nbytes, sizes(c, 4))
        np.testing.assert_array_equal(batch.context[0][0, 0, :, :1], kv_cache.codes(k, c.kv_scales[0][0]))
        np.testing.assert_array_equal(y, np.repeat(kv_cache.rounded(v, c.kv_scales[0][1]).astype("f4"), 4, axis=0))

    def test_every_form_and_contract(self):
        c = replace(self.c, cache=256, qk_norm="before", kv_scales=((single(.04), single(.02)),))
        weights = Weights({k: (1, *s) if len(s) == 1 else s for k, s in shapes(c).items()})
        for form in ("published", "max", "products", "rows", {"prompt": {"attention": "two_products"}}):
            with self.subTest(form=form):
                graph = write_graph(c, form, (16,))
                model = Model(Source(graph))
                self.assertFalse(contract.broken(model))
                self.assertLess(prove_graph(graph, c, weights), 1.e-11)
                update = next(o for o in model.signature("decode").graph.operators if o.kind == kv_cache.WRITE)
                update.attributes["scale_v"] *= 2
                self.assertIn("cache_scale", [b.check for b in contract.broken(model)])


class Command(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "small.litertlm"

    def test_eligibility_for_every_decoder(self):
        c = Config(1, 64, 4, 2, 16, 96, 128, 256, 10000., 1e-6)
        refusals = {"mistral", "ministral"}
        for kind in hf_config.DECODERS:
            with self.subTest(kind=kind):
                settings = {"model_type": kind}
                config = NemotronConfig(1, 64, 4, 2, 16, 96, 128, 256, 10000., 1e-6, blocks=("*",)) if kind == "nemotron_h" else c
                args = mock.Mock(runtime=None, no_test=True)
                if kind in refusals:
                    with self.assertRaisesRegex(Refused, "sliding window"):
                        kv_balance.eligible(args, settings, config)
                else:
                    kv_balance.eligible(args, settings, config)

    def test_attention_rows_with_one_key_head_is_refused_before_download(self):
        write_original(self.folder, "llama", num_attention_heads=2, num_key_value_heads=1)
        with (mock.patch.object(find_model.Source, "get_weights", side_effect=AssertionError("weights requested")),
              mock.patch.object(model, "check_chat", return_value=("checked", None)),
              mock.patch("fast.model_rounding.tokens_of", return_value=[[1] + [3] * 511]),
              self.assertRaisesRegex(Refused, "rows needs more than one key head")):
            run_model(self.folder, self.path, "--bits", 4, "--kv-cache", "int8", "--form", "attention.rows", "--context", 128)

    def test_old_installed_runtime_is_refused_before_download(self):
        write_original(self.folder, "llama")
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        args = parser.parse_args(["model", str(self.folder), str(self.path), "--bits", "4", "--kv-cache", "int8", "--context", "128", "--no-gpu"])
        with (mock.patch("importlib.metadata.version", return_value="0.20.0"),
              mock.patch.object(find_model.Source, "get_weights", side_effect=AssertionError("weights requested")),
              mock.patch.object(model, "check_chat", return_value=("checked", None)),
              mock.patch("fast.model_rounding.tokens_of", return_value=[[1] + [3] * 511]),
              redirect_stdout(StringIO()), self.assertRaisesRegex(Refused, "LiteRT-LM 0.21.0 or later")):
            args.run(args)

    def test_cache_graph_is_proved_before_download(self):
        write_original(self.folder, "llama")
        with (mock.patch.object(model, "prove_graph", wraps=model.prove_graph) as prove,
              mock.patch.object(model, "check_chat", return_value=("checked", None)),
              mock.patch("fast.model_rounding.tokens_of", return_value=[[1] + [3] * 511]),
              mock.patch.object(find_model.Source, "get_weights") as fetch):
            def downloaded(_):
                prove.assert_called_once()
                self.assertTrue(prove.call_args.args[1].kv_scales)

            fetch.side_effect = downloaded
            code, told = run_model(self.folder, self.path, "--bits", 4, "--kv-cache", "int8", "--context", 128, "--threads", 1)
        self.assertEqual(code, 0, told)
        self.assertEqual(prove.call_count, 2)
        self.assertNotEqual(prove.call_args_list[0].args[1].kv_scales, prove.call_args_list[1].args[1].kv_scales)

    def test_cache_sample_needs_a_full_piece(self):
        for count in (0, 1, 2, 511):
            with self.subTest(count=count), self.assertRaisesRegex(Unusable, rf"\b{count} tokens?\b.*512.*--text"):
                kv_balance.sample([list(range(count))])
        for count, pieces in ((512, 1), (1023, 2), (4090, 6)):
            with self.subTest(count=count):
                result = kv_balance.sample([list(range(count))])
                self.assertEqual(len(result), pieces)
                self.assertTrue(all(len(piece) == 512 and piece[0] == 0 for piece in result))

    def test_cache_scale_attributes(self):
        from fast import check_kernels
        from fast.check_file import TYPE
        from fast.check_run import Program, attributes

        write_original(self.folder, "llama")
        run_model(self.folder, self.path, "--bits", 8, "--context", 128, "--threads", 1)
        program = Program(File(self.path).decoder, "decode")
        update = next(op for op in program.sub.operators if program.graph.name(op) == check_kernels.WRITE)
        told = attributes(update)
        for kind in (TYPE.FLOAT32, TYPE.INT8):
            for i in update.inputs[3:5]:
                program.sub.tensors[i].type = kind
            for keys in (("scale_k",), ("scale_v",), ("scale_k", "scale_v"), ()):
                if len(keys) == (2 if kind == TYPE.INT8 else 0):
                    continue
                with self.subTest(kind=kind, keys=keys), mock.patch.object(check_kernels, "attributes", return_value=told | dict.fromkeys(keys, .5)):
                    with self.assertRaises(Refused) as caught:
                        check_kernels._difference(program, {}, update, np.random.default_rng(0), 1)
                    if kind == TYPE.FLOAT32:
                        self.assertEqual(str(caught.exception), f"odml.cache_update with the attribute {keys[0]}: this test does not know what a GPU makes of it.")

    def test_variable_context(self):
        from fast.cache_layout import layout, slots_first
        from fast.check_run import Program

        write_original(self.folder, "llama")
        # A prime on disk stands for the context supplied by the runtime.
        with (mock.patch("fast.hf_config.choose_context", return_value=1031),
              mock.patch("fast.model_rounding.tokens_of", return_value=[[1, *range(2, 90)]] * 6)):
            code, told = run_model(self.folder, self.path, "--bits", 8, "--threads", 1, "--kv-cache", "int8")
        self.assertEqual(code, 0, told)
        file = File(self.path)  # its metadata name the longest length that the runtime can put in that place
        program = Program(file.decoder, "decode", 512)
        self.assertEqual(set(file.decoder.cache_layout.lengths.values()), {1031})
        for name in file.decoder.cache_layout.lengths:
            self.assertEqual(program.capacities[program.outputs[name]], 512)
            cache = np.empty(program.port(name)[1], "i1")
            self.assertEqual(len(slots_first(cache, program.slots, name, file)), 512)
        value = program.sub.tensors[program.outputs["kv_cache_v_0"]]
        value.shape = value.shape.copy()
        value.shape[3] = 512
        with self.assertRaisesRegex(Refused, "kv_cache_v_0"):
            layout(file.decoder)

    def test_verify_without_tokens(self):
        from fast.cache_layout import layout
        graph = SimpleNamespace(signatures={"verify": 0}, slots=lambda: 16, ports=lambda _: ({"words": 0}, {}),
                                subgraph=lambda _: SimpleNamespace(tensors=[SimpleNamespace(shape=(1, 4))], operators=[]))
        with self.assertRaisesRegex(Refused, "named tokens"):
            layout(graph)

    def test_plain_and_text(self):
        for kind, rounding in (("qwen3", "plain"), ("llama", "text"), ("qwen2", "plain"), ("lfm2", "plain"), ("qwen3_5_text", "plain"), ("dory2", "plain")):
            with self.subTest(kind=kind), mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
                folder = self.folder / kind
                folder.mkdir()
                write_original(folder, kind)
                path = folder / "small.litertlm"
                with mock.patch("fast.model_rounding.tokens_of", return_value=[[1, *range(2, 90)]] * 6):
                    code, told = run_model(folder, path, "--bits", 4, "--scales", 32, "--rounding", rounding,
                                           "--context", 256, "--threads", 1, "--kv-cache", "int8")
                self.assertEqual(code, 0, told)
                file = File(path)
                old = read(path) if kind != "dory2" else read_model(folder, 256)
                c = old.config
                self.assertEqual(set(file.kv_scales), set(kv_balance.attention_layers(c)))
                lengths = {f"kv_cache_{part}_{i}": 256 for i in file.kv_scales for part in "kv"}
                self.assertEqual(file.decoder.cache_layout.lengths, lengths)
                if not c.parts:
                    self.assertTrue(c.kv_scales)
                result = compare_with_original(file, folder, 1)
                self.assertTrue(result.passed, result.sentence)
                check = AgainstTheOriginal(file, read_model(folder, 256), 1)
                for program in check.programs[file].values():
                    self.assertEqual(program.capacities, {program.outputs[k]: n for k, n in lengths.items()})
                kernels = compare_kernels(check.programs[file].values(), 1)
                self.assertTrue(kernels.passed, kernels.sentence)
                for line in check.run():
                    self.assertTrue(line.passed, line.sentence)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_on_tensors(self):
        """The rounding on a device measures and folds as the one on the processor, and goes on behind a stop."""
        from fast.saved_layers import Saved

        commit, stops = Saved.commit, []

        def stopped(saved, layer, reading):
            commit(saved, layer, reading)
            if not stops:
                stops.append(layer)
                raise RuntimeError("stopped behind the first layer")

        for kind in ("llama", "qwen3"):
            with self.subTest(kind=kind), mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
                folder = self.folder / kind
                folder.mkdir()
                write_original(folder, kind)
                made = []
                for name, extra in (("cpu", ()), ("tensors", ("--torch-cpu",)), ("resumed", ("--torch-cpu",))):
                    path = folder / f"{name}.litertlm"
                    arguments = folder, path, "--bits", 4, "--scales", 32, "--rounding", "text", "--context", 256, "--threads", 1, "--kv-cache", "int8", *extra
                    with mock.patch("fast.model_rounding.tokens_of", return_value=[[1, *range(2, 90)]] * 6):
                        if name == "resumed":
                            stops.clear()
                            with mock.patch.object(Saved, "commit", stopped), self.assertRaisesRegex(RuntimeError, "first layer"):
                                run_model(*arguments)
                        code, told = run_model(*arguments)
                    self.assertEqual((code, "already finished" in told), (0, name == "resumed"), told)
                    file = File(path)
                    line = compare_with_original(file, folder, 1)
                    self.assertTrue(line.passed, line.sentence)
                    made.append((file.kv_scales, read(path).matrices))
                (one, _), (other, tensors), (again, resumed) = made
                self.assertEqual(set(one), set(other))
                for i in one:
                    np.testing.assert_allclose(one[i], other[i], rtol=1e-4)
                self.assertEqual(other, again)
                for name, m in tensors.items():
                    rows = m.shape[0]
                    self.assertEqual((m.codes(0, rows), m.scales(0, rows)), (resumed[name].codes(0, rows), resumed[name].scales(0, rows)), name)

    def test_refused_before_reading_weights(self):
        for kind, args in (("olmo3", ()), ("relic", ()), ("lfm3", ()), ("ministral", ()),
                           ("llama", ("--runtime", "0.20.0")), ("qwen3", ("--layers-from", self.path))):
            with self.subTest(kind=kind), mock.patch("fast.model.read_hf.read_model", side_effect=AssertionError):
                write_original(self.folder, kind)
                with self.assertRaises(Refused):
                    run_model(self.folder, self.path, "--bits", 4, "--kv-cache", "int8", *args)
        with mock.patch("fast.model.read_hf.read_model", side_effect=AssertionError):
            write_original(self.folder, "llama", kv_lora_rank=16)
            with self.assertRaisesRegex(Refused, "kv_lora_rank"):
                run_model(self.folder, self.path, "--bits", 4, "--kv-cache", "int8")

    def test_only_active_windows_are_refused(self):
        layers = ["conv", "full_attention", "full_attention", "conv"]
        write_original(self.folder, "lfm3", layer_types=layers)
        settings, _, c = read_settings(self.folder, 256)
        kv_balance.eligible(mock.Mock(runtime=None, no_test=True), settings, c)
        self.assertEqual(kv_balance.attention_layers(c), [1, 2])


if __name__ == "__main__":
    unittest.main()
