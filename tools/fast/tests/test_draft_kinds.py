"""The draft command on a small model trained with a look-ahead layer. No downloads."""
import json
import sys
import tempfile
import unittest
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_drafter import write_tensors
from test_original import tensors, write_original

from fast import check_drafts, drafting, look_ahead_weights, metadata, pack, quantize, read_hf, read_lm, small_table, spread
from fast.check_file import File, Line
from fast.container import Container
from fast.decoder import write_graph
from fast.errors import Refused
from fast.find_model import find_model

KIND = "qwen3_5_text"


def checkpoint(folder, tied=False, kind=None):
    kind = KIND if kind is None else kind
    data = tensors(kind)
    random = np.random.default_rng(12)
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        data[name] = random.normal(0, 0.12, (1024, 64)).astype("f4")
    if tied:
        del data["lm_head.weight"]
    data.update({k.replace("model.layers.3.", "mtp.layers.0."): v for k, v in data.items() if k.startswith("model.layers.3.")})
    data["mtp.fc.weight"] = random.normal(0, 0.12, (64, 128)).astype("f4")
    for role in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
        data[f"mtp.{role}.weight"] = random.normal(0, 0.2, 64).astype("f4")
    write_original(folder, kind, data, vocab_size=1024, tie_word_embeddings=tied, mtp_num_hidden_layers=1)
    tokenizer = folder / "tokenizer.json"
    tokenizer.write_text(json.dumps(json.loads(tokenizer.read_text()) | {"pre_tokenizer": {"type": "Whitespace"}}))
    return data


def old_file(folder, turned=False, bits=8, form="max", context=128, output_bits=4, **notes):
    original = read_hf.read_model(folder, context)
    items = {"model_type": "tf_lite_prefill_decode"} | notes
    if turned:
        original = spread.turned(original)[0]
        items["model_spread"] = spread.KIND
    c = replace(original.config, prefill_input="tokens", decode_input="tokens", conv_length=5 if turned else 4)
    old = folder / "old.litertlm"
    with ThreadPoolExecutor(1) as pool:
        from fast.expert_weights import Bank, Tables

        plain = {k: v for k, v in original.weights.items() if not isinstance(v, Bank)}
        matrices = dict(quantize.rounded(plain, bits, pool, table=8, output=output_bits)) | original.vectors
        if c.mixture:
            c = replace(c, mixture=replace(c.mixture, bits=bits, block=32 if bits == 4 else 0))
            tables = Tables(c.mixture, pool, 1)
            for name in original.weights.keys() - plain.keys():
                matrices.update(tables.tables(name, original.weights[name]))
        pack.write_file(old, write_graph(c, form, (16,)), matrices, metadata.describe(folder, c)[0], items=items)
    return old


def arguments(old, parent, new, *more):
    parser = ArgumentParser()
    drafting.add_draft_command(parser.add_subparsers())
    return parser.parse_args(["draft", str(old), str(parent), str(new), "--threads", "1", *more])


class Command(unittest.TestCase):
    def test_cache_axes_and_added_buffers(self):
        from types import SimpleNamespace
        from fast import check_draft_source, roles
        from fast.check_file import Graph
        from tests.test_drafted import DSPARK, made
        from tests.test_late import BASE

        data = made(BASE)
        graph = Graph(SimpleNamespace(map=data, sections=[]), None, None, 0, len(data))
        meta = metadata.caches(BASE)
        old = meta.llm_executor_metadata.state_buffers
        value = next(b for b in old if b.decode_input_name.startswith("kv_cache_v_"))
        value.sequence_axis = 2
        before = meta.SerializeToString()
        after = b"".join(drafting.with_caches(roles.own_axes(before), BASE, DSPARK.config.layers, rows=DSPARK.rows(4))())
        check_draft_source.executor(before, after, graph)
        for index in (len(old), len(old) + 1, -1):
            for field in ("type", "sequence_axis", "maximum_sequence_length"):
                with self.subTest(index=index, field=field):
                    wrong = metadata.ExecutorMetadata.FromString(after)
                    buf = wrong.llm_executor_metadata.state_buffers[index]
                    if field == "type":
                        buf.type = metadata.StateBuffer.TYPE_GLOBAL_VALUE_CACHE if index == len(old) else metadata.StateBuffer.TYPE_GLOBAL_KEY_CACHE
                    else:
                        setattr(buf, field, 1)
                    with self.assertRaisesRegex(Refused, buf.decode_input_name):
                        check_draft_source.executor(before, wrong.SerializeToString(), graph)

        buffers = metadata.ExecutorMetadata.FromString(after).llm_executor_metadata.state_buffers
        for index in (len(old), len(old) + 1, len(old) + 2 * DSPARK.config.layers, -1):
            name = buffers[index].decode_input_name
            for signature in graph.signatures:
                for side, ports in enumerate(graph.ports(signature)):
                    tensor = graph.subgraph(signature).tensors[ports[name]]
                    for axis in range(len(tensor.shape)):
                        wrong = tensor.shape.copy()
                        wrong[axis] += 1
                        with self.subTest(name=name, signature=signature, side=side, axis=axis), mock.patch.object(tensor, "shape", wrong):
                            with self.assertRaisesRegex(Refused, name):
                                check_draft_source.executor(before, after, graph)

    def test_mask_vector_with_empty_rows_and_scaling(self):
        from types import SimpleNamespace
        from tests.test_drafter import LANGUAGE

        both = drafting.Both.__new__(drafting.Both)
        both.turned = False
        mine = np.ones((LANGUAGE.vocab, LANGUAGE.hidden), "f4")
        theirs = mine * 2
        both.plan = SimpleNamespace(old=SimpleNamespace(config=LANGUAGE, matrices={"embed": theirs}))
        own = look_ahead_weights.Rows("table", mine)
        with mock.patch.object(drafting, "numbers_of", lambda table, i, n: table[i:i+n]):
            for a, b in ((1, 2), (0, 0), (0, 2), (1, 0), (1, -2), (np.nan, 2)):
                mine[9], theirs[9] = a, b
                with self.subTest(draft=a, old=b):
                    if np.isfinite(a):  # another vector goes into the new file beside the table
                        self.assertEqual((both._table_factor(own, 9), both.own_mask), (2, b != 2 * a))
                    else:
                        with self.assertRaises(Refused):
                            both._table_factor(own, 9)

    def test_look_ahead_with_empty_sample(self):
        from types import SimpleNamespace
        from fast.look_ahead_download import table_rows
        from tests.test_drafter import LANGUAGE

        c = replace(LANGUAGE, vocab=1024)
        both = drafting.Both.__new__(drafting.Both)
        both.turned = False
        table = np.ones((c.vocab, c.hidden), "f4")
        sample = table_rows(c.vocab)
        table[sample] = 0
        with ThreadPoolExecutor(1) as pool:
            old = quantize.Rounded(look_ahead_weights.Rows("old", table), 8, pool)
            both.plan = SimpleNamespace(old=SimpleNamespace(config=c, matrices={"embed": old}))
            for rows in (table[sample], np.zeros_like(table)):
                with self.subTest(rows=len(rows)), self.assertRaisesRegex(Refused, "No available row"):
                    both._table_factor(look_ahead_weights.Rows("own", rows), None)
            self.assertEqual(both._table_factor(look_ahead_weights.Rows("own", table), None), 1)

    def test_saved_attention_when_prompt_stops_at_the_only_attention_layer(self):
        from tests.draft_fixture import model

        checkpoint(self.folder)
        old = self.folder / "products.litertlm"
        done = model(self.folder, self.folder, old, "--bits", 8, "--form", "attention.two_products", context=128)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        both = drafting.Both.__new__(drafting.Both)
        both.a = arguments(old, self.folder, self.folder / "new.litertlm", "--no-test")
        plan = both._plan()
        self.assertTrue(plan.is_fast)
        self.assertEqual(plan.form["prompt"]["attention"], "two_products")

    def test_mask_with_rounded_table(self):
        from types import SimpleNamespace
        from fast.look_ahead_download import table_rows
        from tests.test_drafter import LANGUAGE

        both = drafting.Both.__new__(drafting.Both)
        both.turned = False
        mine = np.ones((LANGUAGE.vocab, LANGUAGE.hidden), "f4")
        theirs = mine * 1.025
        both.plan = SimpleNamespace(old=SimpleNamespace(config=LANGUAGE, matrices={}))

        def factor(mask):
            with ThreadPoolExecutor(1) as pool:
                both.plan.old.matrices["embed"] = quantize.Rounded(look_ahead_weights.Rows("old", theirs), 8, pool)
                return both._table_factor(look_ahead_weights.Rows("own", mine), mask)

        theirs[9] = 1.35
        self.assertEqual((factor(9), both.own_mask), (1, True))
        theirs[9] = .81
        self.assertEqual((factor(9), both.own_mask), (1, False))
        theirs[:] = 1.234
        theirs[9] = .986
        self.assertEqual(factor(9), 1.23)
        sample = table_rows(LANGUAGE.vocab)
        mine[sample] = theirs[sample] = 0
        self.assertEqual(factor(0), 1.23)
        mine[0], theirs[0] = 1, 2
        self.assertEqual((factor(0), both.own_mask), (1.23, True))
        mine[1:] = theirs[1:] = 0
        with self.assertRaisesRegex(Refused, "find the token table scale"):
            factor(0)
        mine[1], theirs[1] = 1, 2
        mine[0], theirs[0] = 1e-30, 0
        self.assertEqual((factor(0), both.own_mask), (2, True))
        mine[0] = np.nan
        with self.assertRaisesRegex(Refused, "mask vector"):
            factor(0)

    def test_zero_channel_in_tied_gain(self):
        from fast.errors import Unusable

        data = checkpoint(self.folder, tied=True)
        data["model.norm.weight"][0] = -1
        data["mtp.norm.weight"][:] = 0
        write_tensors(self.folder / read_hf.ONE, data)
        path = old_file(self.folder, turned=True, bits=4)
        args = arguments(path, self.folder, self.folder / "new.litertlm")
        with self.assertRaisesRegex(Unusable, "hidden state.*--original"):
            drafting.Both(args, find_model(str(self.folder)))
        args.author = str(self.folder)
        both = drafting.Both(args, find_model(args.author))
        self.assertEqual(both.last_gain[0], 0)
        with ThreadPoolExecutor(1) as pool:
            added = look_ahead_weights.matrices(both.look, both.plan.old, both.last_gain, True, pool)
            self.assertTrue(np.isfinite(added["look.h"].weights.data).all())
            np.testing.assert_array_equal(added["look.back"].weights.data, 0)
        for value in (-1, np.inf, np.nan):
            data["model.norm.weight"][:] = value
            write_tensors(self.folder / read_hf.ONE, data)
            with self.subTest(value=value), self.assertRaises(Refused):
                both._last_gain()

    def test_tied_output_rounded_separately(self):
        from fast.reading import numbers_of

        data = checkpoint(self.folder, tied=True)
        data["mtp.norm.weight"][:] = 0
        data["model.norm.weight"][:] = np.tile([-.5, .5], 32)
        write_tensors(self.folder / read_hf.ONE, data)
        path = old_file(self.folder, turned=True, bits=4)
        args = arguments(path, self.folder, self.folder / "new.litertlm", "--original", str(self.folder))
        both = drafting.Both(args, find_model(str(self.folder)))
        old = both.plan.old
        self.assertTrue(old.config.back_at_head)
        self.assertEqual((old.matrices["embed"].bits, old.matrices["head"].bits), (8, 4))
        self.assertEqual(both.drafter.table, "head")
        with ThreadPoolExecutor(1) as pool:
            added = look_ahead_weights.matrices(both.look, old, both.last_gain, both.turned, pool)
            correction = numbers_of(added["look.back"], 0, 64)
            np.testing.assert_array_equal(correction, 0)
            rotation = spread.spread(np.eye(64))
            x = rotation[0] + 2 * rotation[1]
            np.testing.assert_allclose(((x + correction @ x) @ rotation.T)[:2], [1, 2], atol=1e-6)

    def test_look_ahead_with_written_rotation_and_two_products(self):
        checkpoint(self.folder)
        parts = dict(rotation="written", attention="two_products")
        old = old_file(self.folder, form=dict(form="max", prompt=parts, decode=parts))
        new = self.folder / "new.litertlm"
        args = arguments(old, self.folder, new, "--no-test", "--path", "metal", "--form", "rotation.written", "--form", "attention.two_products")
        self.assertEqual(args.run(args), 0)
        graph = File(new).decoder
        self.assertFalse(any(graph.name(op) == "odml.sdpa_transposed" for op in graph.subgraph("verify").operators))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_mixture(self):
        for bits in (4, 8):
            with self.subTest(bits=bits):
                folder = self.folder / str(bits)
                folder.mkdir()
                checkpoint(folder, kind="qwen3_5_moe_text")
                old = old_file(folder, bits=bits)
                args = arguments(old, folder, folder / "draft.litertlm", "--no-test")
                self.assertEqual(args.run(args), 0)

    def test_parent_table_and_state_weights(self):
        from fast import check_draft_source, drafter_weights
        from fast.look_ahead_download import table_rows

        data = checkpoint(self.folder)
        old = old_file(self.folder)
        args = arguments(old, self.folder, self.folder / "good.litertlm", "--no-test")
        both = drafting.Both(args, find_model(str(self.folder)))
        table = data["model.embed_tokens.weight"]
        sample = table_rows(len(table))
        for count in (102, 103, 960):
            rows = table.copy()
            rows[np.setdiff1d(np.arange(len(table)), sample)[:count]] *= -1
            own = look_ahead_weights.Rows("token table", rows)
            if count == 102:
                self.assertEqual(both._table_factor(own, None), 1)
            else:
                with self.assertRaisesRegex(Refused, f"{count} of 1024"):
                    both._table_factor(own, None)
        rows = table[sample]
        rows[:7] = 0
        with self.assertRaisesRegex(Refused, "7 of 64"):
            both._table_factor(look_ahead_weights.Rows("table", rows), None)
        with ThreadPoolExecutor(1) as pool:
            both.read_weights(pool)
            for name in ("0.rate", "0.z", "0.filter"):
                m = both.matrices[name]
                wrong = drafter_weights.Scaled(m, 0) if name == "0.z" else drafter_weights.Numbers(np.zeros(m.shape))
                path = self.folder / f"{name}.litertlm"
                with mock.patch.dict(both.matrices, {name: wrong}):
                    both.write(path)
                    file = File(path)
                    self.assertTrue(check_drafts.compare_numbers(file, both.graph, both.matrices).passed)
                    line = check_draft_source.compare(old, file, None, Line(True, ""))
                    self.assertFalse(line.passed)
                    self.assertIn(name, line.sentence)

    def test_repeat(self):
        checkpoint(self.folder)
        old = old_file(self.folder)
        files = [self.folder / f"{n}.litertlm" for n in range(2)]
        for file in files:
            report = file.with_suffix(".json")
            args = arguments(old, self.folder, file, "--json", str(report))
            with mock.patch.object(check_drafts, "check_opens", return_value=Line(True, "opened")), redirect_stdout(StringIO()) as words:
                self.assertEqual(args.run(args), 1)
            self.assertIn("STOPPED", words.getvalue())
            self.assertFalse(file.exists())
            self.assertIn("--gpu", words.getvalue())
            found = json.loads(report.read_text())
            self.assertEqual(found["drafts"]["kind"], "look_ahead")
            self.assertEqual(found["drafts"]["for_each_pass"], 3)
            self.assertIn("among the 512", words.getvalue())
            self.assertEqual(found["small_table"]["candidates"], 512)
            self.assertEqual(found["small_table"]["tokens"], 16384)
            self.assertEqual(found["cpu_memory"]["pieces"], 32)
            self.assertEqual(found["cpu_memory"]["calibration_tokens"], 16384)
            self.assertGreater(found["cpu_memory"]["estimated_seconds"], 0)
            self.assertEqual(found["range"]["drafts"], 4 * 12)  # four histories with decode and three checks
            self.assertEqual(found["range"]["acceptance"]["passes"], 4 * 3)
            self.assertEqual(found["small_table"]["held_out"] * 4, found["small_table"]["states"])
            self.assertGreater(found["small_table"]["share"], 0.95)
            self.assertFalse(found["test"]["checks"][-1]["finished"])
            self.assertIsNone(found["test"]["passed"])
            self.assertEqual(found["output"]["path"], str(file.with_suffix(".unchecked.litertlm")))
            self.assertFalse(found["test"]["complete"])
            self.assertEqual(found["test"]["not_run"], ["replies"])
            self.assertIn("incomplete", words.getvalue())
        files = [file.with_suffix(".unchecked.litertlm") for file in files]
        self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
        self.check_ports(files[0])
        self.check_existing(old, files[0])

    def check_existing(self, old, path):
        from tests.draft_fixture import command

        self.assertEqual(File(path).draft_note, "look_ahead 3 one_operator")
        report = self.folder / "file.json"
        for words in (("look", path, "--json"),
                      ("file", path, self.folder / "copy.litertlm", "--json", report, "--no-test", "--threads", 1),
                      ("test", old, path, "--json", "--no-gpu", "--threads", 1)):
            with self.subTest(command=words[0]):
                result = command(self.folder, *words)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                data = json.loads(report.read_text() if words[0] == "file" else result.stdout)
                if words[0] == "test":
                    self.assertIn("numbers", [line["name"] for line in data["checks"]])
                else:
                    self.assertEqual(data["drafts"], {"kind": "look_ahead", "for_each_pass": 3, "check": "one_operator"})
        new = self.folder / "again.litertlm"
        args = arguments(path, self.folder, new, "--no-test", "--path", "metal")
        self.assertEqual(args.run(args), 0)
        self.assertEqual(File(new).draft_note, "look_ahead 3 rows")

    def test_no_adapter(self):
        checkpoint(self.folder)
        old = old_file(self.folder)
        new = self.folder / "new.litertlm"
        args = arguments(old, self.folder, new)
        with mock.patch("fast.check_opens.check_opens", return_value=Line(None, "no adapter")), redirect_stdout(StringIO()) as words:
            self.assertEqual(args.run(args), 1)
        self.assertFalse(new.exists())
        self.assertTrue(new.with_suffix(".unchecked.litertlm").exists())
        self.assertIn("Run draft with --gpu", words.getvalue())

    def test_explicit_skips(self):
        for option in ("--no-gpu", "--no-test"):
            args = arguments("old", "source", "new", option)
            both = mock.Mock()
            ok = Line(True, "ok")
            with (mock.patch.object(check_drafts, "File", return_value=mock.Mock(only_on_a_gpu=True)),
                  mock.patch.object(check_drafts, "compare_graph", return_value=ok),
                  mock.patch.object(check_drafts, "compare_numbers", return_value=ok),
                  mock.patch.object(check_drafts.check_draft_source, "compare", return_value=ok),
                  mock.patch.object(check_drafts.check_draft_range, "compare", return_value=ok)):
                line = dict(check_drafts.lines(both, "new", args))["replies"]
            self.assertIsNone(line.passed)
            self.assertNotIn("finished", line.details)

    def check_ports(self, path):
        file, container = File(path), Container(path)
        self.assertTrue(file.only_on_a_gpu)
        self.assertIn("drafter_licence", container.system)
        section = next(s for s in container.sections if s.kind == "ExecutorMetadataProto")
        notes = metadata.ExecutorMetadata.FromString(bytes(container.data(section))).llm_executor_metadata
        names = {s.decode_input_name for s in notes.state_buffers}
        self.assertEqual(len(names), len(notes.state_buffers))
        for signature in file.decoder.signatures:
            for ports in file.decoder.ports(signature):
                self.assertEqual(names, {k for k in ports if k.startswith("kv_cache_")})
        self.assertEqual({k for k in file.decoder.ports("verify")[1] if k.startswith("w_prime_")}, {"w_prime_0", "w_prime_1", "w_prime_2"})

    def test_a_file_that_asks_for_32_bits(self):
        """The new file keeps the note, so the command says how to change it before."""
        checkpoint(self.folder)
        for note, said in (("fp32", True), ("fp16", False)):
            with self.subTest(note):
                old = old_file(self.folder, prefer_activation_type=note)
                words = "\n".join(drafting.Both(arguments(old, self.folder, self.folder / "new.litertlm"), find_model(str(self.folder))).words())
                self.assertEqual("--form activations.fp16" in words, said, words)
                old.unlink()

    def test_long_context_advice(self):
        checkpoint(self.folder)
        old = old_file(self.folder, context=4100, prefer_activation_type="fp32")
        args = arguments(old, self.folder, self.folder / "new.litertlm")
        words = "\n".join(drafting.Both(args, find_model(str(self.folder))).words())
        self.assertIn("slower on many GPUs", words)
        self.assertIn("--form activations.fp16_fp32_accum --gpu", words)
        self.assertNotIn("--form activations.fp16 ", words)

    def test_turned(self):
        data = checkpoint(self.folder, tied=True)
        old = old_file(self.folder, turned=True)
        parent = self.folder / "parent"
        parent.mkdir()
        other = checkpoint(parent)
        other["model.norm.weight"] = np.zeros(64, "f4")
        write_tensors(parent / read_hf.ONE, other)
        new = self.folder / "out.litertlm"
        args = arguments(old, parent, new, "--original", str(self.folder), "--gpu", "--path", "metal", "--drafts", "6")
        both = drafting.Both(args, find_model(str(parent)))
        self.assertEqual(both.drafter.table, "embed")
        self.assertEqual(both.check, "rows")
        gain = 1 + data["model.norm.weight"]
        np.testing.assert_allclose(both.last_gain, gain / gain.mean())
        both.prove()
        report = {}
        with mock.patch.object(check_drafts, "compare_replies", return_value=Line(True, "checked")) as replies, redirect_stdout(StringIO()) as words:
            with mock.patch.object(small_table, "share", return_value=0.94):
                self.assertTrue(drafting.write_and_test(args, both, report))
        self.assertIn("reduce the number of accepted drafts", words.getvalue())
        self.assertEqual(report["small_table"]["share"], 0.94)
        replies.assert_called_once_with(mock.ANY, "gpu", 1, 6, old=str(old))
        from fast.draft_file import plain

        with plain(report["output"]["path"]) as base:
            self.assertEqual(base, str(old))
        with mock.patch("fast.draft_file.digest_of", return_value="changed"), self.assertRaisesRegex(Refused, "original base"):
            with plain(report["output"]["path"]):
                self.fail("used a different base model")
        for name, matrix in both.new.items():
            if name.startswith("look.") and matrix.shape[0] > 1:
                self.assertEqual(matrix.bits, 8 if name[5:] in ("h", "h2", "back", "small_in") else 4)
                self.assertEqual(matrix.block, 32 if matrix.bits == 4 and name != "look.small_out" else 0)

    def test_turned_output_matrix(self):
        data = checkpoint(self.folder)
        old = old_file(self.folder, turned=True)
        args = arguments(old, self.folder, self.folder / "out.litertlm", "--original", str(self.folder))
        both = drafting.Both(args, find_model(str(self.folder)))
        self.assertEqual(both.drafter.table, "head")
        with ThreadPoolExecutor(1) as pool:
            added = look_ahead_weights.matrices(both.look, both.plan.old, both.last_gain, True, pool)
            for name in ("e", "h", "h2", "q", "k", "v", "gate", "up", "channel_gate"):
                self.assertEqual(added["look." + name].least, 2**-14)
            ratio = (1 + data["mtp.norm.weight"]) / (1 + data["model.norm.weight"])
            back = spread.spread_sums(np.diag(ratio / ratio.mean() - 1), 1)
            np.testing.assert_allclose(added["look.back"].weights.data, back, atol=1e-6)
        data["model.embed_tokens.weight"] *= -1
        write_tensors(self.folder / read_hf.ONE, data)
        with self.assertRaisesRegex(Refused, "token table"):
            both._table_factor(both.look.table, None)

    def test_uneven_table(self):
        from fast.reading import numbers_of

        # The last row crosses a fitting batch boundary and belongs to the first group.
        size, groups = 4097, 512
        data = np.zeros((size, 4), "f4")
        data[[4096, 4095, 1, 514]] = x = np.eye(4, dtype="f4")
        with ThreadPoolExecutor(2) as pool, ThreadPoolExecutor(1) as rounding:
            table = quantize.Rounded(look_ahead_weights.Rows("table", data), 8, rounding)
            cov, square = small_table.moments(table, x, np.arange(4), pool)
            small = small_table.factors(table, cov, square, x, pool, groups)
            self.assertEqual(small_table.share(table, small, x, x, pool, groups), 1)
            inner, outer = (numbers_of(w, 0, w.shape[0]) for w in small)
            order = np.concatenate([np.arange(i, size, groups) for i in range(groups)])
            np.testing.assert_allclose(outer @ inner, data[order], atol=.002)

    def test_covariance(self):
        x = np.diag([2., 1.])
        table = look_ahead_weights.Rows("table", np.diag([3., 5.]))
        with ThreadPoolExecutor(1) as pool:
            table = quantize.Rounded(table, 8, pool)
            cov, square = small_table.moments(table, x, np.array([0, 0, 0, 0, 1]))
        expected = np.diag([2., 0.5]) + 0.3 * 2.5 * np.diag([2., 1.]) / 3
        expected += np.eye(2) * 1e-4 * np.trace(expected) / 2
        np.testing.assert_allclose(cov, expected)
        np.testing.assert_allclose(square, np.diag([9., 25.]))

    def test_shards(self):
        data = checkpoint(self.folder)
        old = read_lm.read(old_file(self.folder))
        parent = self.folder / "parent"
        parent.mkdir()
        (parent / "config.json").write_bytes((self.folder / "config.json").read_bytes())
        names = {"model.norm.weight": "unused.safetensors"}
        for prefix, file in (("mtp.", "layer.safetensors"), ("model.embed_tokens.", "tokens.safetensors")):
            part = {k: v for k, v in data.items() if k.startswith(prefix)}
            write_tensors(parent / file, part)
            names.update(dict.fromkeys(part, file))
        index = parent / read_hf.INDEX
        index.write_text(json.dumps({"weight_map": names}))
        source = find_model(str(parent))
        layer = look_ahead_weights.Checkpoint(source, old, print)
        self.assertEqual(source.read, ["layer.safetensors", "tokens.safetensors"])
        c = layer.drafter.config
        joined = data["mtp.layers.0.self_attn.q_proj.weight"].reshape(c.heads, 2, c.head_dim, c.hidden)
        for i, role in enumerate(("q", "channel_gate")):
            np.testing.assert_array_equal(layer.matrix(role), joined[:, i].reshape(-1, c.hidden))
        np.testing.assert_array_equal(layer.row("norm"), 1 + data["mtp.norm.weight"])
        index.write_text(json.dumps({"weight_map": {k: v for k, v in names.items() if not k.startswith("mtp.")}}))
        with self.assertRaisesRegex(Refused, "mtp"):
            look_ahead_weights.Checkpoint(source, old, print)
