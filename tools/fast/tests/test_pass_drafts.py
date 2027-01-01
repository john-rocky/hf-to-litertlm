"""DFlash 2 reads visits, including a tap immediately before a loop update."""
import json
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from draft_fixture import draft
from test_draft_kinds import arguments
from test_drafter import write_drafter
from test_original import Folder, run_model, write_original

from fast import check_draft_range, contract, drafter, find_model, simulate, small_table, spread, text_inputs
from fast.check_file import TYPE, File
from fast.container import Container, Source
from fast.dflash2_settings import with_kernels
from fast.drafted import write_drafted
from fast.drafter_weights import HALF, Taps, matrices, with_lifts
from fast.graph import SIDE_BY_SIDE
from fast.old_graph import Model
from fast.pass_file import Language
from fast.prove import Weights
from fast.prove_drafts import prove_drafts, stand_ins
from fast.prove_states import Memory
from fast.read_hf import read_model
from fast.reading import numbers_of

SETTINGS = dict(model_type="qwen3", hidden_size=64, vocab_size=128, num_attention_heads=4, num_key_value_heads=2,
                hidden_act="silu", intermediate_size=96, num_hidden_layers=3, head_dim=16, rms_norm_eps=1e-5,
                num_target_layers=10, rope_theta=1000000, block_size=8,
                dflash_config=dict(target_layer_ids=[0, 6, 8], mask_token_id=7, input_embedding_scale=1.0,
                                   conv_kernel_size=2, conv_group_size=32, selector_rank=128, selector_top_k=16))


step = Memory.step


def compare_body(memory, op, inputs):
    """Compare the fallback with a kernel that owns its output buffer."""
    expected = step(memory, op, inputs)
    graph = op.inputs[0].model.graph(op.body)
    made = simulate.run(graph, inputs, lambda tensor: None, body=True)
    for x, y in zip(made, expected, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)
    return expected


def unequal(hidden, sizes=(0.04, 0.0003, 0.005)):
    """fc.weight of a draft model that reads layers whose numbers differ much in size."""
    random = np.random.default_rng(3)
    return np.concatenate([random.normal(0, size, (hidden, hidden)) for size in sizes], 1).astype("<f4")


class Visits(Folder):
    def test_writer_refuses_an_int8_cache(self):
        c = read_model(write_original(self.folder, "dory2"), 128).config
        folder = write_drafter(self.folder / "draft", SETTINGS, c)
        d = with_kernels(drafter.Checkpoint(folder, drafter.read_settings(folder, c)))
        c = replace(c, kv_scales=tuple((.01, .01) for _ in range(c.layers)))
        with self.assertRaisesRegex(ValueError, "8-bit key/value cache"):
            write_drafted(c, "published", [16], d, 3)

    def test_command_names_the_int8_cache(self):
        old = self.folder / "old.litertlm"
        original = write_original(self.folder, "dory2")
        folder = write_drafter(self.folder / "draft", SETTINGS, read_model(original, 64).config)
        with patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4), \
                patch("fast.model_rounding.tokens_of", return_value=[[1, *range(2, 55)]] * 6):
            code, text = run_model(original, old, "--bits", 4, "--context", 64, "--threads", 1, "--kv-cache", "int8")
        self.assertEqual(code, 0, text)
        self.refused(old, folder, "This tool has no form for the file with a draft model: it keeps the conversation's keys and values in 8 bits.")

    def test_file(self):
        old, folder, new = self.write_and_check()
        self.refused(new, folder, "The dory2 file already holds a draft model.")
        remote = self.folder / "remote.litertlm"
        args = arguments(old, "owner/model@main", remote, "--no-test")
        sizes = {p.name: p.stat().st_size for p in folder.iterdir()}
        cache = self.folder / "empty"
        cache.mkdir()
        info = SimpleNamespace(sha="123", last_modified=None, card_data=None,
                               siblings=[SimpleNamespace(rfilename=k, size=v) for k, v in sizes.items()])

        def fetch(model, revision, files):
            self.assertEqual((model, revision), ("owner/model", "123"))
            for name in files:
                if name in sizes:
                    shutil.copyfile(folder / name, cache / name)
            return cache

        with patch("huggingface_hub.HfApi.model_info", return_value=info) as server, \
                patch.object(find_model, "download", side_effect=fetch) as download, redirect_stdout(StringIO()):
            self.assertEqual(args.run(args), 0)
        server.assert_called_once_with("owner/model", revision="main", files_metadata=True)
        self.assertEqual(download.call_count, 2)
        self.assertIn("config.json", download.call_args_list[0].args[2])
        self.assertEqual(download.call_args.args[2], ["model.safetensors"])
        self.assertEqual((cache / "model.safetensors").read_bytes(), (folder / "model.safetensors").read_bytes())
        self.assertEqual(new.read_bytes()[Container(new).sections[0].begin:], remote.read_bytes()[Container(remote).sections[0].begin:])
        self.compare_prompts(old, new)

    def compare_prompts(self, old, new):
        """Let the CPU runtime choose the mask and padding for each prompt."""
        import litert_lm as lm

        def scores(path):
            with tempfile.TemporaryDirectory() as cache, lm.Engine(
                str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=128, cache_dir=cache, enable_ynnpack=True
            ) as engine:
                rows = []
                for separator, token in (("<unk>", 0), ("<|start|>", 1)):
                    prompt = f"word1{separator}word2<|start|>word3"
                    self.assertEqual(engine.tokenize(prompt), [4, token, 5, 1, 6])
                    with engine.create_session(apply_prompt_template=False) as session:
                        session.run_prefill([prompt])
                        rows.append(session.run_text_scoring(["word4", "word5", "word6"]).scores)
                return rows

        expected = scores(old)
        self.assertEqual(np.shape(expected), (2, 3))
        self.assertTrue(np.isfinite(expected).all())
        np.testing.assert_allclose(scores(new), expected, atol=1e-5, rtol=0)

    def refused(self, old, folder, sentence):
        def snapshot():
            return {p: p.read_bytes() if p.is_file() else None for p in self.folder.rglob("*")}

        before = snapshot()
        result = draft(self.folder, old, folder, self.folder / "refused.litertlm", "--no-test")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertEqual(result.stderr.splitlines(), [sentence])
        self.assertEqual(snapshot(), before)

    def test_refusals(self):
        old = self.folder / "old.litertlm"
        original = write_original(self.folder, "dory2")
        folder = write_drafter(self.folder / "draft", SETTINGS, read_model(original, 128).config)
        code, text = run_model(original, old, "--bits", 4, "--context", 128, "--threads", 1)
        self.assertEqual(code, 0, text)
        taps = SETTINGS["dflash_config"]
        for changes, sentence in (
            (dict(dflash_config=dict(target_layer_ids=[0], mask_token_id=7)), "The dory2 decoder needs a DFlash 2 draft model."),
            (dict(hidden_size=128), "The dory2 decoder needs DFlash 2 with hidden_size 64 and vocab_size 128."),
            (dict(vocab_size=256), "The dory2 decoder needs DFlash 2 with hidden_size 64 and vocab_size 128."),
            (dict(num_hidden_layers=4), "The draft settings name 4 layers. The weights hold 3."),
            (dict(num_hidden_layers=2), "The draft settings name 2 layers. The weights hold 3."),
            (dict(num_target_layers=7), "The draft setting num_target_layers must match OLD (10)."),
            (dict(dflash_config=taps | dict(target_layer_ids=[0, 6, 10])), "DFlash 2 needs distinct taps from visit 0 to 9 for this dory2 decoder."),
        ):
            with self.subTest(changes):
                (folder / "config.json").write_text(json.dumps(SETTINGS | changes))
                self.refused(old, folder, sentence)

    def test_file_with_unequal_layers(self):
        fc = unequal(SETTINGS["hidden_size"])
        _, _, new = self.write_and_check(**{"fc.weight": fc})
        graph = File(new).decoder
        columns = np.sqrt(np.square(fc, dtype="f8").mean(0))
        minimum = np.sqrt(np.square(columns.reshape(3, -1)).mean(1)).repeat(64) / 64
        wanted = np.maximum(columns, minimum) * 8
        for name in graph.signatures:
            lift, = [t for t in graph.subgraph(name).tensors if t.name == b"draft.lifts"]
            np.testing.assert_allclose(graph.constant(lift), wanted, rtol=1e-6)

    def write_and_check(self, **others):
        old, new, report = (self.folder / name for name in ("old.litertlm", "new.litertlm", "draft.json"))
        original = write_original(self.folder, "dory2")
        folder = write_drafter(self.folder / "draft", SETTINGS, read_model(original, 128).config, **others)
        code, text = run_model(original, old, "--bits", 4, "--context", 128, "--threads", 1)
        self.assertEqual(code, 0, text)
        result = draft(self.folder, old, folder, new, "--no-test", "--json", report)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        file = File(new)
        self.assertEqual(file.passes, 2)
        self.assertEqual(set(file.decoder.signatures), {"prefill_64", "prefill_16", "decode", "verify"})
        self.check_operators(file.decoder)
        data = json.loads(report.read_text())
        self.assertEqual([(row["name"], row["passed"]) for row in data["test"]["checks"][:2]],
                         [("graphs", True), ("numbers", True)])
        self.assertEqual(data["drafts"]["for_each_pass"], 5)
        sample = small_table.sample(Language(File(old)), 1)[0]
        for tokens in (sample, np.arange(1, 64)):
            measured = data["range"].copy()
            check = check_draft_range.compare(file, tokens, measured)
            self.assertTrue(measured["finite"], check)
            self.assertLess(measured["largest_half"], check_draft_range.LIMIT)
            self.assertEqual(measured["drafts"], 15)
            # A random drafter can miss the precision target on other inputs.
            self.assertEqual(check.passed, measured["mean_tv"] <= 0.1, check)
            if tokens is sample:
                self.assertTrue(check.passed, check)
        return old, folder, new

    def check_operators(self, decoder):
        for sub in decoder.model.subgraphs:
            live = set(sub.inputs)
            for op in sub.operators:
                name = decoder.name(op)
                self.assertTrue(live.intersection(op.inputs), name)
                if decoder.model.operatorCodes[op.opcodeIndex].builtinCode in SIDE_BY_SIDE:
                    for i in op.inputs:
                        x = sub.tensors[i]
                        if i not in live and x.type in (TYPE.INT32, TYPE.INT64, TYPE.BOOL):
                            self.assertEqual(len(x.shape), len(sub.tensors[op.outputs[0]].shape), name)
                if name == "GATHER":
                    indices = sub.tensors[op.inputs[1]]
                    self.assertEqual((indices.type, len(indices.shape)), (TYPE.INT32, 1))
                live.update(op.outputs)

    def test_replies(self):
        original = read_model(write_original(self.folder, "dory2"), 96)
        c = original.config
        folder = write_drafter(self.folder / "draft", SETTINGS, c)
        checkpoint = drafter.Checkpoint(folder, drafter.read_settings(folder, c))
        d = with_kernels(checkpoint)
        sizes = {name: w.shape for name, w in (original.weights | original.vectors).items()}
        self.assertEqual(d.shapes()["state"], (128, 64))
        self.assertEqual(d.shapes()["0.mlp_conv"], (8, 64))
        taps = np.random.default_rng(12).normal(size=(len(d.taps), c.hidden)).astype("f4")
        fc = checkpoint("fc")
        turned = Taps(fc, c.norm_groups, c.hidden, True).rows(0, c.hidden)
        projected = turned @ spread.spread(taps, c.norm_groups).ravel()
        np.testing.assert_allclose(projected * HALF, fc.rows(0, c.hidden) @ taps.ravel(), atol=2e-6)
        lengths, bodies, slots = set(), set(), set()

        def checked(memory, op, inputs):
            bodies.add(op.kind)
            slots.add(op.inputs[0].model.sizes.get(config.cache, config.cache))
            if count == 5 and op.kind == "gated_delta_update" and inputs[0].shape[2] == 3 * (6 + 1):
                lengths.add(inputs[6].item())
            return compare_body(memory, op, inputs)

        cases = [(n, "pairs" if n == 6 else "one_operator") for n in range(1, 7)]
        for count, check in [*cases, (4, "rows")]:
            with self.subTest(drafts=count, check=check):
                bodies.clear()
                slots.clear()
                config = replace(c, cache={2: 324, 5: 176}.get(count, c.cache))
                draft_model = d.with_a_last_matrix() if count == 6 else d
                graph = write_drafted(config, "published", [16], draft_model, count, check)
                self.assertFalse([f for f in contract.broken(Model(Source(graph))) if f.effect in (contract.WRONG, contract.REFUSED)])
                with patch.object(Memory, "step", checked):
                    worst = prove_drafts(graph, config, draft_model, count, stand_ins(Weights(sizes), draft_model))
                self.assertLess(worst, 3e-6)
                self.assertEqual(bodies, {"gated_delta_update", "odml.short_conv_step"})
                if count == 2:
                    self.assertLess(min(slots), config.cache)
                if count == 5:
                    self.assertEqual(slots, {176})
        self.assertIn(3, lengths)   # ordinary decode
        self.assertIn(21, lengths)  # all five drafts and the anchor, then decode

    def test_unequal_layers(self):
        """One scale a row for all layers would round the weights for the largest layer to zero."""
        original = read_model(write_original(self.folder, "dory2"), 96)
        c, fc = original.config, unequal(SETTINGS["hidden_size"])
        read = lambda folder: with_kernels(drafter.Checkpoint(folder, drafter.read_settings(folder, c)))
        same = write_drafter(self.folder / "same", SETTINGS, c)
        self.assertIsNone(with_lifts(drafter.Checkpoint(same, read(same)), False).lifts)
        folder = write_drafter(self.folder / "draft", SETTINGS, c, **{"fc.weight": fc})
        sizes = {name: w.shape for name, w in (original.weights | original.vectors).items()}
        for turned in (False, True):
            with self.subTest(turned=turned), ThreadPoolExecutor(1) as pool:
                d = with_lifts(drafter.Checkpoint(folder, read(folder)), turned)
                graph = write_drafted(c, "published", [16], d, 3, "one_operator")
                self.assertFalse([f for f in contract.broken(Model(Source(graph))) if f.effect in (contract.WRONG, contract.REFUSED)])
                self.assertLess(prove_drafts(graph, c, d, 3, stand_ins(Weights(sizes), d)), 3e-6)
                wanted = fc.reshape(-1, c.hidden)
                wanted = (spread.spread(wanted, c.norm_groups) if turned else wanted).reshape(c.hidden, 3, c.hidden)
                for lifts, least, most in ((d, 0, 0.05), (replace(d, lifts=None), 0.7, 1.1)):
                    found = matrices(drafter.Checkpoint(folder, lifts), pool, c.norm_groups, turned)
                    x = numbers_of(found["draft.fc"], 0, c.hidden) * HALF
                    x = (x * numbers_of(found["draft.lifts"], 0, 1)[0] if "draft.lifts" in found else x).reshape(wanted.shape)
                    error = np.sqrt(np.square(x - wanted).mean((0, 2)) / np.square(wanted).mean((0, 2)))
                    self.assertTrue(least <= error[1] <= most, error)
                    if lifts.lifts is not None:
                        self.assertTrue((error <= most).all(), error)

    def test_zero_and_tiny_layers(self):
        c = read_model(write_original(self.folder, "dory2"), 96).config
        fc = unequal(c.hidden, (1., 0., 2**-30))
        folder = write_drafter(self.folder / "draft", SETTINGS, c, **{"fc.weight": fc})
        checkpoint = drafter.Checkpoint(folder, drafter.read_settings(folder, c))
        for turned in (False, True):
            lifts = with_lifts(checkpoint, turned).lifts
            self.assertIsNotNone(lifts)
            self.assertTrue(np.isfinite(lifts.astype("f2")).all())
            self.assertTrue((lifts >= 2**-14).all())
            np.testing.assert_array_equal(lifts[c.hidden:2*c.hidden], 1)
            taps = Taps(checkpoint("fc"), c.norm_groups, c.hidden, turned, lifts)
            values = taps.rows(0, c.hidden)
            wanted = spread.spread(fc.reshape(-1, c.hidden), c.norm_groups).reshape(fc.shape) if turned else fc
            np.testing.assert_allclose(values * lifts * HALF, wanted, rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
