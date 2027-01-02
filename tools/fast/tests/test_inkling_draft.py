from argparse import ArgumentParser
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
import json
import tempfile

import numpy as np

from fast import check_draft_range, dflash2, drafting, graph, inkling_drafted, old_graph, simulate
from fast.ask_engine import draft_metrics
from fast.check_file import File
from fast.container import Source
from fast.drafter_weights import DIGIT
from fast.errors import Refused
from fast.hf_config import to_config
from fast.inkling_stored import decoder
from fast.parts import Form
from fast.read_hf import read_settings
import inkling_drafts as draft
from inkling_fixture import checkpoint, settings
from test_inkling_file import PIECES
from test_original import Folder, run_model


class Draft(Folder):
    def test_settings(self):
        c = to_config(settings())
        for field, value in (("selector_softcap_mode", "before"), ("target_layer_ids", [0, 17]),
                             ("final_logit_softcapping", 2.), ("unknown", False), ("selector_top_k", 7)):
            s = draft.draft_settings(c)
            s["dflash_config"][field] = value
            self.assertRaisesRegex(Refused, field, inkling_drafted.settings, s, c)
        s = draft.draft_settings(c)
        s["num_target_layers"] = c.layers
        self.assertRaisesRegex(Refused, "num_target_layers", inkling_drafted.settings, s, c)

    def test_visits(self):
        c = to_config(settings())
        s = draft.draft_settings(c)
        for ids in ([1, 7, 13], [7, 1, 16], [1, 1, 16], [-1, 16], []):
            bad = draft.draft_settings(c)
            bad["dflash_config"]["target_layer_ids"] = ids
            self.assertRaisesRegex(Refused, "target_layer_ids", inkling_drafted.settings, bad, c)
        d = inkling_drafted.settings(s, c)
        bases = {f"d{i}.{part}_conv": np.ones((2, 2, c.hidden)) for i in range(2) for part in ("attention", "mlp")}
        model = old_graph.Model(Source(inkling_drafted.write(c, [4], replace(d, bases=bases), 2)))
        for signature in model.signature_names:
            ops = model.signature(signature).graph.operators
            made = {t: op for op in ops for t in op.outputs}
            fc = next(op for op in ops if op.kind == "FULLY_CONNECTED" and op.inputs[1].name == "weight:draft.fc")
            *visits, last = made[fc.inputs[0]].inputs
            for j, state in zip((1, 7, 13), visits, strict=True):
                self.assertEqual(made[state].kind, "ADD")
                conv = made[made[made[state].inputs[1]].inputs[0]]
                self.assertEqual(conv.outputs[1].name, f"out_kv_cache_c_{j}_3")
            self.assertEqual((made[last].kind, made[last].inputs[1].name), ("odml.rms_norm", "weight:norm"))

    def selector(self):
        c = replace(to_config(settings()), cap=30., vocab=320, output=300)
        d = inkling_drafted.settings(draft.draft_settings(c), c)
        model = graph.Model()
        g = model.graph("selector")
        call = inkling_drafted.Checking(g, c, Form(), "verify", 2, d, 1, "one_operator")
        x, anchor = call.port("x", [1, 1, c.hidden]), call.port("anchor", [1], graph.INT32)
        word = dflash2.choose(call, anchor, x)
        model.signature(g, call.inputs, dict(word=word))
        sub = old_graph.Model(Source(model.serialize())).signature("selector").graph
        # Two contenders have the same low byte. Padded rows would beat both.
        scores = np.arange(c.vocab, dtype="f4") / 10
        scores[2], scores[258], scores[c.output:] = 65, 50, 1000
        def weight(t):
            if not t.name.startswith(graph.WEIGHT):
                return None
            w = np.zeros(t.shape)
            if t.name == "weight:head":
                w[:, 0] = scores[:len(w)]
            elif t.name == "weight:draft.succ":
                w[2, 0] = -9
            else:
                w[0, 0] = 1
            return w

        seen = {}
        result, = simulate.run(sub, [np.ones((1, 1, c.hidden)), np.array([0], "i4")], weight,
                               watch=lambda t, y: seen.update({t.name: y}))
        return result.item(), seen

    def test_unpadded_candidates(self):
        _, seen = self.selector()
        np.testing.assert_array_equal(seen["candidates"].ravel(), [2, 258, *range(299, 285, -1)])

    def test_cap_after_correction(self):
        word, seen = self.selector()
        self.assertEqual(word, 2)
        np.testing.assert_allclose(seen["fit 0"].ravel()[:2], 30*np.tanh(np.array([65-9, 50])/30), rtol=1e-7)

    def test_empty_drafts(self):
        c = replace(to_config(settings()), cache=1048576)
        d = inkling_drafted.settings(draft.draft_settings(c), c)
        model = graph.Model()
        g = model.graph("decode")
        call = inkling_drafted.Checking(g, c, Form(), "decode", 1, d, 7, "one_operator")
        call.input_pos = call.port("input_pos", [1], graph.INT32)
        call.names = iter(["previous"])
        call.commit = g.add(call.count(8), g.integers([1]))
        call.empty_drafts()
        model.signature(g, call.inputs, dict(activations=call.outputs["activations"]))
        sub = old_graph.Model(Source(model.serialize())).signature("decode").graph
        for position in (0, 65518, 65519, 65520, c.cache-1):
            high, low = divmod(max(0, position-8), DIGIT)
            inputs = [np.array([position], "i4"), np.array([[[high, low, 1, 0]]], "f4")]
            out, = simulate.run(sub, inputs, lambda t: None, half_width=True)
            np.testing.assert_array_equal(out, np.zeros((1, 1, 16)))

    def write_pair(self, bits, *options):
        old, new, report, folder = (self.folder / name for name in ("old.litertlm", "new.litertlm", "draft.json", "draft"))
        code, log = run_model(self.folder, old, "--bits", bits, "--threads", 2, "--context", 256, "--prompt-lengths", 8)
        self.assertEqual(code, 0, log)
        c = read_settings(self.folder, 256)[2]
        draft.checkpoint(folder, c)
        parser = ArgumentParser()
        drafting.add_draft_command(parser.add_subparsers())
        args = parser.parse_args(["draft", str(old), str(folder), str(new), "--json", str(report), "--threads", "2", *options])
        with redirect_stdout(StringIO()) as told:
            self.assertEqual(args.run(args), 0, told.getvalue())
        result = json.loads(report.read_text())
        self.assertEqual(result["drafts"]["for_each_pass"], 7)
        self.assertEqual(result["drafts"]["tokens_known"], c.output)
        self.assertEqual(result["drafts"]["embedding_norm"], "--inkling-embedding-norm" in options)
        self.assertLess(result["proof"]["largest_difference"], 1e-5)
        self.assertIn("277 language weights", told.getvalue())
        return old, new, c, result

    def test_open_expert_context(self):
        checkpoint(self.folder, separated=True)
        with self.assertRaisesRegex(Refused, "--context open cannot be used with this model"):  # one score more than the cache
            run_model(self.folder, self.folder / "open.litertlm", "--bits", 8, "--threads", 2, "--context", "open:256", "--prompt-lengths", 8)
        self.assertEqual(list(self.folder.glob("*.litertlm")), [])
        open_to_the_app = SimpleNamespace(cache=257, tables=None)  # as a file of another exporter can be
        for experts, lengths in ((True, (8, 1)), (False, (264, 1))):
            with self.assertRaisesRegex(Refused, "context is variable .*256 tokens.*drafts need a fixed one.*without `--context open`"):
                drafting.fixed_context(open_to_the_app, 0, lengths, experts)

    def test_embedding_norm(self):
        checkpoint(self.folder, separated=True)
        _, new, _, result = self.write_pair(4, "--no-test", "--inkling-embedding-norm")
        file = File(new)
        line = check_draft_range.compare(file, np.arange(128) % 113, result["range"], threads=2)
        self.assertTrue(line.passed, line)
        sub = file.decoder.subgraph("verify")
        self.assertEqual(sum(t.name == b"embed_norm" for t in sub.tensors), 1)
        gain = next(i for i, t in enumerate(sub.tensors) if t.name == b"embed_norm")
        self.assertEqual(sum(gain in op.inputs for op in sub.operators), 2)

    def test_long_accepted_prefixes(self):
        draft.predictable(self.folder)
        _, _, _, result = self.write_pair(4, "--no-gpu", "--path", "metal")
        replies = next(x for x in result["test"]["checks"] if x["name"] == "replies")
        self.assertGreater(replies["tokens_for_each_pass"], 3)
        self.assertEqual([x["text"] for x in replies["replies"]["off"]], [x["text"] for x in replies["replies"]["on"]])

    def test_draft(self):
        import litert_lm as lm

        checkpoint(self.folder, separated=True)
        old, new, c, result = self.write_pair(8, "--no-test")
        line = check_draft_range.compare(File(new), np.arange(128) % 113, result["range"], threads=2)
        self.assertTrue(line.passed, line)

        # A randomly initialized draft cannot pass the tool's acceptance-rate
        # test for a trained checkpoint. Check actual MTP rounds and logits.
        greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
        mode = lm.SpeculativeDecodingConfig(mode=lm.SpeculativeDecodingMode.ON)
        with tempfile.TemporaryDirectory() as cache, lm.Engine(
            str(new), backend=lm.Backend.CPU(thread_count=2), cache_dir=cache, max_num_tokens=c.cache,
            enable_benchmark=True, enable_ynnpack=False, speculative_decoding_config=mode
        ) as engine:
            with engine.create_conversation(sampler_config=greedy) as talk:
                for piece in talk.send_message_stream("word7", max_output_tokens=24):
                    last = piece
                self.assertGreater(draft_metrics(last)["passes"], 0)
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=112) as session:
                prompt = []
                for part in PIECES:
                    prompt.extend(engine.tokenize(part))
                    session.run_prefill([part])
                answer = [engine.tokenize(word)[0] for word in session.run_decode().texts[0].split()]
        self.assertEqual(len(answer), 112)
        scores = decoder(old, c).run(prompt + answer[:-1])[len(prompt)-1:]
        gap = scores.max(axis=1) - scores[np.arange(len(answer)), answer]
        self.assertLess(gap.max(), .05)
        self.assertGreaterEqual(np.count_nonzero(gap == 0.), 100)
