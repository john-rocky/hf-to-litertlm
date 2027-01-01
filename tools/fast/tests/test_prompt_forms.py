"""Prompt forms alone, together and against an independent token recurrence."""
from unittest.mock import patch

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from test_forms import EIGHT
from test_kimi import Calls
from test_kimi_products import ALL
from test_original import run_model, write_original
from bailing_compare import programs
from held import with_numbers_of
from fast import attributes, decoder, forms, gated_delta, kimi_block, latent, read_hf
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_logits import LIMIT, Question, Text, _gap, _keep_rows, ask
from fast.container import Source
from fast.errors import Differs, Refused
from fast.graph import Model
from fast.old_graph import Model as Written
from fast.prove import LIMIT as PROOF

NEW = ("kimi_decay.factored", "kimi_state.scale", "kimi_scan.tiles", "kimi_values.latent", "kimi_heads.rms")


class Layers(Calls):
    def two_caches(self):
        # A cache-only graph still has to compute attention in the first pair.
        with np.load(self.folder / "original.npz") as f:
            weights = {k: a for k, a in f.items() if ".1.self_attn." not in k}
        weights.update({k.replace(".3.", ".1."): a for k, a in weights.items() if ".3.self_attn." in k})
        write_original(self.folder, "bailing_hybrid", weights, layer_group_size=2, pad_token_id=1)
        self.c = read_hf.read_model(self.folder, 256).config


class Prompt(Layers):
    def test_single(self):
        for switch in NEW:
            with self.subTest(switch=switch):
                if switch == "kimi_values.latent":
                    self.two_caches()
                file = self.packed(switch)
                self.compare(file)
                (self.folder / "4.litertlm").rename(self.folder / (switch + ".litertlm"))

    def test_all(self):
        self.two_caches()
        file = self.packed(*NEW, *ALL[:-1])
        self.assertIn("prefill_4", file.decoder.signatures)
        self.compare(file)

    def test_long_call(self):
        self.two_caches()
        path = self.folder / "4.litertlm"
        code, told = run_model(self.folder, path, "--bits", 4, "--context", 2048, "--threads", 1,
                               *(arg for s in NEW for arg in ("--form", s)))
        self.assertEqual(code, 0, told)
        calls = programs(File(path).decoder)
        tokens = np.random.default_rng(42).integers(0, 128, 1030)
        scores = next_scores(with_numbers_of(self.folder, path, 2048), tokens, 1)
        for used in (1024, 967):
            text = Text(tokens)
            for name, pos, n in (("prefill_1024", 0, used), ("prefill_4", used, 3), ("decode", used + 3, 1)):
                q = Question(calls[name], pos, calls[name].count, writes=True, filled=n)
                ask([q], text, 1, lambda q, k, before, after: _keep_rows(q, k, after, text))
            self.assertLess(_gap(scores[pos], q.answers["logits"]), LIMIT)

    def test_choices(self):
        for switch in NEW:
            with self.assertRaises(forms.LedgerError):
                forms.choose(EIGHT, "", 4, switches=[switch])
            with self.assertRaises(forms.LedgerError):
                forms.choose(self.c, "", 4, switches=["decode:" + switch])

    def test_head_epsilon(self):
        both = dict(cache="written", attention="written", mask="float")
        form = dict(prompt=dict(both, kimi_heads="rms"), decode=both)
        graph = decoder.write_graph(self.c, form, (16,))
        prompt = Written(Source(graph)).signature("prefill_16")
        attributes.compare(prompt, self.c)
        head = next(o for o in prompt.graph.operators if o.kind == "odml.rms_norm" and o.inputs[1].name == "kimi_head_gain")
        head.attributes["epsilon"] = float(self.c.norm_eps)
        with self.assertRaisesRegex(Refused, "epsilon"):
            attributes.compare(prompt, self.c)

    def test_scores(self):
        # Include the layer behind the last cache write.
        both = dict(cache="written", attention="written", mask="float")
        prompt = dict(both, end="logits", kimi="block", **dict(s.split(".") for s in NEW))
        self.assertLess(self.prove(prompt, both), PROOF)
        right = latent.value_attention

        def wrong(call, q, k, v, gate):
            return right(call, q, k, call.g.multiply(v, call.g.number(.9)), gate)

        with patch.object(latent, "value_attention", wrong), self.assertRaises(Differs):
            self.prove(prompt, both)

        scan = kimi_block.scan

        def wrong_state(g, state, *args):
            output, new = scan(g, state, *args)
            return output, g.multiply(new, g.number(.9))

        with patch.object(kimi_block, "scan", wrong_state), self.assertRaises(Differs):
            self.prove(prompt, both)

    def test_channel_extremes(self):
        rng = np.random.default_rng(42)
        for t in (4, 16, 64, 256, 1024):
            h, d = 2, 32
            old = rng.standard_normal((1, h, d, d), dtype="f4")
            q, k, v = rng.standard_normal((3, 1, t, h, d), dtype="f4")
            q /= np.linalg.norm(q, axis=-1, keepdims=True) * np.sqrt(d)
            k /= np.linalg.norm(k, axis=-1, keepdims=True)
            take = rng.random((1, t, h), dtype="f4")
            logs = -5 * rng.random(q.shape, dtype="f4") ** 8
            logs[..., :2] = [-5, 0]
            args = dict(state=old, q=q, k=k, v=v, beta=take, logs=logs)
            m = Model()
            g = m.graph("update")
            ports = {name: g.tensor(x.shape, name=name) for name, x in args.items()}
            y, new = kimi_block.update(g, **ports, factored=True, scale=True, tile=128)
            m.signature(g, ports, dict(y=y, new=new))
            run = Interpreter(model_content=m.serialize(), num_threads=1).get_signature_runner("update")

            def compare():
                result = run(**args)
                expected, last = gated_delta.update(q[0], k[0], v[0], take[0], np.exp(logs[0]), old[0])
                self.assertLess(_gap(expected, result["y"]), LIMIT)
                self.assertLess(_gap(last, result["new"][0]), LIMIT)
                return result["new"]

            for real in (t, t // 2 + 1, 0):
                take[:, real:] = 0
                logs[:, real:] = 0
                state = compare()
                if not real:
                    np.testing.assert_array_equal(state, old)
            k.fill(0)
            k[..., 0] = 1
            q[:] = k / np.sqrt(d)
            take.fill(.99)
            compare()
            logs.fill(-5)
            compare()
