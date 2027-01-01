"""Compare packed prompt and reply calls with an independent channel-wise recurrence."""
from unittest.mock import patch

import numpy as np

from bailing_compare import prepare, programs, rounded
from test_original import Folder, run_model, tensors, write_original

from fast import bailing, check_logits, contract, convolutions, decoder, gated_delta, kimi_block, kimi_delta, read_hf, reference
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_kernels import compare_kernels
from fast.check_model import AgainstTheOriginal
from fast.check_half import fault, for_cpu
from fast.check_rounding import compare_with_original
from fast.check_logits import LIMIT, Question, Text, _gap, _keep_rows, ask
from fast.errors import Differs, Refused
from fast.graph import Model
from fast.prove_new import ExpertWeights, prove_graph


def reference_rows(model, tokens):
    """Keep the running matrix after every token as well as all the convolution rows."""
    c = model.config
    layers = iter(c.conv_layers)
    states, histories = {}, {}
    real = reference.linear_parts

    def parts(*args):
        rows, projected, inputs = real(*args)
        conv, state = c.states(next(layers))
        histories[conv] = rows
        matrix = np.zeros((c.linear_heads, c.key_width, c.linear_value), rows.dtype)
        states[state] = [matrix]
        for j in range(len(tokens)):
            _, matrix = gated_delta.update(*(x[j:j + 1] for x in inputs), matrix)
            states[state].append(matrix)
        return rows, projected, inputs

    with patch.object(reference, "linear_parts", parts):
        scores = next_scores(model, tokens, 1)
    return scores, histories, states


class Calls(Folder):
    def setUp(self):
        super().setUp()
        prepare(self.folder)
        self.c = read_hf.read_model(self.folder, 256).config

    def prove(self, prompt, decode=None, lengths=(16,)):
        c = self.c
        shapes = {k: (1, int(np.prod(v))) if len(v) == 1 or k.endswith(".filter") else v
                  for k, v in bailing.stored_shapes(c, read_hf.shapes(c)).items() if len(v) < 3}
        graph = decoder.write_graph(c, dict(prompt=prompt, decode=decode or {}), lengths)
        return prove_graph(graph, c, ExpertWeights(shapes))

    def packed(self, *names):
        path = self.folder / "4.litertlm"
        code, told = run_model(self.folder, path, "--bits", 4, "--context", 256, "--threads", 1,
                               *(arg for name in ("kimi.rows", *names) for arg in ("--form", name)))
        self.assertEqual(code, 0, told)
        file = File(path)
        self.assertIsNone(fault(file))
        line = compare_with_original(for_cpu(file), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        return file

    def compare(self, file):
        """Use the same rounded weights on both sides. Check each state as it is written."""
        tokens = np.random.default_rng(42).integers(0, 128, 256)
        scores, histories, states = reference_rows(rounded(self.folder, "4"), tokens)
        calls = programs(for_cpu(file).decoder)
        kernels = compare_kernels(calls.values(), 1)
        self.assertTrue(kernels.passed, kernels.sentence)
        logits, control = AgainstTheOriginal(file, read_hf.read_model(self.folder, 256), 1).run()
        self.assertTrue(logits.passed, logits.sentence)
        self.assertTrue(control.passed, control.sentence)

        # Exercise the new casts as well as the usual widened comparison.
        if file.kimi_products == "only":
            multiply = check_logits.multiply
            roles = set()

            def rounded_query(matrix, x, pool, router=False):
                role = matrix.label.rpartition(".")[2]
                if role not in ("qa", "qb"):
                    return multiply(matrix, x, pool, router)
                roles.add(role)
                y = multiply(matrix, x.astype("f2").astype("f4"), pool, router)
                return y.astype("f2").astype("f4")

            self.enterContext(patch.object(check_logits, "multiply", rounded_query))

        def run(cuts):
            text, pos = Text(tokens), 0
            for width, filled in cuts:
                program = calls["decode" if width == 1 else f"prefill_{width}"]
                q = Question(program, pos, width, writes=True, filled=filled)

                def check(q, name, before, after):
                    if name in histories:
                        expected = histories[name][end:end + 3]
                    elif name in states:
                        expected = states[name][end][None]
                    else:
                        expected = None
                    if expected is not None:
                        self.assertEqual(expected.shape, after.shape)
                        self.assertLess(_gap(expected, after), LIMIT, (name, pos, width, filled))
                    _keep_rows(q, name, after, text)

                end = pos + filled
                ask([q], text, 1, check)
                if "logits" in q.answers and filled == width:
                    self.assertLess(_gap(scores[end - 1], q.answers["logits"]), LIMIT, (pos, width))
                pos = end
            self.assertGreater(pos, 200)

        if "prefill_256" in calls:
            run([(256, 0), (256, 256)])
            run([(256, 219), (1, 1)])
            run([(64, 64)] * 3 + [(64, 55), (1, 1)])
            run([(1, 1), (64, 49), (16, 11), (64, 64), (64, 64), (16, 16), (1, 1)])
        run([(1, 1)] * 256)
        run([(16, 16)] * 15 + [(16, 9), (1, 1)])
        run([(16, 7), (16, 0), (16, 11), (16, 1), (1, 1)] + [(16, 16)] * 13 + [(1, 1)])
        if file.kimi_products == "only":
            self.assertEqual(roles, {"qa", "qb"})


class Reply(Calls):
    def test_wrong_read(self):
        real = kimi_delta.paired

        def exchanged(g, state, q, k, v, beta, keep):
            return real(g, state, k, q, v, beta, keep)

        with patch.object(kimi_delta, "paired", exchanged), self.assertRaises(Differs):
            self.prove({}, dict(kimi_step="pair"))

    def test_paired(self):
        file = self.packed("kimi_step.pair")
        graph = file.decoder
        sub = graph.subgraph("decode")
        products = [o for o in sub.operators if graph.name(o) == "BATCH_MATMUL"]
        # The one layer with attention multiplies twice, with keys and with values, over its whole cache.
        products, others = products[:len(self.c.conv_layers)], products[len(self.c.conv_layers):]
        self.assertEqual([len(sub.tensors[o.inputs[1]].shape) for o in others], [4, 4])
        self.assertEqual(len(products), len(self.c.conv_layers))
        for op in products:
            self.assertEqual(list(sub.tensors[op.inputs[0]].shape), [1, 4, 2, 32])
        self.compare(file)


class States(Calls):
    def test_two_buffers(self):
        """No kernel changes the matrix states in place, so no state may ask for it."""
        for name, parts in self.packed("kimi_prompt.long", "kimi_step.pair").decoder.signatures.items():
            graph = File(self.folder / "4.litertlm").decoder
            inputs, outputs = graph.ports(name)
            self.assertNotIn("param_tensor", inputs)
            self.assertEqual({k for k in inputs if k.startswith("kv_cache_")}, {k for k in outputs if k.startswith("kv_cache_")})
            kinds = {graph.name(o) for o in graph.subgraph(name).operators}
            self.assertFalse(kinds & contract.IN_PLACE, name)

    def test_mask_beside_a_norm(self):
        """The table of 16 by 16 zeros and ones has as many numbers as the norm of a query of 256, and the check has to tell them apart."""
        weights = tensors("bailing_hybrid")
        draw = np.random.default_rng(3).normal
        for name in [n for n in weights if ".q_a_" in n or ".q_b_" in n]:
            shape = tuple(256 if (".q_b_" in name) == (i == 1) else n for i, n in enumerate(weights[name].shape))
            weights[name] = draw(1. if len(shape) == 1 else 0., .1, shape).astype("<f4")
        write_original(self.folder, "bailing_hybrid", weights, pad_token_id=1, q_lora_rank=256)
        self.packed("kimi.block")


class Blocks(Calls):
    def test_block(self):
        self.compare(self.packed("kimi.block"))

    def test_long(self):
        file = self.packed("kimi_prompt.long")
        self.assertEqual(set(file.decoder.signatures), {"decode", "prefill_16", "prefill_64", "prefill_256"})
        self.assertEqual(bailing.lengths({"prompt": {"kimi_prompt": "long"}}, 128), [64, 16])
        self.compare(file)

    def test_wrong_block(self):
        good = dict(kimi="block")
        self.assertLess(self.prove(good), 1e-6)
        real, solve = kimi_block.update, kimi_block.triangular_inverse

        def twice(g, state, q, k, v, beta, logs):
            return real(g, state, q, k, v, beta, g.add(logs, logs))

        def exchange(g, state, q, k, v, beta, logs):
            order = g.integers([1, 0, *range(2, 16)])
            return real(g, state, *(g.gather(x, order, 1) for x in (q, k, v, beta, logs)))

        def missing(g, a):
            mask = np.ones((16, 16))
            mask[1, 0] = 0
            return solve(g, g.multiply(a, g.constant(mask, [1, 16, 16])))

        for name, change in (("update", twice), ("update", exchange), ("triangular_inverse", missing)):
            with self.subTest(change=change.__name__), patch.object(kimi_block, name, change), self.assertRaises(Differs):
                self.prove(good)

        flags = convolutions.real_tokens

        def padding(g, mask, t):
            real, count = flags(g, mask, t)
            return g.add(g.multiply(real, g.number(0)), g.number(1)), count

        with patch.object(convolutions, "real_tokens", padding), self.assertRaisesRegex(Refused, "with 1 tokens, then decode"):
            self.prove(good)

    def test_missing_cross_terms(self):
        combine = kimi_block.combine

        def apart(g, inverse, coupling):
            return combine(g, inverse, g.multiply(coupling, g.number(0)))

        with patch.object(kimi_block, "combine", apart), self.assertRaises(Differs):
            self.prove(dict(kimi="block"), lengths=(64, 16))

    def test_channels(self):
        """Long retention, strong decay and an empty suffix can share a head."""
        from ai_edge_litert.interpreter import Interpreter

        rng = np.random.default_rng(92)
        h, d = self.c.linear_heads, self.c.linear_value
        for t in (16, 64, 128, 256):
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
            y, new = kimi_block.update(g, **ports)
            m.signature(g, ports, dict(y=y, new=new))
            readers = [op for op in g.sub.operators if ports["state"] in op.inputs]
            self.assertEqual(len(readers), 1)
            self.assertEqual(readers[0].inputs[1], ports["state"])
            run = Interpreter(model_content=m.serialize(), num_threads=1).get_signature_runner("update")
            for real in (t, t // 2 + 1, 0):
                take[:, real:] = 0
                logs[:, real:] = 0
                output = run(**args)
                expected, last = gated_delta.update(q[0], k[0], v[0], take[0], np.exp(logs[0]), old[0])
                self.assertLess(_gap(expected, output["y"]), LIMIT)
                self.assertLess(_gap(last, output["new"][0]), LIMIT)
                if real == 0:
                    np.testing.assert_array_equal(output["new"], old)

            # Nearly identical writes leave a small residual. Powers of the
            # triangular coefficient grow even though the state stays bounded.
            k.fill(0)
            k[..., 0] = 1
            q[:] = k / np.sqrt(d)
            take.fill(.99)
            logs.fill(0)
            output = run(**args)
            expected, last = gated_delta.update(q[0], k[0], v[0], take[0], np.exp(logs[0]), old[0])
            self.assertLess(_gap(expected, output["y"]), LIMIT)
            self.assertLess(_gap(last, output["new"][0]), LIMIT)
