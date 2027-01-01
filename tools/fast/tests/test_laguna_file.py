"""Write both placements and check the correction separately in every signature."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from fast.check import test_report as checkpoint_report
from fast.check_file import File
from fast.read_lm import read
from fast.rewrite import Rewrite
from fast.check_rounding import compare_with_original
from fast.check_expert_weights import tables_by_layer
from tests.laguna_model import checkpoint
from tests.test_original import Folder, run_model
from tests.test_expert_checks import byte_tokenizer


def byte_settings(c, w):
    c['vocab_size'] = 259
    rng = np.random.default_rng(38)
    for name in ('model.embed_tokens.weight', 'lm_head.weight'):
        w[name] = rng.normal(0, .08, (259, 64)).astype('f4')


class Written(Folder):
    def test_one_block(self):
        path = self.make()
        matrices = read(path).matrices
        down = matrices["1.down"]
        self.assertEqual((down.bits, down.shape[1], down.block, down.scale_bits), (4, 32, 0, 32))
        self.assertEqual((matrices["0.down"].block, matrices["0.down"].scale_bits), (32, 16))
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)

    def make(self, inside=False, zero=False, bits=4, chosen=5):
        def alter(c, w):
            byte_settings(c, w)
            if zero:
                for k in w:
                    if k.endswith('e_score_correction_bias'):
                        w[k].fill(0.)
        checkpoint(self.folder, alter=alter, chosen=chosen)
        byte_tokenizer(self.folder / 'tokenizer.json')
        path = self.folder / f'model-{inside}-{bits}-{zero}.litertlm'
        extra = ['--form', 'experts.with_dense'] if inside else []
        code, result = run_model(self.folder, path, '--context', 256, '--bits', bits, '--threads', 1, *extra)
        self.assertEqual(code, 0, result)
        return path

    def test_rewrite(self):
        for inside, bits, chosen in ((False, 4, 5), (True, 4, 5), (True, 8, 8)):
            path = self.make(inside, bits=bits, chosen=chosen)
            self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)
            switches = ['projection.joined', 'attention.two_products']
            if chosen >= 8:
                switches.append('experts.by_rank')
            plan = Rewrite(path, switches)
            new = path.with_suffix('.new.litertlm')
            plan.write(new)
            self.assertTrue(plan.compare(new)['same'])
            after = read(new)
            for original in (plan.old, after):
                c = original.config
                self.assertEqual(c.heads_per_layer, (4, 6, 6, 6, 4))
                self.assertEqual(c.window_layers, (1, 2, 3))
                self.assertEqual(c.window, 6)
                self.assertEqual(c.head_activation, 'softplus')
                self.assertEqual(c.frequency_layers, (0, 4))
                self.assertAlmostEqual(c.rope_gain, 1.34657359, places=6)
            self.assertLess(after.prove(), 1e-4)

    def test_bias_in_every_signature(self):
        for zero in (False, True):
            file = File(self.make(zero=zero))
            self.assertTrue(compare_with_original(file, self.folder, 1).passed)
            graph = file.decoder
            original = graph.constant
            for signature in graph.signatures:
                sub = graph.subgraph(signature)
                bias = tables_by_layer(graph, signature)[1]['up'].bias
                self.assertEqual(bias.shape, (12,))
                # Change the correction of just this graph, even when the bytes are shared.
                candidates = {id(t) for t in sub.tensors if tuple(t.shape) == (1, 1, 12)
                              and graph.stored(t) is not None and np.array_equal(original(t), bias)}
                self.assertTrue(candidates)
                def changed(t):
                    x = original(t)
                    if id(t) in candidates:
                        x = x.copy()
                        x[0], x[1] = x[1], x[0]
                        if zero:
                            x[0] = .5
                    return x
                with patch.object(graph, 'constant', changed):
                    line = compare_with_original(file, self.folder, 1)
                    self.assertFalse(line.passed)
                    self.assertIn(f'{signature}: the expert bias', line.sentence)

    @unittest.skipUnless(importlib.util.find_spec('litert_lm'), 'needs the released runtime')
    def test_full_checkpoint_comparison(self):
        for inside in (False, True):
            path = self.make(inside)
            report = checkpoint_report(self.folder, path, False, 1, no_gpu=True)
            self.assertTrue(report['passed'], report)
            checks = {line['name']: line for line in report['checks']}
            for name in ('weights', 'kernels', 'logits', 'control', 'limits', 'prompts', 'agreement', 'sums', 'answers'):
                self.assertTrue(checks[name]['passed'], checks[name])
            self.assertEqual(checks['weights']['expert_matrices'], 12)


class PackedShares(unittest.TestCase):
    def test_routed_and_shared_alone(self):
        from types import SimpleNamespace
        from fast.check_file import Graph
        from fast.check_experts import compute
        from fast.old_graph import Model as Reader
        from fast.container import Source
        from fast.simulate import run
        from fast.graph import Model, WEIGHT
        from fast.moe_layer import write
        from fast.record import Mixture

        for chosen in (8, 10):
            m = Mixture(256, chosen, 32, shares='sigmoid', gate=True, bias=True, total=2.5,
                        direct=True, bits=4, block=32, inside=1)
            c = SimpleNamespace(hidden=32, shared_width=32, mixture=m, shared_layers=(1,),
                                gated_shared=(), activation='silu')
            for only, factor in [('shared', 1.), ('routed', 2.5), ('both', 3.5)]:
                model = Model()
                g = model.graph('decode')
                x = g.tensor([1, 1, 32])
                form = SimpleNamespace(choice='top', router='apart')
                y = write(SimpleNamespace(g=g, c=c, form=form, t=1), 1, x)
                model.signature(g, dict(x=x), dict(y=y))
                # Each nonzero expert gives SiLU(1) in every channel.
                for t in g.sub.tensors:
                    if not t.name.startswith(WEIGHT):
                        continue
                    if t.name.endswith('_codes'):
                        raw = np.full((32, 257, 1, 16), 0x11, 'u1')
                        if only == 'shared':
                            raw[:, :-1] = 0
                        elif only == 'routed':
                            raw[:, -1] = 0
                    elif t.name.endswith('_scales'):
                        raw = np.full(t.shape, 1/32 if 'down' in t.name else 1., '<f2')
                    else:
                        raw = np.zeros(t.shape, '<f4')
                    t.buffer = model.buffer(raw.tobytes())
                data = model.serialize()
                graph = Reader(Source(data)).signature('decode').graph
                graph.outputs = graph.operators[-1].inputs[1:3]
                graph.operators = graph.operators[:-1]
                row = np.full((1, 1, 32), 1/32, 'f4')
                shares, ids = run(graph, [row], lambda t: None)
                self.assertEqual(ids[0, 0, -1], 256)
                self.assertEqual(shares[0, 0, -1], 1.)
                self.assertAlmostEqual(shares.sum(), 3.5)
                decoder = Graph(SimpleNamespace(map=data, sections=[]), None, None, 0, len(data))
                program = SimpleNamespace(graph=decoder, sub=decoder.subgraph("decode"))
                op = program.sub.operators[-1]
                inputs = row, shares.astype('f4'), ids.astype('i4')
                actual = compute(program, op, dict(zip(op.inputs[:3], inputs)), 1)
                np.testing.assert_allclose(actual, factor / (1 + np.exp(-1)), rtol=2e-6)


class NineHeads(Folder):
    def test_graph_and_file(self):
        from fast.hf_config import to_config
        from tests.test_laguna import proof

        settings, _ = checkpoint(self.folder, nine=True, alter=byte_settings)
        byte_tokenizer(self.folder / "tokenizer.json")
        c = to_config(settings, 256)
        self.assertEqual((c.kv_heads, c.heads_per_layer), (4, (24, 36)))
        self.assertLess(proof(c, "max"), 1e-5)
        path = self.folder / "nine.litertlm"
        code, result = run_model(self.folder, path, "--context", 256, "--bits", 4, "--scales", 32, "--threads", 1)
        self.assertEqual(code, 0, result)
        model = read(path)
        self.assertEqual((model.config.kv_heads, model.config.heads_per_layer), (4, (24, 36)))
        self.assertLess(model.prove(), 1e-4)
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)
