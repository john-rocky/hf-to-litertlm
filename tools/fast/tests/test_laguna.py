"""Public settings and a small checkpoint with the same operations."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import json
import unittest
import numpy as np
from fast import head_gate
from fast import moe_layer
from fast.check_rounding import _original
from fast.container import Source
from fast.decoder import write_graph
from fast.errors import Refused
from fast.graph import OP
from fast.hf_config import to_config
from fast.old_graph import Model
from fast.prove import Weights as RandomWeights
from fast.prove_new import prove_graph
from fast.read_hf import read_model
from fast.read_hf import shapes
from fast.record import Config
from fast.reference import rotations, turn
from tests.laguna_model import checkpoint
from tests.laguna_plain import rotate
from tests.test_original import Folder
from fast.experts import branches
from fast.simulate import run


def public(name):
    return json.loads(Path(__file__).with_name('laguna_configs.json').read_text())[name]


class Settings(unittest.TestCase):
    def test_public(self):
        for name, n, h, f, k, q in [('XS', 40, 2048, 512, 8, 64), ('S', 48, 3072, 1024, 10, 72)]:
            c = to_config(public(name + '-2.1'))
            self.assertEqual((c.layers, c.hidden, c.ffn, c.vocab, c.kv_heads, c.head_dim), (n, h, 4*h, 100352, 8, 128))
            self.assertEqual(c.heads_per_layer, (48, q, q, q) * (n // 4))
            self.assertEqual(c.shared_layers, tuple(range(1, n)))
            self.assertEqual(c.expert_layers, c.shared_layers)
            self.assertEqual((c.mixture.width, c.shared_width, c.mixture.experts, c.mixture.chosen), (f, f, 256, k))
            self.assertEqual(c.window_layers, tuple(i for i in range(n) if i % 4))
            self.assertEqual(c.frequency_layers, tuple(range(0, n, 4)))
            self.assertEqual((c.cache, c.window), (4096, 512))
            self.assertEqual(c, Config.from_dict(json.loads(json.dumps(c.as_dict()))))

    def test_refusals(self):
        with self.assertRaisesRegex(Refused, 'per-head'):
            to_config(public('XS-2.1') | dict(gating=True))  # The earlier XS used a switch.
        for key, value in dict(gating_types=[], mlp_layer_types=[], num_attention_heads_per_layer=[49]*40,
                               moe_router_logit_softcapping=1, norm_topk_prob=1, partial_rotary_factor=1,
                               moe_apply_router_weight_on_input=True, sliding_window=0, rope_parameters={},
                               moe_routed_scaling_factor=1, shared_expert_intermediate_size=None).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                to_config(public('XS-2.1') | {key: value})


class Weights(Folder):
    def test_shards(self):
        for dtype in ('F32', 'BF16'):
            settings, w = checkpoint(self.folder, dtype)
            m = read_model(self.folder)
            found, extra, *_ = _original(self.folder)
            self.assertFalse(extra)
            self.assertNotIn('0.expert_router', m.weights)
            for i, heads in enumerate(settings['num_attention_heads_per_layer']):
                p = f'model.layers.{i}.'
                def same(role, key):
                    x = m.weights[f'{i}.{role}']
                    np.testing.assert_array_equal(x.rows(0, x.shape[0]), w[p + key])
                same('head_gate', 'self_attn.g_proj.weight')
                same('q', 'self_attn.q_proj.weight')
                self.assertEqual(m.weights[f'{i}.o'].shape, (64, heads * 16))
                for role in ('gate', 'up', 'down'):
                    same(role, 'mlp.' + ('shared_expert.' if i else '') + role + '_proj.weight')
                    if i:
                        for e in range(12):
                            np.testing.assert_array_equal(m.weights[f'{i}.expert_{role}'].expert(e),
                                                          w[p + f'mlp.experts.{e}.{role}_proj.weight'])
                if i:
                    same('expert_router', 'mlp.gate.weight')
                    b = w[p + 'mlp.experts.e_score_correction_bias']
                    np.testing.assert_array_equal(found[i, 'expert weights'].bias, b)
                    np.testing.assert_array_equal(np.frombuffer(m.vectors[f'{i}.expert_bias'].codes(0, 1), '<f4'), b)


def proof(c, form, against=None):
    sizes = {k: s if len(s) > 1 else (1, *s) for k, s in shapes(c).items()}
    return prove_graph(write_graph(against or c, form, (8, 1)), c, RandomWeights(sizes))


DENSE = Config(3, 64, 4, 2, 16, 96, 128, 80, 10000., 1e-6, heads_per_layer=(4, 6, 4), qk_norm='before')


class Widths(unittest.TestCase):
    def test_prompt_and_decode(self):
        for form in ('plain', 'max', 'products'):
            self.assertLess(proof(DENSE, form), 1e-5)

    def test_second_layer_shape(self):
        wrong = replace(DENSE, heads_per_layer=(4, 8, 4))
        with self.assertRaises((Refused, ValueError)):
            proof(DENSE, 'max', wrong)


class Rotation(unittest.TestCase):
    def test_pairing_and_gain(self):
        for name in ('XS', 'S'):
            settings = public(name + '-2.1')
            c = to_config(settings)
            pos = np.array([0, 1, 511, 512, 513, 2049, 8192, settings['max_position_embeddings'] - 1])
            x = np.random.default_rng(123).normal(size=(2, len(pos), 128))
            for kind, waves in zip(('sliding_attention', 'full_attention'), rotations(c, None, pos, stored=False)):
                expected = rotate(x, pos, settings['rope_parameters'][kind])
                actual = turn(x, *waves)
                np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-9)
                if kind == 'full_attention':
                    wrong = np.roll(turn(np.roll(x, 64, axis=-1), *waves), 64, axis=-1)
                    self.assertGreater(abs(wrong - expected).max(), 1.)

    def test_window_off_by_one(self):
        c = replace(DENSE, window=6, window_layers=(1,), frequencies=(1., .1, .02, .001),
                    frequency_layers=(0, 2), rope_gain=1.35)
        self.assertLess(proof(c, 'max'), 1e-5)
        with self.assertRaises(Refused):
            proof(c, 'max', replace(c, window=7))


class HeadGate(unittest.TestCase):
    def test_binary16(self):
        z = np.arange(65536, dtype='u2').view('f2')
        z = z[np.isfinite(z) & (z >= -20) & (z <= 100)].astype('f8')
        self.assertEqual(len(z), 41794)
        def half(a):
            return a.astype('f2').astype('f8')
        tail = half(np.log(half(1 + half(np.exp(-abs(z))))))
        actual = half(np.maximum(0, z) + tail)
        target = np.logaddexp(z, 0)
        self.assertLess(np.max(abs(actual-target)/np.maximum(1, target)), 1e-3)

    def test_sigmoid_substitution(self):
        c = replace(DENSE, head_gates=True, head_activation='softplus')
        self.assertLess(proof(c, 'max'), 1e-5)
        with self.assertRaises(Refused):
            proof(c, 'max', replace(c, head_activation='sigmoid'))


class GateFaults(unittest.TestCase):
    def test_gate_behind_output_matrix(self):
        from fast.decoder import Call
        c = replace(DENSE, heads_per_layer=(), head_gates=True, head_activation="softplus")
        linear, gated = Call.linear, Call.gated
        def defer(call, y, gate):
            call.late = gate
            return y
        def late(call, x, name, *args, **kwargs):
            y = linear(call, x, name, *args, **kwargs)
            if name.endswith(".o"):
                g = call.g
                shaped = g.reshape(y, [1, call.t, 4, 16])
                return g.reshape(gated(call, shaped, call.late), g.shapes[y])
            return y
        with patch.object(Call, "linear", late), patch.object(Call, "gated", defer):
            with self.assertRaisesRegex(Refused, "softplus"):
                proof(c, "max")

    def test_wrong_constant_or_projection(self):
        c = replace(DENSE, head_gates=True, head_activation='softplus')
        for wrong in ('constant', 'projection'):
            def broken(g, z, function):
                v = g.each(OP.NEG, z) if wrong == 'projection' else z
                tail = g.each(OP.EXP, g.each(OP.NEG, g.each(OP.ABS, v)))
                log = g.each(OP.LOG, g.add(tail, g.number(2 if wrong == 'constant' else 1)))
                return g.add(g.each(OP.RELU, z), log)
            with patch.object(head_gate, 'activate', broken), self.assertRaisesRegex(Refused, 'gate|softplus'):
                proof(c, 'max')


def small():
    return to_config(checkpoint(None)[0] | dict(model_type='laguna', architectures=['LagunaForCausalLM'], rms_norm_eps=1e-6), 128)


class Routing(unittest.TestCase):
    def test_raw_probabilities(self):
        c = small()
        model = Model(Source(write_graph(c, lengths=(1, 4, 8, 20))))
        for name in model.signature_names:
            n = model.signature(name).inputs['input_pos'].shape[0]
            scores = np.random.default_rng(43).normal(size=(n, 12))
            scores[0, :4] = [-16, 1., 1.00001, .99]
            for bias in (np.zeros(12), np.array([50., 0., .1, .1] + [0.] * 8)):
                p = 1 / (1 + np.exp(-scores))
                ids = np.argsort(-(p + bias), axis=1)[:, :5]
                selected = np.take_along_axis(p, ids, 1)
                expected = 2.5 * selected / selected.sum(axis=1, keepdims=True)
                branch = branches(model.signature(name))[0]
                branch.inputs = branch.operators[0].outputs
                branch.outputs = branch.moe.inputs[1:3]
                branch.operators = branch.operators[1:-1]
                def value(t):
                    if t.name.endswith('.expert_bias'):
                        return bias[None, None]
                shares, actual = (a[0] for a in run(branch, [scores[None]], value))
                np.testing.assert_array_equal(actual, ids)
                np.testing.assert_allclose(shares, expected, atol=0, rtol=1e-12)

    def test_factor_omitted(self):
        c = small()
        with self.assertRaisesRegex(Refused, 'choices and shares'):
            proof(c, 'max', replace(c, mixture=replace(c.mixture, total=1.)))

    def test_correction_used_in_shares(self):
        c = small()
        picked = moe_layer.picked
        def broken(g, p, numbers):
            correction = next(v for k, v in reversed(g.weights.items()) if k.endswith('.expert_bias'))
            return picked(g, g.add(p, correction), numbers)
        with patch.object(moe_layer, 'picked', broken), self.assertRaisesRegex(Refused, 'choices and shares'):
            proof(c, 'max')


class AttentionFaults(unittest.TestCase):
    def test_head_exchange_fails_projection_shape_check(self):
        c = small()
        with self.assertRaises((Refused, ValueError)):
            proof(c, 'max', replace(c, heads_per_layer=(4, 4, 6, 6, 6)))

    def test_swapped_rotary_half_fails_key_comparison(self):
        from fast.decoder import Call
        original = Call.turn
        def wrong(call, x):
            g = call.g
            if call.stretched and g.shapes[x][-1] == 16:
                order = g.integers([*range(8, 16), *range(8)])
                return g.gather(original(call, g.gather(x, order, 3)), order, 3)
            return original(call, x)
        with patch.object(Call, 'turn', wrong), self.assertRaisesRegex(Refused, 'keys of layer'):
            proof(small(), 'max')


class DeclaredSettings(unittest.TestCase):
    def test_causal_and_rotations(self):
        from fast.hf_config import notes
        for name in ("XS-2.1", "S-2.1"):
            base = public(name)
            with self.subTest(name=name):
                self.assertEqual(to_config(base), to_config(base | dict(is_causal=True, swa_rope_parameters=None)))
                for value in (False, "text"):
                    extra = base | dict(unknown_remark=value)
                    self.assertEqual(to_config(base), to_config(extra))
                    self.assertIn("unknown_remark", " ".join(notes(extra, None)))
            for key, values in (
                ("is_causal", [False, None, 1]),
                ("swa_rope_parameters", [False, "text", {}, 0, []]),
                ("original_max_position_embeddings", [None, False, "text", 8192]),
            ):
                for value in values:
                    with self.subTest(name=name, key=key, value=value), self.assertRaisesRegex(Refused, key):
                        to_config(base | {key: value})

    def test_numbers_lists_and_objects(self):
        keys = """
            vocab_size hidden_size intermediate_size num_hidden_layers num_attention_heads num_key_value_heads
            max_position_embeddings initializer_range rms_norm_eps rope_parameters sliding_window attention_dropout
            moe_intermediate_size shared_expert_intermediate_size num_experts_per_tok num_experts router_aux_loss_coef
            layer_types pad_token_id bos_token_id eos_token_id head_dim num_attention_heads_per_layer mlp_layer_types
            moe_routed_scaling_factor moe_router_logit_softcapping
            partial_rotary_factor decoder_sparse_step mlp_only_layers gating_types
        """
        for name in ("XS-2.1", "S-2.1"):
            base = public(name)
            for key in keys.split():
                for value in (False, "text"):
                    with self.subTest(name=name, key=key, value=value), self.assertRaisesRegex(Refused, key):
                        to_config(base | {key: value})


class GateStructure(unittest.TestCase):
    config = replace(DENSE, heads_per_layer=(), head_gates=True, head_activation="softplus")

    def check(self, message):
        from fast import accounted
        for form in ("plain", "max"):
            with self.subTest(form=form), self.assertRaisesRegex(Refused, message):
                accounted.check(Model(Source(write_graph(self.config, form, (1,)))))

    def test_exchanged_additions(self):
        def wrong(g, z, function):
            tail = g.each(OP.EXP, g.each(OP.NEG, g.each(OP.ABS, z)))
            return g.add(g.each(OP.LOG, g.add(g.each(OP.RELU, z), tail)), g.number(1.))
        with patch.object(head_gate, "activate", wrong):
            self.check("one inside the logarithm")

    def test_two_ones(self):
        def wrong(g, z, function):
            g.each(OP.RELU, z)
            tail = g.each(OP.EXP, g.each(OP.NEG, g.each(OP.ABS, z)))
            return g.add(g.each(OP.LOG, g.add(tail, g.number(1.))), g.number(1.))
        with patch.object(head_gate, "activate", wrong):
            self.check("RELU and LOG")

    def test_other_layer(self):
        from fast.decoder import Call
        original = Call.head_gate

        def wrong(call, x, name):
            if name == "0.":
                call.first = x
            return original(call, call.first if name == "1." else x, name)
        with patch.object(Call, "head_gate", wrong):
            self.check("own attention layer")

    def test_reused_gate(self):
        from fast.decoder import Call
        original = Call.head_gate

        def reused(call, x, name):
            if name == "1.":
                return call.first_gate
            result = original(call, x, name)
            if name == "0.":
                call.first_gate = result
            return result
        with patch.object(Call, "head_gate", reused):
            self.check("own attention layer")

    def test_before_norm(self):
        from fast.decoder import Call
        original, gate = Call.norm_in_front, Call.head_gate

        def remember(call, x, name):
            call.before = x
            return original(call, x, name)
        with patch.object(Call, "norm_in_front", remember), patch.object(Call, "head_gate", lambda c, x, name: gate(c, c.before, name)):
            self.check("after the attention norm")
