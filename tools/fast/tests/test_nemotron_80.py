"""Nemotron Nano with 80 columns per Mamba head, against the unsplit recurrence."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from bailing_compare import programs
from held import with_numbers_of
from test_nemotron import checkpoint, proof, settings
from test_original import Folder
from fast import contract, decoder, forms, gated_delta, mamba, metadata, pack, read_hf, read_lm
from fast.check_file import File
from fast.check_kernels import compare_kernels
from fast.check_logits import Question, Text, _keep_rows, ask
from fast.check_model import AgainstTheOriginal
from fast.check_rounding import compare_with_original
from fast.container import Source
from fast.errors import Refused
from fast.graph import Graph
from fast.hf_config import to_config
from fast.old_graph import Model
from fast.optional_torch import torch
from fast.quantize import rounded


def mixer(x, project, w, c):
    """modeling_nemotron_h.py:521-559, 566-617. Run the cached step even for the first token."""
    f = torch.nn.functional
    h, d, s = c.mamba_heads, c.mamba_width, c.state_size
    joined = torch.cat([project(key) for key in ("z", "channels", "dt")], -1)
    gate, channels, time = joined.split([h*d, h*d + 2*c.groups*s, h], -1)
    mixed = f.conv1d(channels.T, w("conv1d.weight"), w("conv1d.bias"), padding=3, groups=channels.shape[1])
    u, b, query = f.silu(mixed.T[:len(x)]).split([h*d, c.groups*s, c.groups*s], -1)
    b, query = [a.reshape(len(x), c.groups, s).repeat_interleave(h // c.groups, 1) for a in (b, query)]
    u = u.reshape(len(x), h, d)
    dt = f.softplus(time + w("dt_bias"))
    rate = -w("A_log").exp()
    skip = w("D")[:, None]
    state = torch.zeros(h, d, s)
    states, out = [], []
    for j, step in enumerate(dt):
        state = state * torch.exp(step * rate)[:, None, None] + u[j, :, :, None] * (step[:, None] * b[j])[:, None, :]
        states.append(state)
        out.append(torch.bmm(state, query[j, :, :, None]).squeeze(-1) + u[j] * skip)
    # Lines 271-277, 338 and 697-702. The gate comes before the group norm.
    y = (torch.stack(out).flatten(1) * f.silu(gate)).reshape(len(x), c.groups, -1)
    return f.rms_norm(y, (y.shape[-1],), eps=c.norm_eps).flatten(1) * w("norm.weight"), states


def plain(original, raw, tokens):
    c = original.config
    f = torch.nn.functional
    matrices = {k: torch.tensor(v.rows(0, v.shape[0])) for k, v in original.weights.items()}
    hidden, states = matrices["embed"][tokens], {}
    for i, block in enumerate(c.blocks):
        prefix = f"backbone.layers.{i}."
        gain = torch.tensor(raw[prefix + "norm.weight"])
        x = f.rms_norm(hidden, (c.hidden,), gain, c.norm_eps)
        project = lambda role: f.linear(x, matrices[f"{i}.{role}"])
        if block == "M":
            w = lambda role: torch.tensor(raw[prefix + "mixer." + role])
            y, states[i] = mixer(x, project, w, c)
        elif block == "*":
            q, k, v = [project(key).reshape(len(x), -1, c.head_dim).transpose(0, 1) for key in "qkv"]
            k, v = [a.repeat_interleave(c.heads // c.kv_heads, 0) for a in (k, v)]
            y = f.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).flatten(1)
        else:
            hidden = hidden + f.linear(f.relu(project("up")).square(), matrices[f"{i}.down"])
            continue
        hidden = hidden + f.linear(y, matrices[f"{i}.o"])
    gain = torch.tensor(raw["backbone.norm_f.weight"])
    return f.linear(f.rms_norm(hidden, (c.hidden,), gain, c.norm_eps), matrices["head"]).numpy(), states


def write(folder, original, bits):
    c = original.config
    switches = ["steps.short", "mamba_input.joined", "decode:attention.two_products"] if bits == 4 else []
    form, _ = forms.choose(c, "nemotron_h", bits, path="webgpu", switches=switches)
    form["prompt"].update(input="tokens", end="logits")
    graph = decoder.write_graph(c, form, (16, 1))
    sections, _, _ = metadata.describe(folder, c)
    items = dict(model_type="tf_lite_prefill_decode", nemotron_h="".join(c.blocks), prefer_activation_type="fp32", model_rounding="plain")
    path = folder / f"{bits}.litertlm"
    with ThreadPoolExecutor(1) as pool:
        weights = dict(rounded(original.weights, bits, pool, output=bits)) | original.vectors
        pack.write_file(path, graph, weights, sections, items=items, runtime="0.21.0")
    return path


class Nano(Folder):
    def test_sizes(self):
        for heads, hidden, ffn in ((96, 3136, 12544), (128, 4480, 15680)):
            data = settings("M-*", 8) | dict(mamba_num_heads=heads, mamba_head_dim=80, ssm_state_size=128, hidden_size=hidden,
                                            intermediate_size=ffn, num_attention_heads=40, num_key_value_heads=8, head_dim=128)
            c = to_config(data)
            self.assertEqual(c.mamba_state, (5 * heads, 128, 16))
            self.assertEqual(read_hf.shapes(c)["0.o"], (hidden, heads * 80))
            form, _ = forms.choose(c, "nemotron_h", 4, path="webgpu")
            model = Model(Source(decoder.write_graph(c, form, (128, 1))))
            self.assertFalse(contract.broken(model))
            for name in model.signature_names:
                mamba.ports(model.signature(name), c)

    def test_groups(self):
        for groups in (1, 2, 4):
            c = to_config(settings("M-*M", groups) | dict(mamba_head_dim=80), 256)
            self.assertLess(proof(c, lengths=(20, 7, 1)), 1e-10)
        form, _ = forms.choose(c, "nemotron_h", 4, switches=["steps.short", "mamba_input.joined"])
        self.assertLess(proof(c, form), 1e-10)

    def test_wrong_gate_order(self):
        gather = Graph.gather

        def interleaved(g, x, places, axis=0):
            if axis == 1 and g.shapes[places] == [20]:
                places = g.integers(list(range(4)) * 5)
            return gather(g, x, places, axis)

        c = to_config(settings("M") | dict(mamba_head_dim=80), 256)
        with patch.object(Graph, "gather", interleaved), self.assertRaisesRegex(Refused, "five times"):
            proof(c)

    @unittest.skipIf(torch is None, "needs PyTorch")
    def test_file(self):
        raw = checkpoint(self.folder, "M-*-M", mamba_head_dim=80, ssm_state_size=128)
        original = read_hf.read_model(self.folder, 256)
        tokens = np.random.default_rng(42).integers(0, 128, 45)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                path = write(self.folder, original, bits)
                old = read_lm.read(path)
                self.assertEqual((old.config.mamba_heads, old.config.mamba_width), (4, 80))
                self.assertEqual(forms.kept_forms(old), ["steps.short", "mamba_input.joined"] if bits == 4 else [])
                for op in old.decode.graph.operators:
                    if op.kind == gated_delta.UPDATE:
                        self.assertEqual(op.inputs[2].shape, (1, 20, 1, 16))
                        self.assertEqual(op.inputs[5].shape, (1, 20, 128, 16))
                self.assertFalse(contract.broken(old.model))
                self.assertLess(old.prove(), 1e-10)
                file = File(path)
                calls = programs(file.decoder)
                for line in (compare_with_original(file, self.folder, 1), compare_kernels(calls.values(), 1),
                             *AgainstTheOriginal(file, original, 1).run()):
                    self.assertTrue(line.passed, line.sentence)
                expected, states = plain(with_numbers_of(self.folder, path), raw, tokens)
                self.compare(calls, tokens, expected, states, [16, 7, 16] + [1] * 6)
                self.compare(calls, tokens, expected, states, [1] * len(tokens))

    def compare(self, calls, tokens, expected, states, pieces):
        text, pos = Text(tokens), 0
        for n in pieces:
            program = calls["decode" if n == 1 else "prefill_16"]
            q = Question(program, pos, program.count, writes=True, filled=n)
            ask([q], text, 1, lambda q, name, before, after: _keep_rows(q, name, after, text))
            pos += n
            if n == program.count:
                np.testing.assert_allclose(q.answers["logits"].ravel(), expected[pos - 1], atol=1e-5, rtol=0)
            for i, matrices in states.items():
                state = text.cache[f"kv_cache_mr_{i}"][pos]
                self.assertEqual(state.shape, (1, 20, 128, 16))
                actual = state[0].transpose(0, 2, 1).reshape(4, 80, 128)
                np.testing.assert_allclose(actual, matrices[pos - 1].numpy(), atol=1e-6, rtol=0)
