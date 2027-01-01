"""Supply original float matrices at the graph's weight ports, including unrounded expert banks."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import simulate
from fast.container import Source
from fast.decoder import write_graph
from fast.experts import branches
from fast.graph import WEIGHT
from fast.old_graph import Model
from fast.pack import JOINED
from fast.read_hf import read_model
from tests.laguna_model import checkpoint
from tests.laguna_plain import logits
from tests.test_laguna import proof, small
from tests.test_original import Folder

TOKENS = np.random.default_rng(88).integers(0, 128, 25)


def arrays(model, inside):
    values = {k: np.frombuffer(v.codes(0, 1), '<f4') for k, v in model.vectors.items()}
    for name, src in model.weights.items():
        if hasattr(src, 'expert'):
            pieces = [src.expert(i) for i in range(src.experts)]
            if inside:
                dense = model.weights[name.replace('expert_', '')]
                pieces.append(dense.rows(0, dense.shape[0]))
            values[name + '_codes'] = np.stack(pieces, 1)[:, :, None, :]
            values[name + '_scales'] = np.ones((*values[name + '_codes'].shape[:-1], 1), 'f4')
        else:
            values[name] = src.rows(0, src.shape[0])

    def weight(t):
        if t.name.startswith(WEIGHT):
            key = t.name[len(WEIGHT):]
            i, _, part = key.rpartition('.')
            if part in JOINED:
                return np.concatenate([values[i + '.' + p] for p in JOINED[part]])
            return values[key].reshape(t.shape)
    return weight


def execute(graph, weights, chunks):
    state, start = {}, 0
    for n in chunks:
        s = graph.signature('decode' if n == 1 else f'prefill_{n}')
        end = start + n
        pos = np.arange(start, end)
        given = dict(tokens=TOKENS[start:end], input_pos=pos, param_tensor=np.array([start, end, end, 0, 0, 0, 0]),
                     mask=np.arange(128) <= pos[:, None])
        ports = {t: k for k, t in s.inputs.items()}
        inputs = [(given | state).get(ports[t], np.zeros(t.shape, 'f4')).reshape(t.shape) for t in s.graph.inputs]
        results = dict(zip(s.graph.outputs, simulate.run(s.graph, inputs, weights)))
        state = {k: results[t] for k, t in s.outputs.items()}
        yield end - 1, state['logits'].ravel()
        start = end


class Shared(Folder):
    def test_placements(self):
        for inside in (0, 1):
            c = small()
            c = replace(c, mixture=replace(c.mixture, inside=inside))
            self.assertLess(proof(c, 'max'), 1e-5)

    def test_original_logits(self):
        settings, w = checkpoint(self.folder)
        self.assertEqual(settings["num_attention_heads_per_layer"], [4, 6, 6, 6, 4])
        expected = logits(settings, w, TOKENS)
        original = read_model(self.folder, 128)
        types = simulate.number_type
        def single(t):
            return np.float32 if types(t) == np.float64 else types(t)
        for inside in (0, 1):
            c = replace(original.config, prefill_input='tokens', mixture=replace(original.config.mixture, inside=inside))
            graph = Model(Source(write_graph(c, {'form': 'max', 'prompt': {'end': 'logits'}}, (20, 16, 4))))
            weights = arrays(original, inside)
            self.assertEqual(len(branches(graph.signature('decode'))), 4)
            # The normal proof evaluates floats in double and treats other divisions as integers.
            with patch.object(simulate, 'number_type', single), patch.dict(simulate.COMPUTE, DIV=simulate.two(np.divide)):
                for chunks in [[1]*25, [20]+[1]*5, [16, 4]+[1]*5]:
                    worst = 0.
                    for i, actual in execute(graph, weights, chunks):
                        gap = np.max(abs(actual - expected[i])) / np.max(abs(expected[i]))
                        worst = max(worst, gap)
                        self.assertLess(gap, 1e-4)
                    print('inside', inside, 'first chunk', chunks[0], 'maximum relative logit error', worst)
