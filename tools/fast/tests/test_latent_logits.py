"""Supply the original float32 numbers at the generated graph's weight ports."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import forms, simulate
from fast.container import Source
from fast.decoder import write_graph
from fast.graph import WEIGHT
from fast.old_graph import Model
from fast.pack import JOINED
from fast.read_hf import read_model
from fast.rewrite import without_precision
from tests.latent_model import CLASSES, checkpoint
from tests.latent_plain import logits
from tests.test_original import Folder

TOKENS = np.random.default_rng(88).integers(3, 259, 25)


def arrays(model, inside):
    values = {k: np.frombuffer(v.codes(0, 1), "<f4") for k, v in model.vectors.items()}
    for name, src in model.weights.items():
        if hasattr(src, "expert"):
            pieces = [src.expert(i) for i in range(src.experts)]
            if inside:
                dense = model.weights[name.replace("expert_", "")]
                pieces.extend(np.split(dense.rows(0, dense.shape[0]), inside, axis=int(name.endswith("down"))))
            values[name + "_codes"] = np.stack(pieces, 1)[:, :, None, :]
            values[name + "_scales"] = np.ones((*values[name + "_codes"].shape[:-1], 1), "f4")
        else:
            values[name] = src.rows(0, src.shape[0])
    return values


def execute(graph, values, chunks):
    def weight(t):
        if t.name.startswith(WEIGHT):
            key = t.name[len(WEIGHT):]
            i, _, part = key.rpartition(".")
            if part in JOINED:
                return np.concatenate([values[i + "." + p] for p in JOINED[part]])
            return values[key].reshape(t.shape)

    state, start = {}, 0
    for n in chunks:
        s = graph.signature("decode" if n == 1 else f"prefill_{n}")
        end = start + n
        pos = np.arange(start, end)
        given = dict(tokens=TOKENS[start:end], input_pos=pos, param_tensor=np.array([start, end, end, 0, 0, 0, 0]),
                     mask=np.arange(128) <= pos[:, None])
        ports = {t: k for k, t in s.inputs.items()}
        inputs = [(given | state).get(ports[t], np.zeros(t.shape, "f4")).reshape(t.shape) for t in s.graph.inputs]
        results = dict(zip(s.graph.outputs, simulate.run(s.graph, inputs, weight)))
        state = {k: results[t] for k, t in s.outputs.items()}
        if "logits" in state:
            yield end - 1, state["logits"].ravel()
        start = end


def gap(model, values, chunks, expected):
    types = simulate.number_type

    def single(t):
        return np.float32 if types(t) == np.float64 else types(t)

    with patch.object(simulate, "number_type", single), patch.dict(simulate.COMPUTE, DIV=simulate.two(np.divide)):
        return max(np.max(abs(y - expected[i])) / np.max(abs(expected[i])) for i, y in execute(model, values, chunks))


class Logits(Folder):
    def test_expanded(self):
        for kind in CLASSES:
            settings, w = checkpoint(self.folder, kind)
            expected = logits(settings, w, TOKENS)
            original = read_model(self.folder, 128)
            c = replace(original.config, prefill_input="tokens")
            for path, switches in [(None, []), ("cpu", ["experts.with_dense"]), ("metal", ["rotation.written"]),
                                   (None, ["decode:attention.one_operator", "prompt:attention.two_products", "experts.with_dense"])]:
                with self.subTest(kind=kind, path=path, switches=switches):
                    form = forms.choose(c, kind, 4, path, None, switches)[0]
                    layout = forms.model_layout(c, form)
                    values = arrays(original, layout.mixture.inside)
                    graph = Model(Source(write_graph(layout, without_precision(form), (20, 16, 4))))
                    worst = max(gap(graph, values, chunks, expected) for chunks in
                                [[1]*25, [20]+[1]*5, [16, 4]+[1]*5])
                    print(kind, path, switches, worst, flush=True)
                    self.assertLess(worst, 1e-4)

    def test_per_signature_choices(self):
        # Exercise each rotation, attention and expert placement together in each signature.
        from itertools import product
        for kind in CLASSES:
            settings, w = checkpoint(self.folder, kind, rope_interleave=False)
            expected = logits(settings, w, TOKENS)
            original = read_model(self.folder, 128)
            c = replace(original.config, prefill_input="tokens")
            for attention, rotation, inside in product(("one_operator", "two_products"), ("operator", "written"), (False, True)):
                with self.subTest(kind=kind, attention=attention, rotation=rotation, inside=inside):
                    switches = ["attention." + attention, "rotation." + rotation]
                    if inside:
                        switches.append("experts.with_dense")
                    form = forms.choose(c, kind, 4, None, None, switches)[0]
                    layout = forms.model_layout(c, form)
                    values = arrays(original, layout.mixture.inside)
                    graph = Model(Source(write_graph(layout, without_precision(form), (20,))))
                    error = max(gap(graph, values, steps, expected) for steps in ([1]*25, [20]+[1]*5))
                    print(kind, switches, error, flush=True)
                    self.assertLess(error, 1e-4)

    def test_prompt_scores(self):
        # A normal prompt stops at the last cache, so also expose its final logits.
        for kind in CLASSES:
            settings, w = checkpoint(self.folder, kind)
            original = read_model(self.folder, 128)
            c = replace(original.config, prefill_input="tokens")
            graph = Model(Source(write_graph(c, {"prompt": {"end": "logits"}}, (20,))))
            error = gap(graph, arrays(original, 0), [20]+[1]*5, logits(settings, w, TOKENS))
            self.assertLess(error, 1e-4)
