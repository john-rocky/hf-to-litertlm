"""Short and full proofs of generated decoders with sliding attention. No checkpoint or download."""
import sys
import time
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import BASE, OWN  # noqa: E402

from fast import forms, hf_config, padded, prove, read_lm, rewrite  # noqa: E402
from fast.decoder import Call, write_graph  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.graph import BOOL, INT32, OP  # noqa: E402
from fast.lengths import NotAlike, ProofLengths  # noqa: E402
from fast.prove import LIMIT, Weights  # noqa: E402
from fast.read_hf import shapes  # noqa: E402
from fast.reference import shared_product  # noqa: E402

PROMPTS = (48, 32, 8)


def small(kind, window):
    settings = BASE | OWN[kind] | dict(model_type=kind, architectures=[hf_config.TYPES[kind].name], sliding_window=window)
    return replace(hf_config.to_config(settings, 256), prefill_input="tokens")


def weights(c):
    return Weights({k: (1, int(np.prod(s))) if len(s) == 1 or k.endswith(".filter") else s for k, s in shapes(c).items()})


def compare(graph, c, full):
    """Full trials bypass both the checks on the window constants and all shortening."""
    original = mock.patch.multiple(read_lm, short_cache=lambda *a: {}, short_sizes=lambda *a: {}, rename=mock.Mock(side_effect=NotAlike),
                                   ProofLengths=lambda model, config, old: ProofLengths(model, config, True))
    calls = []
    prove = read_lm.prove

    def watch(signature, config, *args, **kwargs):
        calls.append((signature.name, signature.inputs["input_pos"].shape[0], config.window, config.cache))
        return prove(signature, config, *args, **kwargs)

    with original if full else nullcontext(), mock.patch.object(read_lm, "prove", watch):
        difference = rewrite.prove_graph(graph, c, weights(c))
    return difference, calls


def faulty(c, fault):
    """Change only the long prompts. Decode still has the right window."""
    build, window = Call.build, Call.in_window

    def changed(call):
        if not call.decode and call.t > 16:
            if fault == "prompt as window":
                call.c = replace(c, window=call.t)
            elif fault == "extra layer":
                call.c = replace(c, window_layers=(0, 1, 2))
            elif fault == "missing layer":
                call.c = replace(c, window_layers=(2,))
            elif fault == "cache":
                call.c = replace(c, cache=c.cache - 1)
            elif isinstance(fault, int):
                call.c = replace(c, window=c.window + fault)
        return build(call)

    def mask(call):
        if call.t <= 16 or fault not in ("window as prompt", "tail"):
            return window(call)
        g = call.g
        slots = np.arange(c.cache)
        if fault == "tail":
            slots[-2] = 0
        t = c.window if fault == "window as prompt" else call.t
        before = g.subtract(g.reshape(call.input_pos, [1, 1, t, 1]), g.constant([c.window], [1, 1, 1, 1], INT32))
        return g.op(OP.GREATER, [g.constant(slots, [1, 1, 1, c.cache], INT32), before], [1, 1, call.t, c.cache], BOOL)

    with mock.patch.object(Call, "build", changed), mock.patch.object(Call, "in_window", mask):
        return write_graph(c, "products", PROMPTS)


class ShortWindow(unittest.TestCase):
    def test_both_decoders(self):
        for kind in ("relic", "lfm3"):
            for width in (32, 64, 79, 7):
                with self.subTest(kind=kind, width=width):
                    c = small(kind, width)
                    graph = write_graph(c, rewrite.without_precision(forms.choose(c, kind, 4)[0]), PROMPTS)
                    short, calls = compare(graph, c, False)
                    full, original = compare(graph, c, True)
                    self.assertLess(max(short, full), LIMIT)
                    self.assertEqual({(w, n) for _, _, w, n in original}, {(width, c.cache)})
                    self.assertIn(("decode", 1, width, c.cache), calls)
                    prompts = [(t, w, n) for name, t, w, n in calls if name != "decode"]
                    self.assertEqual({t for t, _, _ in prompts}, {8, 11})
                    self.assertTrue(all(w == min(width, 20) and w + t < n < c.cache for t, w, n in prompts))

    def test_faults(self):
        for width in (32, 64, 79, 7):
            c = small("relic", width)
            for fault in (-1, 1, "extra layer", "missing layer", "prompt as window", "window as prompt", "cache", "tail"):
                graph = faulty(c, fault)
                for full in (True, False):
                    with self.subTest(width=width, fault=fault, full=full), self.assertRaises(Refused):
                        compare(graph, c, full)

    def test_only_prompt(self):
        c = small("relic", 41)
        graph = write_graph(c, "plain", (41,))
        with mock.patch.object(padded, "run", wraps=padded.run) as run:
            _, calls = compare(graph, c, False)
        self.assertIn(("prefill_41", 11, 20, 98), calls)
        self.assertEqual([call.kwargs["half_width"] for call in run.call_args_list], [False, False, True, True])
        for call in run.call_args_list:
            self.assertEqual(call.args[0].model.sizes[c.cache], 98)

    def test_repeated_reference(self):
        c = small("relic", 32)
        graph = write_graph(c, "products", PROMPTS)
        plain, run = prove.decoder, read_lm.prove
        counts = []

        def counted(config, weight, h, *args, **kwargs):
            counts.append(len(h))
            yield from plain(config, weight, h, *args, **kwargs)

        def separate(*args, **kwargs):
            kwargs["references"] = None
            return run(*args, **kwargs)

        with mock.patch.object(prove, "decoder", counted):
            shared = compare(graph, c, False)
            self.assertEqual(counts.count(11), 2)
            counts.clear()
            with mock.patch.object(read_lm, "prove", separate):
                self.assertEqual(shared, compare(graph, c, False))
            self.assertEqual(counts.count(11), 4)

    def test_shared_heads(self):
        rng = np.random.default_rng(0)
        for precision in ("f4", "f8"):
            for t in (1, 11, 16):
                for share in (1, 2, 8):
                    with self.subTest(precision=precision, t=t, share=share):
                        q = rng.normal(size=(2 * share, t, 128)).astype(precision)
                        k = rng.normal(size=(2, 103, 128)).astype(precision)
                        v = rng.normal(size=(2, 128, 103)).astype(precision).swapaxes(1, 2)
                        scores = q @ np.repeat(k, share, axis=0).swapaxes(1, 2)
                        self.assertEqual(shared_product(q, k, keys=True).tobytes(), scores.tobytes())
                        self.assertEqual(shared_product(scores, v).tobytes(), (scores @ np.repeat(v, share, axis=0)).tobytes())

    def test_small_time(self):
        self.timed(replace(small("relic", 41), cache=2048))

    def timed(self, c):
        form = rewrite.without_precision(forms.choose(c, "relic", 4)[0])
        graph = write_graph(c, form, (1024, 256, 64, 16))
        start = time.perf_counter()
        difference = rewrite.prove_graph(graph, c, weights(c))
        self.assertTrue(np.isfinite(difference))
        self.assertLess(difference, LIMIT)
        print(f"Relic, 4 bits, {c.layers} layers, {time.perf_counter() - start:.2f} s, difference {difference:.2e}")


if __name__ == "__main__":
    unittest.main()
