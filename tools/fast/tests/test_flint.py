"""Flint's learned softmax column, independent schedules and cached prompts."""
from unittest.mock import patch

import numpy as np

from fast import decoder, forms, model, read_hf, read_lm, sinks
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.errors import Differs, Refused
from fast.grouped_experts import choice
from fast.hf_config import to_config
from fast.prove_new import prove_graph
from fast.record import Config
from flint_compare import LONG, graph_scores, grid
from test_original import BASE, OWN, Folder, run_model, tensors, write_original

SETTINGS = BASE | OWN["flint"] | dict(model_type="flint", architectures=["FlintForCausalLM"])
# First six logits after 1 and 65 tokens with the file's weights in FlintForCausalLM.
EXPECTED = {
    8: [[.99174011, -.64486128, -.43760195, 2.14331055, .98706615, 1.18652844],
        [.56307399, .14301085, -.06445710, .02139521, .28560877, -.24720553]],
    4: [[1.03448081, -.58165312, -.59318310, 2.13500547, .78343081, 1.21140277],
        [.39272648, .26556480, -.24820402, -.08365685, .52358729, -.38304049]],
}


class Flint(Folder):
    def test_published_window(self):
        # First six author logits at the last full window, the first eviction and the end.
        expected = {
            8: [[-.41280735, .22267112, .13669194, .89937040, -.62741846, -.23056218],
                [-.04076277, .03462081, -.02698802, .71427256, -.44039685, .01246006],
                [-.18074757, -.17510681, -.26371110, .84200156, -.27816907, -.16503799]],
            4: [[.80040120, .52253264, .48657712, .27569342, -1.74838900, .03712393],
                [.80110870, .33473915, .47821220, .71554350, -1.63911090, .25665155],
                [.86499140, .51269770, .34318855, .47935238, -1.32808880, -.11003327]],
        }
        for bits, rows in expected.items():
            source = write_original(self.folder, "flint", grid(bits), sliding_window=513)
            scores = next_scores(read_hf.read_model(source, 768), LONG, 1)
            np.testing.assert_allclose(scores[[512, 513, 528], :6], rows, rtol=0., atol=1e-5)

    def test_schedules(self):
        c = to_config(SETTINGS)
        self.assertEqual(Config.from_dict(c.as_dict()), c)
        self.assertEqual((c.unrotated, c.window_layers, c.window), ((0, 1, 3), (2,), 5))
        self.assertEqual((c.expert_layers, c.shared_layers, c.gated_shared), ((2, 3), (2, 3), ()))
        self.assertEqual((c.ffn, c.shared_width, c.mixture.width), (96, 64, 32))
        self.assertTrue(c.sinks)
        self.assertFalse(c.mixture.bias)
        other = to_config(SETTINGS | dict(decoder_sparse_step=2, mlp_only_layers=[3], sliding_window=512), 128)
        self.assertEqual((other.expert_layers, other.unrotated, other.window), ((1,), (0, 1, 3), 0))
        for path in ("cpu", "webgpu", "opencl", "metal"):
            chosen, _ = forms.choose(c, "flint", 4, path)
            self.assertEqual({f["attention"] for f in chosen.values()}, {"two_products"})
        with self.assertRaisesRegex(forms.LedgerError, "sinks"):
            forms.choose(c, "flint", 4, switches=["attention.one_operator"])

    def test_reject(self):
        wrong = dict(softmax_type="vanilla", router_score_function="softmax", norm_topk_prob=False, decoder_sparse_step=0,
                     mlp_only_layers=[0, 0], no_rope_layer_indices=[2], attention_bias=True, use_sliding_window=False,
                     sliding_window=None, layer_types=["attention"] * 4, head_dim=0, shared_expert_intermediate_size=0,
                     rope_theta=0, rms_norm_eps=-1, extra_setting=1)
        for key, value in wrong.items():
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                to_config(SETTINGS | {key: value})
        for shape in (None, (2,)):
            data = tensors("flint")
            name = "model.layers.2.self_attn.sinks"
            if shape:
                data[name] = np.zeros(shape, "f4")
            else:
                del data[name]
            with self.assertRaisesRegex(Refused, "sinks"):
                read_hf.read_model(write_original(self.folder, "flint", data))

    def test_published_name(self):
        """The makers' files say softmax_offset. Transformers calls it sinks, and so do the folders of the other tests."""
        data = tensors("flint")
        expected = next_scores(read_hf.read_model(write_original(self.folder, "flint", data), 256), LONG[:65], 1)  # read before the folder is written again
        published = {k.replace("self_attn.sinks", "self_attn.softmax_offset"): x for k, x in data.items()}
        self.assertEqual(sum("softmax_offset" in k for k in published), 4)
        named = read_hf.read_model(write_original(self.folder, "flint", published), 256)
        np.testing.assert_array_equal(next_scores(named, LONG[:65], 1), expected)
        with self.assertRaisesRegex(Refused, "sinks"):  # both names in one checkpoint
            read_hf.read_model(write_original(self.folder, "flint", published | {k: x for k, x in data.items() if "sinks" in k}), 256)

    def test_small_scores(self):
        # The sink may be the only visible column in an empty prompt row.
        scores = np.array([[[-1001., -1000.], [-np.inf, -np.inf]]])
        expected = [1 / (1 + 2 * np.e), np.e / (1 + 2 * np.e)]
        np.testing.assert_allclose(sinks.probabilities(scores, -1000.), [[expected, [0., 0.]]])
        router = -60. - np.arange(8)[None]
        ids, shares = choice(router, to_config(SETTINGS).mixture)
        np.testing.assert_array_equal(ids, [np.arange(6)])
        numerator = np.exp(router[:, :6])
        np.testing.assert_allclose(shares, numerator / numerator.sum())

    def test_dropped_sink_fails_proof(self):
        c = to_config(SETTINGS, 256)
        shapes = {k: shape if len(shape) == 2 else (1, *shape) for k, shape in read_hf.shapes(c).items() if len(shape) <= 2}
        weights = model.ExpertWeights(shapes)
        normal = sinks.softmax

        def wrong(call, scores):
            if call.layer_name == "2." and call.t == 16:
                return call.g.softmax(scores)
            return normal(call, scores)

        with patch.object(sinks, "softmax", wrong):
            graph = decoder.write_graph(c, "max", (16, 1))
        with self.assertRaises(Differs):
            prove_graph(graph, c, weights)

    def test_written_files(self):
        write_original(self.folder, "flint")
        for bits, expected in EXPECTED.items():
            with self.subTest(bits=bits):
                path = self.folder / f"b{bits}.litertlm"
                code, log = run_model(self.folder, path, "--bits", str(bits), "--context", "256", "--threads", "1", "--prompt-lengths", "128,64,16")
                self.assertEqual(code, 0, log)
                self.assertTrue(read_lm.read(path).config.sinks)
                file = File(path)
                self.assertTrue(compare_with_original(file, self.folder, 1).passed)
                for pieces in ([1], [64, 1], [16] * 4 + [1]):
                    found = graph_scores(file, pieces)
                    np.testing.assert_allclose(found[-1, :6], expected[int(len(pieces) > 1)], rtol=0., atol=1e-5)
        data = tensors("flint")
        data["model.layers.1.self_attn.sinks"] *= -1
        write_original(self.folder, "flint", data)
        self.assertFalse(compare_with_original(file, self.folder, 1).passed)
