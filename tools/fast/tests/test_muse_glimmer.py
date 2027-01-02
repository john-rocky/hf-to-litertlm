"""Muse Glimmer text, including the first token outside the sliding window."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import metadata, pack, quantize
from fast.check_agreement import next_scores, plain_picks
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.check_scores import Scores, score
from fast.check_texts import chances
from fast.container import Source
from fast.decoder import Call, write_graph
from fast.errors import Refused
from fast.flow import Flow
from fast.hf_config import to_config
from fast.old_graph import Model
from fast.prove import Weights
from fast.prove_new import prove_graph
from fast.read_hf import read_model, shapes
from fast.read_lm import read
from fast.record import Config
from fast.roles import glimmer_norms
from tests import tiny_file
from tests.muse_glimmer_model import ROOT, checkpoint, forward, settings
from tests.test_command_forms import cli
from tests.test_laguna_logits import TOKENS, arrays, execute
from tests.test_original import Folder


class Settings(Folder):
    def test_published_dimensions(self):
        outer = json.loads(Path(__file__).with_name("muse_glimmer.json").read_text())
        model = to_config(outer)
        self.assertEqual((model.layers, model.hidden, model.ffn, model.vocab), (52, 6656, 19968, 202048))
        self.assertEqual((model.heads, model.kv_heads, model.head_dim), (32, 2, 128))
        self.assertEqual((model.logit_cap, model.logit_scale), (20., 0.19611613513818404))
        self.assertEqual(model.unrotated, tuple(range(3, 52, 4)))
        self.assertEqual(model.window_layers, tuple(i for i in range(52) if i % 4 != 3))
        self.assertEqual((model.window, model.theta), (2048, 500000.))
        self.assertEqual(model, Config.from_dict(json.loads(json.dumps(model.as_dict()))))
        self.assertAlmostEqual(model.q_scale, 3.87 / np.sqrt(128))
        self.assertEqual(to_config(outer, 256).unrotated, model.unrotated)
        self.assertFalse(to_config(outer, 256).window_layers)
        sizes = shapes(model)
        self.assertEqual(sizes["0.channel_gate"], (4096, 6656))
        self.assertEqual(len(sizes), 52 * 12 + 3)
        self.assertNotIn("0.qn", sizes)

    def test_defaults(self):
        outer = settings()
        c = outer["text_config"]
        full, slide = "full_attention", "sliding_attention"
        c.update(num_hidden_layers=6, layer_types=[slide, full, slide, slide, slide, full],
                 layer_rope_theta=[500000., 0, 500000., 500000., 500000., 0],
                 sliding_window=2048, final_logit_softcapping=20., attention_dropout=0.)
        expected = to_config(outer)
        for key in ("layer_types", "layer_rope_theta", "hidden_activation", "attention_bias", "tie_word_embeddings",
                    "post_norm_eps", "sliding_window", "rms_norm_eps", "qk_scale_factor", "output_multiplier",
                    "final_logit_softcapping", "attention_dropout"):
            with self.subTest(key=key):
                short = {k: v for k, v in c.items() if k != key}
                self.assertEqual(to_config(dict(outer, text_config=short)), expected)
                if key in ("layer_types", "layer_rope_theta", "attention_dropout"):
                    self.assertEqual(to_config(dict(outer, text_config=short | {key: None})), expected)
        c.update(sliding_window=None, layer_types=[full] * 6)
        self.assertEqual(to_config(outer), replace(expected, window=0, window_layers=()))
        c["layer_types"][0] = slide
        with self.assertRaisesRegex(Refused, "sliding_window"):
            to_config(outer)

    def test_turns(self):
        outer = settings()
        for turns, still in (([0] * 4, (0, 1, 2, 3)), ([500000.] * 4, ()), ([10000.] * 3 + [0], (3,)),
                             ([1, 2, 3, 0], (3,)), ([1., 0, 0, 2], (1, 2))):
            with self.subTest(turns=turns):
                outer["text_config"]["layer_rope_theta"] = turns
                c = to_config(outer)
                self.assertEqual((c.theta, c.unrotated, c.window_layers), (500000., still, (0, 1, 2)))

    def test_bad_settings(self):
        outer = settings()
        c = outer["text_config"]
        wrong = dict(layer_types=["full_attention"], layer_rope_theta=[500000.] * 5, hidden_size=65,
                     hidden_activation="gelu", tie_word_embeddings=True, head_dim=15, attention_bias=True, sliding_window=False, attention_dropout=.1,
                     num_key_value_heads=3, post_norm_eps=0., rms_norm_eps=float("nan"), output_multiplier=True,
                     qk_scale_factor=-1, final_logit_softcapping=None, rope_parameters=dict(rope_type="yarn"),
                     use_sliding_window=False, other="ignored")
        for key, value in wrong.items():
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                to_config(dict(outer, text_config=c | {key: value}))
        for turns in ([], [None] * 4, ["0"] * 4, [float("inf")] * 4, [float("nan")] * 4, [500000.] * 3 + [False]):
            with self.subTest(turns=turns), self.assertRaisesRegex(Refused, "layer_rope_theta"):
                to_config(dict(outer, text_config=dict(c, layer_rope_theta=turns)))
        for key, value in dict(other=False, projector_hidden_act="relu", vision_config={"model_type": "other"}).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                to_config(outer | {key: value})

    def test_settings_of_the_unused_picture_part(self):
        outer = settings()
        picture = outer.get("vision_config", {"model_type": "muse_glimmer_vision"})
        for more in (dict(dtype="bfloat16"), dict(rope_parameters=dict(rope_theta=10000.0, rope_type="axial"))):
            with self.subTest(more=more):
                self.assertEqual(to_config(outer | {"vision_config": picture | more}), to_config(outer))

    def test_shapes_and_unknown_weights(self):
        for part in ("self_attn.gate_proj", "post_attention_layernorm", "pre_feedforward_layernorm", "mlp.down_proj"):
            key = ROOT + "layers.2." + part + ".weight"
            with self.subTest(key=key), self.assertRaisesRegex(Refused, "shape"):
                checkpoint(self.folder, lambda w: w.update({key: w[key][:-1]}))
                read_model(self.folder)
        checkpoint(self.folder, lambda w: w.update({ROOT + "layers.0.self_attn.q_norm.weight": np.ones(16, "f4")}))
        with self.assertRaisesRegex(Refused, "q_norm"):
            read_model(self.folder)


class Decoder(Folder):
    def test_unrounded(self):
        outer, w = checkpoint(self.folder)
        self.check_logits(outer, w)

    def test_independent_schedules(self):
        outer, w = checkpoint(self.folder)
        outer["text_config"].update(layer_types=["sliding_attention", "full_attention"] * 2,
                                    layer_rope_theta=[1, 2, 0, 0])
        (self.folder / "config.json").write_text(json.dumps(outer))
        self.check_logits(outer, w)

    def test_media_ids(self):
        outer, w = checkpoint(self.folder)
        outer.update(image_token_id=int(TOKENS[1]), video_token_id=int(TOKENS[12]))
        (self.folder / "config.json").write_text(json.dumps(outer))
        self.check_logits(outer, w)

    def check_logits(self, outer, w):
        media = np.isin(TOKENS, [outer["image_token_id"], outer["video_token_id"]])
        expected = forward(outer["text_config"], w, np.where(media, 0, TOKENS))
        original = read_model(self.folder, 128)
        self.assertGreater(len(TOKENS), original.config.window)
        np.testing.assert_allclose(next_scores(original, TOKENS, 1), expected, atol=1e-5, rtol=1e-5)
        c = replace(original.config, prefill_input="tokens")
        graph = Model(Source(write_graph(c, {"form": "max", "prompt": {"end": "logits"}}, (16, 4))))
        for chunks in ([1] * 25, [16, 4] + [1] * 5):
            for i, actual in execute(graph, arrays(original, 0), chunks):
                np.testing.assert_allclose(actual, expected[i], rtol=1e-6, atol=1e-6)

    def test_log_probabilities(self):
        outer, w = checkpoint(self.folder)
        expected = forward(outer["text_config"], w, TOKENS)
        original = read_model(self.folder, 128)
        c = original.config
        reader = Scores(TOKENS[1:], slice(None, -1))
        next_scores(original, TOKENS, 1, head=reader)
        direct, = score([reader], original.weights["head"].rows, c.vocab, c.logit_scale, cap=c.logit_cap)

        def rows(name):
            matrix = original.weights[name]
            return matrix.rows(0, matrix.shape[0])

        with ThreadPoolExecutor(1) as pool:
            actual, = chances(original, rows, lambda ids: rows("embed")[ids], [TOKENS], pool, lambda where: None)
        log_probs = expected - np.log(np.exp(expected).sum(1, keepdims=True))
        for result in (direct, actual):
            np.testing.assert_allclose(result, log_probs[np.arange(len(TOKENS) - 1), TOKENS[1:]], atol=1e-5, rtol=0)

    def test_capped_picks(self):
        outer, w = checkpoint(self.folder)
        # A small cap creates exact ties in float32. The first saturated token wins.
        outer["text_config"]["final_logit_softcapping"] = 1e-5
        (self.folder / "config.json").write_text(json.dumps(outer))
        original = read_model(self.folder, 128)
        expected = forward(outer["text_config"], w, TOKENS).argmax(1)
        np.testing.assert_array_equal(next_scores(original, TOKENS, 1, picks=True), expected)

    def test_no_rotation(self):
        outer, _ = checkpoint(self.folder)
        outer["text_config"].update(layer_rope_theta=[0] * 4, output_multiplier=1., final_logit_softcapping=16.)
        (self.folder / "config.json").write_text(json.dumps(outer))
        original = read_model(self.folder, 128)
        c = original.config
        path = self.folder / "still.litertlm"
        with ThreadPoolExecutor(1) as pool:
            weights = dict(quantize.rounded(original.weights, 8, pool, output=8)) | original.vectors
            pack.write_file(path, write_graph(c, "plain", (16, 4)), weights, metadata.describe(self.folder, c)[0])
        old = read(path)
        self.assertEqual((old.config.logit_scale, old.config.logit_cap), (1., 16.))
        self.assertEqual(old.config.unrotated, (0, 1, 2, 3))
        self.assertLess(old.prove(), 1e-11)

    def test_fixed_norms(self):
        c = to_config(settings(), 128)

        def fixed(form="max"):
            graph = Model(Source(write_graph(c, form, (8, 1))))
            return glimmer_norms(Flow(graph.signature("decode")))

        for form in ("max", "plain", "products"):
            self.assertEqual(len(fixed(form)), 1 + 2 * c.layers)
        with patch.object(Call, "gated", lambda call, y, gate: y):
            self.assertFalse(fixed())
        with patch.object(type(c), "embed_norm", False):
            self.assertFalse(fixed())
        gain = Call.head_gain
        for part in ("qn", "kn"):
            def changed(call, name):
                if name == "2." + part:
                    return call.g.constant(np.arange(c.head_dim), [c.head_dim])
                return gain(call, name)
            with self.subTest(part=part), patch.object(Call, "head_gain", changed):
                self.assertFalse(fixed())

    def test_capped_decoder_with_ordinary_norms(self):
        path = self.folder / "other.litertlm"
        tiny_file.write_tiny_file(path)
        expected = read(path).config
        product = tiny_file._Graph.product

        def capped(g, x, name):
            y = product(g, x, name)
            if name == "head":
                y = g.mul(y, g.floats(1 / 16, []))
                y = g.mul(g.add(tiny_file.OP.TANH, [y], g.shapes[y]), g.floats(16, []))
            return y

        with patch.object(tiny_file._Graph, "product", capped):
            tiny_file.write_tiny_file(path)
        self.assertEqual(read(path).config, expected)
        target = self.folder / "new.litertlm"
        for args in (("look", path), ("file", path, target, "--threads", 1, "--no-gpu")):
            with self.subTest(command=args[0]):
                self.assertIn("The layers have an operator TANH (graph decode)", cli(*args, code=3))
                self.assertFalse(target.exists())

    def test_cpu_command(self):
        _, weights = checkpoint(self.folder)
        path = self.folder / "model.litertlm"
        report = cli("model", self.folder, path, "--threads", 1, "--no-gpu", "--bits", 8,
                     "--context", 256, "--prompt-lengths", "64,16")
        for words in ("language part only", "every byte as computed", "Passed on a CPU"):
            self.assertIn(words, report)
        old = read(path)
        self.assertLess(old.prove(), 1e-11)
        original = read_model(self.folder, 256)
        with patch("fast.check_agreement.score", wraps=score) as scoring:
            plain_picks(File(path), path, original, 1, TOKENS, np.arange(len(TOKENS)))
            self.assertEqual(scoring.call_args.kwargs["cap"], original.config.logit_cap)
        # Store the raw offset in place of the gain and run the independent weight check.
        broken = self.folder / "wrong.litertlm"
        data = bytearray(path.read_bytes())
        at = old.matrices["0.in_norm"].at
        offset = weights[ROOT + "layers.0.input_layernorm.weight"]
        data[at:at + offset.nbytes] = offset.tobytes()
        broken.write_bytes(data)
        line = compare_with_original(File(broken), self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("gain", line.sentence)

    def test_proof(self):
        c = to_config(settings(), 128)
        sizes = {k: (1, *s) if len(s) == 1 else s for k, s in shapes(c).items()}

        def prove(other, form="max"):
            return prove_graph(write_graph(other, form, (8, 1)), c, Weights(sizes))

        for form in ("max", "products", "plain"):
            self.assertLess(prove(c, form), 1e-11)
        for key, value in dict(q_scale=c.head_dim ** -.5, post_norm_eps=c.norm_eps, unrotated=(),
                               window_layers=(0, 1, 2, 3), logit_scale=1., logit_cap=0.).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                prove(replace(c, **{key: value}))
        with patch.object(Call, "gated", lambda call, y, gate: y), self.assertRaises(Refused):
            prove(c)
