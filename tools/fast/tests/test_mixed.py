"""Models whose layers differ from one another (Qwen 3.5 with linear attention, LFM 2 and 3 with short convolutions), and the language parts of
models that also look at pictures: their settings, the names of their weights, and faults that their checks have to find.

    python -m unittest tests.test_mixed        or        python tests/test_mixed.py"""
import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from fast import blocks, forms, padded, simulate, spread, text_inputs  # noqa: E402
from fast.check_agreement import Matrix, next_scores  # noqa: E402
from fast.check_file import File, tables  # noqa: E402
from fast.check_rounding import compare_with_original, stored_by_place  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.decoder import Call, write_graph  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.hf_config import TYPES, WHOLES  # noqa: E402
from fast.metadata import ExecutorMetadata, StateBuffer  # noqa: E402
from fast.pack import oldest_runtime  # noqa: E402
from fast.prove import Weights  # noqa: E402
from fast.quantize import FINE, KEPT, check_width, weights_per_scale  # noqa: E402
from fast.read_hf import read_model, read_settings, shapes  # noqa: E402
from fast.reference import before_a_text, decoder  # noqa: E402
from fast.rewrite import prove_graph, without_precision  # noqa: E402
from test_original import HIDDEN, KEYS, LAYERS, OWN, WIDTH, Folder, run_model, tensors, write_original  # noqa: E402

TOKENS = list(range(5, 29))
CONVOLUTIONS = {"lfm2": ("lfm2_vl", 3), "lfm3": ("lfm3_vl", 7)}


def scores(original, positions, slots, room, stand=None):
    """The scores behind each token, where the tokens stand in these slots of a cache with `room` slots."""
    c, weights = original.config, original.weights
    allowed = np.zeros((len(slots), room), "?")
    for row, slot in enumerate(slots):
        allowed[row, slots[: row + 1]] = True
    empty = np.zeros((c.kv_heads, room, c.head_dim), "f4")
    with ThreadPoolExecutor(1) as pool:

        def weight(name):
            return np.frombuffer(original.vectors[name].codes(0, 1), "<f4") if name in original.vectors else Matrix(name, weights[name], pool, None)

        vectors = np.concatenate([weights["embed"].rows(token, 1) for token in TOKENS])
        *_, last = decoder(c, weight, vectors, np.array(positions), np.array(slots), allowed, lambda layer, q: empty.copy(), lambda layer: empty.copy(), history=before_a_text(c), stand=stand)
    return last


class MixedSettings(Folder):
    WRONG = (
        ("qwen3_5_text", dict(attn_output_gate=False), "attn_output_gate"),
        ("qwen3_5_text", dict(layer_types=None), "every layer"),
        ("qwen3_5_text", dict(layer_types=["linear_attention"] * 2 + ["mamba", "full_attention"]), "mamba"),
        ("qwen3_5_text", dict(linear_num_key_heads=None), "linear_num_key_heads"),
        ("qwen3_5_text", dict(linear_key_head_dim=64), "linear_key_head_dim"),
        ("qwen3_5_text", dict(mlp_only_layers=[1]), "mlp_only_layers"),
        ("qwen3_5_text", dict(output_gate_type="sigmoid"), "output_gate_type"),
        ("qwen3_5_text", dict(rope_parameters=dict(rope_type="default", rope_theta=10000.0)), "partial_rotary_factor"),
        ("qwen3_5_text", dict(partial_rotary_factor=0.25), "partial_rotary_factor"),
        ("qwen3_5_text", dict(rms_norm_eps=1e-5), "rms_norm_eps"),
        ("qwen3_5_text", dict(rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25)), "multiple of eight"),
        ("lfm3", dict(rope_parameters={"sliding_attention": dict(rope_type="default", rope_theta=10000.0), "full_attention": dict(rope_type="default", rope_theta=1e6, partial_rotary_factor=0.25)}), "multiple of eight"),
        ("qwen3_vl_text", dict(rope_parameters=dict(rope_type="yarn", rope_theta=10000.0, factor=2.0)), "yarn"),
        ("lfm2", dict(conv_L_cache=5), "conv_L_cache"),
        ("lfm2", dict(conv_bias=True), "conv_bias"),
        ("lfm2", dict(block_use_swiglu=False), "block_use_swiglu"),
        ("lfm2", dict(output_softcap=30.0), "output_softcap"),
        ("lfm2", dict(block_dim=2 * HIDDEN), "block_dim"),
        ("lfm3", dict(use_sandwich_norm=False), "use_sandwich_norm"),
        ("lfm3", dict(use_attention_gate=False), "use_attention_gate"),
        ("lfm3", dict(rope_parameters=dict(rope_type="default", rope_theta=10000.0)), "both kinds of layers"),
        ("lfm3", dict(auto_map={"AutoModelForCausalLM": "mine.Mine"}), "auto_map"),
        ("relic", dict(rope_local_base_freq=None), "rope_local_base_freq"),
        ("relic", dict(use_sliding_window=False), "use_sliding_window"),
        ("relic", dict(sliding_window=None), "how long it is"),
        ("relic", dict(auto_map={"AutoModelForCausalLM": "mine.Mine"}), "auto_map"),
        ("qwen3", dict(rope_local_base_freq=10000.0), "rope_local_base_freq"),
    )

    def test_what_is_not_understood_is_refused(self):
        for kind, changes, word in self.WRONG:
            with self.subTest(kind=kind, changes=changes):
                self.assertRaisesRegex(Refused, word, read_model, write_original(self.folder, kind, **changes))

    def test_the_width_that_lfm_computes(self):
        """The class of LFM 2 takes two thirds of the width in config.json, times a factor, up to the next multiple."""
        for said, width in (
            (dict(intermediate_size=700, block_auto_adjust_ff_dim=False), 700),
            (dict(intermediate_size=700, block_auto_adjust_ff_dim=True, block_multiple_of=64), 512),
            (dict(intermediate_size=700, block_auto_adjust_ff_dim=None), 512),  # what the class takes when nothing is said
            (dict(intermediate_size=96, block_ff_dim=700, block_auto_adjust_ff_dim=True, block_ffn_dim_multiplier=1.5, block_multiple_of=100), 700),
        ):
            with self.subTest(said=said):
                self.assertEqual(read_settings(write_original(self.folder, "lfm2", **said))[2].ffn, width)

    def test_other_names_that_lfm_has_for_a_setting(self):
        plain = read_settings(write_original(self.folder, "lfm2", tie_word_embeddings=True))[2]
        write_original(self.folder, "lfm2", tie_word_embeddings=None, tie_embedding=True, layer_types=None, full_attn_idxs=[1], num_heads=4, block_dim=HIDDEN, theta=10000.0)
        self.assertEqual(read_settings(self.folder)[2], plain)
        self.assertEqual(plain.conv_layers, (0, 2, 3))

    def test_a_head_of_qwen_where_nothing_is_said(self):
        self.assertRaisesRegex(Refused, "has the shape", read_model, write_original(self.folder, "qwen3_5_text", head_dim=None))
        self.assertEqual(read_settings(self.folder)[2].head_dim, 256)

    def test_the_window_is_a_part_of_the_graph(self):
        """Elsewhere a window is the longest text that a file can hold."""
        config = read_settings(write_original(self.folder, "lfm3"), 256)[2]
        self.assertEqual((config.cache, config.window, config.window_layers), (256, 10, (2,)))
        config = read_settings(write_original(self.folder, "lfm3", sliding_window=256), 256)[2]
        self.assertEqual((config.cache, config.window, config.window_layers), (256, 0, ()))

    def test_layers_with_a_window_and_a_base_of_their_own(self):
        c = read_settings(write_original(self.folder, "relic"), 256)[2]
        self.assertEqual((c.window, c.window_layers, c.theta, c.frequency_layers), (10, (0, 2), 10000.0, (1, 3)))
        np.testing.assert_allclose(c.frequencies, 1e6 ** (-np.arange(0, WIDTH, 2) / WIDTH), rtol=1e-7)

    def test_relic_schedule_and_local_rotation(self):
        schedule = (["sliding_attention"] * 4 + ["full_attention"]) * 10
        folder = write_original(self.folder, "relic", num_hidden_layers=50, max_window_layers=50, layer_types=schedule)
        c = read_settings(folder, 256)[2]
        self.assertEqual(c.frequency_layers, tuple(range(4, 50, 5)))
        self.assertEqual(c.window_layers, tuple(i for i in range(50) if i % 5 != 4))
        self.assertEqual(c.theta, 10000.0)
        np.testing.assert_allclose(c.frequencies, 1e6 ** (-np.arange(0, WIDTH, 2) / WIDTH), rtol=1e-7)
        with self.assertRaisesRegex(Refused, "full_attention"):
            read_settings(write_original(self.folder, "relic", layer_types=["sliding_attention"] * LAYERS))
        for base in (0, -1.0, "wrong", "10000", True, float("inf"), float("nan")):
            with self.subTest(base=base), self.assertRaisesRegex(Refused, "rope_local_base_freq"):
                read_settings(write_original(self.folder, "relic", rope_local_base_freq=base))

    def test_two_names_for_heads_that_turn_in_part(self):
        found = []
        for name in ("default", "proportional"):
            far = OWN["lfm3"]["rope_parameters"]["full_attention"] | dict(rope_type=name)
            found.append(read_settings(write_original(self.folder, "lfm3", rope_parameters=OWN["lfm3"]["rope_parameters"] | dict(full_attention=far)))[2])
        self.assertEqual(*found)
        self.assertEqual([x > 0 for x in found[0].frequencies], [True] * (WIDTH // 4) + [False] * (WIDTH // 4))


class Parts(Folder):
    """The decoder of a model with other parts beside it."""

    def write(self, whole, kind, more=(), **outside):
        begin = {ours: theirs for theirs, ours in WHOLES[whole].begin.items()}
        named = lambda name: next(begin[ours] + name[len(ours) :] for ours in sorted(begin, key=len, reverse=True) if name.startswith(ours))
        weights = {named(name): x for name, x in tensors(kind).items()} | {name + "x.weight": np.zeros((2, 2), "<f4") for name in (*WHOLES[whole].others, *more)}
        write_original(self.folder, kind, weights)
        path = self.folder / "config.json"
        path.write_text(json.dumps({"model_type": whole, "architectures": [WHOLES[whole].name], "vision_config": {"depth": 2}, "text_config": json.loads(path.read_text())} | outside))
        return self.folder

    def test_the_language_part_of_every_whole(self):
        inside = {"qwen3_5": "qwen3_5_text", "qwen3_vl": "qwen3_vl_text", "minicpmv4_7": "qwen3_5_text", "minicpm_ocr": "qwen3_5_text", "lfm2_vl": "lfm2", "lfm3_vl": "lfm3", "mistral3": "ministral3"}
        self.assertEqual(set(inside), set(WHOLES))
        for whole, kind in inside.items():
            with self.subTest(whole=whole):
                found = read_model(self.write(whole, kind))
                self.assertIn("language part only", found.notes[0])
                scores = next_scores(found, TOKENS, 1)
                alone = read_model(write_original(self.folder, kind))
                self.assertEqual(found.config, alone.config)
                np.testing.assert_array_equal(scores, next_scores(alone, TOKENS, 1))
                self.assertRaisesRegex(Refused, "does not have", read_model, self.write(whole, kind, more=("another_part.",)))
                self.assertRaisesRegex(Refused, "another_size", read_model, self.write(whole, kind, another_size=3))

    def test_a_setting_that_stands_outside_once_more(self):
        """Xiaomi-OCR-0 writes the base of its rotation beside text_config too, where it stands in rope_parameters."""
        base = OWN["qwen3_5_text"]["rope_parameters"]["rope_theta"]
        found = read_model(self.write("qwen3_5", "qwen3_5_text", rope_theta=base))
        self.assertEqual(found.config.theta, base)
        self.assertRaisesRegex(Refused, "rope_theta", read_model, self.write("qwen3_5", "qwen3_5_text", rope_theta=2 * base))

    def test_qwen_names_a_decoder_alone_as_a_part(self):
        weights = tensors("qwen3_5_text")
        plain = next_scores(read_model(write_original(self.folder, "qwen3_5_text", weights)), TOKENS, 1)
        named = {k.replace("model.", "model.language_model.", 1): x for k, x in weights.items()} | {"mtp.x.weight": np.zeros((2, 2), "<f4"), "model.visual.x.weight": np.zeros((2, 2), "<f4")}
        np.testing.assert_array_equal(next_scores(read_model(write_original(self.folder, "qwen3_5_text", named)), TOKENS, 1), plain)
        self.assertRaisesRegex(Refused, "has one such weight", read_model, write_original(self.folder, "qwen3_5_text", weights | {"model.language_model.norm.weight": weights["model.norm.weight"]}))


class Scales(Folder):
    def test_every_matrix_has_a_number_of_weights_for_a_scale(self):
        for kind in TYPES:
            original = read_model(write_original(self.folder, kind), 256)
            for word in ("fit", "row", "mixed", "spread", "128", "32"):
                with self.subTest(kind=kind, word=word):
                    scales = blocks.by_matrix(word, None, original.config)
                    for name, w in original.weights.items():
                        if name.rpartition(".")[2] not in KEPT + FINE:
                            check_width(w.shape[1], weights_per_scale(scales, name))
                    if word == "spread":  # one scale a row alone in everything that reads the hidden state
                        self.assertEqual({role for role, n in scales.items() if n}, {"o", "down", "head", "embed"})

    def test_which_models_can_be_spread(self):
        found = {kind for kind in TYPES if not spread.fits(read_settings(write_original(self.folder, kind))[2])}
        self.assertEqual(set(TYPES) - found, {"olmo2", "olmo3", "nanbeige", "lfm3"})


class TheOutputMatrix(Folder):
    def scheme(self, kind, *words, tied=False, **changes):
        folder = self.folder / f"{len(list(self.folder.iterdir()))}"
        folder.mkdir()
        weights = tensors(kind)
        if tied:
            del weights["lm_head.weight"]
        with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
            code, told = run_model(write_original(folder, kind, weights, **{"tie_word_embeddings": tied, **changes}), folder / "new.litertlm", "--bits", "4", "--context", "256", *words)
        self.assertEqual(code, 0, told)
        file = File(folder / "new.litertlm")
        line = compare_with_original(file, folder, 2)
        self.assertTrue(line.passed, line.sentence)
        (head,), (lookup,) = stored_by_place(file.decoder, "decode")[LAYERS, 4 + ("--spread" in words and tied)], tables(file)
        self.assertEqual(head.identity == lookup.identity, tied)
        return head.bits, lookup.bits

    def test_qwen_keeps_8_bits_there(self):
        for tied in (False, True):
            for words, wanted in (
                ((), (8, 8)),
                (("--rounding", "text"), (8, 8)),
                (("--rounding", "text", "--spread", "--scales", "row"), (8, 8)),
                (("--rounding", "text", "--output-bits", "4"), (4, 4)),
                (("--output-bits", "4", "--table", "4"), (4, 4)),
            ):
                with self.subTest(tied=tied, words=words):
                    self.assertEqual(self.scheme("qwen3_5_text", *words, tied=tied), wanted)
        self.assertEqual(self.scheme("qwen3_5_text", "--rounding", "text", "--table", "4"), (8, 4))
        self.assertRaisesRegex(Unusable, "nothing to say here", self.scheme, "qwen3_5_text", "--output-scales", "64")
        self.assertRaisesRegex(Unusable, "is also its output matrix", self.scheme, "qwen3_5_text", "--rounding", "text", "--table", "4", tied=True)

    def test_the_others_do_not(self):
        for kind in ("lfm2", "qwen3"):
            self.assertEqual(self.scheme(kind, "--rounding", "text", "--spread"), (4, 4))
            self.assertEqual(self.scheme(kind, "--output-bits", "8", tied=True), (8, 8))
        self.assertEqual(self.scheme("lfm2", tie_word_embeddings=None, tie_embedding=False), (4, 8))


def coarse(steps):
    """Rounds as `half` does, but to `steps` numbers between 0.5 and 1. Numbers of 16 bits have 1,024."""

    def rounded(x):
        if x.dtype.kind != "f":
            return x
        parts, power = np.frexp(x)
        return np.ldexp(np.round(parts * 2 * steps) / (2 * steps), power)

    return rounded


class RoundingThatGrows(Folder):
    """Behind 20 layers with a convolution the states of LFM2.5-2.6B are off by a tenth in 16 bits, in every graph, when each layer adds as much
    as the token table gives. A small model gets there with numbers that are rougher."""

    def proof(self, kind, layers=16):
        config = read_settings(write_original(self.folder, kind), 256)[2]
        config = replace(config, prefill_input="tokens", decode_input="tokens", layers=layers, conv_layers=tuple(i for i in range(layers) if i % 4 != 2))
        sizes = {k: (1, *s) if len(s) == 1 else (1, s[0] * s[1]) if k.endswith(".filter") else s for k, s in shapes(config).items()}
        return prove_graph(write_graph(config, without_precision(forms.choose(config, kind, 4)[0]), [32]), config, Weights(sizes, None))

    def test_layers_that_add_little(self):
        for kind, steps in (("lfm2", 64), ("qwen3_5_text", 128)):
            with self.subTest(kind=kind), mock.patch.object(simulate, "half", coarse(steps)), mock.patch.object(padded, "half", coarse(steps)):
                with mock.patch.object(Weights, "quiet", lambda weights, config: weights):
                    self.assertRaisesRegex(Refused, "in 16 bits, difference", self.proof, kind)
                self.assertLess(self.proof(kind), 1e-11)

    def test_a_result_that_16_bits_lose(self):
        """Next to 64 numbers of 16 bits have steps of a sixteenth: little is left of what a layer adds. One layer of each kind adds enough to show that."""
        real = Call.linear

        def lost(self, x, name, *more):
            y = real(self, x, name, *more)
            if name.endswith(end):
                far = self.g.constant([64.0], [1])
                y = self.g.subtract(self.g.add(y, far), far)
            return y

        for kind, end in (("lfm2", ".o"), ("lfm2", ".down"), ("qwen3_5_text", ".o"), ("qwen3_5_text", ".down")):
            with self.subTest(kind=kind, matrix=end), mock.patch.object(Call, "linear", lost):
                self.assertRaisesRegex(Refused, "in 16 bits, difference", self.proof, kind, 4)


class States(Folder):
    def test_a_window_over_slots_that_hold_later_tokens(self):
        """The check asks for the last slot of a long cache with a short text in front of it. The measure then has the tokens in other slots."""
        original = read_model(write_original(self.folder, "lfm3"), 256)
        positions = [*range(23), 200]
        there = scores(original, positions, positions, 256)
        here = scores(original, positions, list(range(24)), 24, stand=np.array(positions))
        self.assertTrue(np.isfinite(here).all())
        np.testing.assert_allclose(here, there, atol=1e-5)

    def test_the_runtime_is_told_about_every_state(self):
        for kind, states in (("lfm2", {0: "c", 2: "c", 3: "c"}), ("lfm3", {0: "c", 3: "c"}), ("qwen3_5_text", {0: "cr", 1: "cr", 2: "cr"}), ("qwen3", {})):
            with self.subTest(kind=kind):
                new = self.folder / f"{kind}.litertlm"
                code, told = run_model(write_original(self.folder, kind), new, "--bits", "8", "--context", "256")
                self.assertEqual(code, 0, told)
                c = Container(new)
                self.assertEqual(oldest_runtime(c, "0.0.1"), "0.21.0" if kind == "lfm3" else "0.20.0")
                notes = ExecutorMetadata.FromString(bytes(c.data(next(s for s in c.sections if s.kind == "ExecutorMetadataProto")))).llm_executor_metadata
                self.assertEqual(notes.max_history_size, 0 if states else 256)
                wanted = {f"kv_cache_{part}_{i}": StateBuffer.TYPE_LINEAR_ATTENTION for i, parts in states.items() for part in parts}
                found = {x.prefill_input_name: x.type for x in notes.state_buffers}
                self.assertEqual({k: v for k, v in found.items() if v == StateBuffer.TYPE_LINEAR_ATTENTION}, wanted)
                self.assertEqual(len(found), len(wanted) + 2 * (LAYERS - len(states)))

    def test_the_first_runtime_whose_gpu_takes_the_file(self):
        """A GPU takes a convolution over 7 tokens as one operator since 0.21.0. A CPU runs the body, so there an older one will do."""
        folder, new = write_original(self.folder, "lfm3"), self.folder / "new.litertlm"
        asked = ("--bits", "8", "--context", "256", "--runtime", "0.20.1")
        self.assertRaisesRegex(Unusable, "need LiteRT-LM 0.21.0 or later, not 0.20.1.*over 7 tokens", run_model, folder, new, *asked)
        self.assertFalse(new.exists())
        report = self.folder / "report.json"
        self.assertEqual(run_model(folder, new, *asked, "--path", "cpu", "--json", report)[0], 0)
        self.assertEqual(oldest_runtime(Container(new), "0.0.1"), "0.20.0")
        self.assertEqual(json.loads(report.read_text())["meant_for"], {"path": "cpu", "runtime": "0.20.1", "oldest_runtime": "0.20.0"})


if __name__ == "__main__":
    unittest.main()
