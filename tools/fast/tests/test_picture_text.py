"""Text paths in Docling, OneVision and PaddleOCR."""
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from fast import text_inputs
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_rounding import _original, compare_with_original
from fast.errors import Refused
from fast.find_model import Source
from fast.read_hf import read_head, read_model, read_settings
from fast.wholes import OWN_CODE
from test_original import BASE, OWN, Folder, run_model, shapes, write_original

GRANITE, LLAVA, PADDLE = "granite_docling", "llava_onevision2_5", "paddleocr_vl"
TYPES = {
    GRANITE: ("GraniteDoclingForConditionalGeneration", "granite_docling_text", "model.text_model.", "model.vision_model."),
    LLAVA: ("LlavaOnevision2_5ForConditionalGeneration", "qwen3_5_text", "model.language_model.", "model.visual."),
    PADDLE: ("PaddleOCRVLForConditionalGeneration", "paddleocr_vl_text", "model.", "visual."),
}
TOKENS = [3 + (i * i * 7 + 3 * i + 5) % 118 for i in range(65)]


def small(kind):
    name, decoder, prefix, vision = TYPES[kind]
    text = BASE | OWN[decoder] | dict(model_type=decoder, pad_token_id=0, bos_token_id=1, max_position_embeddings=256)
    config = dict(model_type=kind, architectures=[name], image_token_id=127, tie_word_embeddings=kind == GRANITE)
    if kind in OWN_CODE:
        config["auto_map"] = OWN_CODE[kind].copy()
        config.update(video_token_id=126, vision_start_token_id=125, vision_end_token_id=124)
    visual = dict(hidden_size=64, intermediate_size=96, num_attention_heads=2, image_size=32, patch_size=8, num_hidden_layers=1)
    sizes = shapes(decoder)
    if kind == GRANITE:
        visual.update(out_hidden_size=64, deepstack_visual_indexes=[])
        config.update(density_router_threshold=0.4, density_router_loss_weight=0.1, pad_token_id=0)
        text.update(embedding_multiplier=12, logits_scaling=8, residual_multiplier=0.22, attention_multiplier=1/128,
                    tie_word_embeddings=True, num_mtp_layers=3, rope_theta=None, rms_norm_eps=1e-5,
                    rope_parameters=dict(rope_type="default", rope_theta=10_000_000))
    if kind == LLAVA:
        visual.update(out_hidden_size=64, spatial_merge_size=2)
        text.update(head_dim=32, partial_rotary_factor=0.25, full_attention_interval=4,
                    rope_parameters=dict(rope_type="default", rope_theta=10_000_000, partial_rotary_factor=0.25,
                                         mrope_interleaved=True, mrope_section=[1, 2, 1]))
        for key, shape in sizes.items():
            if ".self_attn." in key:
                sizes[key] = (shape[0], 2 * shape[1]) if ".o_proj." in key else (2 * shape[0], *shape[1:])
    if kind == PADDLE:
        text.update(num_attention_heads=8, rms_norm_eps=1e-5, rope_theta=500_000, rope_is_neox_style=True,
                    use_3d_rope=True, compression_ratio=1.0, weight_share_add_bias=True, sliding_window=None,
                    rope_scaling=dict(rope_type="default", type="default", mrope_section=[2, 3, 3]))
        for i in range(4):
            sizes[f"model.layers.{i}.self_attn.q_proj.weight"] = (128, 64)
            sizes[f"model.layers.{i}.self_attn.o_proj.weight"] = (64, 128)
        config = text | config
    else:
        config["text_config"] = text
    config["vision_config"] = visual
    rng = np.random.default_rng(44)
    weights = {}
    for key, shape in sizes.items():
        gain = "norm.weight" in key and (kind != LLAVA or "linear_attn" in key)
        weights[key.replace("model.", prefix, 1)] = rng.normal(float(gain), 0.055, shape).astype("<f4")
    for other in (vision, *{GRANITE: ("mtp.",), LLAVA: (), PADDLE: ("mlp_AR.",)}[kind]):
        weights[other + "unused.weight"] = np.zeros((2, 2), "<f4")
    return config, weights


def save(folder, config, weights):
    write_original(folder, "llama", weights)
    (folder / "config.json").write_text(json.dumps(config))
    return folder


# First eight logits after 65 text tokens from the three conditional generation classes.
EXPECTED = {
    GRANITE: [-0.008346166, -0.004391168, -0.007587538, -0.05546111, 0.11568743, -0.03467487, 0.008338957, 0.07263134],
    PADDLE: [0.1212135, 0.03353049, 0.20899175, 0.32404563, 0.11034935, -0.34815228, 0.9451895, -0.3426333],
    LLAVA: [-0.46388304, 0.04618322, -0.13993843, -1.051695, 1.1340516, -0.8496798, -0.15569644, 0.86516464],
}


class Pictures(Folder):
    def test_scores(self):
        for kind in TYPES:
            with self.subTest(kind=kind):
                original = read_model(save(self.folder, *small(kind)))
                np.testing.assert_allclose(next_scores(original, TOKENS, 1)[-1, :8], EXPECTED[kind], rtol=0, atol=2e-6)
                found, extra, _, _, tied = _original(self.folder)
                self.assertFalse(extra)
                self.assertFalse(tied)
                np.testing.assert_array_equal(found[None, "head"].floats(0, 4), original.weights["head"].rows(0, 4))

    def test_docling_head(self):
        config, w = small(GRANITE)
        head = w.pop("lm_head.weight")
        original = read_model(save(self.folder, config, w))
        self.assertIs(original.weights["head"], original.weights["embed"])
        self.assertTrue(_original(self.folder)[-1])
        tied = next_scores(original, TOKENS, 1)
        original = read_model(save(self.folder, config, w | {"lm_head.weight": head}))
        self.assertGreater(np.abs(tied - next_scores(original, TOKENS, 1)).max(), 0.01)
        self.assertRaisesRegex(Refused, "lm_head.weight", read_model, save(self.folder, config, w | {"lm_head.weight": head[:-1]}))

    def test_the_checker_detects_substituting_the_table_for_the_head(self):
        config, w = small(GRANITE)
        head = w.pop("lm_head.weight")
        path = self.folder / "wrong.litertlm"
        save(self.folder, config, w)
        source = Source(self.folder, "local")
        source.missing()
        table = w["model.text_model.embed_tokens.weight"]
        np.testing.assert_array_equal(read_head(source, head.shape).rows(0, 4), table[:4] * 12)
        code, message = run_model(self.folder, path, "--bits", 8, "--context", 64, "--threads", 1)
        self.assertEqual(code, 0, message)
        file = File(path)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        save(self.folder, config, w | {"lm_head.weight": head})
        np.testing.assert_array_equal(read_head(source, head.shape).rows(0, 4), head[:4] * 12)
        self.assertFalse(compare_with_original(file, self.folder, 1).passed)

    def test_spread_uses_the_two_stored_matrices(self):
        save(self.folder, *small(GRANITE))
        path = self.folder / "spread.litertlm"
        with mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
            code, message = run_model(self.folder, path, "--threads", 1, "--context", 128, "--bits", 4, "--rounding", "text", "--spread")
        self.assertEqual(code, 0, message)
        line = compare_with_original(File(path), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        self.assertFalse(line.details["table_shared"])

    def test_no_other_decoder_or_code(self):
        for kind in TYPES:
            config, w = small(kind)
            if "text_config" in config:
                bad = config | {"text_config": config["text_config"] | {"model_type": "llama"}}
                self.assertRaisesRegex(Refused, "text_config", read_model, save(self.folder, bad, w))
            bad = config | {"auto_map": {"AutoModel": "other.Model"}}
            self.assertRaisesRegex(Refused, "auto_map", read_model, save(self.folder, bad, w))
            self.assertRaisesRegex(Refused, "unknown", read_model, save(self.folder, config, w | {"model.unknown.weight": w["lm_head.weight"]}))

    def test_flat_settings(self):
        config, w = small(PADDLE)
        for key, value in (("use_bias", True), ("compression_ratio", 0.5), ("rope_is_neox_style", False),
                           ("use_3d_rope", False), ("sliding_window", 64), ("another_switch", True)):
            self.assertRaisesRegex(Refused, key, read_settings, save(self.folder, config | {key: value}, w))
        config["rope_scaling"]["mrope_section"] = [2, 3, 4]
        self.assertRaisesRegex(Refused, "mrope_section", read_settings, save(self.folder, config, w))


if __name__ == "__main__":
    unittest.main()
