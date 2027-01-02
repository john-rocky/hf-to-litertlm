"""A second save must keep the same decoder, weights and picture settings."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fast import check_checkpoint, check_rounding, hf_config, pictures, qwen_eye, read_hf
from fast.errors import Refused, Unusable
from tests import makers, moon_model, saved_v5, test_classic, three_checkpoints, vision_decoders
from tests import test_granite, test_internvl_pictures, test_minicpm_pictures, test_qwen2_vl
from tests.test_original import Folder


def published(folder, source):
    kind = json.loads((source / "config.json").read_text())["model_type"]
    if kind in three_checkpoints.FOLDERS:
        three_checkpoints.headers(folder, kind)
        if kind == three_checkpoints.VL:
            name = "preprocessor_config.json"
            (folder / name).write_bytes((source / name).read_bytes())
    elif kind in ("kimi_vl", "deepseek_v2"):
        moon_model.headers(folder, kind)
    elif kind in ("gpt2", "gpt_neox", "phi"):
        test_classic.sparse(folder, source)
    else:
        vision_decoders.sparse(folder, source.name)


def weights(model):
    def layout(w):
        return w.shape, getattr(w, "name", None), getattr(w, "offset", None)

    return (model.kind, model.config, model.weights["head"] is model.weights["embed"],
            {k: layout(v) for k, v in model.weights.items()}, {k: layout(v.weight) for k, v in model.vectors.items()})


def results(folder, *, headers=True):
    settings, whole, config = read_hf.read_settings(folder)
    if not headers:
        return config
    first = read_hf.read_model(folder, config.cache)
    other = check_checkpoint.original(folder, config.cache)
    found, extra, passes, groups, tied = check_rounding._original(folder)
    eye = None
    if whole:
        media = pictures.Pictures(folder)
        args = Namespace(automatic_cells=True, picture_cells=(256,), picture_forms=frozenset(), picture_bits=8)
        positioned = media.configure(settings, config, args)
        eye = media.config, positioned
    return weights(first), weights(other), set(found), extra, passes, groups, tied, eye


class Saved(unittest.TestCase):
    def test_published(self):
        for name, source in makers.folders().items():
            with self.subTest(model=name), TemporaryDirectory() as temp:
                folder = Path(temp)
                published(folder, source)
                # One Falcon variant supplies only its configuration.
                headers = (source / "tensors.json").read_text() != "{}"
                expected = results(folder, headers=headers)
                saved_v5.save(folder)
                self.assertEqual(results(folder, headers=headers), expected)


class Settings(Folder):
    def write(self, c):
        (self.folder / "config.json").write_text(json.dumps(c))

    def test_granite(self):
        for plain, experts in ((True, 4), (False, 0), (False, 4)):
            with self.subTest(plain=plain, experts=experts):
                c, _ = test_granite.checkpoint(self.folder, experts, plain)
                self.write(dict(c, rope_theta=25000))
                expected = results(self.folder)
                saved_v5.save(self.folder)
                self.assertEqual(results(self.folder), expected)
        for rope in (dict(rope_theta=20000), dict(rope_type="linear"), dict(factor=2), dict(rope_theta=False)):
            with self.subTest(rope=rope), self.assertRaises(Refused):
                hf_config.to_config(c | dict(rope_parameters=rope))

    def test_last_logit(self):
        c, _ = test_granite.checkpoint(self.folder, 4)
        self.assertEqual(hf_config.to_config(c), hf_config.to_config(dict(c, logits_to_keep=1)))
        for n in (True, 2):
            with self.assertRaisesRegex(Refused, "logits_to_keep"):
                hf_config.to_config(dict(c, logits_to_keep=n))

    def test_ernie(self):
        c, _ = three_checkpoints.small(self.folder, three_checkpoints.ERNIE)
        expected = results(self.folder)
        c["multi_token_pred_lambda"] = 1.
        c["auto_map"] = dict(AutoConfig="configuration_ernie4_5_moe.Ernie4_5_MoeConfig",
                             AutoModel="modeling_ernie4_5_moe.Ernie4_5_Model",
                             AutoModelForCausalLM="modeling_ernie4_5_moe.Ernie4_5_MoeForCausalLM")
        self.write(c)
        self.assertEqual(results(self.folder), expected)
        c["auto_map"]["AutoModel"] = "other.Model"
        self.write(c)
        for reader in (read_hf.read_model, check_checkpoint.original):
            with self.assertRaisesRegex(Refused, "auto_map"):
                reader(self.folder, 256)

    def test_tied_flag(self):
        three_checkpoints.small(self.folder, three_checkpoints.VL)
        c = read_hf.read_json(self.folder, "config.json")
        c["text_config"]["tie_word_embeddings"] = True
        self.write(c)
        for reader in (read_hf.read_model, check_checkpoint.original):
            model = reader(self.folder, 256)
            self.assertIsNot(model.weights["head"], model.weights["embed"])
        c["text_config"]["tie_word_embeddings"] = 1
        self.write(c)
        for reader in (read_hf.read_model, check_checkpoint.original):
            with self.assertRaisesRegex(Refused, "tie_word_embeddings"):
                reader(self.folder, 256)

    def test_qwen_sections(self):
        for kind in test_qwen2_vl.KINDS:
            expected, _, _ = test_qwen2_vl.small(self.folder, kind, True)
            c = read_hf.read_json(self.folder, "config.json")
            text = c["text_config"]
            text["rope_scaling"]["type"] = "mrope"
            self.write(c)
            saved_v5.save(self.folder)
            with self.subTest(kind=kind):
                decoder = read_hf.read_model(self.folder).config
                self.assertEqual(qwen_eye.settings(self.folder, decoder, 30, 8), expected)

    def test_merged_qwen(self):
        expected, _, _ = test_qwen2_vl.small(self.folder, "qwen2_5_vl", True)
        c = read_hf.read_json(self.folder, "config.json")
        text = c["text_config"]
        text["rope_parameters"] = dict(text["rope_scaling"], rope_theta=text["rope_theta"])
        self.write(c)
        decoder = read_hf.read_model(self.folder).config
        self.assertEqual(qwen_eye.settings(self.folder, decoder, 30, 8), expected)
        for change in (dict(rope_theta=25), dict(mrope_section=[3, 3, 2]), dict(type="yarn")):
            self.write(c | dict(text_config=text | dict(rope_parameters=text["rope_parameters"] | change)))
            with self.assertRaises(Refused):
                read_hf.read_settings(self.folder)

    def test_vision_defaults(self):
        for kind, width, inner in (("qwen2_vl", 1280, 5120), ("qwen2_5_vl", 3584, 3420)):
            with self.subTest(kind=kind):
                self.write(dict(model_type=kind, vision_config={}, image_token_id=1))
                (self.folder / "preprocessor_config.json").write_text(json.dumps(test_qwen2_vl.IMAGE))
                decoder = Namespace(hidden=3584, head_dim=128, vocab=10)
                eye = qwen_eye.settings(self.folder, decoder, 30, 8)
                self.assertEqual((eye.hidden, eye.inner, eye.layers, eye.heads, eye.patch), (width, inner, 32, 16, 14))

    def test_shared_image_processor(self):
        image = test_qwen2_vl.IMAGE
        scale = qwen_eye.pixel_scale(image, 14, "qwen2_vl")
        self.assertEqual(qwen_eye.pixel_scale(dict(image, processor_class="Qwen2_5_VLProcessor"), 14, "qwen2_vl"), scale)
        with self.assertRaisesRegex(Refused, "processor_class"):
            qwen_eye.pixel_scale(dict(image, processor_class="Other"), 14, "qwen2_vl")

    def test_internvl(self):
        test_internvl_pictures.checkpoint(self.folder, False, "qwen2")
        c = read_hf.read_json(self.folder, "config.json")
        c["text_config"]["rope_theta"] = 70000
        self.write(c)
        image = dict(image_processor_type="GotOcr2ImageProcessorFast", max_patches=9)
        (self.folder / "preprocessor_config.json").write_text(json.dumps(image))
        expected = results(self.folder)
        saved_v5.save(self.folder)
        self.assertEqual(results(self.folder), expected)
        c = read_hf.read_json(self.folder, "config.json")
        text = c["text_config"]
        with self.assertRaises(Unusable):
            read_hf.read_settings(self.folder, text["max_position_embeddings"] + 4)
        for change in (dict(factor=.5), dict(alpha=4), dict(rope_type="linear")):
            self.write(c | dict(text_config=text | dict(rope_parameters=text["rope_parameters"] | change)))
            with self.assertRaises(Refused):
                read_hf.read_settings(self.folder)

    def test_internvl_processor(self):
        test_internvl_pictures.checkpoint(self.folder, False)
        expected = test_internvl_pictures.settings(self.folder)
        saved_v5.save(self.folder)
        self.assertEqual(test_internvl_pictures.settings(self.folder), expected)
        path = self.folder / "processor_config.json"
        spec = json.loads(path.read_text())
        for key, bad in dict(image_processor_type="Other", do_normalize=False, resample=1).items():
            path.write_text(json.dumps(spec | dict(image_processor=spec["image_processor"] | {key: bad})))
            with self.assertRaisesRegex(Refused, key):
                test_internvl_pictures.settings(self.folder)

    def test_internvl_experts(self):
        from fast.hf_rotation import dynamic_ntk
        from fast.wholes import intern_decoder

        text = dict(model_type="qwen3_moe", max_position_embeddings=512,
                    rope_parameters=dict(rope_theta=70000., rope_type="dynamic", factor=2.))
        outer = dict(model_type="internvl", text_config=text)
        plain = intern_decoder(outer)["text_config"]
        self.assertEqual(dynamic_ntk(plain)["rope_theta"], 70000.)
        with self.assertRaisesRegex(Refused, "rope_theta"):
            dynamic_ntk(intern_decoder(dict(outer, text_config=dict(text, rope_theta=10000.)))["text_config"])

    def test_prefixed_vision(self):
        test_internvl_pictures.checkpoint(self.folder, True)
        expected = test_internvl_pictures.settings(self.folder)
        c = read_hf.read_json(self.folder, "config.json")
        code = dict(AutoConfig="owner/repo--configuration_intern_vit.InternVisionConfig",
                    AutoModel="owner/repo--modeling_intern_vit.InternVisionModel")
        c["vision_config"]["auto_map"] = code
        self.write(c)
        self.assertEqual(test_internvl_pictures.settings(self.folder), expected)
        code["AutoModel"] = "owner/repo--other.Model"
        self.write(c)
        with self.assertRaisesRegex(Refused, "auto_map"):
            test_internvl_pictures.settings(self.folder)

    def test_merger(self):
        for kind in (test_minicpm_pictures.V, test_minicpm_pictures.OCR):
            with self.subTest(kind=kind):
                test_minicpm_pictures.checkpoint(self.folder, kind)
                expected = test_minicpm_pictures.settings(self.folder)
                saved_v5.save(self.folder)
                self.assertEqual(test_minicpm_pictures.settings(self.folder), expected)
                c = read_hf.read_json(self.folder, "config.json")
                for key, value in dict(patch_size=5, merger_times=2, merge_kernel_size=[1, 2]).items():
                    self.write(c | {key: value})
                    with self.assertRaises(Refused):
                        test_minicpm_pictures.settings(self.folder)
