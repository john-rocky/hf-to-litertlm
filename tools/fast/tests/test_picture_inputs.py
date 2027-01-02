"""Picture options, processor settings and the last token of a page."""
from argparse import ArgumentParser, ArgumentTypeError
import json

from fast import model, pictures, read_hf
from fast.errors import Refused, Unusable
from tests import ocr_model
from tests.test_minicpm_pictures import checkpoint, settings
from tests.test_original import Folder, run_model
from tests.test_pictures import png


class Inputs(Folder):
    def test_draft_copies_picture_graphs(self):
        from fast.drafting import draft_form

        with self.assertRaisesRegex(ArgumentTypeError, "model --pictures --form picture_mask.in_scores before draft"):
            draft_form("picture_mask.in_scores")

    def configured(self, *words):
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        a = parser.parse_args(["model", str(self.folder), "out.litertlm", "--bits", "8", "--pictures", *words])
        pictures.choose(a)
        text, _, decoder = read_hf.read_settings(self.folder, a.context or 256)
        if a.default_cells and text["model_type"] == pictures.ocr.TEXT:
            a.picture_cells = (256,)
        eye = pictures.Pictures(self.folder)
        eye.configure(text, decoder, a)
        return eye

    def test_optional_slices(self):
        from tests.test_minicpm_pictures import SOURCES, V

        for name in ("config.json", "preprocessor_config.json"):
            (self.folder/name).write_bytes((SOURCES[V]/name).read_bytes())
        args = "--picture-grid", "3x2", "--picture-cells", "4,64", "--context", "496"
        eye = self.configured(*args, "--picture-default", "4")
        # Six slices, a 2x2 or 10x7 overview, two marks per view and two row breaks.
        self.assertEqual(eye.usual, 6*4)
        self.assertEqual(eye.info["max_tokens"], 6*64 + 10*7 + 7*2 + 2)
        self.assertIn("470 of 496 tokens", "\n".join(eye.words()))
        with self.assertRaisesRegex(Unusable, "--context 512"):
            self.configured(*args)

    def test_short_deepseek_context(self):
        ocr_model.checkpoint(self.folder, size=1024)
        eye = self.configured("--picture-cells", "256", "--context", "300")
        # Sixteen rows of sixteen cells and a newline, then the view separator.
        self.assertEqual(eye.info["max_tokens"], 16*(16+1)+1)
        self.assertIn("One page needs 273 tokens. Increase --context from 300", "\n".join(eye.words()))

    def test_past_replies(self):
        checkpoint(self.folder)
        with self.assertRaisesRegex(Refused, "Leave out --past author"):
            run_model(self.folder, self.folder / "past.litertlm", "--pictures", "--bits", 8, "--threads", 1, "--context", 256, "--past", "author")

    def test_document_options(self):
        for kind in ("UnlimitedOCR", "UnlimitedSVG", "DeepseekOCR"):
            ocr_model.checkpoint(self.folder, size=128, name=kind)
            for option, value in (("--picture-grid", "2x3"), ("--picture-mode", "16x"), ("--picture-default", "1")):
                with self.subTest(kind=kind, option=option), self.assertRaisesRegex(Unusable, option):
                    self.configured(option, value)
            self.assertEqual(self.configured("--picture-default", "256").config.cells, 256)

    def test_kimi_padding_advice(self):
        from tests.moon_model import published

        published(self.folder, "kimi_vl")
        # Kimi counts full 14-pixel patches before padding to 28-pixel cells.
        # 900 square has 64**2 patches and pads to 33x33. Even 1093 square
        # has 78**2 patches, over the 4096 limit for a 40x40 grid.
        for grid, pixels in (("32x32", 896), ("33x33", 924), ("40x40", 1120)):
            eye = self.configured("--picture-grid", grid, "--context", "4096")
            words = "\n".join(eye.words())
            self.assertIn(f"stretches the picture to {pixels} by {pixels}", words)
            self.assertEqual("prepare_picture" in words, grid != "40x40")

    def test_one_minicpm_view(self):
        for kind in ("minicpmv4_7", "minicpm_ocr"):
            checkpoint(self.folder, kind)
            # With no slices the processor sends the original view alone.
            self.assertEqual(self.configured().config.grid, ())
            with self.subTest(kind=kind), self.assertRaisesRegex(Refused, "Omit --picture-grid for one view"):
                self.configured("--picture-grid", "1x1")

    def test_picture_help(self):
        parser = ArgumentParser()
        pictures.options(parser)
        help_text = " ".join(parser.format_help().split())
        for word in ("2 to 9 fixed slices", "64 cells at 16x or 256 at 4x", "Unlimited-SVG", "LightOn OCR"):
            self.assertIn(word, help_text)
        self.assertIn("MiniCPM-V 4.7 and MiniCPM-OCR 1.0", help_text)
        self.assertIn("omit --picture-grid for one view", help_text)

    def test_form_advice(self):
        for make in (ocr_model.checkpoint, checkpoint):
            make(self.folder)
            for name in ("picture_table.cpu", "picture_tiles.small", "picture_tiles.tiny", "picture_numbers.half_accum"):
                with self.assertRaisesRegex(Unusable, f"Omit --form {name}"):
                    self.configured("--form", name)

    def test_document_delimiter(self):
        from fast.metadata import LlmMetadata

        model = LlmMetadata().llm_model_type.generic_model
        model.image_enabled = True
        model.image_tensor_height, model.image_tensor_width = size = (960, 640)
        model.image_token_regex = r"<\|image_pad\|>"
        model.delimiter_regex = "(" + model.image_token_regex + ")"
        pictures.check_page(model, size)
        with self.assertRaisesRegex(Refused, "page size"):
            pictures.check_page(model, size[::-1])
        for delimiter in ("(", model.image_token_regex, "(<image>)"):
            model.delimiter_regex = delimiter
            with self.assertRaisesRegex(Refused, "image marks"):
                pictures.check_page(model, size)
        model.delimiter_regex = "(" + model.image_token_regex + r"|\n)"
        with self.assertRaisesRegex(Refused, "image marks"):
            pictures.check_page(model, size)
        model.delimiter_regex = "(" + model.image_token_regex + ")"
        model.image_token_regex = ".*"
        with self.assertRaisesRegex(Refused, "image marks"):
            pictures.check_page(model, size)

    def test_forms_in_the_report(self):
        args = ["--form", "picture_rotation.shared", "--form", "picture_mask.in_scores",
                "--form", "picture_norm.mean_first", "--form", "picture_parts.many", "--why"]
        for make in (ocr_model.checkpoint, checkpoint):
            make(self.folder)
            extra = ["--picture-grid", "2x2", "--picture-cells", "4"] if make == checkpoint else []
            eye = self.configured(*args, *extra)
            self.assertEqual(eye.info["forms"], ["picture_norm.mean_first", "picture_parts.many"])
            said = "\n".join(eye.words())
            for name in ("picture_rotation.shared", "picture_mask.in_scores"):
                self.assertIn(name + " does not apply", said)
            with self.assertRaisesRegex(Refused, "Omit --form picture_numbers.half"):
                self.configured("--form", "picture_numbers.half")

    def test_minicpm_image_settings(self):
        checkpoint(self.folder)
        path = self.folder/"processor_config.json"
        path.write_text(json.dumps(dict(image_processor=dict(use_image_id=False))))
        self.assertFalse(settings(self.folder).image_ids)
        for key, value in [("image_mean", [.3]*3), ("do_rescale", False), ("rescale_factor", 1.)]:
            path.write_text(json.dumps(dict(image_processor={key: value})))
            with self.assertRaisesRegex(Refused, key):
                settings(self.folder)
        path.unlink()
        (self.folder/"preprocessor_config.json").unlink()
        self.assertTrue(settings(self.folder).image_ids)

    def test_resize_settings(self):
        for make in (ocr_model.checkpoint, checkpoint):
            make(self.folder)
            for name, value in (("do_center_crop", True), ("resample", 0), ("do_resize", False), ("do_convert_rgb", False)):
                path = self.folder/"processor_config.json"
                for spec in ({name: value}, {"image_processor": {name: value}}):
                    path.write_text(json.dumps(spec))
                    with self.subTest(field=name, spec=spec), self.assertRaisesRegex(Refused, name):
                        self.configured()
            path.write_text(json.dumps(dict(image_processor=dict(do_center_crop=False, resample=3))))
            self.configured()

    def test_pixel_limits(self):
        from fast import qwen_eye
        from tests.test_qwen_pictures import IMAGE

        for key in ("processor_config.json", "preprocessor_config.json"):
            path = self.folder/key
            for change, error in (({}, None), (dict(min_pixels=0, max_pixels=1024), None),
                                  (dict(size=dict(longest_edge=-1)), "longest_edge"),
                                  (dict(size=dict(shortest_edge=42, longest_edge=20)), "shortest_edge"),
                                  (dict(min_pixels=42, max_pixels=20), "min_pixels"),
                                  (dict(max_pixels=0), "max_pixels")):
                image = IMAGE | change
                path.write_text(json.dumps(image if key.startswith("pre") else dict(image_processor=image)))
                if error:
                    with self.assertRaisesRegex(Refused, error):
                        qwen_eye.processor(self.folder, 8)
                else:
                    qwen_eye.processor(self.folder, 8)
            path.unlink()

    def test_bad_epsilon(self):
        checkpoint(self.folder)
        path = self.folder/"config.json"
        config = json.loads(path.read_text())
        config["vision_config"]["layer_norm_eps"] = -1
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(Refused, "positive.*layer_norm_eps") as error:
            settings(self.folder)
        self.assertNotIn("Pixtral", str(error.exception))

    def test_document_image_settings(self):
        ocr_model.checkpoint(self.folder, size=128)
        for spec, why in ((None, "object"), ({"image_processor": []}, "image_processor"),
                          ({"image_processor": {"image_std": [.2]*3}}, "image_std"),
                          ({"do_rescale": False}, "do_rescale"), ({"rescale_factor": .1}, "rescale_factor")):
            (self.folder/"processor_config.json").write_text(json.dumps(spec))
            with self.subTest(spec=spec), self.assertRaisesRegex(Refused, why):
                self.configured()

    def test_image_without_a_question(self):
        import litert_lm as lm

        ocr_model.checkpoint(self.folder, size=128)
        path = self.folder/"page.litertlm"
        code, log = run_model(self.folder, path, "--pictures", "--bits", 8, "--threads", 1, "--context", 256)
        self.assertEqual(code, 0, log)
        image = png(self.folder/"page.png", 128, 128)
        cpu = lm.Backend.CPU(thread_count=1)
        with lm.Engine(str(path), backend=cpu, vision_backend=cpu, max_num_images=1, cache_dir=str(self.folder)) as engine:
            for parts in ([image], [image, dict(type="text", text="   ")]):
                with engine.create_conversation() as talk:
                    message = dict(role="user", content=parts)
                    self.assertEqual(talk.render_message_to_string(message), "<|image_pad|>\n")
                    talk.send_message(message, max_output_tokens=1)
