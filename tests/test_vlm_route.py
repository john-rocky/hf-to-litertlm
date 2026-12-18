"""Automatic Qwen3.5 task selection, including explicit text builds."""
import datetime
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35vl_work"))
import convert
import vlm_route
from build_qwen35vl_bundle import JINJA, M_PRE, M_SUF, THINK, U_PRE, U_SUF, session_templates


class SessionTemplates(unittest.TestCase):
    header = M_PRE.removesuffix(THINK)
    closed = THINK.rstrip("\n")

    def template(self, generation, history):
        before, delimiter, gen = JINJA.partition("{%- if add_generation_prompt %}")
        return before.replace(M_PRE, self.header + history) + delimiter + gen.replace(M_PRE, self.header + generation)

    def test_plain_and_two_newline_forms_still_match(self):
        for suffix in ("", THINK):
            with self.subTest(suffix=suffix):
                wrappers = session_templates(self.template(suffix, suffix))
                self.assertEqual(wrappers["user"], (U_PRE, U_SUF))
                self.assertEqual(wrappers["model"], (self.header + suffix, M_SUF))

    def test_closed_block_keeps_exact_generation_spacing(self):
        for n in (0, 1, 2, 4):
            with self.subTest(newlines=n):
                generation = self.closed + "\n" * n
                wrappers = session_templates(self.template(generation, THINK))
                self.assertEqual(wrappers["model"], (self.header + generation, M_SUF))
        wrappers = session_templates(self.template(self.closed + "\n", ""))
        self.assertEqual(wrappers["model"], (self.header + self.closed + "\n", M_SUF))

    def test_turns_without_a_trailing_newline_match(self):
        end = U_SUF.rstrip("\n")
        for block in ("<think></think>", self.closed):
            with self.subTest(block=block):
                wrappers = session_templates(self.template(block, block).replace(U_SUF, end))
                self.assertEqual(wrappers["user"], (U_PRE, end))
                self.assertEqual(wrappers["model"], (self.header + block, end))
                self.assertEqual(wrappers["system"][1], end)

    def test_mixed_turn_ends_are_refused(self):
        before, _, after = self.template(THINK, THINK).rpartition(U_SUF)  # the system turn of the content-parts branch
        template = before + U_SUF.rstrip("\n") + after
        with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
            session_templates(template)

    def test_inline_block_must_match_the_history(self):
        inline = "<think></think>"
        for generation, history in ((THINK, inline), (inline, THINK), (inline, ""), ("", inline)):
            with self.subTest(generation=generation, history=history):
                with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
                    session_templates(self.template(generation, history))

    def test_turns_without_a_newline_need_the_same_block_in_history(self):
        template = self.template(THINK, "").replace(U_SUF, U_SUF.rstrip("\n"))
        with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
            session_templates(template)

    def test_newline_only_before_a_later_turn_is_refused(self):
        inline = "<think></think>"
        for end, block in ((U_SUF.rstrip("\n"), THINK), (U_SUF.rstrip("\n"), inline), (U_SUF, inline)):
            for late in ("not loop.last", "not loop.last and loop.nextitem.content != messages[0].content"):
                with self.subTest(end=end, block=block, late=late):
                    template = self.template(block, block).replace(U_SUF, end)
                    marker = "{% elif message.role == 'model' or message.role == 'assistant' %}" + end
                    self.assertIn(marker, template)
                    session_templates(template)
                    template = template.replace(marker, marker + "{% if " + late + " %}{{ '\\n' }}{% endif %}")
                    with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
                        session_templates(template)

    def test_other_assistant_content_is_refused_in_both_places(self):
        for bad in ("<think>\n", "<think>\nReasoning\n</think>\n", self.closed + "\nExtra", "extra"):
            for generation, history in ((bad, THINK), (THINK, bad)):
                with self.subTest(generation=generation, history=history):
                    with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
                        session_templates(self.template(generation, history))


class VlmRoute(unittest.TestCase):
    def test_image_config_candidates(self):
        for family, vision, expected in [
            ("qwen3_5", {"depth": 12}, True),
            ("qwen3_5", {}, False),
            ("qwen3_5_text", None, False),
            ("other", {"depth": 12}, False),
        ]:
            with self.subTest(family=family, vision=vision):
                self.assertEqual(vlm_route.supports({"model_type": family, "vision_config": vision}), expected)

    def test_unflagged_command_refuses_weight_only_before_fetch(self):
        revision = "a" * 40
        info = SimpleNamespace(sha=revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename="model.safetensors")], gated=False,
                               pipeline_tag="image-text-to-text")
        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", "test/qwen", "--revision", revision, "--recipe", "int8-wo", "--out", out]
            cfg = {"model_type": "qwen3_5", "vision_config": {"depth": 12}}
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", return_value=json.dumps(cfg)) as metadata, \
                    patch("huggingface_hub.HfApi.parse_safetensors_file_metadata",
                          return_value=SimpleNamespace(tensors={"model.visual.pos_embed.weight": None})), \
                    patch.object(convert, "download_source") as download, self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, 2)
            metadata.assert_called_once_with("test/qwen", "config.json", revision)
            download.assert_not_called()
            report = json.loads((Path(out) / "convert_report.json").read_text())
            self.assertEqual(report["refusal"]["reason"], "vlm_recipe")


class DecoderRecipe(unittest.TestCase):
    def reach(self, family, recipe):
        """Run the route up to its choice of source files: the refusal's text, or None when the recipe passed."""
        def refuse(report, reason, detail, action):
            raise RuntimeError(f"{reason}: {detail}; {action}")

        class Reached(Exception):
            pass

        cv = SimpleNamespace(refuse=refuse, pick_source_files=unittest.mock.Mock(side_effect=Reached))
        with tempfile.TemporaryDirectory() as out:
            try:
                vlm_route.run(cv, SimpleNamespace(recipe=recipe), {"revision": "a" * 40, "decisions": {}},
                              SimpleNamespace(siblings=[]), None, Path(out),
                              {"model_type": family, "vision_config": {"depth": 12}})
            except Reached:
                return None
            except RuntimeError as e:
                return str(e)

    def test_int4_is_for_the_qwen_route_only(self):
        self.assertIsNone(self.reach("qwen3_5", "int8"))
        self.assertIsNone(self.reach("qwen3_5", "int4"))
        self.assertIsNone(self.reach("granite_docling", "int8"))
        self.assertIn("vlm_recipe", self.reach("granite_docling", "int4"))
        self.assertIn("use --recipe int8 or int4", self.reach("qwen3_5", "gpu"))


class PinnedWeightDispatch(unittest.TestCase):
    revision = "a" * 40
    shard = "model-00001-of-00001.safetensors"
    index = "model.safetensors.index.json"
    text_key = "model.language_model.embed_tokens.weight"
    image_key = "model.visual.patch_embed.proj.weight"

    def entry(self, files, metadata, *, options=(), headers=None, image=False, code=0):
        info = SimpleNamespace(sha=self.revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename=name) for name in files], gated=False)
        cfg = {"model_type": "qwen3_5", "vision_config": {"depth": 12}}
        documents = {"config.json": cfg, **metadata}

        def read(repo, filename, revision):
            self.assertEqual((repo, revision), ("test/qwen", self.revision))
            return json.dumps(documents[filename])

        def read_tensors(repo, filename, revision):
            return SimpleNamespace(tensors=headers[filename])

        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", "test/qwen", "--revision", "moving-branch", "--out", out, "--check", *options]
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", side_effect=read) as read_file, \
                    patch("huggingface_hub.HfApi.parse_safetensors_file_metadata",
                          side_effect=read_tensors) as read_header, \
                    patch.object(convert, "download_source") as download, \
                    patch.object(vlm_route, "run", return_value=0) as image_run, self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, code)
            self.assertEqual(image_run.called, image)
            self.assertEqual([c.args[1] for c in read_file.call_args_list], list(documents))
            self.assertCountEqual(read_header.call_args_list,
                                  [unittest.mock.call("test/qwen", f, revision=self.revision) for f in headers or {}])
            download.assert_not_called()
            return json.loads((Path(out) / "convert_report.json").read_text())

    def indexed(self, keys, **kwargs):
        return self.entry([self.index, self.shard], {self.index: {"weight_map": dict.fromkeys(keys, self.shard)}},
                          **kwargs)

    def test_auto_index_with_vision_selects_image(self):
        other_shard = "model-other.safetensors"
        text_shard = "model-text.safetensors"
        headers = {self.shard: {self.image_key, "model.visual.norm.weight"},
                   other_shard: {"visual.pos_embed.weight"}}
        weight_map = {key: shard for shard, keys in headers.items() for key in keys}
        weight_map[self.text_key] = text_shard
        self.entry([self.index, *headers, text_shard], {self.index: {"weight_map": weight_map}},
                   headers=headers, image=True)

    def test_stale_vision_index_stops_before_dispatch(self):
        # Even a real vision tensor cannot vouch for another key assigned to its shard.
        for actual_keys in ([self.text_key], [self.text_key, "visual.norm.weight"]):
            with self.subTest(actual_keys=actual_keys):
                report = self.indexed([*actual_keys, self.image_key], headers={self.shard: actual_keys}, code=2)
                failure = report["failure"]
                self.assertEqual(failure["stage"], "fetch")
                self.assertIn("inconsistent checkpoint", failure["line"])
                self.assertIn(self.shard, failure["line"])
                self.assertIn(self.image_key, failure["line"])

    def test_auto_index_without_vision_reports_text(self):
        report = self.indexed([self.text_key, "model.language_model.visualization.weight"])
        self.assertEqual(report["status"], "accepted")
        self.assertIn("no vision tensors", report["decisions"]["task_reason"])
        self.assertEqual(report["decisions"]["task"], "text")

    def test_forced_vlm_without_vision_refuses(self):
        report = self.indexed([self.text_key], options=["--task", "vlm"], code=2)
        self.assertIn("no vision tensors", report["refusal"]["detail"])

    def test_invalid_index_stops_before_dispatch(self):
        report = self.entry([self.index, self.shard], {self.index: {}}, code=2)
        self.assertIn("weight_map", report["failure"]["line"])

    def test_single_file_header_decides_route(self):
        for keys, image in [([self.text_key, self.image_key], True), ([self.text_key], False)]:
            with self.subTest(image=image):
                self.entry(["model.safetensors"], {}, headers={"model.safetensors": keys}, image=image)

    def test_forced_text_skips_weight_inspection(self):
        report = self.entry([self.index, self.shard], {}, options=["--task", "text"])
        self.assertEqual(report["status"], "accepted")
