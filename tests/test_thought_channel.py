"""The packaged template decides the channel. Exercise the real metadata pack and echo verdict."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from google.protobuf import text_format
from litert_lm_builder import LitertLmFileBuilder
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_bundle
import convert

PAIRS = [
    ("<think>", "</think>"), ("<analysis>", "</analysis>"), ("<thought>", "</thought>"),
    ("[thought]", "[/thought]"), ("[reasoning]", "[/reasoning]"),
    ("<reasoning>", "</reasoning>"), ("[THINK]", "[/THINK]"), ("<|thinking|>", "<|/thinking|>"),
]


class PackChannel(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bundle = root / "model.litertlm"
        self.report = {"decisions": {}}

    def pack(self, template, existing=None):
        md = template if isinstance(template, LlmMetadata) else LlmMetadata(jinja_prompt_template=template)
        if existing:
            md.channels.add(**existing)
        path = self.bundle.with_suffix(".pbtext")
        path.write_text(text_format.MessageToString(md))
        with self.bundle.open("wb") as f:
            LitertLmFileBuilder().add_llm_metadata(str(path)).build(f)

    def test_prefilled_channel(self):
        for start, end in PAIRS:
            with self.subTest(start=start):
                # Only runtime content parts and a generation prompt take this branch.
                self.pack("Earlier " + end + "{% if add_generation_prompt and "
                          "messages[0].content[0].type == 'text' %}assistant" + start + " \n\t{% endif %}")
                convert.ensure_thought_channel(self.bundle, self.report)
                channel, = convert.packed_llm_metadata(self.bundle).channels
                self.assertEqual((channel.channel_name, channel.start, channel.end, channel.is_reasoning_channel),
                                 ("thought", start, end, True))
                self.assertIn(end, self.report["decisions"]["thought_channel"]["reason"])

    def test_role_affixes_use_the_runtimes_selected_template(self):
        metadata = LlmMetadata()
        metadata.prompt_templates.model.prefix = "<analysis>"
        metadata.prompt_templates.model.suffix = "</analysis>"
        for render, declared in [("user Hello assistant <analysis>\n", True), ("user Hello model", False)]:
            with self.subTest(render=render), patch("litert_lm.Engine") as engine:
                self.pack(metadata)
                chat = engine.return_value.__enter__.return_value.create_conversation.return_value
                renderer = chat.__enter__.return_value.render_message_to_string
                renderer.return_value = render
                convert.ensure_thought_channel(self.bundle, self.report)
                renderer.assert_called_once_with({"role": "user", "content": "Hello"})
                self.assertEqual(bool(convert.packed_llm_metadata(self.bundle).channels), declared)

    def test_no_change(self):
        for template, existing in [
            ("history <analysis>x</analysis>{% if add_generation_prompt %}assistant{% endif %}", None),
            ("{% if add_generation_prompt %}<analysis>{% endif %}", None),
            ("</thought>{% if add_generation_prompt %}<thought>more{% endif %}", None),
            ("{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}"
             "{% if add_generation_prompt %}<|im_start|>assistant{% endif %}"
             "{% if add_reasoning_prompt %}<|im_start|>reasoning{% endif %}", None),
            ("</think><think>", dict(channel_name="thought", start="<think>", end="</think>")),
            ("</analysis><analysis>", dict(channel_name="tools", start="[tool]", end="[/tool]")),
        ]:
            with self.subTest(template=template):
                self.pack(template, existing)
                before = self.bundle.read_bytes()
                convert.ensure_thought_channel(self.bundle, self.report)
                self.assertEqual(self.bundle.read_bytes(), before)
                self.assertNotIn("thought_channel", self.report["decisions"])


class EchoChannel(unittest.TestCase):
    def check(self, stdout):
        with patch.object(check_bundle, "resolve_cli", return_value="litert-lm"), \
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout, "")):
            return check_bundle.check("model.litertlm")

    def test_only_final_answer_counts(self):
        for start, end in PAIRS + [("[custom.name] ", " [/custom.name]")]:
            for space in ("", " ", "\n"):
                with self.subTest(start=start, space=space):
                    prefix = start + space + "line 1\npineapple" + space + end
                    self.assertFalse(self.check(prefix + "pear")["pass"])
                    self.assertEqual(self.check(prefix + "pear")["answer_head"], "pear")
                    self.assertTrue(self.check(prefix + "pineapple")["pass"])

    def test_bare_closer_fails_even_after_a_closed_block(self):
        for start, end in PAIRS:
            with self.subTest(end=end):
                result = self.check(f"{start}closed{end}pineapple{end}pear")
                self.assertFalse(result["pass"])
                self.assertIn(f"FAIL generate: reasoning reached the answer (bare {end}) -> next: "
                              "check the bundle's channel declaration first", result["failure"]["line"])

    def test_unclosed_block_has_no_answer(self):
        for start, _ in PAIRS:
            with self.subTest(start=start):
                self.assertFalse(self.check(start + "pineapple")["pass"])


if __name__ == "__main__":
    unittest.main()
