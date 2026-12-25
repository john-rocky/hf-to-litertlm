"""How the model writes the call of a tool, read from its chat template, and what the file says about it.

    python -m unittest tests.test_tool_calls        or        python tests/test_tool_calls.py"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import chat_template, metadata, tool_calls  # noqa: E402
from fast.check_template import check_template  # noqa: E402
from fast.read_hf import read_settings  # noqa: E402
from test_original import write_original  # noqa: E402

JSON = """{{ '\\n<tool_call>\\n{"name": "' + f.name + '", "arguments": ' }}{{ f.arguments | tojson }}{{ '}\\n</tool_call>' }}"""
FUNCTION = """{{ '\\n<tool_call>\\n<function=' + f.name + '>\\n' }}{% for k, v in f.arguments | items %}{{ '<parameter=' + k + '>\\n' }}{{ v if v is string else v | tojson }}{{ '\\n</parameter>\\n' }}{% endfor %}{{ '</function>\\n</tool_call>' }}"""
KEYS = """{% if loop.first %}{{ '<x|calls>\\n' }}{% endif %}{{ '<x|call>' + f.name + '\\n' }}{% for k, v in f.arguments | items %}{{ '<x|key>' + k + '</x|key>\\n<x|value>' }}{{ v if v is string else v | tojson }}{{ '</x|value>\\n' }}{% endfor %}{{ '</x|call>\\n' }}{% if loop.last %}{{ '</x|calls>' }}{% endif %}"""
QUOTED = """{{ '<function name="' + f.name + '">' }}{% for k, v in f.arguments | items %}{{ '<param name="' + k + '">' }}{{ v if v is string else v | tojson }}{{ '</param>' }}{% endfor %}{{ '</function>' }}"""
PYTHON = """{{ '<calls>' + f.name + '(' }}{% for k, v in f.arguments | items %}{{ k + '=' }}{{ v | tojson }}{% endfor %}{{ ')</calls>' }}"""


def template(call, thoughts="{% if loop.last %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}", end="{{ '<|start|>assistant\\n' }}"):
    """A template whose last answer has other marks than an earlier one, as in many models."""
    return (
        "{% if tools %}{{ '<|start|>system\\n' }}{% for t in tools %}{{ t | tojson }}{% endfor %}{{ '<|end|>\\n' }}{% endif %}"
        "{% for m in messages %}{{ '<|start|>' + ('user' if m.role == 'tool' else m.role) + '\\n' }}{% if m.role == 'assistant' %}" + thoughts + "{% endif %}{{ m.content }}"
        "{% if m.tool_calls %}{% for c in m.tool_calls %}{% set f = c.function %}" + call + "{% endfor %}{% endif %}{{ '<|end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}" + end + "{% endif %}"
    )


class Calls(unittest.TestCase):
    def test_the_form_is_read_from_the_template(self):
        for name, call, start, end in (
            ("JSON", JSON, "<tool_call>", "</tool_call>"),
            ("marks around names", FUNCTION, "<tool_call>", "</tool_call>"),
            ("one mark around all calls", KEYS, "<x|calls>", "</x|calls>"),
            ("a name in quotes", QUOTED, '<function name="', "</function>"),
        ):
            with self.subTest(name):
                form = chat_template.Chat(template(call), {}).calls
                self.assertEqual((form.start, form.end), (start, end))
                self.assertEqual(form.argument == "", call == JSON)

    def test_a_form_that_no_pattern_reads_is_left_alone(self):
        letters = QUOTED.replace("v if v is string", "('<![CDATA[' + v + ']]>' if '\\n' in v else v) if v is string")
        for call in (PYTHON, letters, "", "{{ raise_exception('no calls') }}"):
            chat = chat_template.Chat(template(call), {})
            self.assertIsNone(chat.calls)
            self.assertTrue(chat.offers_tools)

    def test_a_text_stays_a_text(self):
        """A city called 7 is no number, because the tool asks for a text there."""
        form = chat_template.Chat(template(FUNCTION), {}).calls
        written = "Let me look.\n<tool_call>\n<function=get_weather>\n<parameter=city>\n7\n</parameter>\n<parameter=days>\n7\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(tool_calls.read(form, written), [("get_weather", {"city": "7", "days": 7})])
        self.assertIsNone(tool_calls.read(form, "<tool_call>get_weather</tool_call>"))

    def test_the_talk_goes_on_behind_a_call(self):
        """The last answer has empty thoughts in front, and behind it the runtime wants to go on from the same text."""
        chat = chat_template.Chat(template(JSON), {})
        self.assertIn("cut_at", chat.template)
        self.assertIsNone(chat.difference(chat.tool_cases()))
        self.assertEqual([what for what, *_ in chat.tool_cases()], ["a question with a tool", "the answer of a tool", "a question behind the answer of a tool"])
        self.assertFalse(chat.stops_behind([chat_template.USER], tool_calls.call(tool_calls.FIRST), tool_calls.RESULT))

    def test_other_marks_with_less_thinking(self):
        end = "{{ '<|start|>assistant\\n' + {'low': '<think_faster>', 'medium': '<think_fast>'}.get(reasoning_effort | default('high'), '<think>') + '\\n' }}"
        self.assertEqual(chat_template.Chat(template(JSON, end=end), {}).other_thoughts(), {"low": "</think_faster>", "medium": "</think_fast>"})
        self.assertEqual(chat_template.Chat(template(JSON), {}).other_thoughts(), {})


class File(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_original(self.folder, "llama")
        self.config = read_settings(self.folder)[2]

    def about(self, text):
        sections, notes, chat = metadata.describe(self.folder, self.config, text)
        return sections, metadata.LlmMetadata.FromString(sections[0][2]), notes, chat

    def test_retry_keeps_tools_disabled(self):
        from unittest.mock import patch
        from test_original import run_model
        from fast.check_file import File as ModelFile

        (self.folder / "chat_template.jinja").write_text(template(JSON))
        path = self.folder / "out.litertlm"
        with (patch("fast.model.check_template", return_value=("different prompts with tools", False)),
              patch("fast.model.test", side_effect=[False, True]),
              patch("fast.model.low_scores", return_value={"faults": [{"part": "decode"}]})):
            run_model(self.folder, path, "--bits", 8, "--threads", 2, "--context", 256)
        data = next(v for (k, _), v in ModelFile(path).others().items() if k == "LlmMetadataProto")
        meta = metadata.LlmMetadata.FromString(data.tobytes())
        self.assertFalse(meta.supports_function_calling or meta.HasField("tool_call_config"))

    def test_low_effort_without_thoughts(self):
        end = "{% if reasoning_effort | default('high') != 'low' %}<think_long>{% endif %}"
        _, meta, _, chat = self.about(template(JSON, thoughts="", end=end))
        self.assertEqual(meta.channels[0].end, "</think_long>")
        self.assertEqual(chat.other_thoughts(), {})

    def test_what_the_file_says(self):
        sections, meta, notes, _ = self.about(template(FUNCTION))
        self.assertTrue(meta.supports_function_calling and meta.supports_thinking and meta.channels[0].is_reasoning_channel)
        self.assertEqual(meta.tool_call_config.fence_start, "<tool_call>")
        self.assertNotIn(metadata.CALLS_ARE_TEXT, notes)
        sections, notes = metadata.without_tools(sections, notes)
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertFalse(meta.HasField("tool_call_config") or meta.supports_function_calling)
        self.assertEqual(notes[-1], metadata.NO_TOOLS)
        _, meta, notes, _ = self.about(template(PYTHON))
        self.assertFalse(meta.HasField("tool_call_config"))
        self.assertIn(metadata.CALLS_ARE_TEXT, notes)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_the_runtime_is_asked_with_a_tool_as_well(self):
        for call, more in ((JSON, 3), (KEYS, 3), (PYTHON, 1)):
            sentence, same = check_template(self.folder, self.config, template(call), self.about(template(call))[3])
            self.assertTrue(same)
            self.assertIn(f"and {more} more with a tool", sentence)


if __name__ == "__main__":
    unittest.main()
