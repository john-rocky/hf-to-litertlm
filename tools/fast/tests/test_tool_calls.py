"""How the model writes the call of a tool, read from its chat template, and what the file says about it.

    python -m unittest tests.test_tool_calls        or        python tests/test_tool_calls.py"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import chat_template, metadata, tool_calls  # noqa: E402
from fast.check_template import check_template  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.read_hf import read_settings  # noqa: E402
from test_original import run_model, write_original  # noqa: E402

JSON = """{{ '\\n<tool_call>\\n{"name": "' + f.name + '", "arguments": ' }}{{ f.arguments | tojson }}{{ '}\\n</tool_call>' }}"""
FUNCTION = """{{ '\\n<tool_call>\\n<function=' + f.name + '>\\n' }}{% for k, v in f.arguments | items %}{{ '<parameter=' + k + '>\\n' }}{{ v if v is string else v | tojson }}{{ '\\n</parameter>\\n' }}{% endfor %}{{ '</function>\\n</tool_call>' }}"""
KEYS = """{% if loop.first %}{{ '<x|calls>\\n' }}{% endif %}{{ '<x|call>' + f.name + '\\n' }}{% for k, v in f.arguments | items %}{{ '<x|key>' + k + '</x|key>\\n<x|value>' }}{{ v if v is string else v | tojson }}{{ '</x|value>\\n' }}{% endfor %}{{ '</x|call>\\n' }}{% if loop.last %}{{ '</x|calls>' }}{% endif %}"""
QUOTED = """{{ '<function name="' + f.name + '">' }}{% for k, v in f.arguments | items %}{{ '<param name="' + k + '">' }}{{ v if v is string else v | tojson }}{{ '</param>' }}{% endfor %}{{ '</function>' }}"""
UNTIL_ASKED = """{% set last = namespace(user=-1) %}{% for x in messages %}{% if x.role == 'user' %}{% set last.user = loop.index0 %}{% endif %}{% endfor %}{% if m.reasoning_content and loop.index0 > last.user %}{{ '<think>\\n' + m.reasoning_content + '\\n</think>\\n' }}{% else %}{{ '<think></think>' }}{% endif %}"""
ALWAYS = """{% if m.reasoning_content %}{{ '<think>\\n' + m.reasoning_content + '\\n</think>\\n' }}{% else %}{{ '<think></think>' }}{% endif %}"""
NEVER = "{{ '<think></think>' }}"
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

    def test_calls_that_the_runtime_reads_in_its_own_way(self):
        """MiniCPM5 puts a value with a line break into CDATA. The runtime knows that for the type minicpm5, but it takes two calls for one."""
        letters = QUOTED.replace("v if v is string", "('<![CDATA[' + v + ']]>' if '\\n' in v else v) if v is string")
        for call, form in ((letters, tool_calls.MINICPM5), (QUOTED, tool_calls.MINICPM5), (FUNCTION, None), ("", None)):
            self.assertIs(chat_template.Chat(template(call), {}, "minicpm5").calls, form)
        two = '<function name="a"><param name="x">1</param><param name="y"><![CDATA[<b>\n]]></param></function> and <function name="b"><param name="x">2</param></function>'
        self.assertEqual(tool_calls.read_minicpm5("So: " + two), [("a", {"x": "2", "y": "<b>\n"})])
        self.assertEqual(tool_calls.read_minicpm5("no call"), [])
        for text in "a <functional> part, then " + two, *(two.replace("<function ", f"<function{space}", 1) for space in "\u00a0\v"):  # the first "<function" has to be the call
            self.assertEqual(tool_calls.read_minicpm5(text), [])
        self.assertEqual(tool_calls.read_minicpm5('<function name="a"><param name="x"><![CDATA[1</param>2]]></param>'), [("a", {"x": "<![CDATA[1"})])
        self.assertEqual(tool_calls.read_minicpm5('<function name="a"><param name="x"><![CDATA[1]]>\n</param>'), [("a", {"x": "<![CDATA[1]]>\n"})])

    def test_calls_that_a_qwen_type_reads(self):
        """All between the two marks has to be JSON there, with these two names and an object."""
        form = chat_template.Chat(template(JSON), {}, "qwen3").calls
        self.assertEqual(form, chat_template.Chat(template(JSON), {}).calls)
        for inside, found in (('{"name": "a", "arguments": {"x": 1}}', [("a", {"x": 1})]), ('[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]', [("a", {}), ("b", {})]),
                              ('so: {"name": "a", "arguments": {}}', None), ('{"name": "a", "parameters": {}}', None), ('{"name": "a", "arguments": "{}"}', None)):
            self.assertEqual(tool_calls.read_json(form, f"<tool_call>{inside}</tool_call>"), found)
        narrow = template(JSON.replace('": "', '":"').replace('", "arg', '","arg').replace('": \'', '":\''))  # no spaces: the pattern of the type without a name does not know that
        self.assertEqual((chat_template.Chat(narrow, {}).calls, chat_template.Chat(narrow, {}, "qwen3").calls), (None, tool_calls.QWEN))

    def test_a_tool_in_one_way_of_thinking(self):
        """A template can offer tools only where the model does not think. Those prompts are looked at, and no others."""
        only = "{% if enable_thinking is not defined or enable_thinking %}{% set tools = none %}{% endif %}"
        chat = chat_template.Chat(only + template(JSON, end="{{ '<|start|>assistant\\n' + ('<think></think>' if enable_thinking is defined and not enable_thinking else '') }}"), {})
        self.assertEqual({what.rpartition(", ")[2] for what, *_ in chat.tool_cases()}, {"thinking off"})
        self.assertEqual(chat_template.Chat("{% set tools = none %}" + template(JSON), {}).tool_cases(), [])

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

    def test_an_answer_that_is_read_again_without_its_thoughts(self):
        """Granite 4.2 and Qwen3 write the thoughts in front of a call until the next question comes. The runtime takes them out when the answer is whole."""
        loop = [chat_template.USER, tool_calls.call(tool_calls.FIRST) | chat_template.A_THOUGHT, tool_calls.RESULT, chat_template.ASSISTANT | chat_template.A_THOUGHT]
        write = lambda chat, talk: chat_template.render(chat.template, chat_template.parts(talk), tools=[tool_calls.TOOL], add_generation_prompt=False)
        opened, closed = "{{ '<|start|>assistant\\n<think>\\n' }}", "{{ '<|start|>assistant\\n' }}"
        for name, thoughts, end, forgets in (("kept until the next question", UNTIL_ASKED, opened, True), ("the prompt opens nothing", UNTIL_ASKED, closed, True), ("always kept", ALWAYS, opened, False), ("never kept", NEVER, opened, False)):
            with self.subTest(name):
                chat = chat_template.Chat(template(FUNCTION, thoughts=thoughts, end=end), {})
                self.assertIsNotNone(chat.calls)
                self.assertEqual((chat.forgets, chat.stops), (forgets, None))
                self.assertTrue(write(chat, loop).startswith(write(chat, loop[:2])))
                self.assertEqual(chat_template.A_THOUGHT["reasoning_content"] in write(chat, loop), name == "always kept")
                self.assertIsNone(chat.difference(chat.tool_cases()))
                with patch.object(chat_template.Chat, "stops_when_read_again", return_value=None), patch.object(chat_template.Chat, "stops_where", return_value=None):
                    before = chat_template.Chat(template(FUNCTION, thoughts=thoughts, end=end), {})
                self.assertEqual(write(before, loop).startswith(write(before, loop[:2])), not forgets)

    def test_marks_that_only_the_last_answers_have(self):
        """Qwen3.5 has a template of this kind: marks in front of the answers since the last question, also without thoughts. To leave the thoughts out does not help here, so the user is told."""
        chat = chat_template.Chat(template(FUNCTION, thoughts=UNTIL_ASKED.replace("m.reasoning_content and ", "").replace("+ m.reasoning_content +", "+ (m.reasoning_content or '') +").replace("{{ '<think></think>' }}", ""), end="{{ '<|start|>assistant\\n<think>\\n' }}"), {})
        self.assertIsNotNone(chat.calls)
        self.assertEqual((chat.forgets, chat.stops), (False, "the answer of a tool, when the answer is read again"))
        self.assertIsNone(chat.difference(chat.tool_cases()))

    def test_talks_without_thoughts_stay_as_they_are(self):
        """A template can tell an answer without thoughts from one with empty ones. The lines that leave thoughts out must not turn the one into the other."""
        opened, mark = "{{ '<|start|>assistant\\n<think>\\n' }}", "{% if m.reasoning_content is defined and not m.reasoning_content %}[empty]{% endif %}"
        chat = chat_template.Chat(template(FUNCTION, thoughts=UNTIL_ASKED + mark, end=opened), {})
        self.assertTrue(chat.forgets)
        self.assertIsNone(chat.difference() or chat.difference(chat.tool_cases()))
        with patch.object(chat_template, "FORGET", chat_template.FORGET.replace(" and message.reasoning_content else", " else")):
            refused = chat_template.Chat(template(FUNCTION, thoughts=UNTIL_ASKED + mark, end=opened), {})
            self.assertNotIn("set thoughts =", refused.template)
            self.assertIsNone(refused.difference() or refused.difference(refused.tool_cases()))
            self.assertFalse(refused.forgets)

    def test_a_talk_that_the_template_declines(self):
        """It takes the thoughts of one answer only. Such a talk is left out, and the others are still written."""
        one = "{% if messages | selectattr('reasoning_content') | list | length > 1 %}{{ raise_exception('the thoughts of one answer only') }}{% endif %}"
        chat = chat_template.Chat(one + template(FUNCTION, thoughts=ALWAYS, end="{{ '<|start|>assistant\\n<think>\\n' }}"), {})
        self.assertEqual((chat.forgets, chat.stops), (False, None))
        self.assertEqual([what for what, *_ in chat.thought_cases()], ["the answer of a tool, with thoughts"])

    def test_ways_to_ask(self):
        """Where a model thinks unless told not to, the talks in which nothing is said about it are looked at as well."""
        end = "{{{{ '<|start|>assistant\\n' + ('<think>\\n' if enable_thinking | default({}) else '<think></think>') }}}}"
        for unsaid, modes in (("true", [{"enable_thinking": True}, {}]), ("false", [{"enable_thinking": True}])):
            chat = chat_template.Chat(template(FUNCTION, thoughts=UNTIL_ASKED, end=end.format(unsaid)), {})
            self.assertEqual((chat.modes(), len(chat.thought_cases())), (modes, 2 * len(modes)))
        self.assertEqual(chat_template.Chat(template(FUNCTION, thoughts=UNTIL_ASKED), {}).modes(), [{}])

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
        from fast.check_file import File as ModelFile

        (self.folder / "chat_template.jinja").write_text(template(JSON))
        path = self.folder / "out.litertlm"
        with (patch("fast.model.check_template", return_value=("different prompts with tools", False, None)),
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

    def test_the_name_of_the_type(self):
        """Beside the name of a family the runtime takes no pattern: it reads JSON between the marks that the type names."""
        for kind in metadata.TYPES[:3]:
            meta = metadata.LlmMetadata.FromString(metadata.describe(self.folder, self.config, template(JSON), kind)[0][0][2])
            self.assertEqual((meta.llm_model_type.WhichOneof("model_type"), meta.supports_function_calling), (kind, True))
            self.assertEqual(meta.HasField("tool_call_config"), kind == "generic_model")
            if kind != "generic_model":
                named = getattr(meta.llm_model_type, kind)
                self.assertEqual((named.code_fence_start, named.code_fence_end), ("<tool_call>", "</tool_call>"))
        for call, kind in ((FUNCTION, "qwen3"), (JSON.replace("arguments", "parameters", 1), "qwen3"), (JSON, "minicpm5")):  # with these the calls would be lost
            with self.assertRaisesRegex(Refused, f"--type {kind} is not for this model"):
                metadata.describe(self.folder, self.config, template(call), kind)
        self.assertEqual(metadata.describe(self.folder, self.config, "{# tools #}" + chat_template.read(self.folder), "qwen3")[1], [])  # a word alone offers none
        sections, notes, _ = metadata.describe(self.folder, self.config, template(QUOTED), "minicpm5")
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertTrue(meta.llm_model_type.HasField("minicpm5") and meta.supports_function_calling and not meta.HasField("tool_call_config"))
        self.assertIn(metadata.ONE_CALL, notes)
        with self.assertRaisesRegex(Refused, "--type qwen3 is the name of another family: config.json calls this model llama"):
            run_model(self.folder, self.folder / "no.litertlm", "--bits", 8, "--type", "qwen3")

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_a_named_type_is_asked_for_every_prompt(self):
        """With such a type the runtime takes calls out of an answer, declared or not. So one other prompt refuses it: one that does not show the tool,
        one that only the switch for the thoughts brings, and one with thoughts. `none is iterable` is true in the runtime alone."""
        ask = lambda text, kind="qwen3": check_template(self.folder, self.config, text, metadata.describe(self.folder, self.config, text, kind)[2], kind)
        sentence, same, other = ask(template(JSON))
        self.assertEqual((same, other), (True, None))
        self.assertIn("and 9 more with a tool", sentence)
        other = "{% if none is iterable %}{{ 'another' }}{% endif %}"
        shown_once = template(JSON, thoughts="").replace("{% if tools %}", "{% if tools and messages | length == 1 %}").replace("{{ m.content }}", "{{ m.content }}{% if m.role == 'tool' %}" + other + "{% endif %}")
        switched_off = "{% if tools and enable_thinking is defined and not enable_thinking %}" + other + "{% endif %}" + template(JSON)
        for text in shown_once, switched_off:
            with self.subTest(text=text):
                self.assertFalse(ask(text, "generic_model")[1])
        for text in shown_once, switched_off, template(JSON, thoughts=ALWAYS + "{% if m.reasoning_content %}" + other + "{% endif %}"):
            with self.assertRaisesRegex(Refused, "--type qwen3 is not for this model: the runtime writes its prompts with a tool in another way"):
                ask(text)
        self.assertEqual(ask(template(QUOTED), "minicpm5")[1:], (True, None))
        with patch("fast.check_template.importlib.util.find_spec", return_value=None), self.assertRaisesRegex(Unusable, "--type qwen3 needs LiteRT-LM"):
            ask(template(JSON))

    def test_what_the_file_says(self):
        opened = "{{ '<|start|>assistant\\n<think>\\n' }}"
        self.assertIn(metadata.FORGOTTEN, self.about(template(FUNCTION, thoughts=UNTIL_ASKED, end=opened))[2])
        sections, meta, notes, _ = self.about(template(FUNCTION))
        self.assertNotIn(metadata.FORGOTTEN, notes)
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

    def test_tool_result_must_reach_the_next_prompt(self):
        body = template(JSON).replace("{{ m.content }}", "{% if m.role != 'tool' %}{{ m.content }}{% else %}clear{% endif %}")
        _, meta, _, chat = self.about(body)
        self.assertIsNone(chat.calls)
        self.assertFalse(meta.supports_function_calling or meta.HasField("tool_call_config"))

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_the_runtime_is_asked_with_a_tool_as_well(self):
        for call, more in ((JSON, 9), (KEYS, 9), (PYTHON, 3)):  # all three settings of the thinking switch
            sentence, same, other = check_template(self.folder, self.config, template(call), self.about(template(call))[3])
            self.assertEqual((same, other), (True, None))
            self.assertIn(f"and {more} more with a tool", sentence)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_the_runtime_writes_only_the_thoughts_in_another_way(self):
        """`none is iterable` is true in the runtime. Where a user can turn thinking off, the calls stay in the file and a note says when to do so."""
        from test_original import run_model
        from fast.check_file import File as ModelFile

        thoughts = ALWAYS + "{% if m.reasoning_content and none is iterable %}{{ 'another' }}{% endif %}"
        for n, end in enumerate(("{{ '<|start|>assistant\\n' + ('<think>\\n' if enable_thinking | default(true) else '<think></think>') }}", "{{ '<|start|>assistant\\n<think>\\n' }}")):
            (self.folder / "chat_template.jinja").write_text(template(JSON, thoughts=thoughts, end=end))
            code, told = run_model(self.folder, self.folder / f"out{n}.litertlm", "--bits", 8, "--threads", 2, "--context", 256, "--no-test")
            self.assertEqual(code, 0, told)
            meta = metadata.LlmMetadata.FromString(next(v for (k, _), v in ModelFile(next(self.folder.glob(f"out{n}*.litertlm"))).others().items() if k == "LlmMetadataProto").tobytes())
            self.assertEqual((meta.supports_function_calling, meta.HasField("tool_call_config")), (n == 0,) * 2)
            self.assertIn(metadata.OTHER_THOUGHTS.format("the answer of a tool, with thoughts") if n == 0 else metadata.NO_TOOLS, told)


if __name__ == "__main__":
    unittest.main()
