"""An answer with a thought is read again without it, and the runtime has to go on behind it.

    python -m unittest tests.test_thought_rewind        or        python tests/test_thought_rewind.py"""
import importlib.util
import sys
import tempfile
from contextlib import nullcontext
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import chat_template, metadata, thought_rewind, check_template as checks  # noqa: E402
from fast.check_original import compare_prompts  # noqa: E402
from fast.check_template import check_template, small_model  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.read_hf import read_settings  # noqa: E402
from fast.thought_rewind import MARK  # noqa: E402
from test_original import Folder, write_original  # noqa: E402
from test_tool_calls import ALWAYS, FUNCTION, UNTIL_ASKED, template  # noqa: E402

OFF, TOOLS = chat_template.OFF, {"tools": [chat_template.TOOL]}
USER, SAID, AGAIN = chat_template.USER, chat_template.SAID, chat_template.AGAIN
CALL, CALLED, RESULT = chat_template.call(chat_template.FIRST), chat_template.CALLED, chat_template.RESULT
EMPTY = "<think>\n\n</think>\n\n"
END = "{{ '<|start|>assistant\\n' + ('<think></think>' if enable_thinking is false else '<think>\\n') }}"
ALWAYS_MARKED = template(FUNCTION, thoughts=ALWAYS, end=END)
OMIT = "{% if enable_thinking is not false %}" + ALWAYS + "{% endif %}"
SOMETIMES_MARKED = template(FUNCTION, thoughts=OMIT, end=END)
# As in Qwen 3.5: the thought, or an empty one, in front of each answer since the last question. A call without a text has no line break in front.
SINCE = """{% set last = namespace(user=-1) %}{% for x in messages %}{% if x.role == 'user' %}{% set last.user = loop.index0 %}{% endif %}{% endfor %}"""
SINCE += """{% if loop.index0 > last.user %}{{ '<think>\\n' + (m.reasoning_content or '') + '\\n</think>\\n\\n' }}{% endif %}"""
LINE = "{{ '\\n' if m.content else '' }}"
SINCE_MARKED = template(LINE + FUNCTION.replace("'\\n<tool_call>", "'<tool_call>"), thoughts=SINCE, end=END.replace("'<think></think>'", repr(EMPTY)))
# As in Qwen 3: the thought in front of each answer since the last question, and nothing in front of an answer without one.
UNTIL_ASKED_MARKED = template(FUNCTION, thoughts=UNTIL_ASKED, end=END.replace("'<think></think>'", repr(EMPTY)))
KEEPS = UNTIL_ASKED_MARKED.replace("loop.index0 > last.user", "(keep_thinking or loop.index0 > last.user)")
PART = "{% if p.type == 'text' %}{{ p.text }}{% elif p.type == 'tool_response' %}{{ p.response | tojson }}{% endif %}"
PARTS_ONLY = UNTIL_ASKED_MARKED.replace("{{ m.content }}", "{% for p in m.content %}" + PART + "{% endfor %}")
BROKEN = SOMETIMES_MARKED.replace("{{ '<|start|>' + (", "{{ ('<|begin|>' if m.reasoning_content is defined and enable_thinking is false else '<|start|>') + (")
AT_ONCE = {"nothing said, no thoughts": "{% set enable_thinking = enable_thinking | default(false) %}", "no switch, no thoughts": "{% set enable_thinking = false %}"}
ENDS_ONLY = ALWAYS_MARKED.replace("'<think></think>' if enable_thinking is false else", "'</think>' if enable_thinking is false else").replace("{{ '<think></think>' }}", "{{ '</think>' }}")
MENDED = {"always": ALWAYS_MARKED, "sometimes": SOMETIMES_MARKED, "since the last question": SINCE_MARKED, "the prompt ends a thought that nothing began": ENDS_ONLY}
LAST_ONLY = """{{ bos_token }}{% set tag = 'continue ' %}{% for m in messages %}{{ '[' + m.role + ']' }}
{%- if loop.last and m.role == 'assistant' %}<think>{{ '' if enable_thinking is false else m.reasoning_content or '' }}</think>{% endif -%}
{% set text = m.content %}{% if text.endswith(tag | trim) %}{{ text[:-8] }}{% else %}{{ text }}{% endif %}
{{- '[end]\\n' }}{% endfor -%}
{% if add_generation_prompt %}[assistant]{% if enable_thinking is false %}<think></think>{% elif prefill_think %}<think>{% endif %}{% endif %}"""


def as_it_was(author):
    with patch.object(chat_template.Chat, "take_thoughts_out", return_value=None):
        return chat_template.Chat(author, {})


def render(chat, messages, ask, **context):
    return chat_template.render(chat.template, chat_template.parts(messages), add_generation_prompt=ask, **context)


class Rewind(unittest.TestCase):
    def test_empty_thought_only_on_the_last_answer(self):
        chat = chat_template.Chat(LAST_ONLY, {"bos_token": "[start]"})
        self.assertTrue(any("empty thought before earlier answers" in note for note in metadata_notes(chat)))
        self.assertIsNone(chat.stops)
        self.assertIsNone(chat.difference())
        answer = chat_template.ASSISTANT | dict(content="Here is [assistant] in a reply.")
        for mode, system in product(chat_template.SWITCHES, ([], [chat_template.SYSTEM])):
            messages = system + [USER]
            prompt = render(chat, messages, True, **mode)
            self.assertEqual("[start]" + prompt, chat.prompt(messages, **mode))
            for reply in (answer, SAID):
                messages.append(reply)
                done = render(chat, messages, False, **mode)
                self.assertEqual(done, prompt + reply["content"] + "[end]")
                messages.append(AGAIN)
                prompt = render(chat, messages, True, **mode)
                self.assertTrue(prompt.startswith(done + "\n[user]" + AGAIN["content"]))

    def test_judging_the_last_speaker_is_still_refused(self):
        author = """Assess the last {{ messages[-1].role }}.
{% for m in messages %}{{ m.role + ' ' + m.content }}{% endfor %}Verdict: <think></think>"""
        chat = chat_template.Chat(author, {})
        self.assertIsNone(chat.kept_empty)
        self.assertRaisesRegex(Refused, "cannot keep the previous answer intact", metadata_notes, chat)

    def test_a_working_history_keeps_its_suffix_test(self):
        author = LAST_ONLY.replace("loop.last and ", "").replace("else m.reasoning_content or ''", "else ''")
        chat = chat_template.Chat(author, {})
        self.assertIn("text.endswith(tag | trim)", chat.template)
        self.assertIsNone(chat.kept_empty)
        self.assertFalse(any("empty thought before earlier answers" in note for note in metadata_notes(chat)))

    def test_the_runtime_goes_on_behind_an_answer_with_a_thought(self):
        for name, author in MENDED.items():
            with self.subTest(name):
                before, after = as_it_was(author), chat_template.Chat(author, {})
                self.assertIn("when the answer is read again", before.thinking_off_stops)
                self.assertEqual(before.thinking_on_stops, "the answer of a tool" if author == SINCE_MARKED else None)
                self.assertEqual((after.stops, after.thinking_on_stops, after.thinking_off_stops), (None, None, None))
                self.assertEqual(after.forgets, author in (SINCE_MARKED, ALWAYS_MARKED, ENDS_ONLY))
                self.assertEqual("fast_piece" in after.template, author in (SOMETIMES_MARKED, SINCE_MARKED))
                self.assertTrue(after.read_again())
                self.assertEqual(len(after.read_again()), sum(len(after.cases_read_again(x)) for x in chat_template.SWITCHES))

    def test_what_is_read_again_begins_as_the_prompt_did(self):
        for name, author in MENDED.items():
            with self.subTest(name):
                chat = chat_template.Chat(author, {})
                begun, whole = render(chat, [USER], True, **OFF), render(chat, [USER, SAID], False, **OFF)
                self.assertEqual(whole, begun + SAID["content"] + "<|end|>")
                self.assertTrue(render(chat, [USER, SAID, AGAIN], True, **OFF).startswith(whole + "\n"))

    def test_a_model_that_answers_at_once_when_nobody_asks_for_thoughts(self):
        """Then the prompt ends with an empty thought also where nothing is said about thinking, and where the template has no switch at all."""
        for (name, author), (what, front) in product(MENDED.items(), AT_ONCE.items()):
            with self.subTest(name, front=what):
                before, after = as_it_was(front + author), chat_template.Chat(front + author, {})
                if not after.can_think and author == ENDS_ONLY:  # nothing says that this mark ends a thought
                    self.assertEqual(after.at_once, [])
                    continue
                self.assertEqual(len(after.at_once), 2 if after.can_think else 3)
                self.assertIn("when the answer is read again", before.stops_where(before.at_once))
                self.assertIsNone(after.stops)
                begun = render(after, [USER], True)
                self.assertEqual(render(after, [USER, SAID], False), begun + SAID["content"] + "<|end|>")

    def test_a_loop_of_calls_from_its_first_question_to_the_next_one(self):
        """Each text of the talk begins with the text before it, with thinking on and off, whichever of the answers carry a thought."""
        plain = chat_template.ASSISTANT
        for name, author in MENDED.items():
            chat = chat_template.Chat(author, {})
            for switch in chat_template.SWITCHES:
                for calls, last in (((CALLED, CALLED), SAID), ((CALL, CALLED), SAID), ((CALLED, CALL), plain), ((CALL, CALL), SAID), ((CALLED,), plain)):
                    with self.subTest(name, switch=switch, calls=[c is CALLED for c in calls], thought=last is SAID):
                        talk, before = [USER], ""
                        for answer in (*calls, last):
                            begun = render(chat, talk, True, **switch, **TOOLS)
                            self.assertTrue(begun.startswith(before))
                            if switch == OFF and "reasoning_content" in answer:  # the prompt had an empty thought: the runtime goes back to its end
                                before = begun
                            talk = [*talk, answer]
                            whole = render(chat, talk, False, **switch, **TOOLS)
                            if "reasoning_content" in answer:
                                self.assertTrue(whole.startswith(before), (whole, before))
                                self.assertEqual(answer["reasoning_content"] in whole, author != SINCE_MARKED and switch != OFF)
                            before, talk = whole, [*talk, RESULT if answer is not last else AGAIN]
                        self.assertTrue(render(chat, talk, True, **switch, **TOOLS).startswith(before))

    def test_a_talk_without_thoughts_is_written_as_before(self):
        for name, author in MENDED.items():
            before, after = as_it_was(author), chat_template.Chat(author, {})
            self.assertIsNotNone(after.calls)
            self.assertIsNone(after.difference() or after.difference(after.tool_cases()))
            cases = before.cases(every=True) + before.tool_cases(every=True)
            if author != SINCE_MARKED:  # nothing was wrong there with thinking on
                cases += [case for case in before.thought_cases(every=True) if case[2] != OFF | TOOLS]
            for what, messages, context, _ in cases:
                for ask in (True, False):
                    with self.subTest(name, what=what, context=context, ask=ask):
                        self.assertEqual(render(before, messages, ask, **context), render(after, messages, ask, **context))

    def test_the_mark_in_the_text_of_a_user(self):
        for name, author in MENDED.items():
            with self.subTest(name):
                chat = chat_template.Chat(author, {})
                user = USER | {"content": f"{chat_template.QUESTION} {MARK}"}
                begun, whole = render(chat, [user], True, **OFF, **TOOLS), render(chat, [user, CALLED, RESULT, SAID], False, **OFF, **TOOLS)
                self.assertTrue(whole.startswith(begun))
                self.assertEqual(whole.count(MARK), 1)
                self.assertNotIn(SAID["reasoning_content"], whole)
                self.assertTrue(render(chat, [user, CALLED, RESULT, SAID, AGAIN], True, **OFF, **TOOLS).startswith(whole))

    def test_an_empty_thought_stays_in_front_of_a_call(self):
        """Qwen 3.5 takes it away with the next question. The runtime has read it by then, so the file keeps it, and shows no thought in front of a call from the start."""
        chat = chat_template.Chat(SINCE_MARKED, {})
        for switch in chat_template.SWITCHES:
            loop = render(chat, [USER, CALLED, RESULT], True, **switch, **TOOLS)
            self.assertEqual(loop, render(as_it_was(SINCE_MARKED), [USER, CALL, RESULT], True, **switch, **TOOLS))
            later = render(chat, [USER, CALLED, RESULT, SAID, AGAIN], True, **switch, **TOOLS)
            self.assertEqual(later.count(EMPTY), 1 if switch != OFF else 3)  # with thinking off: the call, the answer with a thought, and the prompt itself
        self.assertIn(metadata.FORGOTTEN, metadata_notes(chat))

    def test_a_template_that_no_way_helps_is_left_and_the_user_is_told(self):
        before, after = as_it_was(BROKEN), chat_template.Chat(BROKEN, {})
        self.assertEqual(after.template, before.template)
        self.assertEqual(after.stops, "a question, when the answer is read again")
        warning, = [note for note in metadata_notes(after) if "With thinking off" in note]
        self.assertEqual(warning.count("."), 1)
        self.assertIn("--template", warning)


def metadata_notes(chat):
    notes, meta = [], metadata.LlmMetadata()
    meta.llm_model_type.generic_model.SetInParent()
    metadata.describe_chat(chat, Mock(starts_plain_text=lambda: False), meta, notes)
    return notes


@unittest.skipUnless(importlib.util.find_spec("litert_lm"), "litert-lm is not installed")
class Runtime(Folder):
    def test_filtered_suffix_on_an_earlier_answer(self):
        config = read_settings(write_original(self.folder, "llama"))[2]
        _, _, chat = metadata.describe(self.folder, config, LAST_ONLY)
        self.assertIn("Compatible prefixes", check_template(self.folder, config, LAST_ONLY, chat)[0])

    def test_the_runtime_itself_is_asked(self):
        write_original(self.folder, "llama")
        config = read_settings(self.folder)[2]
        for name, author in (*MENDED.items(), ("broken", BROKEN)):
            with self.subTest(name):
                _, notes, chat = metadata.describe(self.folder, config, author)
                self.assertEqual(any("With thinking off" in note for note in notes), author == BROKEN)
                self.assertIn("attempted thought cases", check_template(self.folder, config, author, chat)[0])
                again = [case for x in chat_template.SWITCHES for case in chat.cases_read_again(x)]
                with small_model(self.folder, config, author) as path:
                    line = compare_prompts(path, chat.cases(), again, chat.thought)
                self.assertEqual(line.passed, author != BROKEN, line.sentence)
                self.assertEqual(line.details["stops_behind_a_thought"], chat.stops)
                self.assertIn("incompatible prefixes" if author == BROKEN else "Compatible prefixes", line.sentence)

    def test_a_text_that_the_runtime_writes_in_another_way_refuses_the_template(self):
        write_original(self.folder, "llama")
        config = read_settings(self.folder)[2]
        _, _, chat = metadata.describe(self.folder, config, ALWAYS_MARKED)
        chat.template = as_it_was(ALWAYS_MARKED).template  # what this library was asked about is no longer what the file holds
        with patch.object(chat_template.Chat, "read_again", lambda self: self.cases_read_again(OFF)):
            self.assertRaisesRegex(Refused, "incompatible prefixes", check_template, self.folder, config, ALWAYS_MARKED, chat)


PLAIN = chat_template.ASSISTANT
LITERAL = ALWAYS_MARKED.replace("{% else %}{{ '<think></think>' }}", "{% elif '<think>' not in m.content %}{{ '<think></think>' }}")
TRIMMED = SINCE_MARKED.replace("{{ m.content }}", "{{ m.content | trim }}").replace("set f = c.function", "set f = c.function | default(c)")
TRIMMED = TRIMMED.replace("if enable_thinking is false else", "if enable_thinking is not true else")
PARTS = ALWAYS_MARKED.replace("{{ m.content }}", "{{ m.content if m.content is string else m.content | join('') }}")


class Histories(unittest.TestCase):
    def test_an_open_thinking_switch_is_off(self):
        body = ALWAYS_MARKED.replace(END, "{{ '<|start|>assistant\\n' }}{% if enable_thinking is defined %}"
                                    "{{ '<think>' if enable_thinking else '<think></think>' }}{% endif %}")
        chat = chat_template.Chat(body, {})
        self.assertNotIn(chat.prompt([USER]), [chat.prompt([USER], **given) for given in chat_template.SWITCHES[1:]])
        for given in chat_template.SWITCHES:
            for talk in ([USER], [USER, PLAIN, AGAIN]):
                self.assertEqual(render(chat, talk, True, **given), chat.prompt(talk, **{"enable_thinking": False, **given}))
        self.assertTrue(chat.left_open)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_json_call_keeps_its_key_order_after_the_result(self):
        import litert_lm as lm

        body = template("<tool_call>{{ c.function | tojson }}</tool_call>", thoughts=ALWAYS, end=END)
        chat = chat_template.Chat(body, {})
        with tempfile.TemporaryDirectory() as place:
            folder = write_original(Path(place), "llama")
            with (small_model(folder, read_settings(folder)[2], body) as path,
                  lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=512, cache_dir=place) as engine):
                write = checks.prompt_writer(engine, lm)
                talk = [USER, chat_template.call({"city": "one"}, {"city": "two"})]
                whole = write(talk, TOOLS, "{% set add_generation_prompt = false %}" + chat.template)
                later = write(talk + [RESULT, RESULT], TOOLS, chat.template)
                self.assertTrue(later.startswith(whole), (whole, later))
                self.assertEqual(whole + chat.behind_mark, chat.prompt(talk, add_generation_prompt=False, **TOOLS))

    def test_refused_probes_leave_a_usable_template(self):
        for guard in ("thinking is defined", "messages[-1].role == 'user' and not add_generation_prompt"):
            chat = chat_template.Chat("{% if " + guard + " %}{{ raise_exception('unsupported') }}{% endif %}" + SOMETIMES_MARKED, {})
            notes = metadata_notes(chat)
            if "role" in guard:
                self.assertTrue(chat.stops)
                self.assertTrue(any("runtime can stop" in n for n in notes))

    def test_system_header_can_change_the_thought_mode(self):
        body = SOMETIMES_MARKED.replace("if enable_thinking is false else", "if enable_thinking is false or messages[0].role == 'system' else")
        chat = chat_template.Chat(body, {})
        self.assertIn("system message", chat.stops)
        self.assertEqual(len([n for n in metadata_notes(chat) if "runtime can stop" in n]), 1)
        self.assertNotIn("fast_piece", chat.template)
        self.assertTrue(any("system message" in n for n in metadata_notes(chat)))

    def test_switch_keeps_working_thoughts(self):
        for name in ("keep_thinking", "preserve_thinking", "clear_thinking", "truncate_thinking", "thinking_keep"):
            inverse = name.startswith(("truncate", "clear"))
            body = KEEPS.replace("keep_thinking", name + (" is false" if inverse else ""))
            chat = chat_template.Chat(body, {})
            for state in ({}, {name: False}, {name: True}):
                self.assertIsNone(chat.stops_where([state | mode for mode in chat_template.SWITCHES]))
            for mode in ({}, {"enable_thinking": True}):
                given = mode | {name: not inverse}
                for talk in ([USER, SAID], [USER, SAID, AGAIN]):
                    self.assertIn(SAID["reasoning_content"], render(chat, talk, len(talk) == 3, **given))
        default_keep = chat_template.Chat(KEEPS.replace("keep_thinking", "not truncate_thinking"), {})
        self.assertIn(SAID["reasoning_content"], render(default_keep, [USER, SAID, AGAIN], True))
        self.assertIsNone(default_keep.stops_where([{"truncate_thinking": True}]))
        self.assertIn(metadata.FORGOTTEN, metadata_notes(chat_template.Chat(ALWAYS_MARKED, {})))

    def test_headers_are_independent_of_the_day(self):
        body = SOMETIMES_MARKED.replace("'<|start|>", "strftime_now('%Y-%m-%d') + '<|start|>")
        chat = chat_template.Chat(body, {})
        self.assertNotIn("fast_piece", chat.template)
        self.assertTrue(chat.stops)
        self.assertTrue(any("runtime can stop" in n for n in metadata_notes(chat)))

    def test_strict_parts_keep_tool_calls(self):
        body = PARTS_ONLY.replace("{% for m in messages %}", "{% for m in messages %}{% if m.content is string %}{{ raise_exception('parts') }}{% endif %}")
        chat = chat_template.Chat(body, {})
        self.assertTrue(chat.as_parts)
        self.assertIsNotNone(chat.calls)
        self.assertIsNone(chat.stops)
        last = template(FUNCTION).replace("{{ m.content }}", "{% for p in m.content %}" + PART + "{% endfor %}")
        synthetic = chat_template.Chat(last, {})
        self.assertIn("dict(type='text'", synthetic.template)
        self.assertIn("dict(type='tool_response'", synthetic.template)
        self.assertIsNotNone(synthetic.calls)
        self.assertNotIn(chat_template.NEXT, render(synthetic, [USER, CALL], False, **TOOLS))
        self.assertIsNone(chat.difference(chat.tool_cases()))
        self.assertEqual(chat_template.parts([RESULT | {"content": None}])[0]["content"][0]["response"], "")

    def test_equivalent_turn_loops(self):
        for name, suffix in product(("messages", "rest", "loop_messages"), ("[0:]", " | list")):
            body = "{% set " + name + " = messages %}" + SOMETIMES_MARKED.replace("for m in messages", "for m in " + name + suffix)
            self.assertIsNone(chat_template.Chat(body, {}).stops)

    def test_local_skips_and_runtime_errors(self):
        chat = chat_template.Chat(BROKEN, {})
        again = chat.read_again()
        self.assertEqual(len(again), 14)
        excluded = chat.excluded(again)
        self.assertEqual(len(excluded), 7)
        with patch("fast.check_original.written_prompts", return_value=(([], True, None, []), None)):
            line = compare_prompts("file", [], again, chat.thought, excluded)
        self.assertTrue(line.passed)
        for word in ("skipped 7", "a question", "rendered prompts", "No thought was generated or removed"):
            self.assertIn(word, line.sentence)
        for message in ("Not enough space left in the context window", "unknown filter"):
            short = message.startswith("Not enough")
            with patch.object(checks, "prompt_writer", return_value=Mock(side_effect=RuntimeError(message))):
                stop, missed = checks.runtime_stop(None, None, again[:2], chat.thought, chat.template)
            with patch("fast.check_original.written_prompts", return_value=(([], True, stop, missed), None)):
                line = compare_prompts("file", [], again[:2], chat.thought)
            self.assertEqual(line.passed, short)
            self.assertIn("2 histories were not asked" if short else "Template error", line.sentence)

    def test_literal_think_in_a_reply(self):
        chat = chat_template.Chat(LITERAL, {})
        self.assertIsNone(chat.stops)
        answer = SAID | dict(content="Say <think>")
        self.assertTrue(render(chat, [USER, answer], False, **OFF).startswith(render(chat, [USER], True, **OFF)))

    def test_empty_channel_is_still_a_channel(self):
        chat = chat_template.Chat(SOMETIMES_MARKED, {})
        answer = PLAIN | chat_template.NO_THOUGHT | {"channels": {"thought": ""}}
        self.assertTrue(render(chat, [USER, answer], False, **OFF).startswith(render(chat, [USER], True, **OFF)))

    def test_other_switch(self):
        chat = chat_template.Chat(SOMETIMES_MARKED.replace("enable_thinking", "thinking"), {})
        self.assertFalse(chat.can_think)
        self.assertNotIn("fast_piece", chat.template)
        self.assertEqual(sum("uses thinking" in n for n in metadata_notes(chat)), 1)

    def test_thoughts_that_stay_until_the_next_question(self):
        """They are left out from the start, and the empty thought of a prompt with thinking off comes back. Also where another switch says which
        thoughts stay, and where the template takes the content as a list of parts."""
        for name, author, parts in (("plain", UNTIL_ASKED_MARKED, False), ("a switch that keeps thoughts", KEEPS, False), ("parts", PARTS_ONLY, True)):
            with self.subTest(name):
                before, after = as_it_was(author), chat_template.Chat(author, {})
                self.assertEqual((after.as_parts, after.other_switch), (parts, None))
                self.assertIn("when the answer is read again", before.thinking_off_stops)
                self.assertEqual((after.stops, after.forgets), (None, True))
                self.assertEqual(len(after.read_again()), sum(len(after.cases_read_again(x)) for x in chat_template.SWITCHES))
                self.assertIsNone(after.difference() or after.difference(after.tool_cases()))
                for talk, given in (([USER, SAID, AGAIN], {}), ([USER, CALLED, RESULT, SAID, AGAIN], TOOLS)):
                    for n in range(1, len(talk), 2):
                        begun, whole = render(after, talk[:n], True, **OFF, **given), render(after, talk[:n + 1], False, **OFF, **given)
                        self.assertTrue(whole.startswith(begun), (begun, whole))
                        self.assertTrue(render(after, talk[:n + 2], True, **OFF, **given).startswith(whole))

    def test_a_switch_that_takes_a_word(self):
        """Such a template refuses true and false there. The file gets its template all the same, with the repairs."""
        front = ("{%- if enable_thinking is defined -%}{%- set thinking_option = 'on' if enable_thinking else 'off' -%}"
                 "{%- elif thinking_option is not defined -%}{%- set thinking_option = 'on' -%}{%- endif -%}{{ 'Thinking ' + thinking_option + '.' }}")
        chat = chat_template.Chat(front + UNTIL_ASKED_MARKED, {})
        self.assertEqual((chat.other_switch, chat.stops, chat.forgets), (None, None, True))
        for given, word in ((OFF, "off"), ({"enable_thinking": True}, "on"), ({"thinking_option": "off"}, "off")):
            self.assertTrue(render(chat, [USER], True, **given).startswith(f"Thinking {word}."))

    def test_other_preservation_switch(self):
        body = "{% if preserve_thinking is false %}{{ '' }}{% endif %}" + SOMETIMES_MARKED
        chat = chat_template.Chat(body, {})
        self.assertEqual(sum("preserve_thinking=false" in n for n in metadata_notes(chat)), 1)
        given = dict(enable_thinking=False, preserve_thinking=False)
        self.assertEqual(render(chat, [USER, SAID], False, **given) + "\n", chat.prompt([USER, SAID], add_generation_prompt=False, **given))

    def test_supplied_reasoning_survives(self):
        body = ("{% for m in messages %}{% if m.role == 'assistant' %}"
                "{% if m.reasoning_content is undefined %}{{ raise_exception('required') }}{% endif %}"
                "{{ m.reasoning_content }}{% endif %}{{ m.content }}{% endfor %}")
        chat = chat_template.Chat(body, {})
        self.assertTrue(chat.wants_thoughts)
        messages = [USER, SAID]
        self.assertEqual(chat.prompt(messages), chat_template.render(body, messages, add_generation_prompt=True))

    def test_fixed_empty_thought_without_a_switch(self):
        # A template with a fixed, empty thought, no variable to turn it off or on.
        chat = chat_template.Chat("{% set enable_thinking = false %}" + SOMETIMES_MARKED, {})
        self.assertFalse(chat.can_think)
        for switch in chat_template.SWITCHES:
            self.assertTrue(render(chat, [USER, SAID], False, **switch).startswith(render(chat, [USER], True, **switch)))

    def test_call_quotes_an_assistant_header(self):
        chat = chat_template.Chat(SOMETIMES_MARKED, {})
        answer = CALLED | {"content": "Example " + chat.marks_to_keep()[0] + "text"}
        whole = render(chat, [USER, answer], False, **OFF, **TOOLS)
        self.assertTrue(whole.startswith(render(chat, [USER], True, **OFF, **TOOLS)))

    def test_next_message_is_a_real_question(self):
        chat = chat_template.Chat(TRIMMED, {})
        talk = [USER | dict(content=chat_template.NEXT)]
        self.assertTrue(render(chat, talk + [SAID], False, **OFF).startswith(render(chat, talk, True, **OFF)))

    def test_mark_made_by_a_template_without_any_thought(self):
        # Content transformations can create the mark after the JSON scan.
        body = SOMETIMES_MARKED.replace("{{ m.content }}", "{{ m.content | replace('EMPTY THOUGHT', 'empty thought') }}")
        chat = chat_template.Chat(body, {})
        self.assertNotIn(MARK, chat.template)
        user = USER | dict(content=MARK.upper())
        self.assertEqual(render(chat, [user], True, **OFF), chat.prompt([user], **OFF))

    def test_real_mark_in_split_text_is_safe(self):
        chat = chat_template.Chat(TRIMMED, {})
        for switch, text in product(chat_template.SWITCHES, (MARK, MARK * 2, "<think>literal</think>")):
            user = dict(role="user", content=[dict(type="text", text=x) for x in (text[:5], text[5:])])
            self.assertEqual(chat_template.render(chat.template, [user], add_generation_prompt=True, **switch),
                             chat.prompt([USER | dict(content=text)], **switch))

    def test_tools_and_thoughts(self):
        chat = chat_template.Chat(TRIMMED, {})
        for switch, n in product(chat_template.SWITCHES, (1, 2, 3)):
            for thoughts in product((False, True), repeat=n + 1):
                with self.subTest(switch=switch, thoughts=thoughts):
                    messages = [chat_template.SYSTEM, USER]
                    for i, thinking in enumerate(thoughts):
                        before = render(chat, messages[:-1], False, **switch, **TOOLS) if i else ""
                        prompt = render(chat, messages, True, **switch, **TOOLS)
                        self.assertTrue(prompt.startswith(before))
                        answer = chat_template.call(chat_template.FIRST, {"days": 2}) if i < n else PLAIN
                        messages.append(answer | (chat_template.A_THOUGHT if thinking else {}))
                        whole = render(chat, messages, False, **switch, **TOOLS)
                        if thinking:
                            self.assertTrue(whole.startswith(before if switch.get("enable_thinking") else prompt))
                        messages.append(RESULT if i < n else AGAIN)
                        self.assertTrue(render(chat, messages, True, **switch, **TOOLS).startswith(whole))

    def test_quoted_header_in_a_tool_turn(self):
        chat = chat_template.Chat(TRIMMED, {})
        answer = CALLED | dict(content="Quote " + chat.marks_to_keep()[0] + "text")
        messages = [USER, answer, RESULT, SAID, AGAIN]
        prompt = render(chat, messages[:3], True, **OFF, **TOOLS)
        whole = render(chat, messages[:4], False, **OFF, **TOOLS)
        self.assertTrue(whole.startswith(prompt))
        self.assertTrue(render(chat, messages, True, **OFF, **TOOLS).startswith(whole))

    def test_flat_call_with_a_thought(self):
        chat = chat_template.Chat(TRIMMED, {})
        messages = [USER, CALLED | dict(tool_calls=[dict(name="foo", arguments={})])]
        self.assertIn("<function=foo>", chat.prompt(messages, **OFF, **TOOLS))
        try:
            text = render(chat, messages, False, **OFF, **TOOLS)
        except chat_template.TemplateError as error:
            self.fail(str(error))
        self.assertIn("<function=foo>", text)

    def test_spaces_before_the_answer(self):
        chat = chat_template.Chat(TRIMMED, {})
        answer = SAID | dict(content="  indented ")
        wanted = chat.prompt([USER, answer | chat_template.NO_THOUGHT], add_generation_prompt=False, **OFF)
        self.assertEqual(render(chat, [USER, answer], False, **OFF) + "\n", wanted)

    def test_a_working_turn_with_thought_is_unchanged(self):
        # This author can keep thoughts with tools. Only the bare prompt needs repair.
        body = ALWAYS_MARKED.replace("if enable_thinking is false else", "if enable_thinking is false and not tools else")
        chat = chat_template.Chat(body, {})
        case = ("tools", [USER], SAID, AGAIN, OFF | TOOLS, chat_template.ANSWER)
        previous = as_it_was(body)
        self.assertIsNone(previous.first_stop([case]))
        self.assertEqual(render(chat, [USER, SAID, AGAIN], True, **OFF, **TOOLS),
                         chat.prompt([USER, SAID, AGAIN], **OFF, **TOOLS))

    def test_switch_only_with_tools(self):
        # The default and explicit on agree on one question. Off is ignored
        # on that question but it changes the tool prompt.
        body = SOMETIMES_MARKED.replace("if enable_thinking is false else",
                                        "if tools and enable_thinking is false else")
        chat = chat_template.Chat(body, {})
        self.assertFalse(chat.can_think)
        self.assertIsNone(chat.stops)
        self.assertTrue(render(chat, [USER, SAID], False, **OFF, **TOOLS).startswith(render(chat, [USER], True, **OFF, **TOOLS)))

    def test_empty_tool_text(self):
        chat = chat_template.Chat(TRIMMED, {})
        messages = [USER, CALL, RESULT | dict(content="")]
        self.assertEqual(chat_template.render(chat.template, messages, **TOOLS, add_generation_prompt=True), chat.prompt(messages, **TOOLS))

    def test_visible_parts(self):
        chat = chat_template.Chat(PARTS, {})
        messages = [dict(role="user", content=["one", "two"])]
        self.assertEqual(chat_template.render(chat.template, messages, add_generation_prompt=True), chat.prompt(messages))

    def test_rewind_uses_only_the_new_turn_to_find_an_open_channel(self):
        # The opener was in a previous turn. This turn contains no channel tags.
        history = [USER | dict(content="<think>"), PLAIN]
        def write(messages, ask, context):
            return "".join(m["content"] for m in messages) + ("assistant" if ask else "")
        case = ("second", history + [AGAIN], SAID, AGAIN, {}, chat_template.ANSWER)
        self.assertFalse(write(case[1] + [SAID], False, {}).startswith(write(case[1], True, {})))
        self.assertIsNotNone(thought_rewind.rewind_failure([case], ("<think>", "</think>"), write, ValueError))

    def test_checker_must_detect_answer_loss(self):
        case = ("question", [USER], SAID, AGAIN, OFF, chat_template.ANSWER)
        write = lambda messages, ask, context: "identical"
        self.assertIsNotNone(thought_rewind.rewind_failure([case], ("<think>", "</think>"), write, ValueError))

    def test_only_some_rewinds_were_tried(self):
        chat = chat_template.Chat(BROKEN, {})
        self.assertTrue(chat.stops)
        self.assertTrue(chat.read_again())
        answers = [s for *_, s in chat.cases() + chat.tool_cases() + chat.thought_cases()]
        with patch.object(checks, "small_model", return_value=nullcontext("file")), \
                patch.object(checks, "in_own_process", return_value=((answers, None), None)):
            text, _, _ = check_template(None, None, BROKEN, chat)
        self.assertIn("skipped", text)

    def test_markers_are_left_in_the_file(self):
        chat = chat_template.Chat(TRIMMED, {})
        self.assertTrue(chat.forgets)
        self.assertIn(EMPTY, render(chat, [USER, SAID, AGAIN], True, **OFF))
        self.assertIn("empty", metadata.FORGOTTEN)

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "needs litert-lm")
    def test_real_runtime_renderings(self):
        import litert_lm as lm

        with tempfile.TemporaryDirectory() as place:
            folder = write_original(Path(place), "llama")
            config = read_settings(folder)[2]
            with (small_model(folder, config, LITERAL) as path,
                  lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=512, cache_dir=place) as engine):
                for pattern, user, answer, given in (
                    (LITERAL, USER, SAID | dict(content="Say <think>"), OFF),
                    (TRIMMED, USER | dict(content=chat_template.NEXT), SAID, OFF),
                    (SOMETIMES_MARKED, USER, PLAIN | chat_template.NO_THOUGHT | {"channels": {"thought": ""}}, OFF),
                ):
                    with self.subTest(template=pattern):
                        chat = chat_template.Chat(pattern, {})
                        written = []
                        for messages, ask in (([user], True), ([user, answer], False), ([user, answer, AGAIN], True)):
                            template = ("" if ask else "{% set add_generation_prompt = false %}") + chat.template
                            with engine.create_conversation(messages=messages[:-1], extra_context=given,
                                                            thinking_config=lm.ThinkingConfig(given["enable_thinking"]),
                                                            chat_template=template) as talk:
                                written.append(talk.render_message_to_string(messages[-1]))
                        self.assertEqual(written, [render(chat, [user], True, **given), render(chat, [user, answer], False, **given),
                                                   render(chat, [user, answer, AGAIN], True, **given)])
                        prompt, whole, later = written
                        if given == OFF:
                            self.assertTrue(whole.startswith(prompt))
                        self.assertTrue(later.startswith(whole))


if __name__ == "__main__":
    unittest.main()
