"""Simulate the two checkpoints in LiteRT-LM with just Jinja.

    python -m unittest tests.test_past
"""
import argparse
import sys
import unittest
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import past, past_template, thought_rewind
from fast.arguments import add_past
from fast.chat_template import AGAIN, ASSISTANT, OFF, SWITCHES, SYSTEM, USER, Chat, parts, render
from fast.errors import Refused
from fast.tool_calls import FIRST, RESULT, TOOL, call, read

ON = SWITCHES[1]
TOOLS = {"tools": [TOOL]}
QWEN35 = (HERE / "qwen35.jinja").read_text()
H, B = past_template.HEADER, past_template.BLOCK
START = H + B
QWEN3 = """{% for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}
{%- if enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}{% endif %}"""
GEMMA = QWEN3.replace("<|im_start|>", "<|turn>").replace("assistant", "model").replace("m.role", "'model' if m.role == 'assistant' else m.role")
GEMMA = GEMMA.replace("<think>\\n\\n</think>\\n\\n", "<|channel>thought\\n<channel|>").replace("<|im_end|>", "<turn|>")
OPEN = QWEN3.replace("if enable_thinking is false", "if enable_thinking is not true").replace("{% endif %}{% endif %}", "{% else %}<think>{% endif %}{% endif %}")
FIXED = "{% set enable_thinking = false %}" + QWEN3
KEPT = QWEN3.replace("{{ m.content }}", "{% if m.role == 'assistant' %}{{ " + repr(B) + " }}{% endif %}{{ m.content }}")
SIMPLE = """{% macro format_content(parts) %}{% for p in parts %}{{ p.text }}{% endfor %}{% endmacro %}
{% for message in messages %}{% if message.role == 'assistant' %}""" + START + """{{ format_content(message.content) }}{% else %}<|im_start|>{{ message.role }}
{{ format_content(message.content) }}{% endif %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}""" + START + """{% endif %}"""


class Channels(list):
    def add(self, **fields):
        self.append(SimpleNamespace(**fields))

    def open_in(self, text):
        candidates = [c for c in self if c.start and text.rfind(c.start) > (text.rfind(c.end) if c.end else -1)]
        return max(candidates, key=lambda c: text.rfind(c.start), default=None)

    def read(self, text, opened):
        """The completed message is parsed in metadata order, unlike the stream."""
        hidden = {}
        for channel in self:
            before, inside = "", ""
            found = channel is opened
            if found:
                value, text = self.consume(text, channel.end)
                inside += value
            while channel.start in text:
                visible, _, rest = text.partition(channel.start)
                before += visible
                value, text = self.consume(rest, channel.end)
                inside += value
                found = True
            if found:
                hidden[channel.channel_name] = inside
                text = before + text
        return text, hidden

    @staticmethod
    def consume(text, end):
        if not end:
            return "", text
        inside, _, rest = text.partition(end)
        return inside, rest


def metadata(template, thought=None):
    meta = SimpleNamespace(jinja_prompt_template=template, min_runtime_version="", channels=Channels(), supports_function_calling=False, supports_thinking=bool(thought),
                           ListFields=lambda: [], llm_model_type=SimpleNamespace(WhichOneof=lambda name: "generic_model"))
    if thought:
        meta.channels.add(channel_name="thought", start=thought[0], end=thought[1], is_reasoning_channel=True)
    return meta


@lru_cache(None)
def converted(source, choice="author"):
    return Chat(source, {}, past=choice)


class Session:
    """Track what was read separately from the rendered history used for subtraction."""

    def __init__(self, case, chat, system=(), tools=False):
        self.case, self.chat, self.history = case, chat, list(system)
        self.settings = TOOLS if tools else {}
        self.cache = self.last = ""
        meta = metadata(chat.template, chat.thought)
        if chat.prompt_end:
            past.add_channel(meta, chat.prompt_end)
        self.channels = meta.channels

    def expected(self, talk, **given):
        # Qwen 3.5's existing tool repair forgets reasoning on a call from the start.
        if self.chat.author == QWEN35:
            talk = [m | {"reasoning_content": ""} if m.get("tool_calls") else m for m in talk]
        return self.chat.expected(talk, **given)

    def turn(self, question, answer, mode, *, compare=True, replay=True):
        check, chat = self.case, self.chat
        given = self.settings | mode
        write = lambda talk, ask: render(chat.template, parts(talk), add_generation_prompt=ask, **given)
        old = write(self.history, False) if self.last else ""
        check.assertEqual(old, self.last)
        talk = [*self.history, question]
        prompt = write(talk, True)
        check.assertTrue(prompt.startswith(old))
        if compare:
            check.assertEqual(prompt, self.expected(talk, **given))
        delta = prompt[len(old):]
        opened = self.channels.open_in(delta)
        saved = self.cache
        self.cache += delta
        if not opened:
            saved = self.cache

        decoded = answer["content"]
        if answer.get("tool_calls"):
            wire = chat.written_call(answer)
            decoded = wire[wire.index(chat.calls.start):].removesuffix(chat.answer_end)
        if opened and opened.end:
            decoded = answer.get("reasoning_content", "reason") + opened.end + decoded
        elif answer.get("reasoning_content"):
            decoded = chat.thought[0] + answer["reasoning_content"] + chat.thought[1] + decoded
        visible, hidden = self.channels.read(decoded, opened)
        if answer.get("tool_calls"):
            functions = [c["function"] for c in answer["tool_calls"]]
            check.assertEqual(read(chat.calls, visible), [(f["name"], f["arguments"]) for f in functions])
        else:
            check.assertEqual(visible, answer["content"])
        if hidden:
            answer = answer | {"channels": hidden}
            if "thought" in hidden:
                answer["reasoning_content"] = hidden["thought"]
        talk.append(answer)
        done = write(talk, False)
        if hidden and replay:
            cut = old if opened else prompt
            check.assertTrue(done.startswith(cut), (done, cut))
            self.cache = saved + done[len(cut):]
        else:
            self.cache += decoded + chat.answer_end.removesuffix(chat.behind_mark)
        self.history, self.last = talk, done
        follow = RESULT if answer.get("tool_calls") else AGAIN
        check.assertTrue(write(talk + [follow], True).startswith(done))
        if compare:
            wanted = self.expected(talk + [follow], **given)
            check.assertTrue(wanted.startswith(done), (wanted, done))
        if chat.prompt_end and hidden and replay:
            check.assertEqual(self.cache, done)
        return prompt, done, hidden


class Past(unittest.TestCase):
    def test_three_turns(self):
        for source, choice in product((QWEN35, QWEN3, GEMMA, FIXED, OPEN), ("prompt", "author")):
            chat = converted(source, choice)
            self.assertEqual(bool(chat.prompt_end), choice == "author")
            settings = [(mode,) * 3 for mode in SWITCHES]
            if choice == "author":
                settings += [(OFF, ON, OFF), (ON, OFF, ON)]
            for system, modes in product(([], [SYSTEM]), settings):
                with self.subTest(source=source[:30], choice=choice, modes=modes):
                    session = Session(self, chat, system)
                    for i, mode in enumerate(modes):
                        user = USER | {"content": "Question " + str(i)}
                        reply = ASSISTANT | {"content": "Answer " + str(i)}
                        prompt, done, hidden = session.turn(user, reply, mode)
                        if chat.prompt_end and prompt.endswith(chat.prompt_end):
                            self.assertEqual(hidden, {"prompt_end": ""})
                            self.assertTrue(done.endswith(reply["content"] + chat.answer_end.removesuffix(chat.behind_mark)))
                        if choice == "prompt" and prompt.endswith(START) and modes == (OFF,) * 3:
                            self.assertEqual(session.cache.count(START), i + 1)

    def test_missing_channel_leaves_the_prompt_in_the_cache(self):
        chat = converted(QWEN35)
        session = Session(self, chat)
        self.assertEqual([c.channel_name for c in session.channels], ["thought", "prompt_end"])
        self.assertEqual((session.channels[1].start, session.channels[1].end, session.channels[1].is_reasoning_channel), (START, "", False))
        session.channels.pop()
        _, done, hidden = session.turn(USER, ASSISTANT, OFF)
        self.assertEqual(hidden, {})
        self.assertNotIn(START, done)
        self.assertIn(START, session.cache)
        case = ("first", [USER], ASSISTANT, AGAIN, OFF, ASSISTANT["content"])
        write = lambda talk, ask, mode: past.writes(chat, talk, ask, mode)
        self.assertTrue(thought_rewind.rewind_failure([case], chat.thought, write, ValueError))
        self.assertIsNone(thought_rewind.rewind_failure([case], chat.thought, write, ValueError, START))

    def test_call_then_result(self):
        chat = converted(QWEN35)
        self.assertIsNotNone(chat.calls)
        for modes in product((OFF, ON), repeat=3):
            with self.subTest(modes=modes):
                session = Session(self, chat, [SYSTEM], tools=True)
                first, second, last = modes
                session.turn(USER, call(FIRST), first)
                session.turn(RESULT, call({"city": "Rome"}), second)
                # The author drops both call blocks at the next question. The calls are already committed.
                prompt, done, _ = session.turn(RESULT, ASSISTANT, last, compare=False)
                self.assertEqual(prompt, session.expected(session.history[:-1], tools=[TOOL], **last))
                self.assertEqual(done.count(START), 2)
                self.assertIn(H + ASSISTANT["content"], done)
                later, _, _ = session.turn(AGAIN, ASSISTANT, OFF, compare=False)
                self.assertTrue(later.startswith(done))
                self.assertEqual(later.count(START), 3)

    def test_quoted_marks_newlines_and_image(self):
        session = Session(self, converted(QWEN3))
        for text in (START, START[:-1], "I wrote <think> and </think>"):
            prompt, done, _ = session.turn(USER | {"content": text}, ASSISTANT | {"content": "\n\nHere"}, OFF)
            self.assertIn(text, prompt)
            self.assertIn(H + "\n\nHere", done)
        session = Session(self, converted(QWEN35))
        question = USER | {"content": [{"type": "image", "path": "a.jpg"}, {"type": "text", "text": "Which " + START + " one?"}]}
        _, done, _ = session.turn(question, ASSISTANT | {"content": "\nHere"}, OFF)
        self.assertIn(H + "Here", done)  # This author trims content.
        for mode in (ON, OFF):
            prompt, _, _ = session.turn(AGAIN, ASSISTANT, mode)
            self.assertEqual(prompt.count("<|image_pad|>"), 1)

    def test_spontaneous_thought(self):
        session = Session(self, converted(QWEN35))
        for mode in (OFF, ON, OFF):
            _, done, hidden = session.turn(USER, ASSISTANT | {"reasoning_content": "Why?"}, mode)
            self.assertEqual(hidden["thought"], "Why?")
            self.assertNotIn("Why?", done)
            self.assertNotIn(B, done)

    def test_only_the_tool_prompt_needs_the_channel(self):
        source = OPEN.replace("enable_thinking is not true", "tools and enable_thinking is not true")
        chat = converted(source)
        self.assertEqual(chat.prompt_end, START)
        for tools in (False, True):
            session = Session(self, chat, tools=tools)
            for mode in (OFF, ON, {}):
                _, _, hidden = session.turn(USER, ASSISTANT, mode)
                self.assertEqual("prompt_end" in hidden, tools and mode != ON)

    def test_past_and_generation_need_the_same_header(self):
        third = QWEN3.replace("{% if add_generation_prompt %}", "{% if add_generation_prompt %}{% if messages|length >= 5 %}late{% endif %}")
        day = QWEN3.replace("'<|im_start|>assistant", "strftime_now('%Y') + '<|im_start|>assistant")
        for source in (third, day):
            self.assertIsNone(converted(source).prompt_end)

    def test_no_block_no_change(self):
        for source in (KEPT, QWEN3.replace("think", "something"), QWEN3.replace("<think>",""),
                       QWEN3.replace("<think>", "<think>non-empty"), QWEN3.replace("assistant\\n", ""),
                       QWEN3.replace("assistant\\n", "assistant\\n!"), QWEN3.replace("assistant\\n", "different")):
            chat = converted(source)
            self.assertFalse(chat.prompt_end)
            self.assertEqual(chat.template, converted(source, "prompt").template)

    def test_partial_or_ambiguous_start(self):
        marks = "<think>", "</think>"
        self.assertFalse(past.assistant_header(B, marks))
        with self.assertRaises(Refused):
            past.add_channel(metadata("", marks), B)
        for tail in (START[:-1], H):
            self.assertEqual(thought_rewind.prefix("", tail, marks, START), tail)
        self.assertEqual(thought_rewind.prefix("", START + "quoted", marks, START), "")
        self.assertEqual(thought_rewind.prefix(H, START, marks, START), START)
        self.assertEqual(thought_rewind.prefix("", START, marks, START), "")
        meta = metadata("", marks)
        past.add_channel(meta, START)
        self.assertEqual(meta.channels.read("<think>why</think>\n" + H, meta.channels[1]),
                         ("\n" + H, {"thought": "why", "prompt_end": ""}))

    def test_fixed_file(self):
        for marks in (None, ("<think>", "</think>")):
            meta = metadata(SIMPLE, marks)
            self.assertEqual(past_template.update(meta), START)
            self.assertEqual(meta.jinja_prompt_template.count(START), 1)
            saved = [USER, ASSISTANT | {"channels": {"prompt_end": ""}}]
            done = render(meta.jinja_prompt_template, parts(saved), add_generation_prompt=False)
            self.assertTrue(done.endswith(H + ASSISTANT["content"] + "<|im_end|>"))
            self.assertTrue(render(meta.jinja_prompt_template, parts(saved + [AGAIN]), add_generation_prompt=True).startswith(done + "\n"))
            self.assertEqual(meta.channels[-1].channel_name, "prompt_end")
            self.assertRaises(Refused, past_template.update, meta)
        for bad in (QWEN3, SIMPLE.replace("<|im_end|>", ""), SIMPLE.replace("if add_generation_prompt", "if add_generation_prompt and messages|length < 7"),
                    SIMPLE.replace("{{ format_content", "{% if message.channels %}wrong{% endif %}{{ format_content", 1),
                    SIMPLE + START, SIMPLE.replace(START, H, 1), SIMPLE.replace("assistant'", "system'"),
                    SIMPLE.replace("add_generation_prompt", "true"), SIMPLE.replace(START, START + "more")):
            self.assertRaises(Refused, past_template.update, metadata(bad))
        for bad in (("<thought>", "</thought>"), ("<think>", "other")):
            self.assertRaises(Refused, past_template.update, metadata(SIMPLE, bad))

    def test_existing_settings(self):
        meta = metadata(SIMPLE, ("<think>", "</think>"))
        meta.channels.add(channel_name="other", start="a", end="b", is_reasoning_channel=False)
        self.assertRaises(Refused, past_template.update, meta)
        self.assertEqual(len(meta.channels), 2)
        self.assertEqual(meta.jinja_prompt_template, SIMPLE)
        for field in ("prompt_templates", "text_content_config", "tool_call_config"):
            meta = metadata(SIMPLE)
            meta.ListFields = lambda: [(SimpleNamespace(name=field), True)]
            self.assertRaises(Refused, past_template.update, meta)
        for old, expected in (("", "0.21.0"), ("0.20.0", "0.21.0"), ("0.22.1", "0.22.1")):
            meta = metadata(SIMPLE)
            meta.min_runtime_version = old
            past_template.update(meta)
            self.assertEqual(meta.min_runtime_version, expected)

    def test_generated_file(self):
        old = converted(QWEN35, "prompt")
        meta = metadata(old.template, old.thought)
        self.assertEqual(past_template.update(meta), START)
        self.assertEqual(meta.jinja_prompt_template, converted(QWEN35).template)
        self.assertIn("fast_direct or", old.template)
        self.assertRaises(Refused, past_template.update, metadata(old.template.replace("fast_direct or", "false or"), old.thought))
        # A second newline would make the runtime miss the real open thought.
        self.assertRaises(Refused, past_template.update, metadata(old.template, ("<think>\n\n", "</think>")))

    def test_disabled_filter_and_empty_preface(self):
        chat = converted(QWEN35)
        self.assertEqual(past.writes(chat, [], False, OFF), "")
        session = Session(self, chat)
        _, done, hidden = session.turn(USER, ASSISTANT, OFF, replay=False)
        self.assertEqual(hidden, {"prompt_end": ""})
        self.assertNotIn(START, done)
        self.assertIn(START, session.cache)
        session.turn(AGAIN, ASSISTANT, OFF, replay=False)
        self.assertIn("<|im_end|>\n<|im_start|>user", session.cache)
        self.assertEqual(session.cache.count(START), 2)

    def test_preface_and_consecutive_questions(self):
        chat = converted(QWEN35)
        for mode in OFF, ON:
            for channel in ({}, {"channels": {"prompt_end": ""}}):
                saved = [SYSTEM, USER, ASSISTANT | channel]
                session = Session(self, chat, saved)
                prompt, done, _ = session.turn(AGAIN, ASSISTANT, mode)
                self.assertEqual(prompt.count(START), int(mode == OFF))
                self.assertNotIn(START, done)
        session = Session(self, chat, [SYSTEM, USER])
        _, done, _ = session.turn(AGAIN, ASSISTANT, OFF)
        self.assertEqual(done.count("<|im_start|>user"), 2)
        self.assertEqual(done.count("<|im_start|>system"), 1)

    def test_marker_order_and_repeated_thoughts(self):
        session = Session(self, converted(QWEN35))
        channels = session.channels
        self.assertIs(channels.open_in(START + "quote" + H + "<think>\n"), channels[0])
        self.assertIs(channels.open_in(START + "quote" + H), channels[1])
        self.assertEqual(channels.read("<think>\nA</think>ok<think>\nB</think>", channels[1]),
                         ("ok", {"thought": "AB", "prompt_end": ""}))
        self.assertEqual(channels.read("", channels[1]), ("", {"prompt_end": ""}))
        # In a completed message the real channel is removed first.
        self.assertEqual(channels.read(START + "ok", channels[1])[0], H + "\n\nok")

    def test_rejected_candidate_keeps_the_old_marks(self):
        kept = GEMMA.replace("{{ m.content }}", "{% if m.role == 'assistant' %}{{ '<|channel>thought\\n<channel|>' }}{% endif %}{{ m.content }}")
        for source in (kept, QWEN3.replace("{{ m.content }}", "{% if m.channels %}bad{% endif %}{{ m.content }}")):
            new, old = converted(source), converted(source, "prompt")
            self.assertIsNone(new.prompt_end)
            self.assertEqual((new.template, new.prompt_marks), (old.template, old.prompt_marks))

    def test_switch(self):
        for finished in (False, True):
            parser = argparse.ArgumentParser()
            add_past(parser, finished)
            self.assertEqual(parser.parse_args([]).past, None if finished else "prompt")
            self.assertEqual(parser.parse_args(["--past", "author"]).past, "author")
