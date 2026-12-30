"""Named reply channels in finished files, including the next two questions."""
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from fast import asking, check_original, check_template, forms, metadata, right
from fast.check_file import File
from fast.errors import Refused, Unusable
from fast.reply_channels import stored_marks
from test_reply_channels import ANALYSIS, CALL, CONFIG, END, FINAL, NAMED, RETURN, START, fixed, three_turns, tiny, unigram

SWITCHED = """{%- set header = 'final' if enable_thinking | default(true) else 'quick' -%}
{%- if reasoning_effort == 'high' and enable_thinking is false -%}
    {%- set header = 'terse' -%}
{%- endif -%}""" + NAMED.replace("final", '" + header + "').replace("if message.thinking", "if message.thinking and enable_thinking | default(true)")


class ChannelCases(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def exercise(self, **options):
        """Check visible and hidden text and the next two prompts on the same file."""
        import litert_lm as lm

        self.notes = []
        self.path, self.chat = tiny(self.folder, True, notes=self.notes, **options)
        self.file = File(self.path)
        self.meta = metadata.LlmMetadata.FromString(next(data.tobytes() for (kind, _), data in self.file.others().items()
                                                         if kind == "LlmMetadataProto"))
        thought = "\u65e5\u672c" if options.get("bare") else " try"
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
            str(self.path), backend=lm.Backend.CPU(thread_count=1), cache_dir=str(self.folder), enable_benchmark=True
        ) as engine:
            for stream in False, True:
                with self.subTest(stream=stream):
                    for actual, expected in three_turns(engine, self.chat, stream, thought, " 42" if options.get("ordinary") else "42"):
                        self.assertEqual(actual, expected)

    def test_no_space_before_thought(self):
        self.exercise(bare=True)
        self.assertEqual(self.meta.channels[0].start, "<|channel|> analysis<|message|>")
        self.assertEqual(self.meta.text_content_config.start, "<|channel|> final<|message|> ")

    def test_headers_that_stay_get_a_note(self):
        from fast import chat_template

        def notes(template):
            found, chat = [], chat_template.Chat(template, {})
            meta = metadata.LlmMetadata()
            meta.llm_model_type.generic_model.SetInParent()
            with patch.object(metadata.importlib.util, "find_spec", return_value=None):
                metadata.set_thinking(meta, chat, found, 320, b"")
            return [note for note in found if "in front of an answer" in note]

        self.assertEqual(notes(NAMED), [])
        for trimmed in (NAMED.replace("message.content", "(message.content | trim)"), NAMED.replace(END, END + "\n"),
                        NAMED.replace(START + "{% endif", START + "<|channel|>{% endif")):
            self.assertIn("final<|message|>", "".join(notes(trimmed)))
        plain = ("{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor -%}{%- if add_generation_prompt %}<|assistant|>{% endif -%}")
        self.assertEqual(notes(plain), [])
        self.assertEqual(notes(plain.replace("{{ m.content }}", "{% if m.role == 'assistant' %}<think>\n\n</think>\n\n{% endif %}{{ m.content }}")), [])

    def test_an_opened_answer_has_nothing_to_separate(self):
        from fast import chat_template

        for direct in "", FINAL:
            source = SWITCHED.replace(START + "{% endif", START + "{% if enable_thinking is false %}" + direct + "{% endif %}{% endif")
            notes = chat_template.Chat(source.replace("'quick'", "'final'").replace("'terse'", "'final'"), {}).named.notes
            self.assertEqual(any("separates the reply headers" in note for note in notes), not direct, notes)

    def test_comment_cannot_hide_a_pair(self):
        self.exercise(source="{# <think> #}" + NAMED)
        self.assertFalse(any("</think>" in note for note in self.notes))
        self.assertEqual(self.chat.text_content, (FINAL, END))

    def test_identical_decoded_headers(self):
        self.exercise()
        path = self.folder / "tokenizer.json"
        data = json.loads(path.read_text())
        data["decoder"]["decoders"].append(dict(type="Replace", pattern={"String": "analysis"}, content="final"))
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(Unusable, "thought start.*answer start.*final"):
            metadata.describe(self.folder, replace(CONFIG, vocab=320), NAMED)

    def test_thought_stop_and_empty_answer(self):
        from fast.check_answers import compare_answers

        words = unigram(self.folder, True)
        (self.folder / "generation_config.json").write_text(json.dumps({"eos_token_id": [words[END], words[CALL]]}))
        self.exercise()
        self.assertEqual({s.token_ids.ids[0] for s in self.meta.stop_tokens}, {words[RETURN], words[CALL]})
        self.assertTrue(any(str(words[END]) in note and END in note and "stop" in note for note in self.notes))
        self.path.rename(self.folder / "answered.litertlm")
        path, _ = tiny(self.folder, True, empty=True)
        for line in (check_original.judge_answers(path, 1), compare_answers(path, path, 1024, "cpu", 1)):
            self.assertFalse(line.passed)
            self.assertIn("empty reply", line.sentence)

    def test_a_thought_that_fills_the_reply_is_no_empty_answer(self):
        """The first try has room for 48 tokens, which is too few for a model that always thinks."""
        from fast.answer_tasks import CHAT, UNFINISHED
        from fast.check_answers import compare_answers

        path, _ = tiny(self.folder, True, empty="never ends")
        for line in (check_original.judge_answers(path, 1), compare_answers(path, path, 1024, "cpu", 1)):
            self.assertTrue(line.passed, line.sentence)
            task = next(t for t in line.details["tasks"] if t["task"] == CHAT[0])
            self.assertEqual((task["new"], task["right"]), (UNFINISHED, False))

    def test_a_reply_that_ends_inside_the_header_of_the_answer(self):
        """The runtime gives out the part of a header that it has read. The task is asked again, and only then."""
        from fast.answer_tasks import SENTENCES, main

        self.exercise()
        start = stored_marks(self.meta)[1][0].strip()
        cuts = [start[:n] for n in (len("<|channel|>"), len(start) - len("<|message|>"), len(start))]
        limits, engine = [], MagicMock()
        engine.__enter__.return_value = engine
        engine.tokenize.side_effect = str.split
        chat = engine.create_conversation.return_value.__enter__.return_value
        chat.render_message_to_string.return_value = "a question"

        def send(message, max_output_tokens):
            limits.append(max_output_tokens)
            chat.get_benchmark_info.return_value.last_decode_token_count = 48
            return SimpleNamespace(contents=shown if len(limits) == 1 else "Rome")

        chat.send_message.side_effect = send
        for shown, times in (*((cut, 2) for cut in cuts), ("Rome is the capital of Italy, and", 1), ("<|channel|>other", 1)):
            with self.subTest(shown=shown):
                limits.clear()
                module = SimpleNamespace(**{name: MagicMock() for name in ("Backend", "SamplerConfig")}, Engine=lambda *_, **__: engine)
                with patch.dict(sys.modules, litert_lm=module), redirect_stdout(StringIO()) as out:
                    main(str(self.path), 1024, "cpu", 1, str(len(SENTENCES)))
                self.assertEqual(len(limits), times)
                self.assertEqual(json.loads(out.getvalue().splitlines()[-1])["text"], "Rome" if times == 2 else shown)

    def test_header_switch_and_effort(self):
        self.exercise(source=SWITCHED)
        self.assertEqual(self.chat.text_content, (FINAL, END))
        self.assertTrue(self.chat.can_think)
        self.assertEqual(len(self.chat.contexts), 12)
        self.assertTrue(any("enable_thinking=true" in note and "high" in note for note in self.notes))
        self.assertTrue(any("terse" in note and "visible" in note for note in self.notes))
        self.assertIsNone(self.chat.stops)
        self.assertFalse(self.chat.excluded(self.chat.read_again()))
        self.assertIn("Compatible prefixes", check_template.check_template(
            self.folder, replace(CONFIG, vocab=320), SWITCHED, self.chat)[0])

    def test_extra_headers_in_turn_and_call(self):
        extra = """{%- if message.tool_calls -%}
            <|start|>assistant to=weather<|channel|>commentary <|constrain|> json<|message|>{}
        {%- elif tools and message.content -%}
            <|start|>assistant<|channel|>summary<|message|>today
        {%- endif -%}"""
        notice = START + "<|channel|>notice<|message|>today" + END
        source = NAMED.replace(START + FINAL, notice + START + FINAL, 1)
        source = source.replace("{%- if loop.last", extra + "{%- if loop.last")
        self.exercise(source="{# <|channel|>unused<|message|> #}" + source)
        self.assertTrue(any("notice" in note and "visible" in note for note in self.notes))
        self.assertTrue(any("commentary" in note and "visible" in note for note in self.notes))
        self.assertTrue(any("summary" in note and "visible" in note for note in self.notes))
        self.assertFalse(any("unused" in note for note in self.notes))

    def test_special_in_completion(self):
        from fast.answer_tasks import SENTENCES
        from fast.check_answers import compare_answers

        self.exercise(completion="<think>")
        for line in (check_original.judge_answers(self.path, 1), compare_answers(self.path, self.path, 1024, "cpu", 1)):
            task = next(t for t in line.details["tasks"] if t["task"] == SENTENCES[0][0])
            self.assertIn("<think>", task["new"])
            self.assertTrue(line.passed, line.sentence)
            self.assertNotIn("visible_special_tokens", line.details)

    def test_cut_and_switch(self):
        source = "{# enable_thinking #}" + NAMED
        self.exercise(source=source)
        for i, body in enumerate((source, SWITCHED)):
            path, _ = fixed(self.folder, [ANALYSIS, "42", RETURN], body)
            path = path.rename(self.folder / f"cut-{i}.litertlm")
            out = self.folder / str(i)
            row, = asking.ask(path, out, ["sums"], first=1, cpu=True, threads=1, tokens=16, think=True if i else None)
            self.assertTrue(row["cut"])
            self.assertIs(right.load(out)[0]["think"], True if i else None)
            if not i:
                with self.assertRaisesRegex(Unusable, "no enable_thinking switch"):
                    asking.ask(path, self.folder / "refused", ["sums"], first=1, cpu=True, threads=1, think=False)

    def test_runtime_floor(self):
        self.exercise()
        self.assertEqual(self.meta.min_runtime_version, "0.21.0")
        self.path.rename(self.folder / "named.litertlm")
        self.exercise(ordinary=True)
        self.assertEqual(self.meta.min_runtime_version, forms.OLDEST_RUNTIME)

    def test_compare_stored_marks(self):
        self.exercise()
        path, _ = tiny(self.folder, True, broken=True, original=True)
        with self.assertRaisesRegex(Refused, "answer start"):
            next(check_original.checkpoint_lines(self.folder, File(path), False, 1))
        stored = check_original.file_chat(self.file, {}, 320)
        self.assertEqual(stored.reply_marks, self.chat.reply_marks)
        tokenizer = next(v.tobytes() for (k, _), v in self.file.others().items() if k == "HF_Tokenizer_Zlib")

        def check(meta):
            return check_original.stored_chat(meta, {}, lambda rows: check_template.reply_texts(320, tokenizer, rows))

        for part, field in (("thought", "start"), ("thought", "end"), ("answer", "start"),
                            ("answer", "end"), ("thought", "channel_name")):
            for replacement in ("", "wrong"):
                with self.subTest(part=part, field=field, replacement=replacement):
                    meta = metadata.LlmMetadata.FromString(self.meta.SerializeToString())
                    obj = meta.channels[0] if part == "thought" else meta.text_content_config
                    expected = getattr(obj, field)
                    setattr(obj, field, replacement)
                    with self.assertRaises(Refused) as caught:
                        check(meta)
                    self.assertIn(repr(expected), str(caught.exception))
                    self.assertIn(repr(replacement), str(caught.exception))
        for field in ("channels", "text_content_config"):
            meta = metadata.LlmMetadata.FromString(self.meta.SerializeToString())
            meta.ClearField(field)
            with self.assertRaisesRegex(Refused, "start is ''"):
                check(meta)
