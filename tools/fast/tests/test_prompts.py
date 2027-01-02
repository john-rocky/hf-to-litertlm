"""The chat template of an original model: what the released runtime makes of it, and what the tool says where the two do not agree.

    python -m unittest tests.test_prompts        or        python tests/test_prompts.py"""
import importlib.util
import subprocess
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast import chat_template, check_agreement, check_original, metadata, read_hf  # noqa: E402
from fast.check_file import Line  # noqa: E402
from fast.check_original import compare_prompts, error_line, judge_answers, no_room  # noqa: E402
from fast.check_template import check_template  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.read_hf import read_settings  # noqa: E402
from test_original import TEMPLATE, Folder, write_original  # noqa: E402

PARTS = ("{{bos_token}}{% for m in messages %}{{m.role}}:"
         "{% for p in m.content %}{{p.text if p.type=='text' else '<'+p.type+'>'}}{% endfor %}"
         "<|end|>{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}")
LINES = ("{% for m in messages %}<|start|>{{ m.role }}\n{{ m.content }}<|end|>\n{% endfor %}"
         "{% if add_generation_prompt %}<|start|>assistant\n{% endif %}")


def enable_media(meta):
    meta.jinja_prompt_template = PARTS.removeprefix("{{bos_token}}")
    inputs = meta.llm_model_type.generic_model
    inputs.delimiter_regex = "(<image>|<audio>|<other>)"
    inputs.image_token_regex = "(<image>)"
    inputs.audio_token_regex = "(<audio>)"
    return inputs


@unittest.skipUnless(importlib.util.find_spec("litert_lm"), "litert-lm is not installed")
class Runtime(Folder):
    def test_renewal_checks_each_enabled_part(self):
        from fast.check_template import small_model
        from fast.container import Container
        from tests.test_text_original import FORM, about, copy, run

        write_original(self.folder, "llama")
        config = read_settings(self.folder, 256)[2]
        with small_model(self.folder, config, TEMPLATE) as base:
            meta = about(Container(base))
            old = copy(base, self.folder / "old.litertlm")
        body = PARTS
        template = self.folder / "chat_template.jinja"
        template.write_text(body.replace("{% for p", "{% if m.content is string %}{{m.content}}{% else %}{% for p")
                            .replace("<|end|>", "{% endif %}<|end|>"))
        (self.folder / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|start|>"}))
        (self.folder / "config.json").write_text(json.dumps({"text_config": {"vocab_size": config.vocab, "eos_token_id": [2, 7]}}))
        new = self.folder / "new.litertlm"
        inputs = enable_media(meta)
        for kind in ("image", "audio"):
            setattr(inputs, kind + "_enabled", True)
            source = copy(old, self.folder / f"{kind}.litertlm", meta=meta)
            done = run("file", source, new, *FORM, "--original", self.folder, "--no-test")
            self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
            self.assertIn(f"{kind} placeholder", done.stderr)
            self.assertFalse(new.exists())
            setattr(inputs, kind + "_enabled", False)
        inputs.image_enabled = inputs.audio_enabled = True
        source = copy(old, self.folder / "both.litertlm", meta=meta)
        template.write_text(body.replace("+p.type+", "+p.type.swapcase().lower()+"))
        done = run("file", source, new, *FORM, "--original", self.folder, "--no-test")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertIn("swapcase", done.stderr)
        self.assertIn("first question with image", done.stderr)
        self.assertFalse(new.exists())
        template.write_text(body)
        done = run("file", source, new, *FORM, "--original", self.folder, "--no-test")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("writes all 42 normalized test prompts", done.stdout)
        fresh = about(Container(new))
        self.assertEqual(fresh.start_token.token_str, "<|start|>")
        self.assertEqual(fresh.llm_model_type.generic_model, inputs)
        self.assertEqual([s.token_ids.ids[0] for s in fresh.stop_tokens], [2, 7])

    def test_the_runtime_is_asked_about_the_template(self):
        write_original(self.folder, "llama")
        config = read_settings(self.folder)[2]
        for more, wrong in (("", None), ("{{ messages[0].role.title() }}{{ messages[0].content.split(' ', 2)[2] }}", None), ("{{ messages[0].role.swapcase() }}", "no method named swapcase")):
            with self.subTest(wrong=wrong):
                chat = chat_template.Chat(more + TEMPLATE, {})
                chat.check()  # the library writes both
                if wrong:
                    self.assertRaisesRegex(Refused, wrong, check_template, self.folder, config, more + TEMPLATE, chat)
                else:
                    self.assertIn("writes all", check_template(self.folder, config, more + TEMPLATE, chat)[0])

    def test_the_runtime_ends_a_finished_talk_at_the_mark(self):
        write_original(self.folder, "llama")
        config = read_settings(self.folder)[2]
        for author in (LINES, TEMPLATE):  # the second one writes the last answer in another way, so the file puts a message behind it
            with self.subTest(author=author):
                chat = chat_template.Chat(author, {})
                self.assertEqual(chat.behind_mark, "\n")
                self.assertIn("writes all", check_template(self.folder, config, author, chat)[0])
        with mock.patch("fast.check_template.render", return_value="another end"):  # as if the two engines cut in another way
            self.assertRaisesRegex(Refused, "ends a finished talk with", check_template, self.folder, config, author, chat)

    def test_syntax_error_exit_codes(self):
        write_original(self.folder, "llama")
        (self.folder / "chat_template.jinja").write_text("{% if %}")
        path = self.folder / "new.litertlm"
        model = subprocess.run([sys.executable, "fast.py", "model", str(self.folder), str(path), "--bits", "8", "--no-test"],
                               capture_output=True, text=True)
        self.assertEqual(model.returncode, 3, model.stderr)
        self.assertIn("Expected an expression", model.stderr + model.stdout)
        code = """
import runpy
from contextlib import nullcontext
from unittest.mock import patch, Mock
from fast import check_original as check
data = check.metadata.LlmMetadata(jinja_prompt_template="{% if %}").SerializeToString()
file = Mock(only_on_a_gpu=False, passes=None, spread=False, mamba_fault=lambda: None, decoder=Mock(signatures={}, subgraph=Mock(return_value=Mock(tensors=[]))), sections=[(check.KIND.LlmMetadataProto, {}, 0, len(data))], bytes=data)
with patch("fast.check_file.File", return_value=file), patch.object(check.check_checkpoint, "original") as read, patch.object(check.cpu_budget, "checking", return_value=nullcontext(1)):
    read.return_value.config.vocab = 256
    with patch.object(check.metadata, "Tokenizer", return_value=Mock(special={})):
        runpy.run_path("fast.py", run_name="__main__")
"""
        test = subprocess.run([sys.executable, "-c", code, "test", str(self.folder), str(path)], capture_output=True, text=True)
        self.assertEqual(test.returncode, 4, test.stderr)
        self.assertIn("Expected an expression", test.stderr)

    def test_finished_file_uses_the_preliminary_histories(self):
        from fast.check_template import small_model
        from test_thought_rewind import BROKEN

        write_original(self.folder, "llama")
        config = read_settings(self.folder)[2]
        chat = chat_template.Chat(BROKEN, {})
        original = read_hf.read_model(self.folder)
        with (small_model(self.folder, config, BROKEN) as path,
              mock.patch.object(check_original, "compare_with_original", return_value=Line(True, "")),
              mock.patch.object(check_original, "run_lines", return_value=[])):
            lines = check_original._lines(path, chat, original, 1, False)
            next(lines)
            name, line = next(lines)
        self.assertEqual(name, "prompts")
        self.assertTrue(line.passed, line.sentence)
        self.assertIn("14 attempted thought cases", line.sentence)
        self.assertIn("skipped 7 histories, starting with a question", line.sentence)

    def test_questions_that_have_no_room_are_left_out(self):
        cases = [("a question", [], {}, "Hi"), ("a longer talk", [], {}, "Hi, hi")]
        for written, second, passed, words in (
            (["Hi", "Hi, hi"], True, True, "matched 2 of 2 normalized prompts. The second question with default settings fit"),
            (["Hi", None], False, True, "matched 1 of 2 normalized prompts. Skipped 1 for lack of room. The second question with default settings had no room"),
            (["Ho", None], False, False, "for a question the released runtime writes 'Ho'"),
        ):
            with self.subTest(written=written), mock.patch("fast.check_original.written_prompts", return_value=((written, second, None), None)):
                line = compare_prompts("file", cases)
                self.assertEqual(line.passed, passed)
                self.assertIn(words, line.sentence)
        for found, too_long, words in (([("a", "b", True)], ["c"], "1 of 1 small tasks are right on a CPU; 1 left out, because the file has no room"), ([], ["c"], "not asked: the file has no room")):
            with mock.patch("fast.check_answers.answers", return_value=(found, [], too_long, ([], []), None)):
                line = judge_answers("file", 1)
                self.assertTrue(line.passed)
                self.assertIn(words, line.sentence)

    def test_a_gpu_is_asked_as_well(self):
        """The last line tells the verdict that a real GPU has answered. A software driver is none."""
        file = SimpleNamespace(path="file", rounding="text", only_on_a_gpu=False)
        for software in (False, True):
            adapter = {"name": "a name", "software": software}
            with self.subTest(software=software), mock.patch("fast.check_answers.answers", return_value=([("a", "b", True)], [], [], ([], []), adapter)) as asked:
                line = judge_answers(file.path, 1, "gpu")
                self.assertEqual(asked.call_args.args, ("file", "gpu", 1))
                self.assertEqual(line.details.get("gpu", False), not software)
                self.assertIn("a name", line.sentence)

    def test_too_few_places_show_nothing(self):
        said = json.dumps({"tokens": [5] * 216, "places": [24, 216], "picks": ["a", "b"]})
        with mock.patch("fast.check_agreement.subprocess.run", return_value=mock.Mock(returncode=0, stderr="", stdout=said)):
            line = check_agreement.compare_agreement("file", mock.Mock(config=mock.Mock(cache=4096)), 1)
        self.assertIn("Next-token agreement was skipped. The passage has too few token-preserving split points (2 found, 30 needed).", line.sentence)
        self.assertFalse(line.details["shown"])

    def test_added_tokens_count_by_their_text_or_by_none(self):
        words = {10: "<place>", 11: " lamp"}
        vocabulary = SimpleNamespace(beginning=[], special={"<place>": 10}, text=words.get)
        places, scores = [*range(24, 56)], np.zeros((216, 12), "f4")
        for place in places:
            scores[place - 1, 10 + place % 2] = 1
        original = mock.Mock(config=mock.Mock(cache=4096, conv_layers=(), inkling=False))
        for marks, word, same in (("<place>", "lamp", 32), ("", "lamp", 32), ("<other>", "lamp", 16), ("", "", 16), ("<place>", "<place>", 16)):
            found = {"tokens": [5] * 216, "places": places, "picks": [word if place % 2 else marks for place in places]}
            with self.subTest(marks=marks, word=word), mock.patch.multiple(
                check_agreement, asked=mock.Mock(return_value=found), File=mock.Mock(), Vocabulary=mock.Mock(return_value=vocabulary),
                next_scores=mock.Mock(return_value=scores.argmax(1)),
            ):
                self.assertEqual(check_agreement.compare_agreement("file", original, 1).details["same"], same)

    def test_a_tokenizer_that_begins_every_text_as_a_word(self):
        def tokenize(text):
            return [x for word in text.split() for x in ("_" + word[:3], word[3:]) if x]

        def detokenize(tokens):
            return "".join(tokens).replace("_", " ").strip()

        tokens = tokenize("one longer day the weather was milder and " * 12)
        found = check_agreement.pieces(tokenize, detokenize, tokens)
        self.assertGreater(len(found), 30)
        self.assertTrue(all(tokens[start].startswith("_") for start, _ in found))
        self.assertEqual([start for start, _ in found][1:], [end for _, end in found][:-1])
        letters = list("a text of letters, which any piece gives back " * 5)
        self.assertEqual([check_agreement.some(list(range(n))) for n in (0, 3)], [[], [0, 1, 2]])
        fewer = check_agreement.some(list(range(97)))
        self.assertEqual((len(set(fewer)), fewer[0], fewer == sorted(fewer), max(b - a for a, b in zip(fewer, fewer[1:]))), (check_agreement.ANEW, 0, True, 3))
        found = check_agreement.pieces(list, "".join, letters)
        self.assertEqual([end for _, end in found], list(range(24, len(letters) + 1, 2)))

    def test_an_error_that_is_no_lack_of_room(self):
        self.assertIsNone(no_room(RuntimeError("Input token ids are too long. Exceeding the maximum number of tokens allowed: 88 >= 64")))
        self.assertRaisesRegex(RuntimeError, "no such filter", no_room, RuntimeError("no such filter"))

    def test_the_line_with_the_error(self):
        self.assertEqual(error_line("Traceback\nRuntimeError: no such thing\nINFO: [a.cc:43] closed\n"), "RuntimeError: no such thing")
        self.assertEqual(error_line("W0000 1\nstopped\n  ^^^^\n"), "stopped")
        self.assertEqual(error_line(""), "no message")


class Past(unittest.TestCase):
    def test_stored_thought_marks(self):
        from test_past import GEMMA

        chat = chat_template.Chat(GEMMA, {}, past="author")
        meta = metadata.LlmMetadata(jinja_prompt_template=chat.template)
        with mock.patch("fast.metadata.importlib.util.find_spec", return_value=None):
            metadata.set_thinking(meta, chat, [], 256, b"")
        stored = check_original.stored_chat(meta, {})
        self.assertEqual(stored.thought, ("<|channel>thought\n", "<channel|>"))
        self.assertEqual(stored.prompt_end, chat.prompt_end)
        self.assertIsNone(stored.first_stop(stored.read_again()))

    def test_three_turns_with_both_settings(self):
        from test_past import Session
        from test_thought_rewind import KEEPS, LITERAL, MENDED, PARTS_ONLY, SINCE_MARKED, SOMETIMES_MARKED, TRIMMED, UNTIL_ASKED_MARKED

        sources = MENDED | {"parts": PARTS, "lines": LINES, "last": TEMPLATE, "strict parts": PARTS_ONLY, "until": UNTIL_ASKED_MARKED,
                            "keep": KEEPS, "literal": LITERAL, "trim": TRIMMED}
        for name, source in sources.items():
            for choice in ("prompt", "author"):
                with self.subTest(name=name, choice=choice):
                    chat = chat_template.Chat(source, {}, past=choice)
                    self.assertEqual(bool(chat.prompt_end), choice == "author" and source in (SINCE_MARKED, SOMETIMES_MARKED, TRIMMED))
                    for mode in chat_template.SWITCHES:
                        session = Session(self, chat)
                        for question in (chat_template.USER, chat_template.AGAIN, chat_template.USER):
                            session.turn(question, chat_template.ASSISTANT, mode)

    def test_channel_in_the_metadata(self):
        from test_past import QWEN35, START

        chat = chat_template.Chat(QWEN35, {}, past="author")
        meta = metadata.LlmMetadata()
        with mock.patch("fast.metadata.importlib.util.find_spec", return_value=None):
            metadata.set_thinking(meta, chat, [], 256, b"")
        thought, extra = metadata.LlmMetadata.FromString(meta.SerializeToString()).channels
        self.assertEqual((thought.channel_name, thought.start, thought.end, thought.is_reasoning_channel), ("thought", *chat.thought, True))
        self.assertEqual((extra.channel_name, extra.start, extra.end, extra.is_reasoning_channel), ("prompt_end", START, "", False))

    def test_metadata_only(self):
        import tempfile
        from fast import pack
        from fast.container import Container, KIND
        from test_past import SIMPLE, START
        from tests.test_text_original import about, run

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old, new, report = folder / "old.litertlm", folder / "new.litertlm", folder / "report.json"
        meta = metadata.LlmMetadata(jinja_prompt_template=SIMPLE, max_num_tokens=512)
        meta.stop_tokens.add().token_ids.ids.append(7)
        meta.llm_model_type.generic_model.SetInParent()
        sections = [(KIND.LlmMetadataProto, {"one": "two"}, lambda: [meta.SerializeToString()]),
                    (KIND.TFLiteModel, {"model_type": "test"}, lambda: [b"untouched"]),
                    (KIND.HF_Tokenizer_Zlib, {}, lambda: [b"unchanged"])]
        pack.write_sections(old, sections, {"made_with": "old"}, keep_notes=[1])
        before = old.read_bytes()
        result = run("file", old, new, "--past", "author", "--json", report)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("prompt_end", result.stdout)
        self.assertTrue(json.loads(report.read_text())["test"]["metadata_only"])
        self.assertEqual(old.read_bytes(), before)
        a, b = Container(old), Container(new)
        self.assertEqual(b.check_hashes(), 2)
        self.assertEqual(b.system["made_with"], "old")
        for x, y in zip(a.sections[1:], b.sections[1:], strict=True):
            self.assertEqual((x.number, x.items, a.data(x)), (y.number, y.items, b.data(y)))
        fresh = about(b)
        self.assertEqual(fresh.channels[0].start, START)
        self.assertEqual(fresh.min_runtime_version, "0.21.0")
        self.assertEqual(json.loads(report.read_text())["meant_for"]["oldest_runtime"], "0.21.0")
        fresh.ClearField("min_runtime_version")
        fresh.ClearField("channels")
        fresh.jinja_prompt_template = SIMPLE
        self.assertEqual(fresh, meta)
        again = folder / "again.litertlm"
        self.assertEqual(run("file", new, again, "--past", "author").returncode, 3)
        self.assertEqual(run("file", old, again, "--past", "author", "--in-place").returncode, 2)
        self.assertFalse(again.exists())
        for part in ("image", "audio"):
            media = folder / f"{part}.litertlm"
            setattr(meta.llm_model_type.generic_model, part + "_enabled", True)
            pack.write_sections(media, sections)
            self.assertEqual(run("file", media, again, "--past", "author").returncode, 3)
            self.assertFalse(again.exists())
            meta.llm_model_type.generic_model.ClearField(part + "_enabled")


class Media(unittest.TestCase):
    def setUp(self):
        self.old = metadata.LlmMetadata()
        self.inputs = enable_media(self.old)
        self.inputs.image_enabled = True

    def check(self, expression):
        from fast.text_original import check_media

        chat = chat_template.Chat(PARTS.replace("'<'+p.type+'>'", f"({expression})"), {"bos_token": "<s>"})
        check_media(chat, self.old)
        return chat.cases()

    def test_counts_only_the_delimiters_old_recognizes(self):
        for expression, reason in (("''", "loses"), ("'<pic>'", "loses"), ("'<other>'", "loses"),
                                   ("'<image><image>'", "extra"), ("'<image><audio>'", "extra")):
            with self.subTest(expression=expression), self.assertRaisesRegex(Refused, reason):
                self.check(expression)
        self.inputs.image_token_regex = "(<image>|<pic>)"
        with self.assertRaisesRegex(Refused, "image placeholder"):
            self.check("'<pic>'")
        self.inputs.delimiter_regex = "(<image>|<pic>)"
        self.check("'<pic>'")

    def test_each_question_and_order(self):
        for condition, reason in (("messages|length == 1", "second question"),
                                  ("m.content|length > 1", "alone"),
                                  ("m.content[0].type != 'text'", "after text"),
                                  ("p.path is defined", "without a path"),
                                  ("m == messages[-1]", "both questions"),
                                  ("loop.first or m.content[0].type == 'text'", "file and bytes")):
            with self.subTest(condition=condition), self.assertRaisesRegex(Refused, reason):
                self.check(f"'<image>' if {condition} else ''")

    def test_only_cases_that_old_accepts(self):
        condition = "messages|length > 1 and p.path is defined"
        self.old.jinja_prompt_template = PARTS.replace("'<'+p.type+'>'", f"('<image>' if {condition} else '')")
        cases = self.check(f"'<image>' if {condition} else raise_exception('not supported')")
        self.assertEqual(len(cases), 7)
        with self.assertRaisesRegex(Refused, "second question"):
            self.check("''")

    def test_path_and_template_errors(self):
        self.check("'<image>' if p.blob or p.path[0] == '/' else raise_exception('absolute path needed')")
        for expression, reason in (("raise_exception('Only portraits. Try another.')", "Only portraits. Try another."),
                                   ("p.path.index('!')", "substring not found"),
                                   ("'<image>' + (' ' if tools is none else '')", "differs")):
            with self.subTest(expression=expression), self.assertRaisesRegex(Refused, reason) as caught:
                self.check(expression)
            self.assertNotIn("loses", str(caught.exception))


class Template(unittest.TestCase):
    def test_methods_leave_quoted_text_alone(self):
        from fast.template_render import in_words_of_the_runtime, render

        literal = """help role.upper() x.find('z') x.split(',')[2] role.title() }} role.lower()"""
        body = """{% set role = 'user' %}{{ role.upper() }}{{ role.find('s') }}"""
        template = body + '{{ "' + literal + '" }}' + r"{{ 'it\'s role.capitalize()' }}"
        changed = in_words_of_the_runtime(template)
        self.assertIn("(role | upper)", changed)
        self.assertIn("role.split('s')", changed)
        self.assertEqual(render(changed, []), "USER1" + literal + "it's role.capitalize()")
        self.assertEqual(in_words_of_the_runtime("{{ 'a.find(\"x\")' }}"), "{{ 'a.find(\"x\")' }}")

    def test_line_breaks_inside_quotes(self):
        from fast.template_render import in_words_of_the_runtime, render

        body = "{% for m in messages %}{{ '\n\nUser: ' + m['content'].strip().replace('\n\n', '\n') }}\n{% endfor %}"
        changed = in_words_of_the_runtime(body)
        self.assertEqual(changed.count("\n"), 1)  # the one that is text
        talk = [dict(role="user", content=" a\n\nb "), dict(role="user", content="c")]
        self.assertEqual(render(changed, talk), render(body, talk))

    def test_raw_blocks(self):
        from fast.template_render import in_words_of_the_runtime

        raw = """{% raw %}{{ role.upper() }}{% endraw %}{%- raw -%}{{ role.find('s') }}{%- endraw -%}"""
        self.assertEqual(in_words_of_the_runtime(raw + "{{ role.lower() }}"), raw + "{{ (role | lower) }}")

    def test_empty_find(self):
        from fast.template_render import in_words_of_the_runtime, render

        text = """{{ role.find('') }} {{ role.find("") }} {{ role.find('s') }} {{ messages[0].content.find('') }}"""
        changed = in_words_of_the_runtime(text)
        self.assertNotIn(".find", changed)
        for role in ("", "user"):
            talk = [dict(content=role)]
            self.assertEqual(render(changed, talk, role=role), render(text, talk, role=role))

    def test_what_stands_behind_the_mark_goes_in_front_of_the_next_message(self):
        """Later questions have the author's form too."""
        chat = chat_template.Chat(LINES, {})
        self.assertEqual(chat.behind_mark, "\n")
        write = lambda talk, ask: chat_template.render(chat.template, chat_template.parts(talk), add_generation_prompt=ask)  # noqa: E731
        talk = [chat_template.USER, chat_template.ASSISTANT]
        whole, known = write([*talk, chat_template.AGAIN], True), write(talk, False)
        self.assertEqual(whole, chat.prompt([*talk, chat_template.AGAIN]))
        self.assertTrue(known.endswith("Paris.<|end|>"))
        self.assertEqual(whole[len(known) :], "\n<|start|>user\nAnd of Italy?<|end|>\n<|start|>assistant\n")
        for unfinished in ([chat_template.SYSTEM], [chat_template.USER], [chat_template.SYSTEM, chat_template.USER]):  # no answer of the model stands at the end
            self.assertEqual(write(unfinished, False), chat.prompt(unfinished, add_generation_prompt=False))
        self.assertEqual(write([], False), "")
        self.assertEqual(chat_template.complete_turns(chat.template, {}).answer_end, "<|end|>\n")
        for end in ("<|end|>", "", "\n"):  # nothing behind the mark, or no mark
            chat = chat_template.Chat(LINES.replace("<|end|>\n", end), {})
            self.assertEqual((chat.behind_mark, "talk_so_far" in chat.template), ("", False))

    def test_checks_use_the_checkpoint_folder_above_the_shard(self):
        import tempfile
        from test_original import tensors

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / "shards").mkdir()
        shard = "shards/00001.safetensors"
        weights = tensors("llama")
        write_original(folder, "llama", weights, name=shard)
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(weights, shard)}))
        original = read_hf.read_model(folder)
        with (mock.patch.object(check_original, "File") as file, mock.patch.object(check_original, "compare_with_original") as compare,
              mock.patch.object(check_original, "run_lines", return_value=[("graph", None)]) as run):
            file.return_value.mamba_fault.return_value = None
            compare.return_value.details = {}
            lines = check_original._lines("file", None, original, 1, False)
            self.assertEqual(next(lines)[0], "weights")
            self.assertEqual(next(lines)[0], "graph")
        compare.assert_called_once_with(file.return_value, folder, 1, False)
        self.assertEqual(run.call_args.args[2], folder.resolve())

    def test_completion_with_changing_turn_headers(self):
        body = "{% for m in messages %}[{{ m.role }}]{% if loop.last and m.role == 'assistant' %}last{% endif %}HEADER{{ m.content }}<end>{% endfor %}"
        for header in ("{{ loop.index }}: ", "{{ 'later' if loop.index >= 7 else 'early' }}: ",
                       "{{ 'system' if messages[0].role == 'system' else 'plain' }}: ", "fixed: "):
            with self.subTest(header=header):
                chat = chat_template.Chat(body.replace("HEADER", header), {})
                if header == "fixed: ":
                    self.assertIn("cut_at", chat.template)
                else:
                    self.assertEqual(chat.template, chat.unrepaired)
                    with self.assertRaisesRegex(Refused, "cannot keep the previous answer"):
                        metadata.describe_chat(chat, None, metadata.LlmMetadata(), [])
                for talk in ([], [chat_template.SYSTEM]):
                    for _ in range(4):
                        talk.extend([chat_template.USER, chat_template.ASSISTANT])
                        text = chat_template.render(chat.template, chat_template.parts(talk), add_generation_prompt=False)
                        self.assertNotIn(chat_template.NEXT, text)
                        if header == "fixed: ":
                            self.assertTrue(chat.prompt(talk + [chat_template.AGAIN]).startswith(text))

    def test_assistant_first_keeps_the_whole_header(self):
        body = "{% for m in messages %}{% if m.role != 'assistant' %}{{ bos_token }}{% endif %}{{ m.role }}:{{ m.content }}{% endfor %}"
        chat = chat_template.Chat(body, {"bos_token": "<s>"})
        self.assertFalse(chat.begins)
        for talk in ([chat_template.ASSISTANT, chat_template.USER], [chat_template.USER, chat_template.ASSISTANT, chat_template.AGAIN]):
            self.assertEqual(chat_template.render(chat.template, chat_template.parts(talk), add_generation_prompt=True), chat.prompt(talk))

    def test_unrepairable_end_keeps_the_original(self):
        for body in ("{{ (messages | last).content }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}",
                     "{% for m in messages %}{{ m.content | join(' ') }}{% endfor %}"):
            with self.subTest(body=body):
                chat = chat_template.Chat(body, {})
                talk = [chat_template.USER, chat_template.ASSISTANT]
                self.assertEqual(chat_template.render(chat.template, chat_template.parts(talk), add_generation_prompt=False),
                                 chat.prompt(talk, add_generation_prompt=False))

    def test_start_depends_on_the_first_role(self):
        body = "{% for m in messages %}{% if m.role == 'user' %}{{ bos_token }}{% endif %}{{ m.content }}{% endfor %}"
        chat = chat_template.Chat(body, {"bos_token": "<s>"})
        for talk in chat_template.TALKS.values():
            got = chat_template.render(chat.template, chat_template.parts(talk), add_generation_prompt=True)
            self.assertEqual((chat.start if chat.begins else "") + got, chat.prompt(talk))

    def test_text_fallback_for_changed_or_missing_questions(self):
        for body in ("{{ m.content|upper if m.role == 'user' else m.content }}",
                     "{{ m.content if m.role == 'assistant' else '' }}", "{{ m.content|join(' ') }}"):
            chat = chat_template.Chat("{% for m in messages %}" + body + "{% endfor %}", {})
            self.assertFalse(chat.as_parts)
            chat.check()
        with self.assertRaisesRegex(chat_template.TemplateError, "Expected an expression|unexpected"):
            chat_template.Chat("{% if %}", {})
        self.assertFalse(issubclass(chat_template.TemplateError, chat_template.Refused))

    def test_list_only_template_keeps_the_question(self):
        body = "{% for m in messages %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endfor %}"
        chat = chat_template.Chat(body, {})
        messages = chat_template.parts([chat_template.USER])
        self.assertIn(chat_template.QUESTION, chat_template.render(chat.author, messages, add_generation_prompt=True))
        self.assertIn(chat_template.QUESTION, chat_template.render(chat.template, messages, add_generation_prompt=True))

    def test_metadata_example(self):
        self.assertIn("sections, notes, chat = describe", metadata.__doc__)

    def test_stop_numbers_do_not_scan_the_list_for_each_id(self):
        class Number(int):
            __hash__ = int.__hash__

            def __eq__(self, other):
                raise AssertionError("Compared two different stop numbers")

        ids = list(map(Number, range(1000)))
        notes = []
        with mock.patch.object(metadata, "int", Number, create=True):
            kept = metadata.in_the_table(ids, 999, "a stop token", notes)
        self.assertEqual(list(map(int, kept)), list(range(999)))
        self.assertIn("999", notes[0])

    def test_failed_rewind_fails_the_check(self):
        with mock.patch.object(check_original, "written_prompts", return_value=((["prompt"], True, "a question"), None)):
            result = check_original.compare_prompts("x", [("question", [chat_template.USER], {}, "prompt")], [True])
        self.assertFalse(result.passed)

    def test_a_last_answer_that_is_written_in_another_way(self):
        chat = chat_template.Chat(TEMPLATE, {})
        chat.check()
        self.assertFalse(chat.second_question_fails())
        talk = chat_template.parts([chat_template.USER, chat_template.ASSISTANT])
        self.assertNotIn("<think>", chat_template.render(chat.template, talk, add_generation_prompt=False))

    def test_thoughts_that_only_the_last_answer_keeps(self):
        template = (
            "{% for m in messages %}<|start|>{{ m.role }}\n{% if m.role == 'assistant' %}<think>{% if loop.last and m.reasoning_content %}{{ m.reasoning_content }}{% endif %}</think>{% endif %}"
            "{{ m.content }}<|end|>\n{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant\n<think>\n' }}{% endif %}"
        )
        chat = chat_template.Chat(template, {})
        chat.check()
        self.assertFalse(chat.second_question_fails())
        self.assertIn("cut_at", chat.template)
        chat.template = chat_template.FRONT + template  # without the open end
        self.assertTrue(chat.second_question_fails())

    def test_a_start_token_in_front_of_every_question(self):
        template = "{% for m in messages %}{% if m.role == 'user' %}{{ bos_token + '[INST] ' + m.content.strip() + ' [/INST]' }}{% else %}{{ ' ' + m.content + ' ' + eos_token }}{% endif %}{% endfor %}"
        chat = chat_template.Chat(template, {"bos_token": "<s>", "eos_token": "</s>"})
        chat.check()
        self.assertFalse(chat.second_question_fails())
        talk = chat_template.render(chat.template, chat_template.parts([chat_template.USER, chat_template.ASSISTANT, chat_template.AGAIN]), add_generation_prompt=True)
        self.assertFalse(chat.begins)  # only a user message opens with the start token
        self.assertTrue(talk.startswith("<s>[INST]"))
        self.assertIn(" </s><s>[INST] And of Italy?", talk)

    def test_the_filters_of_the_runtime(self):
        self.assertEqual(chat_template.render("{{ messages[0].content | lstrip('\\n') }}|{{ ' a ' | rstrip }}", [{"content": "\n\n a"}]), " a| a")

    def test_a_template_that_begins_with_white_space(self):
        plain = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
        for begin, rest, wanted in (("\n", plain, "\n"), ("\n  ", plain, "\n"), (" \n ", "{{ '' }}" + plain, " \n "), ("\n", "{%- if true %}" + plain + "{% endif %}", ""), ("\n", TEMPLATE, "\n")):
            with self.subTest(begin=begin, rest=rest[:14]):
                chat = chat_template.Chat(begin + rest, {})
                chat.check()
                self.assertFalse(chat.second_question_fails())
                text = chat_template.render(chat.template, chat_template.parts([chat_template.USER]), add_generation_prompt=True)
                self.assertEqual(text[: len(text) - len(text.lstrip())], wanted)

    def test_tools_are_none_only_where_it_is_needed(self):
        """In the runtime `none is iterable` is true, and the length of none is an error."""
        plain = chat_template.Chat("{% if tools is iterable and tools | length > 0 %}tools{% endif %}" + TEMPLATE, {})
        self.assertNotIn("default(none)", plain.template)
        needed = chat_template.Chat("{% if tools is not none %}{{ tools | tojson }}{% endif %}{% if tools is iterable and tools | length > 0 %}tools{% endif %}" + TEMPLATE, {})
        needed.check()
        self.assertIn("set tools = tools | default(none)", needed.template)
        self.assertIn("(tools is iterable and tools is not none) and tools | length", needed.template)

    def test_what_the_engine_of_the_runtime_lacks(self):
        for author, ours in (
            ("{{ m['role'].title() + ': ' }}", "{{ (m['role'] | title) + ': ' }}"),
            ("{{ m.role.capitalize().strip() }}", "{{ (m.role | capitalize).strip() }}"),
            ("{% set x = m.content.split('</think>', 1)[1] %}", "{% set x = (m.content.split('</think>', 1))[1] %}"),
            ("{{ a.split('(')[1].split(')')[2] }}", "{{ ((a.split('('))[1].split(')'))[2] }}"),
            ("{{ a.split('x')[0] + a.split('x')[-1] + b[1] + c.lstrip('\\n') }}",) * 2,  # all of this it knows
            ("write m.title() and f(x)[1]",) * 2,  # words of the prompt, not of the template
            ("{% endif %}\n\n", "{% endif %}\n"),
            ("{% endif %}\n",) * 2,
        ):
            with self.subTest(author=author):
                self.assertEqual(chat_template.in_words_of_the_runtime(author), ours)

    def test_lines_that_end_as_on_windows(self):
        chat = chat_template.Chat(TEMPLATE.replace("\n", "\r\n"), {})
        chat.check()
        self.assertNotIn("\r", chat.template)

    def test_marks_for_training_keep_the_white_space_beside_them(self):
        """What transformers 5.10.2 writes for these: K2 Horizon has the first form."""
        for template, wanted in (
            ("{{- 'assistant' }}\n   {% generation %}\n   {%- if true -%}thoughts{%- endif -%}\n   {{- '|' -}}\n   {%- endgeneration -%}\n   end", "assistant\nthoughts|end"),
            ("{{- 'assistant' }}\n   {%- generation -%}\n   thoughts {% endgeneration %}\nend", "assistantthoughts end"),
        ):
            self.assertEqual(chat_template.render(template, []), wanted)

    def test_what_the_library_gives_to_every_template(self):
        chat = chat_template.Chat("{% if tools is none %}no tools{% else %}{{ tools | tojson }}{% endif %}" + TEMPLATE, {})
        chat.check()
        self.assertTrue(chat_template.render(chat.template, chat_template.parts([chat_template.USER])).startswith("no tools"))

    def test_a_template_that_wants_the_thoughts_of_every_answer(self):
        thoughts = "{% if m.role == 'assistant' %}{% if m.reasoning_content is not defined %}{{ raise_exception('no thoughts') }}{% endif %}<my|think>\n{{ m.reasoning_content }}</my|think>{% endif %}"
        template = "{% for m in messages %}<|start|>{{ m.role }}\n" + thoughts + "{{ m.content }}<|end|>\n{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant\n<my|think>\n' }}{% endif %}"
        chat = chat_template.Chat(template, {})
        chat.check()
        self.assertTrue(chat.wants_thoughts)
        self.assertFalse(chat.second_question_fails())
        self.assertEqual(chat.thought, ("<my|think>\n", "</my|think>"))
        self.assertEqual(len(chat.cases()), 4)

    def test_a_talk_that_begins_anew_is_noticed(self):
        chat = chat_template.Chat("{{ (messages | last).content }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}", {})
        self.assertTrue(chat.second_question_fails())


if __name__ == "__main__":
    unittest.main()
