"""Chat templates that take a text where LiteRT-LM hands over a list of parts, and the files that hold them.
Run with python -m unittest tests.test_message_text."""
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file
from test_file import Folder, fast
from test_line_ends import section
from test_stop_list import END, entries, settings, with_notes, with_stops

from fast import message_text, pack, stop_list
from fast.chat_template import FRONT
from fast.check import test_report
from fast.check_file import File
from fast.check_weights import compare_weights
from fast.container import Container
from fast.message_text import LISTS, LOSES, STOPS, lost, mended

FORM = "--form", message_text.FORM
EVERY = "the question", "a system text", "the earlier turns"
TURN = "<|im_start|>{{ m.role }}\nTEXT<|im_end|>\n"
ASK = "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
LOOP = "{% for m in messages %}" + TURN + "{% endfor %}" + ASK
# As in litert-community/Qwen3-0.6B-int4, qwen3_0.6b_q4_block32_ekv1280.litertlm.
ONLY_STRINGS = ("{% if messages[0].role == 'system' %}{{ '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}{% endif %}{% for m in messages %}"
                "{% if m.content is string %}{% set content = m.content %}{% else %}{% set content = '' %}{% endif %}{% if not (loop.first and m.role == 'system') %}"
                + TURN.replace("TEXT", "{{ content }}") + "{% endif %}{% endfor %}" + ASK)
# As in Qwen2-0.5B-Instruct of the same owner.
ADDS = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{% endfor %}" + ASK
TRIMS = LOOP.replace("TEXT", "{{ m.content | trim }}")
PARTS = "{% for m in messages %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endfor %}"
BOTH = LOOP.replace("TEXT", "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}")
# The runtime compares with a missing field of a namespace, and the local template library raises an error. Both give the same text.
OTHER_ENGINE = ("{% set ns = namespace() %}{% for m in messages %}{% if m.role == 'user' and m.content is string %}{% set ns.last = loop.index0 %}{% endif %}{% endfor %}"
                "{% for m in messages %}{% if m.role == 'assistant' and loop.index0 > ns.last %}{{ ' ' }}{% endif %}"
                "{% if m.content is string %}{{ m.content }}{% else %}{{ m.content[0].text }}{% endif %}{% endfor %}")
NO_SYSTEM = "{% for m in messages %}{% if m.role == 'user' %}{% if m.content is string %}{{ m.content }}{% else %}{{ m.content[0].text }}{% endif %}{% endif %}{% endfor %}"
PICTURES = ("{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}<image>{% endif %}{% endfor %}"
            "{% endif %}{% endfor %}")
REFUSES = "{% for m in messages %}{% if m.content is not string %}{{ raise_exception('Only text content is supported') }}{% endif %}" + TURN.replace("TEXT", "{{ m.content }}") + "{% endfor %}" + ASK
# Only the system text is lost here. The template reads one kind of part besides text and stops at any other.
ONE_KIND = ("{% for m in messages %}{% if m.role == 'system' %}{{ 'system:' + m.content }}{% elif m.content is string %}{{ m.role + ':' + m.content }}{% else %}{{ m.role }}:"
            "{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% elif p.type == 'KIND' %}WRITTEN{% else %}{{ raise_exception('unknown part') }}{% endif %}{% endfor %}"
            "{% endif %}{% endfor %}")


class Templates(unittest.TestCase):
    def test_lost(self):
        for name, template, found in (
            ("only strings", ONLY_STRINGS, dict(zip(EVERY, (LOSES, STOPS, LOSES)))), ("adds", ADDS, dict.fromkeys(EVERY, STOPS)),
            ("trims", TRIMS, dict.fromkeys(EVERY, LISTS)), ("parts", PARTS, {}), ("both", BOTH, {}), ("mended", FRONT + ONLY_STRINGS, {}),
            ("refuses parts", REFUSES, dict.fromkeys(EVERY, STOPS)), ("one kind", ONE_KIND, {EVERY[1]: STOPS}),
            ("another engine", OTHER_ENGINE, {}), ("no system text", NO_SYSTEM, {}), ("none", "", {}), ("broken", "{% if %}", {}),
        ):
            with self.subTest(name=name):
                self.assertEqual(lost(template), found)

    def test_mended(self):
        for template in (ONLY_STRINGS, ADDS, TRIMS, REFUSES, ONE_KIND, "\n " + ONLY_STRINGS):
            new = mended(template)
            self.assertTrue(new.startswith(FRONT))
            self.assertEqual(lost(new), {})
        self.assertIsNone(mended(PICTURES))

    def test_what_the_template_wrote_itself(self):
        """The lines in front leave out a picture and a sound, and write the answer of a tool as text. That must not change a prompt that was right."""
        for kind, words in ("image", "<image>"), ("audio", "<sound>"), ("tool_response", "<r>{{ p.name }}={{ p.response }}</r>"):
            with self.subTest(kind=kind):
                self.assertIsNone(mended(ONE_KIND.replace("KIND", kind).replace("WRITTEN", words)))
        printed = ONE_KIND.replace("{% else %}{{ m.role }}:", "{% elif m.role == 'tool' %}{{ m.content }}{% else %}{{ m.role }}:")  # a list in brackets is no answer
        self.assertEqual(lost(mended(printed)), {})

    def test_sentences(self):
        said = message_text.sentence(lost(ONLY_STRINGS))
        self.assertTrue(said.endswith("so it loses the question and the earlier turns, and stops with an error at a system text."), said)
        self.assertTrue(message_text.sentence(lost(ADDS)).endswith("so every question ends in an error."))
        self.assertTrue(message_text.sentence({"the question": LISTS}).endswith("so it writes the question as a list in brackets."))

    @unittest.skipUnless(importlib.util.find_spec("litert_lm") and importlib.util.find_spec("tokenizers"), "needs litert-lm and tokenizers")
    def test_the_released_runtime(self):
        """What is said here about the runtime, asked of the runtime."""
        import json
        import tempfile

        from fast.chat_template import ASSISTANT, SYSTEM, USER
        from fast.check_original import in_own_process
        from fast.check_template import small_config, small_model
        from fast.oldest import LlmMetadata

        with tempfile.TemporaryDirectory() as folder:
            tiny_file.write_tiny_file(Path(folder) / "base.litertlm")
            tokenizer = section(Path(folder) / "base.litertlm")

        def asked(template, talk):
            meta = LlmMetadata(max_num_tokens=512, jinja_prompt_template=template)
            meta.llm_model_type.generic_model.SetInParent()
            meta.stop_tokens.add().token_ids.ids.append(0)
            sections = [("LlmMetadataProto", {}, meta.SerializeToString()), ("HF_Tokenizer_Zlib", {}, tokenizer)]
            with small_model(None, small_config(256, 512), None, sections=sections) as path:
                found, error = in_own_process("fast.check_template", path, data=json.dumps({"prompts": [(talk, {})]}))
            return found[0][0] if found else error

        self.assertNotIn(USER["content"], asked(ONLY_STRINGS, [USER]))
        self.assertNotIn(ASSISTANT["content"], asked(ONLY_STRINGS, [USER, ASSISTANT, USER]))
        self.assertIn("unsupported types string and sequence", asked(ONLY_STRINGS, [SYSTEM, USER]))
        self.assertIn("unsupported types string and sequence", asked(ADDS, [USER]))
        self.assertIn("Only text content is supported", asked(REFUSES, [USER]))
        self.assertIn("[{", asked(TRIMS, [USER]))
        self.assertIn(ASSISTANT["content"], asked(OTHER_ENGINE, [USER, ASSISTANT, USER]))
        for template in (ONLY_STRINGS, ADDS, TRIMS, REFUSES):
            self.assertTrue(message_text.runs(mended(template), "HF_Tokenizer_Zlib", tokenizer))
        self.assertFalse(message_text.runs(ADDS, "HF_Tokenizer_Zlib", tokenizer))


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "needs tokenizers")
class Files(Folder):
    def setUp(self):
        super().setUp()
        self.base = self.folder / "base.litertlm"
        tiny_file.write_tiny_file(self.base)
        self.with_template(ONLY_STRINGS)

    def with_template(self, template, source=None):
        notes = settings(source or self.base)
        notes.jinja_prompt_template = template
        self.old.unlink(missing_ok=True)
        with_notes(source or self.base, self.old, notes.SerializeToString())

    def again(self):
        for path in (self.new, self.report):
            path.unlink(missing_ok=True)

    def template(self):
        return settings(self.new).jinja_prompt_template

    def test_look(self):
        code, text = fast("look", self.old)
        line, = (line for line in text.splitlines() if line.startswith("template"))
        self.assertEqual(code, 0, text)
        self.assertIn("loses the question", line)
        self.assertIn("fast.py file OLD.litertlm NEW.litertlm --form metadata.message_text", line)
        self.assertNotIn("template  ", fast("look", self.base)[1])

    def test_only_the_template(self):
        before = self.old.read_bytes()
        code, text, report = self.write(*FORM)
        self.assertEqual((code, report["rewrite"]), (0, "metadata"), text)
        self.assertIn("template  ", text)
        self.assertTrue(report["message_text"]["mended"])
        self.assertEqual(self.template(), FRONT + ONLY_STRINGS)
        a, b = settings(self.old), settings(self.new)
        a.jinja_prompt_template = b.jinja_prompt_template
        self.assertEqual(a, b)
        for kind in ("HF_Tokenizer_Zlib", "TFLiteModel"):
            self.assertEqual(section(self.old, kind), section(self.new, kind))
        self.assertEqual(self.old.read_bytes(), before)
        self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)

    def test_every_rewrite_mends_it(self):
        """A file that is written for its graph never keeps the fault."""
        for words in ((), ("--in-place",), ("--form", "order")):
            with self.subTest(words=words):
                code, text, report = self.write(*words, "--no-test")
                self.assertEqual(code, 0, text)
                self.assertEqual(text.count("template  LiteRT-LM"), 1)
                self.assertEqual(self.template(), FRONT + ONLY_STRINGS)
                self.again()

    def test_with_the_stop_list(self):
        with_stops(self.base, self.folder / "stops.litertlm", [END, "?" + END])
        self.with_template(ONLY_STRINGS, self.folder / "stops.litertlm")
        code, text, _ = self.write("--no-test")
        self.assertEqual(code, 0, text)
        self.assertEqual(self.template(), FRONT + ONLY_STRINGS)
        self.assertEqual(entries(self.new), ["?" + END, END])
        self.assertTrue(stop_list.returned(self.old, self.new)("Yes", "Yes?"))
        self.assertTrue(compare_weights(File(self.old), File(self.new), 1).passed)
        self.again()
        code, text, _ = self.write("--form", stop_list.FORM)  # only what was asked for, and a word about the rest
        self.assertEqual(code, 0, text)
        self.assertEqual(self.template(), ONLY_STRINGS)
        self.assertIn("look at   LiteRT-LM", text)
        self.assertIn("metadata.message_text", text)
        self.assertTrue(stop_list.returned(self.old, self.new)("Yes", "Yes?"))

    def test_cannot_mend(self):
        self.with_template(PICTURES)
        for words in ((), ("--in-place",), FORM):
            code, text, report = self.write(*words, "--no-test")
            self.assertEqual(code, 3, text)
            self.assertIn("--form text.original --original MODEL", text)
            self.assertFalse(self.new.exists())
            self.assertFalse(report["changed"])
            self.again()

    def test_test_sees_it(self):
        """Also when both files have the fault."""
        same = Container(self.old)
        pack.write_sections(self.new, [(s.number, s.items, lambda s=s: [same.data(s)]) for s in same.sections], same.system, same.version)
        report = test_report(self.old, self.new, tell=lambda line: None)
        self.assertEqual((report["exit"], report["checks"][0]["name"]), (1, "template"))
        self.assertIn("loses the question", report["checks"][0]["sentence"])
        self.assertIn("metadata.message_text", report["verdict"])
        self.assertIn("--form metadata.message_text", message_text.copied(self.old))

    def test_test_names_the_command_that_works(self):
        """The advice of `test` and of the notes is that of `look`."""
        self.with_template(PICTURES)
        report = test_report(self.old, self.old, tell=lambda line: None)
        self.assertEqual((report["exit"], report["checks"][0]["name"]), (1, "template"))
        for said in report["verdict"], report["checks"][0]["now"], message_text.copied(self.old), fast("look", self.old)[1]:
            self.assertIn("--form text.original --original MODEL", said)
            self.assertNotIn("metadata.message_text", said)

    def test_another_template_is_a_change(self):
        notes = settings(self.old)
        notes.jinja_prompt_template = FRONT + ONLY_STRINGS + "x"
        with_notes(self.old, self.new, notes.SerializeToString())
        line = compare_weights(File(self.old), File(self.new), 1)
        self.assertIn("jinja_prompt_template", line.sentence)

    def test_no_template_library(self):
        with mock.patch.dict(sys.modules, {"fast.chat_template": None}):
            stops = stop_list.StopList(Container(self.old), only=None)
        self.assertIsNone(stops.section)
        self.assertEqual([*message_text.told(stops.report())], ["look at   " + message_text.NO_LIBRARY])

    def test_no_runtime(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            message_text.runs.cache_clear()
            self.assertTrue(message_text.runs(ADDS, "HF_Tokenizer_Zlib", b""))
        message_text.runs.cache_clear()


if __name__ == "__main__":
    unittest.main()
