"""Prompts of the file, even when the questions all have the same answer."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from fast import asking, choose_steps, right
from fast.container import Container
from tests.test_text_original import about, copy
from tests.tiny_file import write_tiny_file


class Prompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        place = tempfile.TemporaryDirectory()
        cls.addClassCleanup(place.cleanup)
        cls.folder = Path(place.name)
        cls.model = cls.folder / "tiny.litertlm"
        write_tiny_file(cls.model)
        cls.template = about(Container(cls.model)).jinja_prompt_template
        second = r"{% if messages|length == 3 and messages[-1].role == 'user' %}{{ 'old\n' }}{% endif %}"
        cls.old = cls.ask("old", cls.template + second)
        cls.new = cls.ask("new", cls.template + second.replace(r"old\n", r"new\t"))

    @classmethod
    def ask(cls, name, template, override=None, gemma=False):
        meta = about(Container(cls.model))
        meta.jinja_prompt_template = template
        if gemma:
            meta.llm_model_type.gemma3.SetInParent()
        if not template:
            meta.ClearField("jinja_prompt_template")
            meta.prompt_templates.user.prefix = "U["
            meta.prompt_templates.user.suffix = "]"
            meta.prompt_templates.model.prefix = "A["
            meta.prompt_templates.model.suffix = "]"
        model = copy(cls.model, cls.folder / (name + ".litertlm"), meta=meta)
        out = model.with_suffix(".replies")
        asking.ask(model, out, ["sums"], first=1, cpu=True, threads=1, tokens=2, template=override)
        return out

    def compare(self, old, new):
        with redirect_stdout(io.StringIO()) as output:
            code = right.compare([old, new])
        return code, [s for s in output.getvalue().splitlines() if s.startswith("look at   Prompt for ")]

    def test_second_turn(self):
        self.assertEqual(right.load(self.old)[1], right.load(self.new)[1])
        code, lines = self.compare(self.old, self.new)
        self.assertEqual(len(lines), 1)
        self.assertIn("second turn differs (character 101,", lines[0])
        self.assertIn(r"old\n", lines[0])
        self.assertIn(r"new\t", lines[0])
        self.assertIn("authors", lines[0])
        self.assertEqual(code, self.compare(self.old, self.older())[0])

    def test_difference_at_the_end_still_clears(self):
        from test_compare_replies import both_wordings, command

        old, new = both_wordings(1000)
        old[0]["template_prompts"] = {"second turn": "same"}
        new[0]["template_prompts"] = {"second turn": "same\r"}
        code, text = command(old, new)
        self.assertIn(r"character 5, REFERENCE '', NEW '\r'", text)
        self.assertTrue(text.endswith("CLEAR\n"))
        self.assertEqual(code, 0)

    def older(self):
        path = self.folder / "older.replies"
        head, *rows = self.new.read_text().splitlines()
        head = json.loads(head)
        head.pop("template_prompts", None)
        path.write_text("\n".join([json.dumps(head), *rows]) + "\n")
        return path

    def test_older_on_either_side(self):
        older = self.older()
        self.assertFalse(self.compare(self.old, older)[1])
        self.assertFalse(self.compare(older, self.old)[1])

    def test_system_and_same_template(self):
        refuse = "{% if messages[0].role == 'system' %}{{ raise_exception('no system') }}{% endif %}"
        plain = self.ask("plain", self.template)
        first = self.ask("first", refuse + self.template)
        other = self.ask("other", refuse + self.template)
        self.assertFalse(self.compare(first, other)[1])
        for a, b, side in ((plain, first, "NEW"), (first, plain, "REFERENCE")):
            line, = self.compare(a, b)[1]
            self.assertIn("system", line)
            self.assertIn(side + " refused", line)

    def test_switch_tools_and_date_despite_override(self):
        extra = ("{% if messages|length == 3 and messages[-1].role == 'user' %}"
                 "{{ strftime_now('%Y-%m-%d') }}{% if enable_thinking is defined %}"
                 "{{ 'think' if enable_thinking else 'direct' }}{% endif %}{% endif %}"
                 "{% if tools %}{{ tools[0].function.name }}{% if messages[-1].role == 'tool' %}"
                 "{{ messages[1].tool_calls[0].function.arguments.city }}{{ messages[-1].content[0].response.sky }}"
                 "{% endif %}{% endif %}")
        override = self.folder / "override.jinja"
        override.write_text(self.template)
        path = self.ask("switch", self.template + extra, override)
        prompts = right.load(path)[0]["template_prompts"]
        self.assertTrue(prompts["second turn"].endswith("2000-01-02"))
        self.assertTrue(prompts["second turn, thinking off"].endswith("direct"))
        self.assertTrue(prompts["second turn, thinking on"].endswith("think"))
        self.assertTrue(prompts["tool definition"].endswith("get_weather"))
        self.assertTrue(prompts["tool call and result"].endswith("get_weatherLyonclear"))
        self.assertEqual(len(self.compare(self.old, path)[1]), 5)

    def test_prefixes(self):
        path = self.ask("words", "")
        self.assertEqual(right.load(path)[0]["template_prompts"]["second turn"],
                         "U[What is the capital of France?]A[The capital of France is Paris.]U[And of Italy?]A[")

    def test_native_gemma_prefixes(self):
        from fast.ask_prompt import record

        head, rows = right.load(self.ask("gemma", "", gemma=True))
        prompt = "<start_of_turn>user\nWhat is 17 + 25? Answer briefly.<end_of_turn>\n<start_of_turn>model\n"
        self.assertEqual(rows[0]["prompt_sha256"], record(prompt, 0)["prompt_sha256"])
        self.assertIn("<start_of_turn>user", head["template_prompts"]["second turn"])

    def test_choose_only_needs_two_templates_with_from(self):
        for mode, args in (("from", {"old": "old"}), ("choose", {}), ("model", {"automatic": True})):
            with self.subTest(mode), choose_steps.working(self.folder / mode, args) as work:
                sampled = []
                for name in ("old", "row", "down", "old"):
                    step = dict(words=["ask", name], done=True)
                    if work.options(step, ())["env"].get("FAST_ASK_PROMPTS") != "0":
                        sampled.append(name)
                    work.steps.append(step)
                self.assertEqual(sampled, ["old", "row"] if mode == "from" else [])
