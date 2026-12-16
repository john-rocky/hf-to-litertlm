"""Offline checks for the three-turn proof and the post-export prompt comparison."""
import datetime
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_template_dual as dual
import convert
import desk_render as dr
from failure_line import hint_for

LOOP = "{% for m in messages %}{{ m.role }}:{% if m.role == 'assistant' %}"
END = "{% endif %}{{ m.content }}|{% endfor %}{% if add_generation_prompt %}reply:{% endif %}"
THINK = "<think>{{ m.reasoning_content | default('') }}</think>"
SCAN = ("{% set ns = namespace(last_query_index=-1, last_user_idx=-1, last_assistant_index=-1) %}"
        "{% for m in messages %}{% if m.role == 'user' %}{% set ns.last_query_index = loop.index0 %}"
        "{% set ns.last_user_idx = loop.index0 %}{% elif m.role == 'assistant' %}"
        "{% set ns.last_assistant_index = loop.index0 %}{% endif %}{% endfor %}")
LATEST = "loop.index0 > ns.last_query_index"
SWITCH = "preserve_thinking | default(false) or loop.revindex == 1"
BAD = LOOP + END + "{% if not add_generation_prompt %}placeholder{% endif %}"


def conditional(test, body=THINK):
    return "{% if " + test + " %}" + body + "{% endif %}"


def tokenizer(source):
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"a": 0})), chat_template=source)


class History(unittest.TestCase):
    def repaired(self, source):
        old, _ = dual.prove(source, history=False)
        self.assertTrue(old["pass"], old["reason"])
        self.assertNotIn("history", old)
        record, text = dual.prove(source)
        self.assertTrue(record["pass"], record["reason"])
        self.assertEqual(record["final_sha256"], dual.sha(text))
        self.assertTrue(record["history"]["original_failures"])
        self.assertEqual(dual.history_failures(text), [])
        self.assertTrue(record["history"]["pass"])
        return record["history"], text

    def test_older_form_and_protected_text(self):
        protected = ("loop.last {# loop.last #}{{ 'loop.last }}' }}{% raw %}{{ loop.last }}{% endraw %}")
        for test in ("loop.last", LATEST, "not (loop.index0 < ns.last_user_idx)"):
            with self.subTest(test=test):
                history, final = self.repaired(protected + SCAN + LOOP + conditional(test) + END)
                self.assertIn(protected, final)
                self.assertEqual(len(history["edit"]), 1)
                self.assertNotIn("kept_think_block", history)
                chat = [dr.user_msg("one"), dr.assistant_msg("answer", "secret")]
                self.assertNotIn("secret", dual.render_native(final, chat, False))

    def test_refill_at_third_message(self):
        source = SCAN + LOOP + conditional("loop.index0 == ns.last_assistant_index and m.reasoning_content") + END
        history, _ = self.repaired(source)
        self.assertEqual(history["original_failures"][0], "rt/on/unset/3 refill")
        self.assertEqual(history["edit"], ["loop.index0 == ns.last_assistant_index -> false"])

    def test_assistant_opening_without_the_flag(self):
        source = "{% for m in messages %}<{{ m.role }}>{{ m.content }}<end>{% endfor %}{{ '<assistant>' }}"
        history, final = self.repaired(source)
        self.assertEqual(len(history["edit"]), 1)
        self.assertNotIn("kept_think_block", history)
        chat = [dr.user_msg("one")]
        self.assertEqual(dual.render_native(final, chat, False), "<user>one<end>")
        self.assertEqual(dual.render_native(final, chat, True), "<user>one<end><assistant>")
        for other in (source.replace("{{ '<assistant>' }}", ""), source + "{% if x %}{% endif %}",
                      source + "{{ add_generation_prompt }}"):
            self.assertIsNone(dual.guard_generation_prompt(other))

    def test_two_independent_conditions(self):
        source = SCAN + LOOP + conditional("loop.last", "A") + conditional(LATEST, "B") + END
        history, _ = self.repaired(source)
        self.assertEqual(len(history["edit"]), 2)

    def test_inline_strip_only(self):
        source = (LOOP + "{% if add_generation_prompt and '</think>' in m.content %}"
                  "{{ m.content.split('</think>')[-1] }}{% else %}{{ m.content }}{% endif %}"
                  "{% else %}{{ m.content }}{% endif %}{% endfor %}" + conditional("add_generation_prompt", "GO"))
        history, final = self.repaired(source)
        self.assertEqual(history["edit"], ["add_generation_prompt -> true"])
        self.assertTrue(all(c.startswith("i/on/") for c in history["original_failures"]))
        self.assertTrue(final.endswith(conditional("add_generation_prompt", "GO")))

    def test_switch_and_exact_kept_block(self):
        for switch in (SWITCH, "not (truncate_history_thinking | default(true)) or loop.revindex == 1"):
            with self.subTest(switch=switch):
                history, final = self.repaired(LOOP + conditional(switch) + END)
                self.assertEqual(history["kept_think_block"], "<think></think>")
                chat = [dr.user_msg("one"), dr.assistant_msg("answer", "kept"), dr.user_msg("two")]
                self.assertIn("<think>kept</think>answer", dual.render_native(final, chat, True))

    def test_exact_candidate_wins_over_kept_block(self):
        history, _ = self.repaired(LOOP + conditional("preserve_thinking | default(false) or loop.last") + END)
        self.assertEqual(history["edit"], ["loop.last -> false"])
        self.assertNotIn("kept_think_block", history)

    def test_tool_round_trip(self):
        tools = ("{% if tools %}{{ tools | tojson(ensure_ascii=False) }}{% endif %}")
        call = ("{% if m.tool_calls %}{% set args = m.content.split(',') %}"
                "{{ args|length }}{{ m.tool_calls[0].function.name }}{% endif %}")
        tail = END.replace("{{ m.content }}", "{{ m.content }}" + call)
        history, _ = self.repaired(tools + SCAN + LOOP + conditional(LATEST) + tail)
        self.assertEqual(history["tools"], "assistant think block only")

    def test_tool_call_rules_out_the_shorter_history(self):
        # The older form would omit the call. Keeping the thought preserves it.
        call = conditional("m.tool_calls", "CALL")
        history, _ = self.repaired(SCAN + LOOP + conditional(LATEST, THINK + call) + END)
        self.assertEqual(history["tools"], "equal")
        self.assertEqual(history["kept_think_block"], "<think></think>")

    def test_cannot_drop_a_call_or_change_the_generation_prompt(self):
        for bad in (SCAN + LOOP + conditional(LATEST, "latest" + conditional("m.tool_calls", "CALL")) + END,
                    LOOP + conditional(SWITCH, "<think></think>") + END,
                    LOOP + conditional(SWITCH, THINK + "other") + END,
                    "{% set show = preserve_thinking | default(false) %}" + LOOP
                    + conditional("show or loop.revindex == 1") + END + conditional("show", "changed"),
                    BAD):
            with self.subTest(bad=bad):
                record, _ = dual.prove(bad)
                self.assertFalse(record["pass"])
                self.assertTrue(record["reason"].startswith("the second message of a chat would fail on the runtime:"))
                self.assertIn(record["history"]["failures"][0], record["reason"])

    def test_unchanged_and_opt_out(self):
        source = "{% for m in messages %}{{ m.content }}{% endfor %}"
        current, text = dual.prove(source)
        legacy, old = dual.prove(source, history=False)
        self.assertEqual(text, old)
        self.assertIsNone(current.pop("history")["edit"])
        self.assertEqual(current, legacy)
        self.assertTrue(dual.prove(BAD, history=False)[0]["pass"])

    def test_prepare_stops_with_history_hint(self):
        with tempfile.TemporaryDirectory() as work, patch("transformers.AutoTokenizer.from_pretrained",
                                                         return_value=tokenizer(BAD)):
            report = {"decisions": {}}
            with self.assertRaises(SystemExit) as stop:
                convert.prepare_template(report, Path(work), Path(work))
            self.assertEqual(stop.exception.code, 3)
            self.assertFalse(report["decisions"]["template"]["history"]["pass"])
            self.assertFalse((Path(work) / "chat_template.bundle.jinja").exists())
            self.assertIn("three-turn", hint_for("template", dual.prove(BAD)[0]["reason"]))


class Rendering(unittest.TestCase):
    def compare(self, tok, record, renders):
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok), \
                patch.object(convert, "read_runtime_renders", return_value=renders):
            return convert.check_runtime_template({"decisions": {}}, None, "", record)

    def test_engine_accepts_only_the_recorded_insertion(self):
        source = LOOP + conditional(SWITCH) + END
        tok = tokenizer(source)
        proof, final = dual.prove(source, tokenizer=tok)
        got = {n: dual.runtime_render(final, t, "parts", x)["text"] for n, t, x in dual.cases("")}
        self.assertIn("kept think", self.compare(tok, proof, got)["c3"])
        for name, text in (("c1", "<think></think>" + got["c1"]),
                           ("c3", got["c3"].replace("<think>", "<think>wrong")),
                           ("c3", got["c3"] + "!")):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.compare(tok, proof, {**got, name: text})
        with self.assertRaises(SystemExit):
            self.compare(tok, {**proof, "history": {}}, got)
        with self.assertRaises(SystemExit):
            self.compare(tok, proof, {**got, "c3": got["c3"].replace("<think></think>", "")})

    def test_methods(self):
        for method in ("title", "upper", "lower", "capitalize"):
            source = ("{# m.role.title() #}{% for m in messages %}{{ m['role']." + method +
                      "() + ':' + m.content }}{% endfor %}")
            proof, final = dual.prove(source)
            self.assertTrue(proof["pass"], proof["reason"])
            self.assertIn("| " + method, final)
            self.assertIn("{# m.role.title() #}", final)
        for expr in ("'ßword'.title()", "m.role.casefold()", "m.role.upper('x')"):
            proof, _ = dual.prove("{% for m in messages %}{{ " + expr + " }}{% endfor %}")
            self.assertFalse(proof["pass"])

    def test_marker_in_a_literal_is_preserved(self):
        literal = "{# {% generation %} #}{{ '{% endgeneration %}' }}"
        text, count = dual.neutralize_generation(literal + "{% generation %}a{% endgeneration %}")
        self.assertEqual(count, 2)
        self.assertTrue(text.startswith(literal))

    def test_alternate_keys_and_increment(self):
        source = ("{% for m in messages %}{{ m['from'] + ':' + m.value }}{% endfor %}"
                  "{% if add_generation_prompt %}reply{% endif %}")
        tok = tokenizer(source)
        proof, final = dual.prove(source, tokenizer=tok)
        self.assertTrue(proof["pass"], proof["reason"])
        self.assertFalse(dual.prove(source, history=False)[0]["pass"])
        got = {n: dual.runtime_render(final, t, "parts", x)["text"] for n, t, x in dual.cases("")}
        self.assertEqual(self.compare(tok, proof, got)["c3"], "string")
        got["c3"] = "user:" + dual.Q2 + "reply"
        self.assertEqual(self.compare(tok, proof, got)["c3"], "string increment")
        for key in ("m.role", "m['content']", "m.get('role')"):
            mixed = source.replace("m.value", "m.value + " + key)
            self.assertEqual(dual.rewrite_message_keys(mixed), (mixed, 0))

    def test_fixed_date_and_system_settings(self):
        source = ("{% if not tools is defined %}{% set tools = none %}{% endif %}"
                  "{% if tools is not none %}TOOLS{% endif %}{{ strftime_now('%d %B %Y') }}"
                  "{% if messages[0].role == 'system' %}{% set s = messages[0].content %}"
                  "{% if '/brief' in s %}BRIEF{% endif %}{{ s.replace('/brief', '').rstrip() }}{% endif %}"
                  + LOOP + END)
        proof, final = dual.prove(source, tokenizer=tokenizer(source))
        self.assertTrue(proof["pass"], proof["reason"])
        rendered = dual.render_native(final, dual.messages([("system", "/brief abc"), ("user", "ok")], "parts"), True)
        self.assertTrue(rendered.startswith("01 January 2026BRIEF abc"))
        self.assertTrue(dual.render_native(final, [dr.user_msg("ok")], True, {"tools": []}).startswith("TOOLS"))

    def test_midnight_allows_only_dates_seen_during_engine_render(self):
        source = "{{ strftime_now('%Y-%m-%d') }}:2020-03-04 " + LOOP + END
        tok = tokenizer(source)
        proof, final = dual.prove(source, tokenizer=tok)
        before = datetime.datetime(2026, 7, 2, 23, 59, tzinfo=datetime.timezone.utc)
        after = before + datetime.timedelta(minutes=1)
        got = {n: dual.runtime_render(final, t, "parts", x)["text"].replace(
            "2026-01-01", "2026-07-02" if n == "c1" else "2026-07-03") for n, t, x in dual.cases("")}
        with patch.object(convert, "datetime") as clock:
            clock.datetime.now.side_effect = [before, after] * 3
            self.assertEqual(self.compare(tok, proof, got)["c2"], "string")
            for bad in (got["c1"].replace("2020-03-04", "2020-03-05"), got["c1"].replace("07-02", "07-04")):
                with self.assertRaises(SystemExit):
                    self.compare(tok, proof, {**got, "c1": bad})


if __name__ == "__main__":
    unittest.main()
