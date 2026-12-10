#!/usr/bin/env python3
"""scripts/convert.py replace_eos_variable / inline_eos_token: a chat template that writes eos_token inside the turns
the runtime renders gets the eos string as a literal (the runtime renders the variable as ""), only when the edited
template then renders transformers' prompt (real eos_token) on every case. A template whose eos_token sits only in the
no-generation branch (Phi) is left alone. Needs the conversion environment (transformers, minijinja).

    python3 scripts/test_eos_literal.py
"""
import importlib.util
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("convert", HERE / "convert.py")
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)

# allenai/OLMoE-1B-7B-0125-Instruct @ b89a7c4b tokenizer_config.json chat_template; eos_token '|||IP_ADDRESS|||'
OLMOE = ("{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\n' + "
         "message['content'] + '\n' }}{% elif message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + "
         "'\n' }}{% elif message['role'] == 'assistant' %}{% if not loop.last %}{{ '<|assistant|>\n'  + "
         "message['content'] + eos_token + '\n' }}{% else %}{{ '<|assistant|>\n'  + message['content'] + eos_token }}"
         "{% endif %}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
         "{% endfor %}")
# the TinyLlama-1.1B-Chat-v1.0 / Zephyr form: eos_token after every message
TINY = ("{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] + "
        "eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] + eos_token }}\n"
        "{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n"
        "{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}")
# microsoft/Phi-tiny-MoE-instruct: eos_token only when no generation prompt is asked for
PHI = ("{% for message in messages %}{{'<|' + message['role'] + '|>' + '\n' + message['content'] + '<|end|>\n' }}"
       "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% else %}{{ eos_token }}{% endif %}")


def transformers_render(template, turns, eos):
    from transformers.utils.chat_template_utils import render_jinja_template
    from chat_template_dual import messages
    out = render_jinja_template(conversations=[messages(turns, "string")], chat_template=template,
                                add_generation_prompt=True, bos_token="", eos_token=eos)
    return (out[0] if isinstance(out, tuple) else out)[0]


class Replace(unittest.TestCase):
    def test_variable_outside_quotes_only(self):
        text = "{{ m['content'] + eos_token + ' (eos_token)' }} eos_token {% if eos_token %}x{% endif %}"
        got, n = cv.replace_eos_variable(text, "</s>")
        self.assertEqual(n, 2)
        self.assertEqual(got, "{{ m['content'] + '</s>' + ' (eos_token)' }} eos_token {% if '</s>' %}x{% endif %}")

    def test_assigned_or_looped_not_edited(self):
        for text in ("{% set eos_token = '</s>' %}{{ eos_token }}", "{% for eos_token in x %}{{ eos_token }}{% endfor %}"):
            self.assertEqual(cv.replace_eos_variable(text, "</s>"), (text, 0))

    def test_attribute_comment_and_braces_in_strings(self):
        self.assertEqual(cv.replace_eos_variable("{{ tokenizer.eos_token }}", "</s>"), ("{{ tokenizer.eos_token }}", 0))
        self.assertEqual(cv.replace_eos_variable("{# eos_token #}{{ eos_token }}", "</s>"),
                         ("{# eos_token #}{{ '</s>' }}", 1))
        self.assertEqual(cv.replace_eos_variable("{{ 'a }} eos_token' + eos_token }}", "</s>"),
                         ("{{ 'a }} eos_token' + '</s>' }}", 1))


class Inline(unittest.TestCase):
    def run_case(self, template, eos):
        from chat_template_dual import prove
        proof, final = prove(template)
        self.assertTrue(proof["pass"], proof["reason"])
        return final, cv.inline_eos_token(final, template, eos, proof["basis"])

    def test_olmoe_gets_the_literal(self):
        final, (edited, n) = self.run_case(OLMOE, "|||IP_ADDRESS|||")
        self.assertEqual(n, 2)
        from chat_template_dual import cases, runtime_render
        c3 = next(t for name, t, _ in cases(OLMOE) if name == "c3")
        want = transformers_render(OLMOE, c3, "|||IP_ADDRESS|||")
        self.assertIn("|||IP_ADDRESS|||\n<|user|>", want)
        self.assertEqual(runtime_render(edited, c3, "parts", {})["text"], want)
        self.assertNotEqual(runtime_render(final, c3, "parts", {})["text"], want)   # the stop it removes

    def test_tinyllama_gets_the_literal(self):
        from chat_template_dual import cases, runtime_render
        _, (edited, n) = self.run_case(TINY, "</s>")
        self.assertEqual(n, 3)
        for name, t, x in cases(TINY):
            if x:
                continue
            self.assertEqual(runtime_render(edited, t, "parts", x)["text"], transformers_render(TINY, t, "</s>"), name)

    def test_eos_alias_in_a_parts_template(self):
        from chat_template_dual import Q, runtime_render
        template = ("{% set end = eos_token %}{% for m in messages %}"
                    "{% for p in m.content %}{{ p.text }}{% endfor %}{{ end }}{% endfor %}")
        _, (edited, n) = self.run_case(template, "<end>")
        self.assertEqual(n, 1)
        self.assertEqual(runtime_render(edited, [("user", Q)], "parts", {})["text"], Q + "<end>")

    def test_sentencepiece_bundle_left_alone(self):
        from chat_template_dual import prove
        proof, final = prove(TINY)
        self.assertEqual(cv.inline_eos_token(final, TINY, "</s>", proof["basis"], sp_bundle=True), (final, 0))

    def test_edit_dropped_when_the_runtime_render_differs(self):
        """the keep-only-when-equal check: a runtime render that does not equal transformers' drops the edit"""
        from unittest import mock
        import chat_template_dual
        from chat_template_dual import prove
        proof, final = prove(OLMOE)
        with mock.patch.object(chat_template_dual, "runtime_render", lambda *a, **k: {"ok": True, "text": "x"}):
            self.assertEqual(cv.inline_eos_token(final, OLMOE, "|||IP_ADDRESS|||", proof["basis"]), (final, 0))

    def test_edit_dropped_when_it_breaks_the_multi_turn_rule(self):
        """eos_token in the turns and in the no-generation branch: the cases (generation prompt on) pass, but the history
        render would end with an eos the next render lacks, which fails message 2 on the device"""
        both = ("{% for message in messages %}{{ '<|' + message['role'] + '|>\n' + message['content'] + eos_token + "
                "'\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% else %}{{ eos_token }}"
                "{% endif %}")
        final, (edited, n) = self.run_case(both, "</s>")
        self.assertEqual((edited, n), (final, 0))

    def test_olmoe_edit_keeps_the_multi_turn_rule(self):
        from chat_template_dual import cases, messages, render_native
        _, (edited, n) = self.run_case(OLMOE, "|||IP_ADDRESS|||")
        c3 = next(t for name, t, _ in cases(OLMOE) if name == "c3")
        old = render_native(edited, messages(c3[:-1], "parts"), False)
        self.assertTrue(render_native(edited, messages(c3, "parts"), True).startswith(old))
        self.assertTrue(old.endswith("|||IP_ADDRESS|||"))

    def test_eos_only_under_enable_thinking_left_alone(self):
        """an eos that matters only in c4 (enable_thinking) is not edited: the runtime check reads c1-c3 only"""
        think = ("{% for message in messages %}{{ '<|' + message['role'] + '|>\n' + message['content'] + '\n' }}"
                 "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}"
                 "{% if enable_thinking is defined and not enable_thinking %}{{ eos_token }}{% endif %}{% endif %}")
        from chat_template_dual import cases
        self.assertIn("c4_false", [name for name, _, _ in cases(think)])
        final, (edited, n) = self.run_case(think, "</s>")
        self.assertEqual((edited, n), (final, 0))

    def test_phi_left_alone(self):
        final, (edited, n) = self.run_case(PHI, "<|endoftext|>")
        self.assertEqual((edited, n), (final, 0))

    def test_unsafe_eos_left_alone(self):
        final, (edited, n) = self.run_case(TINY, "it's")
        self.assertEqual((edited, n), (final, 0))


if __name__ == "__main__":
    unittest.main()
