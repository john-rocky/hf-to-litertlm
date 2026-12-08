#!/usr/bin/env python3
"""scripts/chat_template_dual.py on templates with transformers' assistant-mask markers ({% generation %} /
{% endgeneration %}, the LFM2.5 base templates' form among them): the runtime render must equal transformers' after
the markers are neutralized, whitespace control included.

    python3 scripts/test_chat_template_generation.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_template_dual import Q, neutralize_generation, prove, reference_render, runtime_render  # noqa: E402

CHATML = ("{%- for m in messages -%}{%- if m['role'] == 'assistant' -%}<|im_start|>assistant\n"
          "{%- generation -%}{{ m['content'] }}{%- endgeneration -%}<|im_end|>\n"
          "{%- else -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endif -%}{%- endfor -%}"
          "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}")


class Generation(unittest.TestCase):
    def test_markers_neutralized_keep_whitespace_control(self):
        out, n = neutralize_generation("a {%- generation -%} b {% endgeneration %} c {%generation%}{%- endgeneration%}")
        self.assertEqual(n, 4)
        self.assertEqual(out, "a {%- if true -%} b {% endif %} c {% if true %}{%- endif %}")

    def test_dash_markers_stop_the_runtime_and_prove_after_the_edit(self):
        turns = [("user", Q)]
        self.assertFalse(runtime_render(CHATML, turns, "string", {})["ok"])  # minijinja: unknown statement
        record, final = prove(CHATML)
        self.assertTrue(record["pass"], record["reason"])
        self.assertIn("generation", record["form"])
        self.assertEqual(record["edits"]["generation_markers"], 2)
        history = [("user", Q), ("assistant", "Paris."), ("user", Q)]
        self.assertEqual(runtime_render(final, history, "string", {})["text"],
                         reference_render(CHATML, history, "string", {})["text"])

    def test_no_markers_unchanged(self):
        plain = CHATML.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
        record, _ = prove(plain)
        self.assertNotIn("generation_markers", record["edits"])


if __name__ == "__main__":
    unittest.main()
