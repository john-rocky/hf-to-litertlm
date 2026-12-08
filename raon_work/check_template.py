#!/usr/bin/env python3
"""check_template.py AUTHOR_TEMPLATE LITE_TEMPLATE

The bundle's template (chat_template.lite.jinja) against the author's chat_template.jinja: the lite template
rendered in minijinja 2.14 set up as the LiteRT-LM 0.18 runtime sets it up (the runtime's rewrites; content as text
parts and as strings) must equal transformers' render of the author's template byte for byte on the cases of
scripts/chat_template_dual.py plus an assistant turn with a closed think block before a newer user turn.

The author's template does not render on the runtime: its `{%- generation %}` / `{%- endgeneration %}` training
markers (they render nothing) escape the runtime's rewrite, which removes only `{% generation %}`, and minijinja has
no such statement. The lite template is the author's without those two lines.
Exit 0 = every case equal.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from chat_template_dual import Q, Q2, ANS, cases, reference_render, runtime_render  # noqa: E402

THINK_TURN = "<think>\nworking it out\n</think>\n\n" + ANS


def main():
  orig = open(sys.argv[1]).read()
  lite = open(sys.argv[2]).read()
  all_cases = cases(orig) + [("c5_think_history", [("user", Q), ("assistant", THINK_TURN), ("user", Q2)], {})]
  ok = True
  for name, turns, extra in all_cases:
    ref = reference_render(orig, turns, "string", extra)
    for form in ("parts", "string"):
      got = runtime_render(lite, turns, form, extra)
      same = ref["ok"] and got["ok"] and ref["text"] == got["text"]
      ok &= same
      print(f"{name:18s} {form:6s} {'equal' if same else 'DIFFERS'}"
            + ("" if same else f"\n  ref {json.dumps(ref)[:300]}\n  got {json.dumps(got)[:300]}"))
  print("PASS" if ok else "FAIL")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
