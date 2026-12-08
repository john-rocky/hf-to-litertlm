#!/usr/bin/env python3
"""check_template.py SNAPSHOT LITE_TEMPLATE

The bundle's template (chat_template.lite.jinja) against the author's (the template transformers loads from the
repo snapshot: chat_template.jinja, else tokenizer_config.json's; convert_klm.author_template): the
LiteRT-LM 0.18 runtime's render of the lite template (minijinja 2.14 with the runtime's rewrites, content as text
parts and as strings) must equal transformers' render of the author's template byte for byte on the cases of
scripts/chat_template_dual.py (user; system + user; user / assistant / user; enable_thinking true and false), plus
an assistant turn with a closed think block before a newer user turn (the author's template drops it).

The author's template does not render on the runtime: `content.split('</think>', 1)[1]` becomes
`content | split('</think>', 1)[1]` (a syntax error), and its content reads expect strings. The lite template:
LiteRT-LM's format_content macro on each content read, the split written as `(content | split('</think>', 1))[1]`,
and the think block dropped from every assistant turn that carries one in its content, not only from those a newer
user turn follows. LiteRT-LM renders the conversation so far (ending with the latest reply, no generation prompt)
and requires the next render to start with it, so a reply rendered with its think block as the last turn and
without it one message later breaks the second message; the author's template does that when a reply's thought is
inside its content. litert-lm 0.18 hands the thought separately (reasoning_content), so the two templates render
the runtime's conversations alike. They differ exactly where an assistant turn whose content starts with a closed
think block comes after the last user turn (the author keeps the block there); `c6_trailing_think` shows one such
render (printed, not counted). Exit 0 = every counted case equal.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from chat_template_dual import Q, Q2, ANS, cases, reference_render, runtime_render  # noqa: E402

THINK_TURN = "<think>\nworking it out\n</think>\n\n" + ANS


def main():
  import importlib.util
  spec = importlib.util.spec_from_file_location("convert_klm", os.path.join(HERE, "convert_klm.py"))
  ck = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(ck)
  orig = ck.author_template(sys.argv[1])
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
  turns = [("user", Q), ("assistant", THINK_TURN)]
  ref, got = reference_render(orig, turns, "string", {}), runtime_render(lite, turns, "string", {})
  print(f"c6_trailing_think  string {'equal' if ref == got else 'differs (by design, not counted)'}")
  print("PASS" if ok else "FAIL")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
