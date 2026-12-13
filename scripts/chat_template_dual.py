#!/usr/bin/env python3
"""Make a chat template render on LiteRT-LM 0.18 the way transformers renders it, and prove it.

From litert-lm 0.18.0 the runtime renders the template with minijinja on native values: every
message `content` is a list of text parts, never a string (tools/chat_template_parts/README.md), and
a map has no Python methods. A template written for transformers then drops the message (`content =
''` when not a string), raises (`'...' + content`, `message.get('k')`: "map has no method named get")
or prints the list. The converter tries these edits when a render differs:
  0. transformers' assistant-mask markers `{% generation %}` / `{% endgeneration %}` render nothing, but the
     runtime's rewrite removes only that exact form and minijinja has no such statement (`{%- generation %}` stops
     the render): each marker becomes an `if true` / `endif` with the same whitespace control;
  1. `X.get('k')` -> `X['k']` (a missing key is undefined, which the runtime's `none` test reads as
     the None that .get returns); `(X['k'] if X['k'] is defined else none)` where the result meets
     an `is none` test. An explicit empty string or empty list default becomes a `default` filter;
  2. the dual form: LiteRT-LM's `format_content` macro prepended and every direct content read
     (`message.content`, `message['content']`, `messages[0].content`) routed through it;
  3. inline the tokenizer's EOS when needed, and its BOS if turns repeat it after the start;
  4. give an absent tools list the same zero length as in transformers.

    uv run python scripts/chat_template_dual.py <template.jinja> [--out final.jinja] [--json proof.json]

The candidate is rendered the runtime's way (tools/chat_template_prefix/desk_render.py: minijinja
2.14.0, the runtime's rewrites of Python idioms, `none` = undefined, bos_token = eos_token = "", and
the messages given as minijinja literals so no Python method leaks in); the reference is
transformers' own render of the original (the converter uses tokenizer.apply_chat_template with the
source's special tokens and accounts for a kept metadata BOS on the runtime side; the standalone
template-file check has no tokenizer and uses empty BOS and EOS), on c1 user,
c2 system + user, c3 user / assistant / user, c4 user with enable_thinking true and false (when the
template reads it). A template that renders parts itself (its parts render keeps every text) is
compared parts with parts; a template that needs the dual form is compared with the string render.
form = unchanged / generation / get / dual / eos / tools / bos and their joins; pass = every case
byte-identical. Exit 0 = pass, 1 = not. A template whose transformers render raises on a key the chat does not
carry (fields: {"title": ""}) is compared with transformers' render with that key "" on every message, the way
the runtime, which does not send it, renders it (empty_fields).

    uv run python scripts/chat_template_dual.py --runtime-render <bundle.litertlm>

prints the litert-lm runtime's own render (Conversation.render_message_to_string, CPU engine, no
compile cache) of c1-c3 as JSON, for scripts/convert.py to compare with the same reference.
"""
import argparse
import hashlib
import importlib.metadata
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "chat_template_prefix"))

# LiteRT-LM a8178d7d, models/qwen3/chat_template.jinja (Apache-2.0): the macro, byte for byte.
FORMAT_CONTENT = """{%- macro format_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is sequence -%}
        {%- for item in content -%}
            {%- if item['type'] == 'text' -%}
                {{- item['text'] -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}"""
MACRO_SOURCE = "LiteRT-LM a8178d7d models/qwen3/chat_template.jinja (format_content, Apache-2.0)"

QUOTED = r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\""
# the loop variable of `{% for m in messages %}`: its content reads are message reads under another name
LOOP_VAR = re.compile(r"\{%-?\s*for\s+([A-Za-z_]\w*)\s+in\s+(?:messages|loop_messages)\b")
GET = (r"(?P<obj>\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[[^\[\]]*\])*)\.get\(\s*(?P<key>'[^'\\]*'|\"[^\"\\]*\")"
       r"\s*(?:,\s*(?P<default>''|\"\"|\[\s*\])\s*)?\)"
       r"(?P<none>\s+is\s+(?:not\s+)?none\b)?")
# a content read of any name, for naming what a failed proof left unwrapped
ANY_ACCESS = re.compile(r"\b[A-Za-z_][\w\[\]0-9]*(?:\.content|\[\s*['\"]content['\"]\s*\])")

Q = "What is the capital of France?"
SYS = "You are a concise, helpful assistant. Preserve system marker SYS_AUDIT_314159."
ANS = "Paris is the capital of France. ASSISTANT_AUDIT_271828."
Q2 = "Which country is Paris in? USER_SECOND_161803."
LEAK = re.compile(r"\[\s*\{\s*['\"](?:type|text)['\"]\s*:")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def edit_expressions(source, pattern, replace):
    """Apply `replace` to the matches of `pattern` inside {{ }} / {% %} only, never inside a
    comment, a string literal or the text between tags. Returns (text, count)."""
    token = re.compile(pattern + "|" + QUOTED)
    pieces, pos, count = [], 0, 0
    while pos < len(source):
        start = re.search(r"\{[{%#]", source[pos:])
        if start is None:
            pieces.append(source[pos:])
            break
        a = pos + start.start()
        pieces.append(source[pos:a])
        opener = source[a:a + 2]
        closer = {"{{": "}}", "{%": "%}", "{#": "#}"}[opener]
        quote, escaped, b = None, False, a + 2
        while b < len(source):
            char = source[b]
            if escaped:
                escaped = False
            elif quote:
                if char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif opener != "{#" and char in "'\"":
                quote = char
            elif source.startswith(closer, b):
                break
            b += 1
        body = source[a + 2:b]

        def sub(match):
            nonlocal count
            if match.group(0).startswith(('"', "'")):
                return match.group(0)
            count += 1
            return replace(match)

        pieces.append(opener + (body if opener == "{#" else token.sub(sub, body)) + source[b:b + 2])
        pos = b + 2
    return "".join(pieces), count


GENERATION = re.compile(r"\{%(-?)\s*(end)?generation\s*(-?)%\}")


def neutralize_generation(source):
    """Each `{% generation %}` / `{% endgeneration %}` (any whitespace control) as `{% if true %}` / `{% endif %}`
    with the same `-` on each side: it renders nothing, as the marker does in transformers, and trims the same
    whitespace. Returns (template, count)."""
    def repl(m):
        return "{%" + m.group(1) + (" endif " if m.group(2) else " if true ") + m.group(3) + "%}"
    return GENERATION.subn(repl, source)


def rewrite_get(source):
    """Rewrite map lookups, preserving explicit empty defaults and none tests."""
    counts = {"get->index": 0, "get->defined-or-none": 0, "get->default-filter": 0}

    def rep(m):
        index = f"{m.group('obj')}[{m.group('key')}]"
        if m.group("default") is not None:
            counts["get->default-filter"] += 1
            return f"({index} | default({m.group('default')})){m.group('none') or ''}"
        if m.group("none"):
            counts["get->defined-or-none"] += 1
            return f"({index} if {index} is defined else none){m.group('none')}"
        counts["get->index"] += 1
        return index

    text, _ = edit_expressions(source, GET, rep)
    return text, {k: v for k, v in counts.items() if v}


def loop_vars(source):
    """Names a template loops over its messages with ({% for m in messages %}, also messages[1:] or a filter), read
    from jinja2's parse tree, so a loop inside a comment or a string names nothing; the regex when it does not parse."""
    import jinja2
    from jinja2 import nodes
    try:
        tree = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).parse(source)
    except jinja2.TemplateError:
        return set(LOOP_VAR.findall(source))
    names = set()
    for loop in tree.find_all(nodes.For):
        # messages, messages[1:], messages | reverse, messages + [...]: the messages name anywhere in what is looped
        over = [loop.iter] if isinstance(loop.iter, nodes.Name) else list(loop.iter.find_all(nodes.Name))
        if any(n.name in ("messages", "loop_messages") and n.ctx == "load" for n in over) and \
                isinstance(loop.target, nodes.Name):
            names.add(loop.target.name)
    return names


def wrap_content_reads(source):
    """The dual form: every direct content read through format_content, the macro in front."""
    names = sorted({"message", *loop_vars(source)} - {"messages"})
    access = (r"\b(?:messages\[0\]|" + "|".join(map(re.escape, names)) + r")"
              r"(?:\.content|\[\s*['\"]content['\"]\s*\])")
    body, n = edit_expressions(source, access, lambda m: "format_content(" + m.group(0) + ")")
    return FORMAT_CONTENT + "\n" + body, n


def cases(source):
    c = [("c1", [("user", Q)], {}),
         ("c2", [("system", SYS), ("user", Q)], {}),
         ("c3", [("user", Q), ("assistant", ANS), ("user", Q2)], {})]
    if "enable_thinking" in source:
        c += [("c4_true", [("user", Q)], {"enable_thinking": True}),
              ("c4_false", [("user", Q)], {"enable_thinking": False})]
    return c


def messages(turns, form, fields=None):
    """The chat of a case; `fields` = extra keys on every message (the reference's empty message fields, below)."""
    return [{"role": r, "content": t if form == "string" else [{"type": "text", "text": t}], **(fields or {})}
            for r, t in turns]


def literal(value):
    """A minijinja literal for a JSON-like value (native maps and lists: no Python methods)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "none"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {literal(v)}" for k, v in value.items()) + "}"
    raise TypeError(type(value).__name__)


def _result(fn):
    try:
        return {"ok": True, "text": fn()}
    except Exception as e:  # noqa: BLE001 — a template error is a result here
        return {"ok": False, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}


def render_native(source, chat, add_generation_prompt, extra=None):
    """Render native MiniJinja maps and sequences, including multimodal content parts."""
    import desk_render
    body = desk_render.none_test_to_undefined(desk_render.edit_for_minijinja(source))
    env = desk_render.make_minijinja_env()
    env.add_template("t", "{% set messages = " + literal(chat) + " %}" + body)
    return env.render_template("t", add_generation_prompt=add_generation_prompt, now=desk_render.NOW_TS,
                               bos_token="", eos_token="", **(extra or {}))


def runtime_render(source, turns, form, extra):
    return _result(lambda: render_native(source, messages(turns, form), True, extra))


def reference_render(source, turns, form, extra, fields=None, tokenizer=None, *, eos_token=""):
    """Use the same tokenizer and template as the post-export reference when one is available."""
    from transformers.utils.chat_template_utils import render_jinja_template

    def go():
        chat = messages(turns, form, fields)
        if tokenizer is not None:
            return tokenizer.apply_chat_template(chat, chat_template=source, tokenize=False,
                                                 add_generation_prompt=True, **extra)
        out = render_jinja_template(conversations=[chat], chat_template=source,
                                    add_generation_prompt=True, bos_token="", eos_token=eos_token, **extra)
        rendered = out[0] if isinstance(out, tuple) else out
        return rendered[0]
    return _result(go)


def same(a, b):
    return (a["ok"] and b["ok"] and a["text"] == b["text"]) or (
        not a["ok"] and not b["ok"] and a["error"] == b["error"])


def prompt_matches(reference, runtime, start_token):
    return (reference["ok"] and runtime["ok"] and bool(runtime["text"])
            and start_token + runtime["text"] == reference["text"])


def classify(turns, ref, got):
    """equal / drop / raise / leak / differs: what the runtime render does to the reference."""
    if same(ref, got):
        return "equal"
    if not got["ok"]:
        return "raise"
    if LEAK.search(got["text"]):
        return "leak"
    if ref["ok"] and any(t in ref["text"] and t not in got["text"] for _, t in turns):
        return "drop"
    return "differs"


# transformers' error for a message key the template reads with a method or `+` and the chat does not carry
MISSING_FIELD = re.compile(r"'dict object' has no attribute '([A-Za-z_]\w*)'")


def empty_fields(source, all_cases, tokenizer=None):
    """{key: ""} for the keys transformers names in a "'dict object' has no attribute" error on the cases' chat
    (NousResearch/Genstruct-7B reads message['title'].strip() on every message, 2026-12-09): transformers raises on
    a chat of role / content only, so no runtime form could match it. The runtime does not send such a key and
    renders it as undefined, which renders as "" wherever the original renders without an error, so the reference
    becomes transformers' render with each such key set to "" on every message. Only while the original renders on
    the runtime in every case. The key is put on the messages whatever object the error was about: what the proof
    then guarantees is only that the runtime's bytes equal that reference; prove() still requires them
    byte-identical."""
    if not all(runtime_render(source, t, "parts", x)["ok"] for _, t, x in all_cases):
        return {}
    fields = {}
    for _ in range(4):
        names = set()
        for _, t, x in all_cases:
            r = reference_render(source, t, "string", x, fields, tokenizer)
            m = None if r["ok"] else MISSING_FIELD.search(r["error"])
            if m and m.group(1) not in ("role", "content"):
                names.add(m.group(1))
        if not names - fields.keys():
            break
        fields.update({k: "" for k in names})
    return fields


def retains(turns, r):
    return r["ok"] and not LEAK.search(r["text"]) and all(t in r["text"] for _, t in turns)


TOKEN_LITERAL_SAFE = re.compile(r"[^'\\\r\n{}%#]+")


def replace_token_variable(text, name, value):
    """Inline a read-only special token in Jinja expressions."""
    import jinja2
    if name not in text or not isinstance(value, str) or not TOKEN_LITERAL_SAFE.fullmatch(value):
        return text, 0
    try:
        tree = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).parse(text)
    except jinja2.TemplateError:
        return text, 0
    names = [n for n in tree.find_all(jinja2.nodes.Name) if n.name == name]
    if not names or any(n.ctx != "load" for n in names):
        return text, 0
    return edit_expressions(text, rf"(?<![\w.]){name}\b", lambda m: f"'{value}'")


def replace_eos_variable(text, eos):
    return replace_token_variable(text, "eos_token", eos)


def inline_eos_token(final, original, eos, basis, sp_bundle=False, fields=None, *, tokenizer=None, start_token=""):
    """Keep a literal EOS only if a runtime case needs it, all renders match, and history still extends.
    A raw SentencePiece tokenizer may split the literal control symbol. The converter uses the HF
    tokenizer for this edit and verifies its prompt IDs on the bundled engine.
    """
    if sp_bundle or not isinstance(eos, str) or not TOKEN_LITERAL_SAFE.fullmatch(eos):
        return final, 0
    edited, count = replace_eos_variable(final, eos)
    if not count:
        return final, 0
    all_cases = cases(original)
    needed = False
    for n, t, x in all_cases:
        form = basis[n]
        want = reference_render(original, t, form, x, fields, tokenizer, eos_token=eos)
        if not prompt_matches(want, runtime_render(edited, t, "parts", x), start_token):
            return final, 0
        if form == "string" and not prompt_matches(want, runtime_render(edited, t, "string", x), start_token):
            return final, 0
        if n in RUNTIME_CASES and not prompt_matches(want, runtime_render(final, t, "parts", x), start_token):
            needed = True
    if not needed:
        return final, 0
    return (edited, count) if preserves_history_prefix(final, edited, all_cases) else (final, 0)


def preserves_history_prefix(original, edited, all_cases):
    """Where the old render extends its no-generation history, the new one must too."""
    def keeps_rule(text, turns, extra):
        old = render_native(text, messages(turns[:-1], "parts"), False, extra)
        return render_native(text, messages(turns, "parts"), True, extra).startswith(old)
    for _, t, x in all_cases:
        if len(t) < 2:
            continue
        try:
            before = keeps_rule(original, t, x)
        except Exception:  # noqa: BLE001 - the history alone does not render: the runtime meets that without the edit too
            continue
        try:
            after = keeps_rule(edited, t, x)
        except Exception:  # noqa: BLE001
            after = False
        if before and not after:
            return False
    return True


def prove(source, *, tokenizer=None, start_token=""):
    """(record, final template). record: form, edits, per-case classes, basis and hashes, pass."""
    oracle = "tokenizer.apply_chat_template" if tokenizer is not None else "render_jinja_template"
    record = {"original_sha256": sha(source), "form": None, "edits": {}, "final_sha256": None,
              "macro": MACRO_SOURCE, "macro_sha256": sha(FORMAT_CONTENT),
              "classes": {}, "basis": {}, "cases": {}, "pass": False, "reason": None,
              "unwrapped": None, "fields": {}}
    all_cases = cases(source)
    fields = empty_fields(source, all_cases, tokenizer)
    record["fields"] = fields
    ref = {n: {f: reference_render(source, t, f, x, fields, tokenizer) for f in ("string", "parts")}
           for n, t, x in all_cases}
    record["classes"] = {n: classify(t, ref[n]["string"], runtime_render(source, t, "parts", x))
                         for n, t, x in all_cases}
    # each case is compared with transformers' string render, or with its parts render when the
    # template renders parts itself (every text kept) and the string render differs from it
    basis = {n: ("string" if same(ref[n]["string"], ref[n]["parts"]) or not retains(t, ref[n]["parts"])
                 else "parts") for n, t, x in all_cases}

    def matches(text, start=start_token, *, strings=False):
        out = {}
        for n, t, x in all_cases:
            got_p = runtime_render(text, t, "parts", x)
            want = ref[n][basis[n]]
            out[n] = {"basis": basis[n], "reference": _h(want), "runtime_parts": _h(got_p),
                      "equal": prompt_matches(want, got_p, start)}
            if strings:
                got_s = runtime_render(text, t, "string", x)
                out[n]["runtime_string"] = _h(got_s)
                out[n]["equal"] &= prompt_matches(ref[n]["string"], got_s, start)
        return out

    def try_eos(text, start=start_token):
        if tokenizer is None:
            return text, 0
        return inline_eos_token(text, source, tokenizer.eos_token, basis, fields=fields,
                                tokenizer=tokenizer, start_token=start)

    form, final = [], source
    checked = matches(final)
    if not all(c["equal"] for c in checked.values()) and GENERATION.search(final):
        final, n = neutralize_generation(final)
        record["edits"]["generation_markers"] = n
        form.append("generation")
        checked = matches(final)
    if not all(c["equal"] for c in checked.values()):
        trial = [runtime_render(final, t, "parts", x) for n, t, x in all_cases]
        if any(not r["ok"] and "no method named get" in r["error"] for r in trial):
            final, counts = rewrite_get(final)
            record["edits"].update(counts)
            form.append("get")
            checked = matches(final)
    n_eos = 0
    if not all(c["equal"] for c in checked.values()):
        final, n_eos = try_eos(final)
        if n_eos:
            checked = matches(final)
    if not all(c["equal"] for c in checked.values()):
        wrapped, n = wrap_content_reads(final)
        if n:
            record["edits"]["format_content"] = n
            form.append("dual")
            basis = {k: "string" for k in basis}  # the dual form gives the string prompt
            final, n_eos = try_eos(wrapped)
            checked = matches(final, strings=True)
    if not all(c["equal"] for c in checked.values()) and "tools" in final:
        # Jinja2 counts an undefined tools list as empty. MiniJinja raises on its length.
        guarded, n = edit_expressions(final, r"(?<![\w.])tools(?=\s*\|\s*length\b)",
                                      lambda m: "tools | default([])")
        if n:
            form.append("tools")
            record["edits"]["tools_length_default"] = n
            final, n_eos = try_eos(guarded)
            checked = matches(final, strings="dual" in form)
    if not all(c["equal"] for c in checked.values()) and tokenizer is not None:
        # Metadata can supply only the initial BOS. Some templates write another BOS
        # before each turn and the assistant prompt. Put every occurrence in the render.
        candidate, n = replace_token_variable(final, "bos_token", tokenizer.bos_token)
        if n:
            candidate, count = try_eos(candidate, "")
            trial = matches(candidate, "", strings="dual" in form)
            if all(c["equal"] for c in trial.values()) and preserves_history_prefix(final, candidate, all_cases):
                start_token = ""
                final, checked, n_eos = candidate, trial, count
                form.append("bos")
                record["edits"]["bos_literal"] = n
    if n_eos:
        record["edits"]["eos_literal"] = n_eos
        form.append("eos")
    record["oracle"] = (f"minijinja {importlib.metadata.version('minijinja')} (runtime settings, "
                       f"literal messages, start_token={start_token!r}) against transformers {oracle}")
    record["form"] = "+".join(form) or "unchanged"
    record["basis"] = {n: c["basis"] for n, c in checked.items()}
    record["cases"] = checked
    record["final_sha256"] = sha(final)
    record["pass"] = all(c["equal"] for c in checked.values())
    if not record["pass"]:
        bad = [n for n, c in checked.items() if not c["equal"]]
        unwrapped = [m.group(0) for m in ANY_ACCESS.finditer(final)
                     if not final[max(0, m.start() - 15):m.start()].endswith("format_content(")]
        record["unwrapped"] = unwrapped[0] if unwrapped else None
        record["reason"] = (f"the runtime's render differs from transformers' in {', '.join(bad)}"
                            + (f"; content read left unwrapped: {unwrapped[0]}" if unwrapped else ""))
    return record, final


def _h(r):
    return {"sha256": sha(r["text"]), "bytes": len(r["text"].encode())} if r["ok"] else {"error": r["error"]}


RUNTIME_CASES = ("c1", "c2", "c3")


def runtime_renders(bundle):
    """{case: the runtime's render} for c1-c3: the history goes in as the conversation's preface,
    the last user message through Conversation.render_message_to_string (litert-lm, CPU). The
    compile cache goes to a temporary dir, never next to the bundle. Key "_ids": {case: the
    engine's own token ids of that render} (Engine.tokenize), for a token-level check."""
    import litert_lm
    out, ids = {}, {}
    with tempfile.TemporaryDirectory() as cache:
        engine = litert_lm.Engine(str(bundle), backend=litert_lm.Backend.CPU(), cache_dir=cache)
        for name, turns, _ in cases(""):
            if name not in RUNTIME_CASES:
                continue
            history = [{"role": r, "content": t} for r, t in turns[:-1]]
            conv = engine.create_conversation(messages=history or None)
            out[name] = conv.render_message_to_string({"role": "user", "content": turns[-1][1]})
            try:
                ids[name] = engine.tokenize(out[name]) if out[name] else []
            except RuntimeError:
                ids[name] = None
        del engine
    return {**out, "_ids": ids}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("template", nargs="?")
    ap.add_argument("--out", help="write the final template here (when it differs from the input)")
    ap.add_argument("--json", help="write the proof here")
    ap.add_argument("--runtime-render", metavar="BUNDLE",
                    help="print the runtime's render of c1-c3 for this bundle as JSON")
    ap.add_argument("--vlm-image", help="render the image route's conversations with this photo")
    args = ap.parse_args()
    if args.runtime_render:
        if args.vlm_image:
            from vlm_route import packed_renders
            rendered = packed_renders(args.runtime_render, args.vlm_image)
        else:
            rendered = runtime_renders(args.runtime_render)
        print(json.dumps(rendered))
        return 0
    if not args.template:
        ap.error("a template file or --runtime-render BUNDLE")
    source = Path(args.template).read_text()
    record, final = prove(source)
    if final != source and args.out:
        Path(args.out).write_text(final)
    text = json.dumps(record, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n")
    return 0 if record["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
