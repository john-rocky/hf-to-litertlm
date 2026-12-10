"""Compare LiteRT-LM's native MiniJinja render of chat_template.lite.jinja with the pinned author's chat render.
The author's renderer accepts string content only, so a render of text parts is compared with the author's render
of the same text as a string. Imports the author's tokenizer code, for this check only."""
import argparse
import sys
import tempfile
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from chat_template_dual import Q, Q2, ANS, SYS, messages, render_native  # noqa: E402

CHATS = [
    ("c1", [("user", Q)], {}),
    ("c2", [("system", SYS), ("user", Q)], {}),
    ("c3", [("user", Q), ("assistant", ANS), ("user", Q2)], {}),
    ("c4_true", [("user", Q)], {"enable_thinking": True}),
    ("c4_false", [("user", Q)], {"enable_thinking": False}),
    ("effort_none", [("user", Q)], {"reasoning_effort": "none"}),
    ("effort_high", [("user", Q)], {"reasoning_effort": "high"}),
    ("empty_system", [("system", ""), ("user", Q)], {}),
    ("history_reasoning", [("user", "Two plus two?"), ("assistant", "4"), ("user", "Plus one?")],
     {"enable_thinking": True}),
]


def chat_for(label, turns, form):
    chat = messages(turns, form)
    if label == "history_reasoning":
        chat[1]["reasoning_content"] = "Two pairs make four."
    return chat


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot")
    ap.add_argument("template", nargs="?", type=Path, default=HERE / "chat_template.lite.jinja")
    ap.add_argument("--bundle", type=Path, help="also check the packed template with the LiteRT-LM CPU engine")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True, trust_remote_code=True)
    lite = a.template.read_text()
    count = 0
    for label, turns, options in CHATS:
        for form in ("parts", "string"):
            for generation in (False, True):
                want = tok.apply_chat_template(chat_for(label, turns, "string"), tokenize=False,
                                               add_generation_prompt=generation, **options)
                got = render_native(lite, chat_for(label, turns, form), generation, options)
                if got.encode() != want.encode():
                    raise ValueError(f"{label} {form} {options} generation={generation}: {got!r} != {want!r}")
                count += 1
    print(f"PASS {count} byte-identical MiniJinja renders")
    if a.bundle:
        import litert_lm
        with tempfile.TemporaryDirectory() as cache:
            with litert_lm.Engine(str(a.bundle), backend=litert_lm.Backend.CPU(thread_count=8), cache_dir=cache) as engine:
                for label, turns, options in CHATS:
                    chat = chat_for(label, turns, "string")
                    history = chat[:-1]
                    full = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **options)
                    with engine.create_conversation(messages=history or None, extra_context=options) as conv:
                        got = conv.render_message_to_string(chat[-1])
                    if got != full:
                        prefix = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=False,
                                                         **options) if history else ""
                        if not got or prefix + got != full:
                            raise ValueError(f"{label} {options}: runtime prompt differs: {got!r}")
                    # The author's ids for the whole prompt, without the BOS the runtime adds as start token.
                    want_ids = tok.apply_chat_template(chat, add_generation_prompt=True, **options)[1:]
                    if engine.tokenize(full) != want_ids:
                        raise ValueError(f"{label} {options}: runtime token IDs differ")
            print(f"PASS {len(CHATS)} packed runtime renders and token-ID comparisons")


if __name__ == "__main__":
    main()
