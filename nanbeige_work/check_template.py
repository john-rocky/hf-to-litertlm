"""Compare LiteRT-LM's native MiniJinja render with the source tokenizer's chat render."""
import argparse
import sys
import tempfile
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from chat_template_dual import cases, messages, render_native


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot")
    ap.add_argument("template", nargs="?", type=Path, default=HERE / "chat_template.lite.jinja")
    ap.add_argument("--bundle", type=Path, help="also check the packed template with the LiteRT-LM CPU engine")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True, trust_remote_code=False)
    lite = a.template.read_text()
    chats = cases(tok.chat_template)
    for thinking in (True, False):
        chats.append(("history", [("user", "你好"), ("assistant", "<think>\nsum\n</think>\n\n 4 "),
                                  ("user", "And now?")], {"enable_thinking": thinking}))
    for preserve in (False, True):
        chats.append(("channel_history", [("user", "Two plus two?"), ("assistant", "4"), ("user", "Plus one?")],
                      {"enable_thinking": True, "preserve_thinking": preserve}))

    def chat_for(label, turns, form):
        chat = messages(turns, form)
        if label == "channel_history":
            chat[1]["reasoning_content"] = "two pairs"
            chat[1]["channels"] = {"thought": "two pairs"}
        return chat

    count = 0
    for label, turns, options in chats:
        for form in ("parts", "string"):
            chat = chat_for(label, turns, form)
            for generation in (False, True):
                want = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=generation, **options)
                got = render_native(lite, chat, generation, options)
                if got.encode() != want.encode():
                    raise ValueError(f"{label} {form} {options} generation={generation}: {got!r} != {want!r}")
                count += 1
    print(f"PASS {count} byte-identical MiniJinja renders")
    if a.bundle:
        import litert_lm
        with tempfile.TemporaryDirectory() as cache:
            with litert_lm.Engine(str(a.bundle), backend=litert_lm.Backend.CPU(thread_count=8), cache_dir=cache) as engine:
                for label, turns, options in chats:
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
                    if engine.tokenize(got) != tok.encode(got, add_special_tokens=False):
                        raise ValueError(f"{label} {options}: runtime token IDs differ")
            print(f"PASS {len(chats)} packed runtime renders and token-ID comparisons")


if __name__ == "__main__":
    main()
