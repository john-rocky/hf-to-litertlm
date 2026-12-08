#!/usr/bin/env python3
"""source_reference.py ORG/NAME|DIR OUT_JSON [--revision SHA] [--max-tokens 512] [--content string|parts]

The source model in float32 on CPU (transformers' own architecture; a repo whose config declares auto_map is
refused, its code is never run) on the 8 questions of scripts/verify_quality.py, each question rendered with the
repo's chat template as one user message: its content a string, or with --content parts a list of one text part
(the form convert.py proved the bundle's template renders as transformers does). Writes the verify_quality.py
--reference file (dtype, prompts[].messages, .decoded_text, the prompt and reply ids) and prints the source model's
own score and whether its answers loop, judged as the exit gate judges a bundle (answer_ok and degenerate on the
reply without its thought).

Decoding follows the gate's runtime: greedy, nothing taken from the repo's generation_config.json but its end and pad
ids (no sampling, beams or repetition penalty), stopping at every end id the repo declares (generation_config.json,
config.json and its text_config, the tokenizer's) and at the special token the template writes after a reply (the
turn end the export puts among the bundle's stops). --max-tokens is the context budget the gate gives the runtime
(prompt and reply together, the CLI's --max-num-tokens): 512, or 3200 for a model whose template thinks. A reply with
no final answer is run once more with 1,200 more tokens, as the gate retries it. When the template's generation prompt
opens a thought (<think>, [thought], [reasoning]: the tags the gate strips), the reply is read with that tag in front,
so a thought that does not close leaves no answer. A reply with a special or added token inside it (a turn end the
stops missed, a role marker) gives no answer either: its text is kept as raw_text and its decoded_text is empty.
turn_end records the one registered special token the template writes after every reply, the same on all 8 prompts
(None otherwise: a reply could run into a turn of its own unseen), thinking_template whether it has enable_thinking or
a thought tag, opening or closing, in its text or in any render of the 8 prompts (both recorded for the reader of
the report). Only the top-level files a transformers load reads are fetched (model.safetensors, else the shards the
index names); a directory with a config.json is a local model.
"""
import argparse
import fnmatch
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_quality import QUESTIONS, SUFFIX, THOUGHT_TAGS, answer_ok, degenerate, strip_think  # noqa: E402

RETRY_TOKENS = 1200  # verify_quality.py: an empty final answer is asked again with this many more tokens
PATTERNS = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]


MARK = "ANSWER_MARK_7731"  # an assistant turn's text, to find what the template writes after a reply


def opened_tag(generation_prompt):
    """The thought tag the template's generation prompt (what add_generation_prompt adds after the conversation)
    leaves open, else ""."""
    for opening, closing in THOUGHT_TAGS:
        if generation_prompt.rfind(opening) > generation_prompt.rfind(closing):
            return opening
    return ""


def generation_prompt(tok, shown):
    """The prompt's text after the user's question: what follows the question in the rendered prompt (found without
    regard to case, as a template may change it), else what add_generation_prompt adds, else the whole prompt. A
    template that writes the reply's opening into every user turn (add_generation_prompt or not) still shows it here."""
    full = tok.apply_chat_template(shown, add_generation_prompt=True, tokenize=False)
    text = shown[0]["content"] if isinstance(shown[0]["content"], str) else shown[0]["content"][0]["text"]
    found = list(re.finditer(re.escape(text), full, flags=re.IGNORECASE))  # offsets of the text itself
    if found:
        return full[found[-1].end():]
    try:
        base = tok.apply_chat_template(shown, add_generation_prompt=False, tokenize=False)
    except Exception:  # noqa: BLE001 — a template that renders only with a generation prompt
        return full
    return full[len(base):] if full.startswith(base) else full


MARK2 = "QUESTION_MARK_7732"  # a second user turn's text, to see what the template writes between turns


def turn(shown, role, text):
    """One message of `role` in the content form of `shown`."""
    parts = text if isinstance(shown[0]["content"], str) else [{"type": "text", "text": text}]
    return [{"role": role, "content": parts}]


def turn_end_id(tok, shown):
    """The id of the special token the template writes right after every assistant reply (<|im_end|>, <end_of_turn>,
    <|eot_id|>: the turn end the export puts among the bundle's stops), else None. Read on a conversation that ends
    with the reply and on one where a user turn follows it: the text after the reply must be exactly one registered
    special token in the first; in the second the user turn must be rendered and the text between the reply and it must
    encode starting with that token. A token written only after the last reply (an
    end of conversation, a plain-text template's </s>) or one that begins a longer marker (<A><B>, <A>END) is not a turn
    end: a reply could run on into a turn of its own past it, or stopping there could cut a reply the bundle lets go
    on."""
    try:
        last = tok.apply_chat_template(shown + turn(shown, "assistant", MARK), tokenize=False)
        between = tok.apply_chat_template(shown + turn(shown, "assistant", MARK) + turn(shown, "user", MARK2),
                                          tokenize=False)
    except Exception:  # noqa: BLE001 — a template that cannot render these has no turn end to read
        return None
    after = (last.split(MARK, 1)[1] if MARK in last else "").strip()
    ids = tok.encode(after, add_special_tokens=False) if after else []
    if (len(ids) != 1 or ids[0] not in set(tok.all_special_ids) or (ids[0] == tok.unk_token_id != tok.eos_token_id)
            or tok.convert_ids_to_tokens(ids[0]) != after):  # exactly one registered special token, by its text
        return None
    # the following user turn must be rendered, and the text between the reply and it must begin with the same token
    rest = between.split(MARK, 1)[1] if MARK in between else ""
    if MARK2 not in rest:
        return None
    gap = rest.split(MARK2, 1)[0].lstrip()
    if tok.encode(gap, add_special_tokens=False)[:1] != ids:
        return None  # not written between turns
    return ids[0]


def turn_end_all(tok, shown_all):
    """turn_end_id on each prompt of `shown_all`, when every one gives the same id, else None."""
    found = {turn_end_id(tok, shown) for shown in shown_all}
    return found.pop() if len(found) == 1 else None


def thinking_template(tok, shown_all):
    """True when the template has enable_thinking or a thought tag (opening or closing) in its text, or renders one in
    any of the prompts `shown_all` (one conversation per question), in a reply turn after one, or in a user turn after
    that (the renders turn_end_id reads; the rendered text, so a tag the template assembles from pieces counts)."""
    tags = [tag for pair in THOUGHT_TAGS for tag in pair]
    if "enable_thinking" in tok.chat_template or any(tag in tok.chat_template for tag in tags):
        return True
    for shown in shown_all:
        replied = shown + turn(shown, "assistant", MARK)
        for conv, gen in ((shown, True), (replied, False), (replied + turn(shown, "user", MARK2), False)):
            try:
                text = tok.apply_chat_template(conv, add_generation_prompt=gen, tokenize=False)
            except Exception:  # noqa: BLE001 — a render the template refuses shows no tag
                continue
            if any(tag in text for tag in tags):
                return True
    return False


def stop_ids(gen, cfg, tok_eos, turn_end=None):
    """Every end id the repo declares: generation_config.json's, config.json's and its text_config's, the
    tokenizer's, and the template's turn end."""
    ids = []
    for e in (gen.get("eos_token_id"), cfg.get("eos_token_id"), (cfg.get("text_config") or {}).get("eos_token_id"),
              tok_eos, turn_end):
        ids += e if isinstance(e, list) else [e]
    return sorted({int(e) for e in ids if e is not None})


def marked_inside(new, marked, stop):
    """The special or added token ids in a reply other than its end ids (a reply that holds one gives no answer)."""
    return sorted({t for t in new if t in marked and t not in stop})


def literal(name):
    """A file name as an fnmatch pattern that matches only itself."""
    return "".join(f"[{c}]" if c in "*?[" else c for c in name)


def top_level(names, index=None):
    """The repo files fetched: top-level names that match PATTERNS; of the weights, the ones a transformers load
    reads: model.safetensors when present, else the shards the index names (`index` = its weight_map's files), else
    none (no load would find them)."""
    picked = [n for n in names if "/" not in n and any(fnmatch.fnmatch(n, p) for p in PATTERNS)]
    keep = {"model.safetensors"} if "model.safetensors" in picked else set(index or ())
    return sorted(n for n in picked if not n.endswith(".safetensors") or n in keep)


def fetch(model, revision):
    """The snapshot directory with the files top_level picks; from the local cache alone when the Hub cannot be
    reached (convert.py has fetched the same revision before it runs this)."""
    from huggingface_hub import HfApi, snapshot_download
    try:
        names = HfApi().list_repo_files(model, revision=revision)
        local = False
    except Exception:  # noqa: BLE001 — an outage or rate limit: the converter's own download is in the cache
        names = None
        local = True

    def get(patterns):
        if local:
            return Path(snapshot_download(model, revision=revision, local_files_only=True))
        return Path(snapshot_download(model, revision=revision, allow_patterns=[literal(n) for n in patterns]))

    if names is None:
        snap = get(None)
        names = [p.name for p in snap.iterdir() if p.is_file()]
    first = [n for n in top_level(names) if not n.endswith(".safetensors")]
    snap = get(first)
    idx = snap / "model.safetensors.index.json"
    index = None
    if "model.safetensors" not in names and idx.exists():  # the index matters only without the single file
        index = sorted(set((json.loads(idx.read_text()).get("weight_map") or {}).values()))
    return get(top_level(names, index))


def reply(model, tok, ids, budget, stop, opened):
    """(reply ids, decoded reply with the opened tag in front, final answer) of a greedy run within `budget` tokens
    of context; `opened` = the thought tag the prompt left open, or ""."""
    import torch
    room = budget - len(ids)
    if room <= 0:
        return [], opened, ""
    x = torch.tensor([ids])
    with torch.no_grad():
        g = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=room)
    new = g[0, len(ids):].tolist()
    text = opened + tok.decode([t for t in new if t not in stop], skip_special_tokens=False)
    return new, text, strip_think(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--revision")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--content", choices=("string", "parts"), default="string")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    # a local model has a config.json; a folder without one (a Hub id's output folder) is not
    snap = Path(a.model) if (Path(a.model) / "config.json").is_file() else fetch(a.model, a.revision)
    cfg = json.loads((snap / "config.json").read_text())
    if cfg.get("auto_map"):
        sys.exit(f"{a.model}: config.json declares auto_map: the architecture is repo code, not run here")
    tok = AutoTokenizer.from_pretrained(snap)
    if not isinstance(tok.chat_template, str) or not tok.chat_template.strip():
        sys.exit(f"{a.model}: the tokenizer has no single chat template")
    gen_path = snap / "generation_config.json"
    gen = json.loads(gen_path.read_text()) if gen_path.exists() else {}
    def form(text):
        return [{"role": "user", "content": text if a.content == "string" else [{"type": "text", "text": text}]}]

    turn_end = turn_end_all(tok, [form(q + SUFFIX) for _, q, _ in QUESTIONS])
    stop = stop_ids(gen, cfg, tok.eos_token_id, turn_end)
    pad = gen.get("pad_token_id", tok.pad_token_id)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32).eval()
    # the repo's generation settings replaced whole: only its end and pad ids are kept
    model.generation_config = GenerationConfig(do_sample=False, num_beams=1, eos_token_id=stop or None,
                                               pad_token_id=pad if pad is not None else (stop or [None])[0])
    load_s = round(time.time() - t0, 1)
    # a reply with a special or added token inside (a turn end the stops missed, a role marker, a tool tag) may run
    # into a turn of its own: no answer is read from it
    marked = set(tok.all_special_ids) | set(tok.added_tokens_decoder)
    thinking = thinking_template(tok, [form(q + SUFFIX) for _, q, _ in QUESTIONS])
    rows = []
    for label, q, pat in QUESTIONS:
        msgs = [{"role": "user", "content": q + SUFFIX}]
        shown = form(q + SUFFIX)
        ids = tok.apply_chat_template(shown, add_generation_prompt=True, tokenize=True, return_dict=False)
        ids = list(ids["input_ids"]) if isinstance(ids, dict) else list(ids)
        opened = opened_tag(generation_prompt(tok, shown))
        t0 = time.time()
        retried = False
        for budget in (a.max_tokens, a.max_tokens + RETRY_TOKENS):  # an answer read empty is asked once more
            new, text, ans = reply(model, tok, ids, budget, stop, opened)
            inside = marked_inside(new, marked, stop)
            raw = text
            if inside:
                text = ans = ""
            if ans.strip() or retried:
                break
            retried = True
        rows.append({"label": label, "messages": msgs, "content_form": a.content, "prompt_ids": ids,
                     "reply_ids": new, "decoded_text": text, "raw_text": raw, "marked_tokens_inside": inside,
                     "empty": not ans.strip(),
                     "ok": answer_ok(pat, ans), "retried": retried, "degenerate": (not ans.strip()) or degenerate(ans),
                     "seconds": round(time.time() - t0, 1)})
        r = rows[-1]
        print(f"   [{'✓' if r['ok'] else '·'}] {'degen' if r['degenerate'] else '     '} {label:16s} "
              f"{'↻ ' if retried else ''}-> {' '.join(ans.split())[:90]!r}", flush=True)
    score = sum(r["ok"] for r in rows)
    any_degen = any(r["degenerate"] for r in rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.model, "revision": a.revision, "dtype": "float32",
               "source": "transformers float32 CPU, greedy, scripts/source_reference.py",
               "max_tokens": a.max_tokens, "content_form": a.content, "stop_ids": stop, "load_seconds": load_s,
               "torch": torch.__version__, "score": score, "degenerate": any_degen,
               "empty": sum(r["empty"] for r in rows), "thinking_template": thinking, "turn_end": turn_end,
               "marked": sum(bool(r["marked_tokens_inside"]) for r in rows), "prompts": rows},
              open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"SOURCE_REFERENCE {a.model}: {score}/8, degenerate {'yes' if any_degen else 'no'} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
