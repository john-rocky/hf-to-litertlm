#!/usr/bin/env python3
"""source_reference.py ORG/NAME|DIR OUT_JSON [--revision SHA] [--max-tokens 512] [--content string|parts]

The source model in float32 on CPU (transformers' own architecture; a repo whose config declares auto_map for a
model_type transformers does not register is refused, and repo code is never run: an auto_map next to a native
model_type is the back-compat shim convert.py ignores too, so the native class loads with trust_remote_code False)
on the 8 questions of scripts/verify_quality.py, each question rendered with the repo's chat template as one user message: its content a string, or with --content parts a list of one text part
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
so a thought that does not close leaves no answer. A control token inside a reply (a turn end the stops missed,
a role marker) leaves raw_text intact and decoded_text empty. Exact thought tags are handled in the decoded text.
turn_end records the one registered special token the template writes after every reply, the same on all 8 prompts
(None otherwise: a reply could run into a turn of its own unseen), thinking_template whether it has enable_thinking or
a thought tag, opening or closing, in its text or in any render of the 8 prompts (both recorded for the reader of
the report). Only the top-level files a transformers load reads are fetched (model.safetensors, else the shards the
index names); a directory with a config.json is a local model.

--stop-on-degenerate screens the source model instead (convert.py --source-check, before an export): each reply gets
an initial 128 new tokens, or 512 for a thinking template to reach its final answer, within --max-tokens. The probe
stops once its final answer loops for good (loops_for_good, read every LOOK_EVERY new tokens). A suspected loop in
a cut reply gets one more generation with the normal run's context budget. Only a whole reply is judged: its answer
loops when the reply has no marked token inside and degenerate judges the nonempty answer a loop. The run stops
at the first answer that loops and exits 4; otherwise it exits 0. An unclosed thought leaves no final answer to
judge. The screen requires a common special turn end across all eight prompts; elsewhere it loads no weights and says
applies: false. The file keeps the replies under screen_rows, never prompts, so it is never read as a --reference
(most of its replies are cut).

--with-echo CONTEXT also records check_bundle.py's echo in prompts, outside the eight-question score.
--echo-only CONTEXT records just that prompt. CONTEXT is the bundle's context length, including the prompt.
"""
import argparse
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
import fnmatch
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_bundle import PROMPT as ECHO_PROMPT  # noqa: E402
from hub_retry import HubRateLimit, on_first_limit, run_cli  # noqa: E402
from verify_quality import QUESTIONS, SUFFIX, THOUGHT_TAGS, answer_ok, degenerate, strip_think  # noqa: E402

RETRY_TOKENS = 1200  # verify_quality.py: an empty final answer is asked again with this many more tokens
PATTERNS = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]
THOUGHT_TAG_TEXTS = {tag for pair in THOUGHT_TAGS for tag in pair}
# Card check: a source answer that ends within this many tokens is compared in full. A longer one is
# free prose, where int8 rounding changes wording without making the answer wrong.
SHORT_TOKENS = 80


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
    content = shown[-1].get("content", shown[-1].get("value"))
    text = content if isinstance(content, str) else content[0]["text"]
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
    row = shown[0].copy()
    role_key, content_key = ("role", "content") if "role" in row else ("from", "value")
    row[role_key] = role
    row[content_key] = text if isinstance(row[content_key], str) else [{"type": "text", "text": text}]
    return [row]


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
    if "enable_thinking" in tok.chat_template or any(tag in tok.chat_template for tag in THOUGHT_TAG_TEXTS):
        return True
    for shown in shown_all:
        replied = shown + turn(shown, "assistant", MARK)
        for conv, gen in ((shown, True), (replied, False), (replied + turn(shown, "user", MARK2), False)):
            try:
                text = tok.apply_chat_template(conv, add_generation_prompt=gen, tokenize=False)
            except Exception:  # noqa: BLE001 — a render the template refuses shows no tag
                continue
            if any(tag in text for tag in THOUGHT_TAG_TEXTS):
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


# Single-spaced text on which a rebuilt tokenizer and its SentencePiece model must agree.
SPACING_PROBES = ("if it rains", "the rain had stopped by noon", "x")


def rebuilt_sentencepiece(snap, tok):
    """The native model behind a fast tokenizer rebuilt from this snapshot's SentencePiece BPE file, or None when the
    two differ by more than the merge order in runs of spaces (add_prefix_space: false in tokenizer_config.json)."""
    path = snap / "tokenizer.model"
    vocab_file = getattr(tok, "vocab_file", None)
    if ((snap / "tokenizer.json").exists() or not path.is_file() or not getattr(tok, "is_fast", False)
            or not vocab_file or Path(vocab_file).resolve() != path.resolve()):
        return None

    from tokenizers.models import BPE
    from transformers.tokenization_utils_base import get_fast_tokenizer_file

    fast_files = tok.init_kwargs.get("fast_tokenizer_files", [])
    backend = getattr(tok, "backend_tokenizer", None)
    if (snap / get_fast_tokenizer_file(fast_files)).is_file() or not isinstance(getattr(backend, "model", None), BPE):
        return None

    try:
        from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2
        sp = SentencePieceProcessor(model_file=str(path))
    except (ImportError, RuntimeError):  # Transformers also accepts tiktoken files named tokenizer.model.
        return None
    proto = sentencepiece_model_pb2.ModelProto.FromString(sp.serialized_model_proto())
    if proto.trainer_spec.model_type != sentencepiece_model_pb2.TrainerSpec.BPE:
        return None
    vocab = backend.get_vocab(with_added_tokens=False)
    if len(vocab) != len(proto.pieces) or any(vocab.get(p.piece) != i for i, p in enumerate(proto.pieces)):
        return None
    if any(sp.encode(text) != tok.encode(text, add_special_tokens=False) for text in SPACING_PROBES):
        return None
    return sp


def encode_text(tok, text, sp=None):
    """Encode plain text without automatic BOS/EOS, preserving Transformers' added-token handling."""
    ids = tok.encode(text, add_special_tokens=False)
    if sp is None:
        return ids
    added = tok.added_tokens_decoder
    # The IDs also catch normalized spellings. SentencePiece may split even a literal BOS or EOS into pieces.
    if added.keys() & set(ids) or any(token.content in text for token in added.values()):
        return ids
    return sp.encode(text)


def marked_token_ids(tok):
    """Control tokens that invalidate a reply. The gate handles exact thought tags in the decoded text."""
    added = tok.added_tokens_decoder
    # Some SentencePiece tokenizers list ordinary added pieces in all_special_ids (Yi lists digits and whitespace).
    # For those entries use the decoder's special flag, keeping named controls and added <|role|>-style markers.
    named = {value for value in tok.special_tokens_map.values() if isinstance(value, str)}
    marked = set(tok.all_special_ids).difference(added)
    marked.update(i for i, token in added.items()
                  if token.special or token.content in named or re.fullmatch(r"<\|[\w.-]+\|>", token.content))
    return {i for i in marked if tok.convert_ids_to_tokens(i) not in THOUGHT_TAG_TEXTS}


def marked_inside(new, marked, stop):
    """The marked token ids in a reply other than its end ids (a reply that holds one gives no answer)."""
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
    from huggingface_hub import HfApi, get_cached_repo_tree, snapshot_download
    from huggingface_hub.errors import CachedRepoTreeNotFoundError

    def get(patterns):
        return Path(snapshot_download(model, revision=revision, allow_patterns=[literal(n) for n in patterns]))

    def cached():
        # The Hub may know about unrelated files that were never downloaded.
        return Path(snapshot_download(model, revision=revision, local_files_only=True,
                                      allow_patterns=["config.json"]))

    def weight_shards(snap, names, weight="model.safetensors"):
        idx = snap / (weight + ".index.json")
        if weight not in names and idx.is_file():
            return sorted(set((json.loads(idx.read_text()).get("weight_map") or {}).values()))
        return []

    def complete_cache():
        try:
            snap = cached()
            files = {p.name for p in snap.iterdir() if p.is_file()}
            try:
                names = {entry.path for entry in get_cached_repo_tree(model, revision=revision)}
            except CachedRepoTreeNotFoundError:
                names = files
            shards = weight_shards(snap, names)
            needed = set(top_level(names, shards)) | set(shards)
            has_weights = "model.safetensors" in files or bool(shards)
            if not has_weights:
                bin_shards = weight_shards(snap, names, "pytorch_model.bin")
                needed.update(bin_shards)
                has_weights = "pytorch_model.bin" in files or bool(bin_shards)
            if not all((snap / name).is_file() for name in needed):
                return None
        except Exception:  # The listing's rate limit takes precedence over a cache miss.
            return None
        has_tokenizer = (any(name in {"tokenizer.json", "vocab.txt"} or name.endswith((".model", ".tiktoken"))
                             for name in files) or {"vocab.json", "merges.txt"}.issubset(files))
        return snap if "config.json" in files and has_weights and has_tokenizer else None

    class CachedSource(Exception):
        pass

    def try_cache():
        if (snap := complete_cache()) is not None:
            raise CachedSource(snap)

    try:
        with on_first_limit(try_cache):
            names = HfApi().list_repo_files(model, revision=revision)
    except CachedSource as hit:
        return hit.args[0]
    except HubRateLimit:
        if (snap := complete_cache()) is not None:
            return snap
        raise
    except Exception:  # An outage or offline mode can use the converter's cached snapshot.
        return cached()

    first = [n for n in top_level(names) if not n.endswith(".safetensors")]
    snap = get(first)
    return get(top_level(names, weight_shards(snap, names)))


SCREEN_TOKENS = 128  # maximum new tokens in the initial probe
THINKING_SCREEN_TOKENS = 512  # allow more room for a thought to close
LOOK_EVERY = 16  # --stop-on-degenerate reads a reply's answer so far every this many new tokens
SCREEN_SOURCE = "transformers float32 CPU, greedy, scripts/source_reference.py --stop-on-degenerate"


def loops_for_good(answer):
    """The parts of verify_quality's degenerate test that more plain text does not undo: a 5-word run seen 3 times
    (the last word left out, as the next token may still extend it) in 10 or more words, or 5 or more "<|" or "<pad>".
    The screen's signal to run a cut reply whole; a thought tag that closes later can still undo it."""
    words = answer.split()[:-1]
    if len(words) >= 10:
        grams = Counter(" ".join(words[i:i + 5]) for i in range(len(words) - 4))
        if grams.most_common(1)[0][1] >= 3:
            return True
    return answer.count("<|") >= 5 or answer.count("<pad>") >= 5


def whole(reply_ids, prompt_len, stop, max_tokens):
    """True when a reply is whole: it ended at an end id, or it filled the max_tokens budget (as the normal run and the
    gate's runtime stop)."""
    return bool(reply_ids) and (reply_ids[-1] in stop or prompt_len + len(reply_ids) >= max_tokens)


def answer_loops(answer, inside, is_whole):
    """True when a reply's final answer loops as the exit gate judges it: the reply is whole, has no control
    token inside (`inside` = those ids), and degenerate judges its answer, not empty, a loop."""
    return bool(is_whole and not inside and answer.strip() and degenerate(answer))


def screen_budget(max_tokens, prompt_len, screen_tokens=SCREEN_TOKENS):
    """The context budget of the initial probe, including its prompt."""
    return min(max_tokens, prompt_len + screen_tokens)


def loop_stop(tok, start, stop, opened):
    """A transformers stopping criterion: true once the reply's final answer so far (the ids after `start` without the
    end ids, read as reply() reads them) loops for good."""
    import torch
    from transformers import StoppingCriteria

    class LoopStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            n = input_ids.shape[1] - start
            hit = bool(n and n % LOOK_EVERY == 0 and loops_for_good(strip_think(opened + tok.decode(
                [t for t in input_ids[0, start:].tolist() if t not in stop], skip_special_tokens=False))))
            return torch.full((input_ids.shape[0],), hit, dtype=torch.bool, device=input_ids.device)

    return LoopStop()


def reply(model, tok, ids, budget, stop, opened, watch=False):
    """(reply ids, decoded reply with the opened tag in front, final answer) of a greedy run within `budget` tokens
    of context; `opened` = the thought tag the prompt left open, or "". With `watch` the reply stops once its answer
    loops for good."""
    import torch
    room = budget - len(ids)
    if room <= 0:
        return [], opened, ""
    x = torch.tensor([ids])
    extra = {}
    if watch:
        from transformers import StoppingCriteriaList
        extra["stopping_criteria"] = StoppingCriteriaList([loop_stop(tok, len(ids), set(stop), opened)])
    with torch.no_grad():
        g = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=room, **extra)
    new = g[0, len(ids):].tolist()
    text = opened + tok.decode([t for t in new if t not in stop], skip_special_tokens=False)
    return new, text, strip_think(text)


def user_message(text, content_form):
    return [{"role": "user", "content": text if content_form == "string" else [{"type": "text", "text": text}]}]


def prompt_ids(tok, shown):
    # Chat exports can keep a metadata BOS or pack the HF tokenizer for literal markers. The snapshot
    # alone does not tell us which tokenizer the bundle uses for the rest of a rendered chat prompt.
    ids = tok.apply_chat_template(shown, add_generation_prompt=True, tokenize=True, return_dict=False)
    return list(ids["input_ids"] if isinstance(ids, Mapping) else ids)


def native_model_type(model_type):
    """True when the installed transformers registers this model_type (convert.py native_model_type): an auto_map next
    to it is a back-compat shim, and without trust_remote_code the library class loads."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    return model_type in CONFIG_MAPPING_NAMES


def load_model(snap, stop, pad):
    """The model in float32 for greedy runs: the repo's generation settings replaced whole, only its end and pad ids
    kept."""
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32, trust_remote_code=False).eval()
    model.generation_config = GenerationConfig(do_sample=False, num_beams=1, eos_token_id=stop or None,
                                               pad_token_id=pad if pad is not None else (stop or [None])[0])
    return model


@contextmanager
def source_snapshot(model, revision, *, pinned=False):
    from convert import phi3_longrope_source

    local = not pinned and (Path(model) / "config.json").is_file()
    snap = Path(model) if local else fetch(model, revision)
    cfg = json.loads((snap / "config.json").read_text())
    with phi3_longrope_source(snap, cfg) as source:
        yield source


def read_generation_config(snap):
    path = snap / "generation_config.json"
    return json.loads(path.read_text()) if path.exists() else {}


class SourceUnavailable(ValueError):
    pass


def final_token_count(tok, new, text, opened, thinking, ended):
    """Count generated tokens, excluding a closed thought when the template thinks."""
    boundary = thought_boundary(text[len(opened):], opened, thinking)
    if not boundary:
        return len(new)
    boundary += len(opened)
    # Find the last token boundary wholly inside the thought. A token that
    # also writes part of the answer belongs to the answer.
    lo, hi = 0, len(new) - int(ended)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        prefix = opened + tok.decode(new[:mid], skip_special_tokens=False)
        if len(prefix) <= boundary:
            lo = mid
        else:
            hi = mid - 1
    return len(new) - lo


def thought_boundary(text, opened, thinking, *, reference=None):
    """Offset after the thought. In a comparison, an inferred opening must also occur in the source."""
    for start, end in THOUGHT_TAGS:
        if opened == start or (not opened and thinking and text.lstrip().startswith(start)
                               and (reference is None or reference.lstrip().startswith(start))):
            before, tag, _ = text.partition(end)
            return len(before) + len(tag)
    return 0


def card_answer(text, opened, thinking, *, reference=None):
    return text[thought_boundary(text, opened, thinking, reference=reference):].strip()


def card_replies(model_id, revision, chats, template, on_reply, *, max_new_tokens=1024):
    """The card-check mode. Deliver each greedy reply before starting the next."""
    from chat_template_dual import reference_messages
    from transformers import AutoTokenizer

    basis = template["basis"]
    fields = template.get("fields")
    from_value = (template.get("edits") or {}).get("from_value")
    with source_snapshot(model_id, revision, pinned=revision is not None) as (snap, cfg):
        if cfg.get("auto_map") and not native_model_type(cfg.get("model_type")):
            raise SourceUnavailable(f"transformers does not register {cfg.get('model_type')!r}")
        for index in snap.glob("*.index.json"):
            shards = (json.loads(index.read_text()).get("weight_map") or {}).values()
            if any(Path(name).name != name for name in shards):
                raise SourceUnavailable(f"{index.name} names a weight file outside the model's folder")
        tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
        try:
            tok.chat_template = tok.get_chat_template()
        except ValueError as exc:
            raise SourceUnavailable(str(exc)) from exc
        gen = read_generation_config(snap)
        pad = gen.get("pad_token_id", tok.pad_token_id)
        stop = stop_ids(gen, cfg, tok.eos_token_id)
        model = load_model(snap, stop, pad)
        marked = marked_token_ids(tok)
        for i, chat in enumerate(chats):
            turns = [(msg["role"], msg["content"]) for msg in chat]
            case = "c3" if any(role == "assistant" for role, _ in turns) else "c2" if len(turns) > 1 else "c1"
            shown = reference_messages(turns, basis.get(case, basis["c1"]), fields, from_value)
            ids = prompt_ids(tok, shown)
            opened = opened_tag(generation_prompt(tok, shown))
            stop = stop_ids(gen, cfg, tok.eos_token_id, turn_end_id(tok, shown))
            model.generation_config.eos_token_id = stop or None
            model.generation_config.pad_token_id = pad if pad is not None else (stop or [None])[0]
            new, raw, _ = reply(model, tok, ids, len(ids) + max_new_tokens, stop, opened)
            ended = bool(new and new[-1] in stop)
            # A neutral prompt: a tag in the card's own text says nothing about the template.
            thinking = thinking_template(tok, [turn(shown, "user", MARK)])
            counted = final_token_count(tok, new, raw, opened, thinking, ended)
            generated = raw[len(opened):]
            final = "" if marked_inside(new, marked, stop) else card_answer(generated, opened, thinking)
            on_reply(i, len(ids), dict(source_reply={"raw": generated, "final": final},
                                       source_new_tokens=len(new), source_ended=ended,
                                       kind="short" if ended and counted <= SHORT_TOKENS else "long"),
                     opened=opened, thinking=thinking)
    return tok


def screen(a, snap, tok, form, stop, pad, turn_end):
    """--stop-on-degenerate (see the module doc): writes a.out and returns the exit status, 4 when an answer loops."""
    import torch
    thinking = thinking_template(tok, [form(q + SUFFIX) for _, q, _ in QUESTIONS])
    screen_tokens = THINKING_SCREEN_TOKENS if thinking else SCREEN_TOKENS
    applies = turn_end is not None
    rows, stopped_at, load_s = [], None, None
    if not applies:
        print("NOTE: the screen does not apply (no turn end): the end of a "
              "reply is not read here as the runtime reads it; no weights loaded", flush=True)
    else:
        t0 = time.time()
        model = load_model(snap, stop, pad)
        load_s = round(time.time() - t0, 1)
        marked = marked_token_ids(tok)
        for label, q, _ in QUESTIONS:
            shown = form(q + SUFFIX)
            ids = prompt_ids(tok, shown)
            opened = opened_tag(generation_prompt(tok, shown))
            t0 = time.time()
            budget = screen_budget(a.max_tokens, len(ids), screen_tokens)
            new, text, ans = reply(model, tok, ids, budget, stop, opened, watch=True)
            screened = len(new)
            again = (not whole(new, len(ids), stop, a.max_tokens) and loops_for_good(ans)
                     and not marked_inside(new, marked, stop))
            if again:  # a cut reply that loops for good: the gate judges the whole one
                new, text, ans = reply(model, tok, ids, a.max_tokens, stop, opened)
            inside = marked_inside(new, marked, stop)
            is_whole = whole(new, len(ids), stop, a.max_tokens)
            loops = answer_loops(ans, inside, is_whole)
            rows.append({"label": label, "messages": [{"role": "user", "content": q + SUFFIX}], "prompt_ids": ids,
                         "reply_ids": new, "decoded_text": text, "marked_tokens_inside": inside, "whole": is_whole,
                         "screened_tokens": screened, "run_whole": again, "loops": loops,
                         "seconds": round(time.time() - t0, 1)})
            print(f"   {'loops' if loops else '     '} {label:16s} {'(whole) ' if again else ''}"
                  f"-> {' '.join(ans.split())[:90]!r}", flush=True)
            if loops:
                stopped_at = label
                break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    report = {"model": a.model, "revision": a.revision, "dtype": "float32", "source": SCREEN_SOURCE,
              "max_tokens": a.max_tokens, "screen_tokens": screen_tokens, "content_form": a.content,
              "stop_ids": stop, "load_seconds": load_s, "torch": torch.__version__, "applies": applies,
              "thinking_template": thinking, "turn_end": turn_end, "asked": len(rows), "stopped_at": stopped_at,
              "screen_rows": rows}
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    said = (f"loops on {stopped_at} (after {len(rows)} of 8)" if stopped_at
            else f"no loop in {len(rows)} of 8" if applies else "does not apply")
    print(f"SOURCE_SCREEN {a.model}: {said} -> {a.out}")
    return 4 if stopped_at else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--revision")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--content", choices=("string", "parts"), default="string")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--with-echo", type=int, metavar="CONTEXT", help="also record the bundle check's echo")
    mode.add_argument("--echo-only", type=int, metavar="CONTEXT", help="record only the bundle check's echo")
    mode.add_argument("--stop-on-degenerate", action="store_true",
                      help="probe up to 128 new tokens (512 for thinking templates), confirm a loop and exit 4")
    a = ap.parse_args()

    with source_snapshot(a.model, a.revision) as (snap, cfg):
        return run_reference(a, snap, cfg)


def run_reference(a, snap, cfg):
    import torch
    from transformers import AutoTokenizer

    if cfg.get("auto_map") and not native_model_type(cfg.get("model_type")):
        sys.exit(f"{a.model}: config.json declares auto_map for model_type {cfg.get('model_type')!r}, which transformers "
                 "does not register: the architecture is repo code, not run here")
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=False)
    if not isinstance(tok.chat_template, str) or not tok.chat_template.strip():
        sys.exit(f"{a.model}: the tokenizer has no single chat template")
    gen = read_generation_config(snap)
    def form(text):
        return user_message(text, a.content)

    questions = [] if a.echo_only is not None else QUESTIONS
    shown_all = [form(q + SUFFIX) for _, q, _ in questions] or [form(ECHO_PROMPT)]
    turn_end = turn_end_all(tok, shown_all)
    stop = stop_ids(gen, cfg, tok.eos_token_id, turn_end)
    pad = gen.get("pad_token_id", tok.pad_token_id)
    if a.stop_on_degenerate:
        return screen(a, snap, tok, form, stop, pad, turn_end)
    t0 = time.time()
    model = load_model(snap, stop, pad)
    load_s = round(time.time() - t0, 1)
    marked = marked_token_ids(tok)
    thinking = thinking_template(tok, shown_all)
    rows = []
    for label, q, pat in questions:
        msgs = [{"role": "user", "content": q + SUFFIX}]
        shown = form(q + SUFFIX)
        ids = prompt_ids(tok, shown)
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
    data = {"model": a.model, "revision": a.revision, "dtype": "float32",
            "source": "transformers float32 CPU, greedy, scripts/source_reference.py",
            "content_form": a.content, "stop_ids": stop, "load_seconds": load_s, "torch": torch.__version__,
            "thinking_template": thinking, "turn_end": turn_end, "prompts": rows}
    if questions:
        data.update(max_tokens=a.max_tokens, score=score, degenerate=any_degen, empty=sum(r["empty"] for r in rows),
                    marked=sum(bool(r["marked_tokens_inside"]) for r in rows))
    echo_context = a.with_echo if a.with_echo is not None else a.echo_only
    if echo_context is not None:
        shown = form(ECHO_PROMPT)
        ids = prompt_ids(tok, shown)
        echo_stop = stop_ids(gen, cfg, tok.eos_token_id, turn_end_id(tok, shown))
        model.generation_config.eos_token_id = echo_stop or None
        new, raw, ans = reply(model, tok, ids, echo_context, echo_stop, opened_tag(generation_prompt(tok, shown)))
        inside = marked_inside(new, marked, echo_stop)
        rows.append({"messages": [{"role": "user", "content": ECHO_PROMPT}], "content_form": a.content,
                     "max_tokens": echo_context, "prompt_ids": ids, "reply_ids": new, "stop_ids": echo_stop,
                     "raw_text": raw, "marked_tokens_inside": inside, "decoded_text": "" if inside else raw})
        print(f"SOURCE_ECHO {a.model}: {ans[:80]!r}, degenerate {not inside and degenerate(ans)}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1, ensure_ascii=False))
    if questions:
        print(f"SOURCE_REFERENCE {a.model}: {score}/8, degenerate {'yes' if any_degen else 'no'} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
