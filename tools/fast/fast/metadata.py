"""What a file says about its model besides the graph and the weights: tokenizer, chat template, stop tokens, sampling, caches.

    sections, notes, chat = describe(folder, config, template=None)

`sections` go into the file as they are: [(kind, items, bytes)]. `notes` are sentences for the user: what could not be taken over from
the original, and what a person should look at. Some compatibility issues produce notes.
"""
import json
import re
import zlib

from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata, StateBuffer
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from . import chat_template
from .errors import Refused, Unusable
from .read_hf import read_json
from .tool_calls import MINICPM5

SPECIAL = "bos_token", "eos_token", "pad_token", "unk_token"
TYPES = "generic_model", "qwen3", "qwen2p5", "minicpm5"  # what --type can name
# Settings of generation_config.json that change the answers and that a file can not carry, with the value that changes nothing.
NOT_CARRIED = {
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "encoder_no_repeat_ngram_size": 0,
    "min_p": 0.0,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "num_beams": 1,
    "penalty_alpha": 0.0,
    "bad_words_ids": None,
    "force_words_ids": None,
    "forced_bos_token_id": None,
    "forced_eos_token_id": None,
    "begin_suppress_tokens": None,
    "sequence_bias": None,
    "guidance_scale": 1.0,
}


def optional(folder, name):
    return read_json(folder, name) if (folder / name).is_file() else {}


# The tokenizer


class Tokenizer:
    """tokenizer.json, and the names of the special tokens from the two files beside it."""

    def __init__(self, folder, vocab):
        path = folder / "tokenizer.json"
        if not path.is_file():
            raise Refused("The model has no tokenizer.json, the only kind of tokenizer that a file can hold. The transformers library makes one: AutoTokenizer.from_pretrained(FOLDER).save_pretrained(FOLDER).")
        self.data = path.read_bytes()
        try:
            self.read = json.loads(self.data)
            self.added = {t["content"]: t["id"] for t in self.read["added_tokens"]}
            words = self.read["model"].get("vocab") or {}
        except (ValueError, KeyError, TypeError):
            raise Unusable(f"{path} is not a tokenizer. If the folder is a git clone, get the real files with `git lfs pull`.") from None
        self.ids = {**(words if isinstance(words, dict) else {word: i for i, (word, _) in enumerate(words)}), **self.added}
        if self.ids and max(self.ids.values()) >= vocab:
            raise Refused(f"The tokenizer knows token {max(self.ids.values())}, but the token table of the model has only {vocab} rows.")
        self.settings = optional(folder, "tokenizer_config.json")
        named = {**optional(folder, "special_tokens_map.json"), **{k: v for k, v in self.settings.items() if v is not None}}
        self.special = {k: named[k]["content"] if isinstance(named[k], dict) else named[k] for k in SPECIAL if named.get(k)}
        self.new = self.add_missing(vocab)
        self.line_ends_first()
        self.check_all_there(folder)

    def add_missing(self, vocab):
        """The transformers library adds the tokens that only the files beside tokenizer.json name, behind all others. The runtime reads
        tokenizer.json alone and would cut them into letters, so they are written into it here. Returns their names. The runtime gives an
        added token the number behind the last word, whatever stands beside it, so it is not done where the numbers of the words have a hole."""
        beside = self.settings.get("added_tokens_decoder") or {}
        missing = sorted((int(i), x["content"]) for i, x in beside.items() if x["content"] not in self.ids)
        first = max(self.ids.values(), default=-1) + 1
        if not missing or first != len(set(self.ids.values())) or [i for i, _ in missing] != list(range(first, missing[-1][0] + 1)) or missing[-1][0] >= vocab:
            return []  # check_all_there names the first one
        for i, name in missing:
            self.read["added_tokens"].append({"id": i} | {k: beside[str(i)].get(k, k == "content" and name) for k in ("content", "single_word", "lstrip", "rstrip", "normalized", "special")})
            self.added[name] = self.ids[name] = i
        self.data = json.dumps(self.read, ensure_ascii=False).encode()
        return [name for _, name in missing]

    def line_ends_first(self):
        """ByteFallback shows a run of bytes only when all of them make whole letters. In a vocabulary that has a line end only as the byte <0x0A>, a line end
        that is already on the screen would be taken back when half an emoji follows, and a runtime may stop there. As a letter of its own it stays."""
        decoder = self.read.get("decoder") or {}
        steps = decoder.get("decoders") or []
        at = next((i for i, step in enumerate(steps) if step.get("type") == "ByteFallback"), None)
        byte = {"String": "<0x0A>"}
        if at is None or byte["String"] not in self.ids or "\n" in self.ids or any(step.get("pattern") == byte for step in steps[:at]):
            return
        steps.insert(at, {"type": "Replace", "pattern": byte, "content": "\n"})
        self.data = json.dumps(self.read, ensure_ascii=False).encode()

    def check_all_there(self, folder):
        """A mark of the chat template that is cut into letters is no mark, and the model would never stop."""
        beside = {x["content"]: int(i) for i, x in (self.settings.get("added_tokens_decoder") or {}).items()} | optional(folder, "added_tokens.json")
        for token, i in beside.items():
            if self.ids.get(token) != i:
                raise Refused(f"tokenizer.json does not hold {token!r} as token {i}, as the files beside it say. Save the tokenizer again with the transformers library.")
        for name in ("bos_token", "eos_token"):
            if name in self.special and self.special[name] not in self.ids:
                raise Refused(f"tokenizer.json does not hold the {name} {self.special[name]!r}. Save the tokenizer again with the transformers library.")

    def starts_plain_text(self):
        """True when the tokenizer itself puts the start token in front of a text."""
        return bool(self.settings.get("add_bos_token"))

    def section(self):
        """The runtime obeys the limits that are written in the file; the transformers library sets them aside, so they are taken out."""
        data = self.data
        if self.read.get("truncation") or self.read.get("padding"):
            data = json.dumps({**self.read, "truncation": None, "padding": None}, ensure_ascii=False).encode()
        return len(data).to_bytes(8, "little") + zlib.compress(data)

    def first_special(self, text):
        """The special token that a text begins with, white space aside."""
        text = text.lstrip()
        return max((t for t in self.added if t and text.startswith(t)), key=len, default=None)


# When and how the model stops, thinks and samples


def stop_tokens(folder, generation, tokenizer, chat, notes):
    ids = []
    for source in (generation, optional(folder, "config.json")):
        found = source.get("eos_token_id")
        ids += found if isinstance(found, list) else [] if found is None else [found]
    end = tokenizer.first_special(chat.answer_end)
    if end:
        ids.append(tokenizer.added[end])
    elif chat.answer_end.strip():
        notes.append(f"The chat template ends an answer with the plain text {chat.answer_end!r}. The model stops only at its own end token.")
    if not ids:
        raise Refused("Neither the configuration nor the chat template says at which token an answer ends.")
    return list(dict.fromkeys(ids))


def set_sampling(meta, generation, notes):
    """The author's own settings. Without them the runtime takes the most likely token every time."""
    if lost := [k for k, nothing in NOT_CARRIED.items() if generation.get(k) not in (None, nothing)]:
        values = ", ".join(f"{k} = {generation[k]}" for k in lost)
        notes.append(f"The author samples with {values}. A file can not carry that; an application has to set it if it can.")
    if generation.get("suppress_tokens"):
        meta.suppress_tokens.ids.extend(generation["suppress_tokens"])
    if generation.get("do_sample") is not True or generation.get("temperature") == 0:
        return
    s = meta.sampler_params
    s.type, s.temperature = s.TOP_P, float(generation.get("temperature") or 1.0)
    s.p = float(generation.get("top_p") or 1.0)
    s.k = int(50 if generation.get("top_k") is None else generation["top_k"] or meta.max_num_tokens)  # 50 is what transformers takes; 0 is no limit


def set_thinking(meta, chat, notes):
    if chat.thought:
        meta.channels.add(channel_name="thought", start=chat.thought[0], end=chat.thought[1], is_reasoning_channel=True)
        meta.supports_thinking = True
        for effort, marker in chat.other_thoughts().items():
            notes.append(f"With reasoning_effort={effort}, reasoning may appear in the visible answer before its closing marker {marker!r}.")
    elif chat.can_think:
        notes.append("The chat template can turn thinking on, but has no <think> mark: the thoughts will stand in the answer.")
    if chat.wants_thoughts:
        notes.append("The chat template wants the thoughts of earlier answers. Where an application hands over a talk without them, the file writes empty ones.")
    if chat.left_open:
        notes.append("The chat template does not say whether the model thinks first when nobody asks for it. The file requests thinking off by default, though the model may still think.")


def describe_chat(chat, tokenizer, meta, notes):
    chat.check()
    if chat.second_question_fails():
        raise Refused("The template cannot keep the previous answer intact on the next turn, so give another one with --template FILE.")
    meta.jinja_prompt_template = chat.template
    if chat.begins:
        meta.start_token.token_str = chat.start
    elif tokenizer.starts_plain_text() and not chat.cases()[0][3].startswith(chat.start):
        notes.append(f"The tokenizer puts {chat.start} in front of plain text, the chat template does not. The file follows the chat template.")
    if chat.other_switch:
        notes.append(f"The template uses {chat.other_switch} and the file does not repair thought history for that switch.")

    if chat.forgets:
        notes.append(FORGOTTEN)
    for switch in chat.retention:
        notes.append(f"Check later prompts with {switch}=false and true. The file can remove reasoning to repair a failing prefix.")
    if stop := chat.stops or chat.thinking_off_stops:
        mode = "With thinking off" if stop == chat.thinking_off_stops else "With this template"
        advice = "turn thinking off" if chat.can_think and not chat.stops_where([chat_template.OFF]) else "try another template with --template FILE"
        notes.append(f"{mode}, the runtime can stop after a thought ({stop}), so {advice}.")
    kind = meta.llm_model_type.WhichOneof("model_type")
    if kind != TYPES[0] and not chat.calls and (kind == "minicpm5" or chat.tool_cases()):
        raise Refused(NOT_READ.format(kind))
    if chat.calls:
        set_calls(meta, chat.calls)
        if chat.calls is MINICPM5:
            notes.append(ONE_CALL)
    elif chat.offers_tools:
        notes.append(CALLS_ARE_TEXT)
    elif chat.tool_cases():
        notes.append(NO_TOOLS)


FORGOTTEN = "The file removes some earlier reasoning. It can insert empty thought markers, including before tool calls."
OTHER_THOUGHTS = "The runtime writes {}, in another way than the library of the template's author. Turn thinking off where you offer tools."
ONE_CALL = "With --type minicpm5 the runtime takes one call out of an answer and drops the text behind it. A second call is lost, and its arguments go into the first. Every value comes as a text, also a number."
NOT_READ = "--type {} is not for this model: its chat template offers tools, and with that type the runtime does not read the calls that it writes. Leave --type out."
CALLS_ARE_TEXT = "The chat template can offer tools to the model. A call of a tool comes back as plain text, so an application has to find it in the answer by itself."
NO_TOOLS = "The chat template can offer tools to the model, but the runtime writes them in another way than its author. Do not offer tools with this file."


def set_calls(meta, form):
    """With this the runtime hands a call over with its name and its arguments. It knows patterns since version 0.19. For a type with a name of
    its own it refuses them: there it reads JSON between the two marks that the type names."""
    meta.supports_function_calling = True
    kind = meta.llm_model_type.WhichOneof("model_type")
    if kind == "minicpm5":
        return
    if kind != TYPES[0]:
        if form.argument:  # JSON alone is read there
            raise Refused(NOT_READ.format(kind))
        named = getattr(meta.llm_model_type, kind)
        named.code_fence_start, named.code_fence_end = form.start, form.end
        return
    meta.tool_call_config.fence_start, meta.tool_call_config.fence_end = form.start, form.end
    meta.tool_call_config.regex_syntax.tool_call_regex = form.call
    if form.argument:
        meta.tool_call_config.regex_syntax.argument_regex = form.argument


def without_tools(sections, notes):
    """The same sections and notes for a file whose tools the runtime writes in another way."""
    meta = LlmMetadata.FromString(sections[0][2])
    meta.ClearField("tool_call_config")
    meta.ClearField("supports_function_calling")
    return [(*sections[0][:2], meta.SerializeToString(deterministic=True)), *sections[1:]], [x for x in notes if x != CALLS_ARE_TEXT] + [NO_TOOLS]


# The sections


def caches(config):
    """The keys and values that the runtime carries from one call to the next, and along which axis they grow. The states of a layer with linear
    attention or a convolution do not grow, and an earlier one can not be had again: so the notes say that there is no history."""
    meta = ExecutorMetadata()
    meta.llm_executor_metadata.max_history_size = 0 if config.conv_layers else config.cache
    for i in range(config.layers):
        if i in config.conv_layers:
            for port in config.states(i) if config.linear_heads else (f"kv_cache_c_{i}",):
                meta.llm_executor_metadata.state_buffers.add(
                    prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port, type=StateBuffer.TYPE_LINEAR_ATTENTION
                )
            continue
        for name, axis, kind in (("k", 2, StateBuffer.TYPE_GLOBAL_KEY_CACHE), ("v", 3, StateBuffer.TYPE_GLOBAL_VALUE_CACHE)):
            port = f"kv_cache_{name}_{i}"
            meta.llm_executor_metadata.state_buffers.add(
                prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port,
                type=kind, sequence_axis=axis, maximum_sequence_length=config.cache,
            )  # fmt: skip
    return meta


def describe(folder, config, template=None, kind=TYPES[0]):
    notes, generation = [], optional(folder, "generation_config.json")
    tokenizer = Tokenizer(folder, config.vocab)
    if tokenizer.new:
        notes.append(f"tokenizer.json lacks {len(tokenizer.new)} tokens that tokenizer_config.json names, such as {tokenizer.new[0]}. The file has them behind the others, where the transformers library puts them too.")
    try:
        chat = chat_template.Chat(template or chat_template.read(folder), tokenizer.special, kind)
        meta = LlmMetadata(max_num_tokens=config.cache)
        getattr(meta.llm_model_type, kind).SetInParent()
        describe_chat(chat, tokenizer, meta, notes)
    except chat_template.TemplateError as e:
        raise Refused(f"The chat template can not write a simple question ({e}). Give another one with --template FILE.") from None
    for i in stop_tokens(folder, generation, tokenizer, chat, notes):
        meta.stop_tokens.add().token_ids.ids.append(i)
    set_thinking(meta, chat, notes)
    set_sampling(meta, generation, notes)
    sections = [
        ("LlmMetadataProto", {}, meta.SerializeToString(deterministic=True)),
        ("ExecutorMetadataProto", {}, caches(config).SerializeToString(deterministic=True)),
        ("HF_Tokenizer_Zlib", {}, tokenizer.section()),
    ]
    return sections, notes, chat
