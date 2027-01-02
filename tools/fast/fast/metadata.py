"""What a file says about its model besides the graph and the weights: tokenizer, chat template, stop tokens, sampling, caches.

    sections, notes, chat = describe(folder, config, template=None)

`sections` go into the file as they are: [(kind, items, bytes)]. `notes` are sentences for the user: what could not be taken over from
the original, and what a person should look at. Some compatibility issues produce notes.
"""
import importlib.util
import json
import zlib

from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata, StateBuffer
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from . import ocr, chat_template, line_ends, reply_channels, thought_marks
from .errors import Refused, Unusable
from .forms import version
from .given import opened
from .internlm_words import add_bos
from .read_hf import read_json
from .tool_calls import MINICPM5
from .wholes import INTERNVL, LLAVA, earlier_minicpm, minicpm_text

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
    "stop_strings": None,
}


def optional(folder, name):
    if (folder / name).is_file():
        return read_json(folder, name)
    if name == "generation_config.json":
        config = optional(folder, "config.json")
        if config.get("model_type") == "gpt2":
            return config
    return {}


# The tokenizer



def as_section(data):
    return len(data).to_bytes(8, "little") + zlib.compress(data)


def with_line_ends(section):
    """The tokenizer of an older file with the step of line_ends.insert, or the same bytes where it has that step or needs none."""
    text = line_ends.changed(section)
    return as_section(text) if text else section


def token_table(doc, rows, sentence_piece=False):
    """Check both lists before an added token can hide a word or take its number."""
    ids, names = {}, {}
    advice = (", so check the SentencePiece tokenizer.model and the settings in tokenizer_config.json."
              if sentence_piece else ". Check tokenizer.json against the model.")
    for word, i in line_ends.entries(doc):
        if type(i) is not int or not 0 <= i < rows or not isinstance(word, str):
            raise Refused(f"Token {word!r} has an invalid number {i!r} for a table of {rows} rows{advice}")
        if ids.setdefault(word, i) != i:
            raise Refused(f"Token {word!r} has two numbers, {ids[word]} and {i}{advice}")
        if names.setdefault(i, word) != word:
            raise Refused(f"Token id {i} names both {names[i]!r} and {word!r}{advice}")
    return ids, names


class Tokenizer:
    """The runtime tokenizer and the names of the special tokens from the two files beside it."""

    def __init__(self, folder, vocab):
        from .byte_bpe import tokenizer_file

        with tokenizer_file(folder) as path:
            self.load(folder, vocab, path)

    def load(self, folder, vocab, path):
        self.notes = []
        built = path != folder / "tokenizer.json"
        self.sentence_piece = not path.is_file()
        if self.sentence_piece and optional(folder, "config.json").get("model_type") == "kimi_vl":
            raise Refused("Give Kimi-VL a tokenizer.json or a tiktoken.model with its Python tokenizer and tokenizer_config.json.")
        self.rows = vocab
        self.settings = optional(folder, "tokenizer_config.json")
        try:
            legacy = optional(folder, "special_tokens_map.json")
            if built:
                from .byte_bpe import defaults_of, special_tokens

                named, _ = special_tokens(defaults_of(folder, optional(folder, "config.json"), self.settings), self.settings, legacy)
            else:
                named = legacy | {k: v for k, v in self.settings.items() if v is not None}
            self.special = {k: named[k]["content"] if isinstance(named[k], dict) else named[k] for k in (named if built else SPECIAL) if named.get(k)}
            if not self.sentence_piece:
                self.data = path.read_bytes()
                self.read = json.loads(self.data)
            else:
                from .find_model import SENTENCE_PIECE
                from .sentence_piece import convert

                path = next((folder / name for name in SENTENCE_PIECE if (folder / name).is_file()), None)
                if path is None:
                    raise Refused("The model has no tokenizer.json, tokenizer.model or spiece.model, so save its tokenizer with the transformers library.")
                self.read = convert(path, named, self.special, optional(folder, "added_tokens.json"), vocab, self.notes)
                self.data = None
            if self.read.get("added_tokens") is None:
                self.read["added_tokens"] = []
            if not isinstance(self.read["added_tokens"], list):
                raise Refused("The added tokens in tokenizer.json are not a list. Save the tokenizer again with the transformers library.")
            self.behind = self.drop_behind(vocab)
            self.check_numbers(vocab)
        except (ValueError, KeyError, TypeError):
            raise Unusable(f"{path} is not a tokenizer. If the folder is a git clone, get the real files with `git lfs pull`.") from None
        self.new = [] if self.data is None or built else self.add_missing(vocab)
        self.added = {t["content"]: t["id"] for t in self.read["added_tokens"]}
        self.markers = {t["content"] for t in self.read["added_tokens"] if t.get("special") is True}
        self.line_reason = line_ends.mend(self.read, self.ids)
        if self.data is None or self.line_reason is None:
            self.data = json.dumps(self.read, ensure_ascii=False).encode()
        self.check_all_there(folder, vocab, built=built)

    def drop_behind(self, vocab):
        """Only spare special tokens can be omitted without changing how ordinary words are split."""
        processor = self.read.get("post_processor") or {}
        pending = [processor]
        while pending:
            step = pending.pop()
            # A processor can emit a number under another name. A sequence's type_id is not a token.
            try:
                pending.extend(step.get("processors", []))
                tokens = step.get("special_tokens", {})
                if step.get("type") == "TemplateProcessing" and ("single" in step or "pair" in step):
                    names = {part["SpecialToken"]["id"] for key in ("single", "pair")
                             for part in step.get(key, []) if "SpecialToken" in part}
                    tokens = {name: tokens[name] for name in names}
                ids = [i for token in tokens.values() for i in token["ids"]]
                ids.extend(step[key][1] for key in ("cls", "sep") if key in step)
            except (AttributeError, IndexError, KeyError, TypeError):
                raise Refused("Check the token numbers in the post_processor of tokenizer.json.") from None
            for i in ids:
                if type(i) is not int or not 0 <= i < vocab:
                    word = next((t["content"] for t in self.read["added_tokens"] if t["id"] == i), None)
                    name = f" ({word!r})" if word is not None else ""
                    raise Refused(f"The post_processor in tokenizer.json uses token {i!r}{name} outside the table of {vocab} rows.")
        words, used = self.read["model"].get("vocab") or {}, json.dumps(processor, ensure_ascii=False)
        behind = [t for t in self.read["added_tokens"] if type(t["id"]) is int and t["id"] >= vocab and t.get("special") is True and t["content"] not in words
                  and json.dumps(t["content"], ensure_ascii=False) not in used]
        if behind:
            self.read["added_tokens"] = [t for t in self.read["added_tokens"] if t not in behind]
            if self.data is not None:
                self.data = json.dumps(self.read, ensure_ascii=False).encode()
        return {t["content"]: t["id"] for t in behind}

    def check_numbers(self, vocab):
        if moved := line_ends.renumbered(self.read):
            if self.sentence_piece:
                raise Refused("Check tokenizer.model and tokenizer_config.json because {!r} has number {} but the runtime gives it {}.".format(*moved))
            raise Refused("tokenizer.json gives {!r} the number {}, but the runtime numbers it {}. Save the tokenizer again with the transformers library.".format(*moved))
        self.ids = token_table(self.read, vocab, self.sentence_piece)[0]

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
        self.check_numbers(vocab)
        if any(not name for _, name in missing):
            raise Refused("The runtime skips empty tokens. Remove the empty token from tokenizer_config.json and save the tokenizer again.")
        self.data = json.dumps(self.read, ensure_ascii=False).encode()
        return [name for _, name in missing]


    def check_all_there(self, folder, vocab, *, built=False):
        """A mark of the chat template that is cut into letters is no mark, and the model would never stop."""
        # For split BPE the library uses these numbers for ordering. The builder already
        # checked them and the runtime numbers above include every added word.
        decoder = self.settings.get("added_tokens_decoder") or {}
        beside = {} if built else {x["content"]: int(i) for i, x in decoder.items()} | optional(folder, "added_tokens.json")
        for token, i in beside.items():
            if token not in self.ids and i >= vocab:
                if str(i) in decoder and decoder[str(i)].get("special") is not True:
                    raise Refused(f"The added word {token!r} has no row {i} in the model's table.")
                self.behind[token] = i
            elif self.ids.get(token) != i:
                raise Refused(f"tokenizer.json does not hold {token!r} as token {i}, as the files beside it say. Save the tokenizer again with the transformers library.")
        for name in ("bos_token", "eos_token"):
            if name in self.special and self.special[name] not in self.ids:
                raise Refused(f"tokenizer.json does not hold the {name} {self.special[name]!r}. Save the tokenizer again with the transformers library.")

    def starts_plain_text(self):
        """True when the tokenizer itself puts the start token in front of a text."""
        return bool(add_bos(self.settings))

    def section(self):
        """The runtime obeys the limits that are written in the file; the transformers library sets them aside, so they are taken out."""
        data = self.data
        if self.read.get("truncation") or self.read.get("padding"):
            data = json.dumps({**self.read, "truncation": None, "padding": None}, ensure_ascii=False).encode()
        return as_section(data)

    def first_special(self, text):
        """The first special token, preferring the longest match at the same place."""
        return min((t for t in self.markers if t and t in text), key=lambda t: (text.index(t), -len(t)), default=None)


# When and how the model stops, thinks and samples


def in_the_table(ids, rows, what, notes):
    """The numbers for which the model has a token. The others would stand in the file without a meaning."""
    known = [i for i in ids if type(i) is int and 0 <= i < rows]
    numbers = set(known)
    if wrong := [i for i in ids if type(i) is not int or i not in numbers]:
        notes.append(f"The settings of the model name {', '.join(map(repr, wrong))} as {what}, but it has no such token. The file leaves this out.")
    return known


def stop_tokens(folder, generation, tokenizer, chat, notes, own=None):
    def tokens(source):
        found = source.get("eos_token_id")
        return found if isinstance(found, list) else [] if found is None else [found]

    config = optional(folder, "config.json")
    if config.get("model_type") == ocr.DASH:
        sp = config["sparse_attention_config"]
        for word, key in (("<image>", "image_token_id"), ("<PAGE>", "page_token_id")):
            ocr.require(tokenizer.added.get(word) == sp[key], key)
        for token in tokenizer.read["added_tokens"]:
            if token["content"] in ("<PAGE>", "<image>"):
                ocr.require(not any(token.get(k) for k in ("lstrip", "rstrip", "single_word")),
                            f"spacing of {token['content']} in tokenizer.json")
        for word, expected in (("bos_token", 0), ("eos_token", 1)):
            ocr.require(tokenizer.ids.get(tokenizer.special.get(word)) == expected, word)
        return [1]
    if config.get("model_type") == "got_ocr2":
        return [ocr.got_stop(config, tokenizer)]
    key = "llm_config" if config.get("model_type") == "internvl_chat" else "text_config"
    given, inner = tokens(generation) + tokens(config), tokens(config.get(key) or {})
    if (config.get(key) or config).get("model_type") in ("internlm2", "internlm3") and "<|im_end|>" in tokenizer.added:
        given.append(tokenizer.added["<|im_end|>"])
    if config.get("model_type") in LLAVA and not given and not inner and not (folder/"generation_config.json").is_file():
        text = config.get("text_config") or {}
        if text.get("model_type") in ("llama", "mistral") and "eos_token_id" not in text:
            inner = [2]
    ids = in_the_table(dict.fromkeys(given + inner), tokenizer.rows, "a stop token", notes)
    for template in (own, chat) if own else (chat,):
        end = tokenizer.first_special(template.answer_end)
        if not end and template.answer_end.strip() in tokenizer.added:
            end = template.answer_end.strip()
        if end:
            ids.append(tokenizer.added[end])
        elif template.answer_end.strip():
            notes.append(f"The chat template ends an answer with the plain text {template.answer_end!r}. The model stops only at its own end token.")
    for token in dict.fromkeys(inner):
        if token in ids and token not in given and not (end and tokenizer.added[end] == token):
            word = next((word for word, i in tokenizer.ids.items() if i == token), None)
            text = repr(word) if word is not None else "(no text in tokenizer.json)"
            notes.append(f"Only {key}.eos_token_id in config.json names token {token} {text} as a stop token. It ends a reply.")
    word = tokenizer.special.get("eos_token")
    if config.get("model_type") == "phi3_v" and word in tokenizer.ids:
        ids.append(tokenizer.ids[word])
    if config.get("model_type") == "minicpmv":
        from .minicpm_eye import TERMINATORS

        for mark in TERMINATORS.get(minicpm_text(config), ()):
            if mark not in tokenizer.ids:
                raise Refused(f"The MiniCPM-V tokenizer needs the stop token {mark!r}.")
            ids.append(tokenizer.ids[mark])
    left_out = None
    if chat.text_content:
        # The thought and earlier answers share a delimiter. A generated answer has its own stop.
        delimiter = chat.text_content[1]
        token = tokenizer.ids.get(delimiter)
        if token != tokenizer.ids.get(end):
            left_out = token
            if token in ids:
                ids = [i for i in ids if i != token]
                notes.append(f"The file leaves out stop token {token} ({delimiter!r}) because it ends the thought before the answer.")
    if not ids and word in tokenizer.ids and tokenizer.ids[word] != left_out:
        ids = [tokenizer.ids[word]]
        notes.append(f"The configuration names no end token, so a reply ends at the one of the tokenizer, {word!r}.")
    if not ids:
        raise Refused("Neither the configuration nor the chat template says at which token an answer ends.")
    return list(dict.fromkeys(ids))


def set_sampling(meta, generation, notes, rows, *, output=None):
    """The author's own settings. Without them the runtime takes the most likely token every time."""
    if lost := [k for k, nothing in NOT_CARRIED.items() if generation.get(k) not in (None, nothing)]:
        values = ", ".join(f"{k} = {generation[k]}" for k in lost)
        notes.append(f"The author samples with {values}. A file can not carry that; an application has to set it if it can.")
    if kept := in_the_table(generation.get("suppress_tokens") or [], rows, "a token never to be written", notes):
        meta.suppress_tokens.ids.extend(kept)
    if generation.get("do_sample") is not True or generation.get("temperature") == 0 or generation.get("top_p") == 0:
        return
    s = meta.sampler_params
    s.type, s.temperature = s.TOP_P, float(generation.get("temperature") or 1.0)
    s.p = float(generation.get("top_p") or 1.0)
    if output and (generation.get("top_k") or 0) <= 0:
        s.k = output
        notes.append(f"Inkling samples from all {output:,} output tokens without a top-k cutoff.")
        return
    k = 50 if generation.get("top_k") is None else int(generation["top_k"])
    s.k = k if k > 0 else min(rows, 4096)
    if k <= 0:
        notes.append(f"The author sets no limit on top_k. To limit GPU memory use, the file samples from the {s.k:,} most likely tokens.")


def set_thinking(meta, chat, notes, vocab, tokenizer):
    changed = None
    if chat.thought:
        from .check_template import reply_texts

        if chat.text_content and meta.llm_model_type.WhichOneof("model_type") != "generic_model":
            raise Refused("Reply channels need the generic model type. Leave --type out.")
        if importlib.util.find_spec("litert_lm") is not None:
            chat.reply_marks = reply_channels.decoded_marks(chat, lambda rows: reply_texts(vocab, tokenizer, rows))
            if chat.reply_marks is None:
                notes.append(chat.mark_warning)
                return
        elif chat.text_content:
            notes.append("Without litert-lm to check the markers, thoughts and answers appear together in the reply." if chat.multipart else
                         "The file omits reply marks because litert-lm is not installed to check them.")
            return
        (start, end), content = chat.reply_marks or chat.prompt_marks
        meta.channels.add(channel_name="thought", start=start, end=end, is_reasoning_channel=True)
        meta.supports_thinking = True
        if chat.prompt_end:
            from .past import COST, add_channel

            add_channel(meta, chat.prompt_end)
            notes.append(COST)
        if content:
            meta.text_content_config.start, meta.text_content_config.end = content
            meta.min_runtime_version = "0.21.0"
            notes.extend(chat.named.notes)
            notes.append("Use LiteRT-LM 0.21.0 or later to hide the reply headers.")
            if any("reasoning_effort" in x for x in chat.contexts) and not chat.can_think:
                notes.append("The template uses reasoning_effort in extra context. It has no enable_thinking switch.")
    elif chat.can_think:
        notes.append("The chat template can turn thinking on, but has no <think> mark: the thoughts will stand in the answer.")
    if not chat.text_content:
        changed, note = thought_marks.change(chat.template, lambda: tokenizer, meta, chat)
        if note:
            notes.append(note)
        if not chat.one_question and (header := chat.stable_header(lambda date: reply_channels.unknown_header(chat, chat.user, date))):
            notes.append(f"The template writes {header!r} in front of an answer. The file does not separate that, so it can stand in the reply.")
    if chat.wants_thoughts:
        notes.append("The chat template wants the thoughts of earlier answers. Where an application hands over a talk without them, the file writes empty ones.")
    if chat.left_open:
        notes.append("The chat template does not say whether the model thinks first when nobody asks for it. The file requests thinking off by default, though the model may still think.")
    return changed


def runtime_for(sections, runtime):
    """The runtime required by the chat metadata, or "0" if it sets no minimum."""
    data = next((data for kind, _, data in sections if kind == "LlmMetadataProto"), b"")
    meta = LlmMetadata.FromString(data)
    needed = meta.min_runtime_version or "0"
    if runtime and version(runtime) < version(needed):
        if any(c.channel_name == "prompt_end" for c in meta.channels):
            raise Unusable(f"--past author targets LiteRT-LM {needed} or later. Use --past prompt for {runtime}.")
        raise Unusable(f"This model writes headers into its replies. LiteRT-LM {needed} or later hides them, and {runtime} does not. Use a later version.")
    return needed


def describe_chat(chat, tokenizer, meta, notes):
    chat.check()
    if chat.one_question:
        notes.append(chat_template.ONE_QUESTION)
    elif chat.second_unverified:
        notes.append("The template rejected the follow-up messages, so a second turn is not verified.")
    elif chat.second_question_fails():
        raise Refused("The template cannot keep the previous answer intact on the next turn. Give another one with --template FILE. "
                      "For a guard or a translator, use --one-question.")
    meta.jinja_prompt_template = chat.template
    if chat.begins:
        meta.start_token.token_str = chat.start
    elif tokenizer.starts_plain_text() and not chat.cases()[0][3].startswith(chat.start):
        notes.append(f"The tokenizer puts {chat.start} in front of plain text, the chat template does not. The file follows the chat template.")
    if chat.other_switch:
        notes.append(f"The template uses {chat.other_switch} and the file does not repair thought history for that switch.")
    if chat.kept_empty:
        notes.append("The file keeps the prompt's empty thought before earlier answers. With thinking on or left unset, it can omit "
                     "the thought block, even an empty one, from the answer just finished or a tool call before its result.")
        notes.append("When changing modes, keep enable_thinking or the prompt_end or thought channel on each answer. "
                     "Without a record the file uses the current mode.")
        if chat.offers_tools:
            notes.append("The file writes each tool result in a separate turn, strings as text and other results as JSON. Quotes or spacing can change.")
        if chat.behind_mark:
            space = "line break" if chat.behind_mark == "\n" else "white space"
            notes.append(f"The file moves the {space} after {chat.answer_end.strip()} from the finished answer to the next prompt.")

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
        raise CallsNotRead(kind)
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


class CallsNotRead(Refused):
    def __init__(self, kind):
        self.kind = kind
        super().__init__(NOT_READ.format(kind))


def set_calls(meta, form):
    """With this the runtime hands a call over with its name and its arguments. It knows patterns since version 0.19. For a type with a name of
    its own it refuses them: there it reads JSON between the two marks that the type names."""
    meta.supports_function_calling = True
    kind = meta.llm_model_type.WhichOneof("model_type")
    if kind == "minicpm5":
        return
    if kind != TYPES[0]:
        if form.argument:  # JSON alone is read there
            raise CallsNotRead(kind)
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
    if getattr(config, "inkling", False):
        from .inkling_file import states
        return states(config)
    # StateBuffer describes the axes only. The graph ports carry the type and scale.
    meta = ExecutorMetadata()
    meta.llm_executor_metadata.max_history_size = 0 if config.conv_layers and not config.parts else opened(config.cache)
    for i in range(config.writers if getattr(config, "layer_width", 0) else config.layers):
        if config.parts and config.parts[config.order[i]] == "mlp":
            continue
        if config.blocks and config.blocks[i] in "-E":
            continue
        if i in config.conv_layers:
            for port in config.states(i) if config.linear_heads or config.mamba_heads else (f"kv_cache_c_{i}",):
                meta.llm_executor_metadata.state_buffers.add(
                    prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port, type=StateBuffer.TYPE_LINEAR_ATTENTION
                )
            if not config.parallel_attention:
                continue
        cache_of(meta, i, config)
        if getattr(config, "dash", False):
            cache_of(meta, f"idx_{i}", config)
    if getattr(config, "sage", False):
        for port in config.histories:
            meta.llm_executor_metadata.state_buffers.add(
                prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port, type=StateBuffer.TYPE_LINEAR_ATTENTION
            )
    if config.place_ports:  # the extra cache for positions or the answer window
        cache_of(meta, config.layers, config)
    return meta


def check_cache_ports(file):
    """Match the named, growing states to the INT8 ports. Other states do not grow."""
    from google.protobuf.message import DecodeError
    from .errors import Refused

    lengths = file.decoder.cache_layout.lengths
    sections = [v for (kind, _), v in file.others().items() if kind == "ExecutorMetadataProto"]
    if not sections:  # LiteRT-LM can also use the names alone.
        return
    try:
        states = ExecutorMetadata.FromString(bytes(sections[0])).llm_executor_metadata.state_buffers
    except DecodeError:
        raise Refused("The cache metadata cannot be read.") from None
    expected = {f"kv_cache_{part}_{i}": (axis, kind) for i in file.kv_scales for part, axis, kind in (
        ("k", 2, StateBuffer.TYPE_GLOBAL_KEY_CACHE), ("v", 3, StateBuffer.TYPE_GLOBAL_VALUE_CACHE))}
    for state in states:
        name = state.decode_input_name
        if not name.startswith(("kv_cache_k_", "kv_cache_v_")):
            continue
        if (expected.pop(name, None) != (state.sequence_axis, state.type)
                or name not in lengths or state.maximum_sequence_length not in (lengths[name], opened(lengths[name]))
                or not name == state.decode_output_name == state.prefill_input_name == state.prefill_output_name):
            raise Refused(f"The cache metadata for {name} disagrees with the graph.")
    if expected or len(sections) != 1:
        raise Refused("The metadata must describe each INT8 cache once.")


def cache_of(meta, i, config):
    for name, axis, kind in (("k", 2, StateBuffer.TYPE_GLOBAL_KEY_CACHE), ("v", 3, StateBuffer.TYPE_GLOBAL_VALUE_CACHE)):
        port = f"kv_cache_{name}_{i}"
        meta.llm_executor_metadata.state_buffers.add(
            prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port,
            type=kind, sequence_axis=axis, maximum_sequence_length=opened(config.cache),
        )  # fmt: skip


def processor_template(folder, outer, tokenizer):
    # These processors tokenize the rendered string with special tokens enabled.
    kind = outer.get("model_type")
    if tokenizer.starts_plain_text() and (kind == "phi3_v" or kind == "minicpmv" and minicpm_text(outer) == "llama"):
        if not tokenizer.special.get("bos_token"):
            raise Refused("Give a bos_token for the processor's add_bos_token setting.")
        return "{{ bos_token }}" + chat_template.read(folder)


def describe(folder, config, template=None, kind=TYPES[0], media=None, *, past="prompt", one_question=False, example=None):
    notes, generation = [], optional(folder, "generation_config.json")
    tokenizer = Tokenizer(folder, config.vocab)
    notes.extend(tokenizer.notes)
    if tokenizer.sentence_piece and tokenizer.read["model"]["type"] == "Unigram":
        if any(len(word) > 1 and not word.strip("▁") for word in tokenizer.ids):
            notes.append("For runs of spaces, the runtime can change the order of SentencePiece tokens without changing the text.")
    outer = optional(folder, "config.json")
    model_type = outer.get("model_type")
    pictures = False
    if media:
        from .pictures import Pictures

        pictures = isinstance(media, Pictures)
    if template is None:
        template = processor_template(folder, outer, tokenizer)
    if earlier_minicpm(outer) and minicpm_text(outer) == "qwen3":
        # Both 4.5 chat methods default to direct answers. Keep a caller's explicit choice.
        kwargs = generation.get("chat_template_kwargs", {})
        if not isinstance(kwargs, dict) or type(kwargs.get("enable_thinking", False)) is not bool:
            raise Refused("Give a boolean for chat_template_kwargs.enable_thinking.")
        default = "true" if kwargs.get("enable_thinking") else "false"
        prefix = "{% if enable_thinking is not defined %}{% set enable_thinking = " + default + " %}{% endif %}"
        template = prefix + (template or chat_template.read(folder))
    if model_type in ocr.KINDS:
        if model_type == ocr.DASH:
            if example is not None:
                raise Refused("Omit --example for Unlimited-OCR-2. Its page checks need a picture.")
            ocr.require(template is None or template == ocr.PAGE, "the built-in one-page template")
            template = ocr.PAGE
        template = template or ocr.PLAIN
        for word in tokenizer.read["added_tokens"]:
            if word["content"] in ocr.MARKS:
                word["special"] = False
        tokenizer.data = json.dumps(tokenizer.read, ensure_ascii=False).encode()
        if outer.get("architectures") == [ocr.QUERY_CLASS]:
            notes.append(ocr.NO_REPEATS)
    if tokenizer.line_reason == line_ends.BOUNDARIES:
        notes.append(tokenizer.line_reason)
    if tokenizer.behind:
        omitted = ", ".join(f"{word!r} (ID {i})" for word, i in tokenizer.behind.items())
        notes.append(f"The file omits tokens behind the last row of the model's table. Input text can no longer select {omitted} as single tokens.")
    if tokenizer.new:
        notes.append(f"tokenizer.json lacks {len(tokenizer.new)} tokens that tokenizer_config.json names, such as {tokenizer.new[0]}. The file has them behind the others, where the transformers library puts them too.")
    try:
        given = {"front": media.front()} if media else {}
        template = template or chat_template.read(folder, pictures=pictures)
        if model_type == "aion_instruct" and "strftime_now" in template:
            from .ask_engine import on_day
            from .text_inputs import DAY

            day = DAY.date().isoformat()
            template = on_day(template, day)
            notes.append(f"LiteRT-LM has no clock, so the chat template takes {day} as the date unless the program passes current_date.")
        if model_type == ocr.DASH:
            chat = ocr.page_chat(tokenizer.special)
        else:
            given.update(past=past, one_question=one_question, example=example)
            chat = chat_template.Chat(template, tokenizer.special, kind, **given)
            if pictures and model_type in ("llava", "llava_next") and tokenizer.starts_plain_text():
                if not chat.start:
                    raise Refused("Give a bos_token for the processor's add_bos_token setting.")
                if not chat.prompt([chat.user]).startswith(chat.start):
                    chat = chat_template.Chat("{{ bos_token }}" + template, tokenizer.special, kind, **given)
            if one_question and model_type == "kimi_vl":
                # The generation settings name EOS but omit the end of the first reply.
                chat.answer_end = chat.opening([chat.user, chat_template.ASSISTANT], chat_template.ANSWER) or ""
        meta = LlmMetadata(max_num_tokens=opened(config.cache))
        getattr(meta.llm_model_type, kind).SetInParent()
        if model_type == ocr.DASH:
            meta.start_token.token_str = chat.start
            meta.jinja_prompt_template = chat.template
        else:
            describe_chat(chat, tokenizer, meta, notes)
        if past == "author" and not chat.prompt_end:
            notes.append("The template checks did not identify a removable empty thought. Keeping --past prompt.")
    except chat_template.TemplateError as e:
        if model_type == ocr.DASH:
            raise Refused("Check the built-in one-page template for Unlimited-OCR-2.") from None
        raise Refused(f"The chat template can not write a simple question ({e}). Give one accepted message with --example FILE "
                      "or another template with --template FILE.") from None
    for i in stop_tokens(folder, generation, tokenizer, chat, notes):
        meta.stop_tokens.add().token_ids.ids.append(i)
    if media:
        media.describe(meta, chat, tokenizer)
        if pictures and model_type == "qwen3_vl_moe":
            for what, _, _, prompt in chat.media:
                if prompt.count("<|vision_start|><|image_pad|><|vision_end|>") != prompt.count("<|image_pad|>"):
                    raise Refused(f"The Qwen3-VL template must put both vision marks around each picture for {what}.")
    data = tokenizer.section()
    data = set_thinking(meta, chat, notes, config.vocab, data) or data
    if model_type in INTERNVL and not (folder/"generation_config.json").is_file():
        # Older InternVL checkpoints save generation settings with the decoder.
        generation = outer.get("llm_config" if model_type == "internvl_chat" else "text_config", {})
    set_sampling(meta, generation, notes, config.vocab, output=config.output if getattr(config, "inkling", False) else None)
    record = {}
    if chat.earlier and chat.calls:
        for _, messages, context, original in chat.tool_cases(every=True):
            changed = chat.tool_prompt(messages, context, original)
            if changed != original:
                action = "omits" if len(changed) < len(original) else "adds"
                record["prompt_repair"] = f"The file {action} an empty thought before a tool result to keep the call unchanged on the next turn."
                notes.append(record["prompt_repair"])
                break
    sections = [
        ("LlmMetadataProto", record, meta.SerializeToString(deterministic=True)),
        ("ExecutorMetadataProto", {}, caches(config).SerializeToString(deterministic=True)),
        ("HF_Tokenizer_Zlib", {}, data),
    ]
    return sections, notes, chat
