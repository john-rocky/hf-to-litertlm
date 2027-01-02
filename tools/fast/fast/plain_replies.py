"""Ask the original weights for replies, using the released tokenizer and checking every prompt in the runtime."""
import hashlib
import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from time import monotonic

from . import chat_template, metadata, progress, read_hf, reply_channels, thought_marks
from .ask_prompt import BAD_CHAT, BAD_TEMPLATE, dated, finish, follow_up, messages, override_for, plan_of, planned, record
from .check import _own_process
from .check_template import small_model
from .errors import Refused, Unusable
from .find_model import BYTE_BPE, SENTENCE_PIECE, TEXT_FILES, find_model, rank_files
from .plain_decoder import Decoder, groups
from .questions import digests
from .right import AUTHOR, FORMAT


class Plain:
    """The named checkpoint and the work of one run of ask."""

    def __init__(self, name, template=None, think=False):
        progress.step("finding the original model")
        try:
            source = find_model(name)
            config = read_hf.read_settings(source.folder)[2]
            if config.parts:
                raise Refused("For dory2, ask needs the file written by the model command.")
            if config.mamba_heads:
                raise Unusable("Ask cannot use original weights with Mamba layers. Give ask a .litertlm file instead.")
            self.prepared = prepare_prompt(source.folder, config, template, think) if source.revision is not None else None
            source.get_weights(lambda text: progress.say(f"download  {text}"))
            folder = self.folder = source.folder
            weights = [(folder / file).stat() for file in source.read]
            self.about = {"format": FORMAT, "file": name, "revision": source.revision, "sha256": None, "bits": 32,
                          "runtime": AUTHOR, "backend": "cpu", "floats": "32 bits", "bytes": sum(w.st_size for w in weights)}
            if source.revision is None:
                # A folder can change between runs. Check its weights and the files that describe them.
                names = (*TEXT_FILES, read_hf.INDEX)
                if not (folder / "tokenizer.json").is_file():
                    names += SENTENCE_PIECE + BYTE_BPE + rank_files(folder)
                files = sorted(set(source.read) | {file for file in names if (folder / file).is_file()})
                stats = [(file, (folder / file).stat()) for file in files]
                self.about["source_files"] = [[file, stat.st_size, stat.st_mtime_ns] for file, stat in stats]
                from .pack import digest_of

                contents = [(file, digest_of(folder / file)) for file in files]
                self.about["sha256"] = hashlib.sha256(json.dumps(contents).encode()).hexdigest()
            self.original = read_hf.read_model(folder)
        except OSError:
            raise Unusable(f"Give ask a readable copy of the model in {name}.") from None

    @contextmanager
    def worker(self, settings):
        if importlib.util.find_spec("litert_lm") is None:
            raise Unusable("Install LiteRT-LM 0.21.0 to read this model's tokenizer.") from None

        with prompt_reader(self.folder, self.original.config, settings, self.prepared) as (engine, chat, start, stops):
            generation = metadata.optional(self.folder, "generation_config.json")
            worker = Replies(self.original, engine, chat, start, stops, settings, generation.get("suppress_tokens"))
            yield worker


class Tokenizer:
    def __init__(self, process):
        self.process = process

    def call(self, action, value):
        try:
            print(json.dumps([action, value]), file=self.process.stdin, flush=True)
            for line in self.process.stdout:
                if line.startswith("{"):
                    row = json.loads(line)
                    if "value" in row:
                        return row["value"]
                    break
        except BrokenPipeError:
            pass
        advice = BAD_TEMPLATE if action == "check" else "Use a model with a tokenizer that LiteRT-LM can read."
        raise Unusable(advice)

    def tokenize(self, text):
        return self.call("tokenize", text)

    def detokenize(self, tokens):
        return self.call("detokenize", tokens)


def prepare_prompt(folder, config, override, think):
    """Check the small files before downloading any weights."""
    tokenizer = metadata.Tokenizer(folder, config.vocab)

    def probe(template):
        try:
            return chat_template.Chat(template, tokenizer.special)
        except chat_template.TemplateError:
            chat = chat_template.Chat(template, tokenizer.special | {"enable_thinking": bool(think)})
            chat.can_think = True  # it cannot be asked without the setting
            return chat

    try:
        template = override
        if template is None:
            template = metadata.processor_template(folder, metadata.optional(folder, "config.json"), tokenizer)
        chat = probe(chat_template.read(folder) if template is None else template)
    except chat_template.TemplateError:
        raise Refused(BAD_TEMPLATE) from None
    start = tokenizer.ids[chat.start] if chat.begins else None
    own = None
    if override is not None:
        # An override changes the prompt but the model keeps its start and stop tokens.
        try:
            own = probe(chat_template.read(folder))
            if own.begins:
                start = tokenizer.ids[own.start]
        except (Refused, chat_template.TemplateError):
            pass
    generation = metadata.optional(folder, "generation_config.json")
    stops = set(metadata.stop_tokens(folder, generation, tokenizer, chat, [], own))
    return tokenizer, chat, start, stops


@contextmanager
def prompt_reader(folder, config, settings, prepared=None):
    """Write a small file with the same tokenizer, as the template check does."""
    tokenizer, chat, start, stops = prepared or prepare_prompt(folder, config, settings["chat_template"], settings.get("think", False))
    meta = metadata.LlmMetadata(max_num_tokens=512)
    meta.llm_model_type.generic_model.SetInParent()
    for token in sorted(stops):
        meta.stop_tokens.add().token_ids.ids.append(token)
    data = tokenizer.section()
    if chat.thought and not chat.text_content:
        data = thought_marks.change(chat.template, lambda: data, chat=chat)[0] or data
    sections = [("LlmMetadataProto", {}, meta.SerializeToString()), ("HF_Tokenizer_Zlib", {}, data)]
    with small_model(folder, config, None, sections=sections) as path:
        command = [sys.executable, "-B", "-m", "fast.check_template", str(path), "tokenizer"]
        with _own_process(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, encoding="utf-8", cwd=Path(__file__).resolve().parents[1]) as process:
            try:
                engine = Tokenizer(process)
                if chat.thought:
                    chat.reply_marks = reply_channels.decoded_marks(chat, lambda rows: [
                        engine.detokenize(engine.tokenize(row)) for row in rows
                    ])
                    if chat.mark_warning:
                        progress.say("look at   " + chat.mark_warning)
                yield engine, chat, start, stops
            finally:
                with suppress(BrokenPipeError):
                    process.stdin.close()


def channels(text, prompt, marks):
    """Take the marked thoughts out of what was written, including an unfinished thought."""
    return split_reply(text, prompt, marks)[:2]


def split_reply(text, prompt, marks, content=None, prompt_marks=None, channels=None):
    if channels:
        opened = max(channels, key=lambda c: prompt.rfind(c.start))
        pieces = []
        for c in channels:
            text, part, _ = split_reply(text, prompt if c == opened else "", (c.start, c.end))
            if part:
                pieces.append(part)
        return text, "\n".join(pieces), False
    if not marks:
        return text, "", False
    start, end = marks
    visible, thought = [], []
    opened, closed = prompt_marks or marks
    inside = prompt.rfind(opened) > prompt.rfind(closed)
    while text:
        piece, mark, text = text.partition(end if inside else start)
        (thought if inside else visible).append(piece)
        if not mark:
            break
        inside = not inside
    text = "".join(visible)
    if content:
        return reply_channels.unwrap(text, content), "".join(thought), inside
    return text, "\n".join(thought), False


class Replies:
    gpu = suppressed = None
    rows = ()

    def __init__(self, original, engine, chat, start, stops, settings, suppressed=None):
        self.original, self.engine, self.chat, self.stops = original, engine, chat, stops
        self.threads = settings["threads"]
        self.suppressed = suppressed
        room = original.config.cache
        rows = plan_of(settings, lambda text: len(engine.tokenize(text)), room)
        override = settings["chat_template"]
        self.prompts, self.limits, self.texts = [], [], []
        plan = []
        has_date = False
        think = reply_channels.ask_mode(settings["think"], bool(chat.text_content), chat.can_think)
        template = chat.template if override is None else override_for(override, think)
        self.rows, self.start, self.cap = rows, start, settings["tokens"]
        self.render = chat.expected if override is None else chat.prompt
        self.options = {} if think is None else {"enable_thinking": think}
        for row in rows:
            message = {"role": "user", "content": row["question"]}
            text, tokens = self.prompt([message])
            if engine.call("check", [template, think, row["question"]]) != text:
                raise Unusable(f"The runtime and the original template render different prompts for {row['id']}.")
            has_date |= dated(settings["day"], text, row["question"])
            plan.append(planned(row, text, record(text, len(tokens)), room, settings["tokens"]))
            self.prompts.append(tokens)
            self.texts.append(text)
            self.limits.append(plan[-1]["limit"])
        self.ready = {"ready": plan, "dated": has_date, **digests(rows)}
        if chat.text_content:
            self.ready.update(named_channels=True, thinking_switch=chat.can_think)
        if override is None:
            self.ready["embedded_template"] = hashlib.sha256(template.encode()).hexdigest()

    def prompt(self, talk):
        try:
            text = self.render(talk, **self.options)
            tokens = self.engine.tokenize(text)
        except (chat_template.TemplateError, RuntimeError, ValueError):
            raise Unusable(BAD_CHAT if len(talk) > 1 else BAD_TEMPLATE) from None
        if not tokens:
            raise Unusable(BAD_TEMPLATE)
        if self.start is not None and tokens[:1] != [self.start]:
            tokens.insert(0, self.start)
        return text, tokens

    def next_prompt(self, i, talk, saved):
        last, row = saved[-1], self.rows[i]
        answer = {"role": "assistant", "content": last["text"]}
        if last["thought"]:
            answer.update(reasoning_content=last["thought"], channels={"thought": last["thought"]})
        talk.extend([answer, {"role": "user", "content": row["messages"][len(saved)]}])
        text, tokens = self.prompt(talk)
        if any(m["content"].strip() not in text for m in talk[:-1]):
            raise Unusable(BAD_CHAT)
        self.texts[i], self.prompts[i] = text, tokens
        self.limits[i] = follow_up(row, len(saved), text, len(tokens), self.original.config.cache, self.cap)

    def continue_group(self, decoder, first, replies):
        """Regroup after each turn as some chats finish and the others grow."""
        talks, saved = {}, {}
        for j, reply in enumerate(replies):
            i = first + j
            if len(messages(self.rows[i])) > 1:
                talks[i] = [{"role": "user", "content": self.rows[i]["question"]}]
                saved[i] = [reply | {"limit": self.limits[i]}]
        active = list(talks)
        while active:
            for i in active:
                self.next_prompt(i, talks[i], saved[i])
            lengths = [len(self.prompts[i]) + self.limits[i] for i in active]
            for a, b in groups(self.original.config, lengths):
                indices = active[a:b]
                found = decoder.replies([self.prompts[i] for i in indices], [self.limits[i] for i in indices], self.stops)
                for i, reply in zip(indices, found, strict=True):
                    saved[i].append(self.reply(i, *reply) | {"limit": self.limits[i]})
            active = [i for i in active if len(saved[i]) < len(self.rows[i]["messages"])]
        for i, turns in saved.items():
            replies[i - first] = finish(turns)

    def groups(self, start):
        lengths = [len(text) + limit for text, limit in zip(self.prompts[start:], self.limits[start:], strict=True)]
        ranges = list(groups(self.original.config, lengths))
        if not ranges:
            return
        with ThreadPoolExecutor(self.threads) as pool:
            decoder = Decoder(self.original, pool, self.suppressed)
            begin = monotonic()
            for number, (first, last) in enumerate(ranges, 1):
                first, last = first + start, last + start
                progress.part(f"questions {first + 1} to {last} of {len(self.prompts)}")
                found = decoder.replies(self.prompts[first:last], self.limits[first:last], self.stops)
                replies = [self.reply(i, *reply) for i, reply in enumerate(found, first)]
                if self.rows:
                    self.continue_group(decoder, first, replies)
                yield replies
                if number == 1 and len(ranges) > 1:
                    left = (monotonic() - begin) * (len(ranges) - 1)
                    progress.say(f"working   about {progress.in_words(left)} for the remaining {len(self.prompts) - last} questions at this speed")

    def reply(self, index, reply, cut):
        words = reply[:-1] if reply[-1] in self.stops else reply
        text = self.engine.detokenize(words) if words else ""
        prompt_marks = self.chat.thought
        marks, content = (self.chat.reply_marks or self.chat.prompt_marks) if prompt_marks else (None, None)
        visible, thought, unfinished = split_reply(text, self.texts[index], marks, content, prompt_marks, getattr(self.chat, "thought_channels", None))
        return {"text": visible, "thought": thought, "tokens": len(reply), "cut": cut or unfinished}
