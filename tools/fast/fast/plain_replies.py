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

from . import chat_template, metadata, progress, read_hf
from .ask_prompt import BAD_TEMPLATE, dated, override_for, plan_of, planned, record
from .check import _own_process
from .check_template import small_model
from .errors import Refused, Unusable
from .find_model import find_model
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
                names = ("config.json", read_hf.INDEX, "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
                         "special_tokens_map.json", "added_tokens.json", "generation_config.json")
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
            return chat_template.Chat(template, tokenizer.special | {"enable_thinking": think})

    try:
        chat = probe(chat_template.read(folder) if override is None else override)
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
    sections = [("LlmMetadataProto", {}, meta.SerializeToString()), ("HF_Tokenizer_Zlib", {}, tokenizer.section())]
    with small_model(folder, config, None, sections=sections) as path:
        command = [sys.executable, "-B", "-m", "fast.check_template", str(path), "tokenizer"]
        with _own_process(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, encoding="utf-8", cwd=Path(__file__).resolve().parents[1]) as process:
            try:
                yield Tokenizer(process), chat, start, stops
            finally:
                with suppress(BrokenPipeError):
                    process.stdin.close()


def channels(text, prompt, marks):
    """Take the marked thoughts out of what was written, including an unfinished thought."""
    if not marks:
        return text, ""
    start, end = marks
    visible, thought = [], []
    inside = prompt.rfind(start) > prompt.rfind(end)
    while text:
        piece, mark, text = text.partition(end if inside else start)
        (thought if inside else visible).append(piece)
        if not mark:
            break
        inside = not inside
    return "".join(visible), "\n".join(thought)


class Replies:
    gpu = suppressed = None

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
        think = settings["think"]
        template = chat.template if override is None else override_for(override, think)
        for row in rows:
            message = {"role": "user", "content": row["question"]}
            try:
                render = chat.expected if override is None else chat.prompt
                text = render([message], enable_thinking=think)
                actual = engine.call("check", [template, think, row["question"]])
                if actual != text:
                    raise Unusable(f"The runtime and the original template render different prompts for {row['id']}.")
                tokens = engine.tokenize(text)
            except (chat_template.TemplateError, RuntimeError, ValueError):
                raise Unusable(BAD_TEMPLATE) from None
            if not tokens:
                raise Unusable(BAD_TEMPLATE)
            if start is not None and tokens[:1] != [start]:
                tokens.insert(0, start)
            has_date |= dated(settings["day"], text, row["question"])
            plan.append(planned(row, text, record(text, len(tokens)), room, settings["tokens"]))
            self.prompts.append(tokens)
            self.texts.append(text)
            self.limits.append(plan[-1]["limit"])
        self.ready = {"ready": plan, "dated": has_date, **digests(rows)}
        if override is None:
            self.ready["embedded_template"] = hashlib.sha256(template.encode()).hexdigest()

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
                yield [self.reply(i, *reply) for i, reply in enumerate(found, first)]
                if number == 1 and len(ranges) > 1:
                    left = (monotonic() - begin) * (len(ranges) - 1)
                    progress.say(f"working   about {progress.in_words(left)} for the remaining {len(self.prompts) - last} questions at this speed")

    def reply(self, index, reply, cut):
        words = reply[:-1] if reply[-1] in self.stops else reply
        text = self.engine.detokenize(words) if words else ""
        visible, thought = channels(text, self.texts[index], self.chat.thought)
        return {"text": visible, "thought": thought, "tokens": len(reply), "cut": cut}
