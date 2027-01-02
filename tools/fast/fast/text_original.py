"""Renew a finished file's chat settings and tokenizer from the author's small files."""
import importlib.util
import re
from contextlib import contextmanager

from . import line_ends, metadata, pack, progress
from .arguments import TEXT
from .chat_template import AGAIN, ASSISTANT, SWITCHES, USER, parts
from .check_template import MediaError, small_config
from .container import Container
from .embedder import EMBEDDER
from .errors import Refused, Unusable
from .find_model import find_model
from .old_graph import Model
from .origin import graph_words, named_model
from .plans import CopySections, test_written
from .read_hf import read_json
from .report import test_space, tool, versions
from .skim import Skim
from .template_render import TemplateError, render
from .weight_map import section_list

ABOUT = "LlmMetadataProto"
WARNING = "The weights were not compared with the original model's weights."
SAME = "The chat settings and tokenizer are already up to date."
RETRY = "use --original with the model that produced OLD"
SOURCE = "give --original a matching folder with a usable tokenizer and chat template"
ANOTHER = "give another one with --template"
OWN = "The chat template comes from --template and not from the author of the model."


def check_source(system, source, settings):
    named = named_model(system)
    if not named:
        return
    name, revision = named
    other, commit = source.name, source.revision
    if not commit:
        folder = source.folder.resolve()
        other = settings.get("_name_or_path", "")
        if folder.parent.name == "snapshots" and folder.parent.parent.name.startswith("models--"):
            other = folder.parent.parent.name[8:].replace("--", "/")
            commit = folder.name
    if name.casefold() != str(other).casefold() and not (revision and revision == commit):
        raise Refused(f"OLD names {name} and the source cannot be matched to it, so give --original {name} or a snapshot of the same revision.")


def table_rows(container):
    """Follow token inputs to their tables, including a separate embedder. A draft can have its own shorter vocabulary."""
    rows = set()
    for section in container.sections:
        if section.kind != "TFLiteModel" or not (section.model_type.endswith("prefill_decode") or section.model_type == EMBEDDER):
            continue
        model = Skim(Model(container.source, section.begin))
        for name, call in model.signatures.items():
            if not name.startswith(("decode", "prefill")):
                continue
            ids = {i for port, i in call.inputs if port in ("tokens", "token_ids")}
            if not ids:
                continue
            for op in call.graph.operators:
                if op.code == "EMBEDDING_LOOKUP" and op.inputs[0] in ids:
                    rows.add(call.graph.shape(op.inputs[1])[0])
                    break
                if op.code == "GATHER" and op.inputs[1] in ids:
                    rows.add(call.graph.shape(op.inputs[0])[0])
                    break
                if ids.intersection(op.inputs):
                    ids.update(op.outputs)
    if len(rows) != 1:
        raise Refused("The token table size in OLD is unclear, so use a file with one language vocabulary.")
    return rows.pop()


def token_names(tokenizer, size, old=False):
    """Check both lists before an added token can hide a word or take its number."""
    doc, _ = tokenizer
    if moved := line_ends.renumbered(doc):
        if old:
            raise Refused("OLD's tokenizer gives {!r} the number {}, and the runtime {}. This form cannot mend that, so make the file anew with `model`.".format(*moved))
        raise Refused("Token {!r} has the number {} in a tokenizer and {} in the runtime, so {}.".format(*moved, RETRY))
    return metadata.token_table(doc, size)[1]


def check_tokens(before, after, size):
    old, new = token_names(before, size, old=True), token_names(after, size)
    for i, word in old.items():
        if i not in new:
            raise Refused(f"The new tokenizer lacks OLD's token {word!r} at id {i}, so {RETRY}.")
        if new[i] != word:
            raise Refused(f"Token id {i} names {word!r} in OLD and {new[i]!r} in the new tokenizer, so {RETRY}.")


# Fields written by the author or inferred from the chat template.
FIELDS = {
    "chat template": ("jinja_prompt_template", "prompt_templates", "start_token", "text_content_config"),
    "thoughts": ("channels", "supports_thinking"),
    "tool calls": ("supports_function_calling", "tool_call_config", "llm_model_type"),
    "stop tokens": ("stop_tokens",),
    "sampling settings": ("sampler_params", "suppress_tokens"),
    "minimum runtime version": ("min_runtime_version",),
}


def renewed(old, fresh, kind, runtime):
    """Keep cache settings, padding, multimodal inputs and unknown fields of OLD."""
    new = metadata.LlmMetadata()
    new.CopyFrom(old)
    for group in FIELDS.values():
        for name in group:
            if name != "llm_model_type" or kind != "generic_model":
                new.ClearField(name)
    new.MergeFrom(metadata.LlmMetadata.FromString(fresh))
    if list(new.pad_token.token_ids.ids) == [0]:
        new.ClearField("pad_token")  # the runtime pads with 0 without it, and `model` leaves it out
    return pack.with_oldest_runtime(ABOUT, new.SerializeToString(deterministic=True), runtime)


def differences(old, new):
    values = lambda message: {field.name: value for field, value in message.ListFields()}
    a, b = values(old), values(new)
    for what, fields in FIELDS.items():
        if any(a.get(k) != b.get(k) for k in fields):
            yield what


def lost_stops(old, new, names):
    def entries(meta):
        return dict.fromkeys(stop.token_str if stop.HasField("token_str") else tuple(stop.token_ids.ids) for stop in meta.stop_tokens)

    def token(i):
        word = names.get(i, "unknown").replace("\n", "\\n").replace("\r", "\\r")
        return f"{i} ({word})"

    kept = entries(new)
    lost = [entry for entry in entries(old) if entry not in kept]
    for entry in lost[:3]:
        words = repr(entry) if isinstance(entry, str) else ", ".join(map(token, entry))
        yield f"OLD also stops at {words}, and the new file does not."
    if len(lost) > 3:
        yield f"OLD also stops at {len(lost) - 3} more tokens or texts, and the new file does not."


def tokenizer_changes(before, after, rows):
    try:
        previous, current = line_ends.unpack(before), line_ends.unpack(after)
        check_tokens(previous, current, rows)
        if previous[0] == current[0]:
            return []
        changes = ["tokenizer"]
        if (line_ends.mend(*previous) == line_ends.KEPT) != (line_ends.mend(*current) == line_ends.KEPT):
            changes.append("line ends")
        return changes
    except Unusable:
        raise Unusable("A tokenizer cannot be read, so check OLD and the tokenizer files of --original.") from None


def check_settings(source, system, rows):
    try:
        settings = read_json(source.folder, "config.json")
    except Unusable:
        raise Unusable("The model needs a readable config.json, so give --original a complete folder or repository.") from None
    key = "llm_config" if isinstance(settings, dict) and settings.get("model_type") == "internvl_chat" else "text_config"
    if not isinstance(settings, dict) or not isinstance(settings.get(key, settings), dict):
        raise Unusable("The model settings are invalid, so check config.json in the source of --original.")
    check_source(system, source, settings)
    vocab = settings.get(key, settings).get("vocab_size")
    if type(vocab) is not int or vocab != rows:
        raise Refused(f"The model gives a vocabulary size of {vocab} and OLD's token table has {rows} rows, so {RETRY}.")


@contextmanager
def reading_the_source(cure=SOURCE):
    try:
        yield
    except metadata.CallsNotRead as why:
        raise Refused(f"OLD is of the type {why.kind}, and with that type the runtime does not read the tool calls of this template. "
                      "Give another template with --template, or make the file anew with `model`.") from None
    except (Unusable, Refused) as why:
        reason = re.split(r"\. |, so give ", str(why))[0].rstrip(".").replace(";", ",")
        raise type(why)(f"{reason}, so {cure}.") from None
    except (KeyError, AttributeError, ValueError, TypeError, OverflowError, OSError):
        raise Unusable("The model's text files cannot be read, so check its tokenizer, settings and chat template.") from None


def media_questions(kind, path):
    file = {"type": kind, "path": path}
    blob = {"type": kind, "blob": "AA=="}
    for turn, history, question in (("first", [], USER), ("second", [USER, ASSISTANT], AGAIN)):
        text = {"type": "text", "text": question["content"]}
        for source, media in (("a file", [file]), ("bytes without a path", [blob]), ("a file and bytes", [file, blob])):
            for how, items in (("before text", [*media, text]), ("after text", [text, *media]), ("alone", media)):
                what = f"the {turn} question with {kind} input {how} ({source})"
                yield what, [*history, question | {"content": items}], len(media)
    yield f"the second question with {kind} input in both questions", [USER | {"content": [file]}, ASSISTANT, AGAIN | {"content": [blob]}], 2


def check_media(chat, old):
    inputs = old.llm_model_type.generic_model
    if not (inputs.image_enabled or inputs.audio_enabled):
        return
    try:
        delimiter = re.compile(inputs.delimiter_regex)
        image, audio = re.compile(inputs.image_token_regex), re.compile(inputs.audio_token_regex)
    except re.error:
        return  # An expression understood only by the runtime cannot establish a loss here.

    def counts(prompt):
        found = {"image": 0, "audio": 0}
        for match in delimiter.finditer(prompt):
            # The processor tests the delimiter's first capture, with images taking precedence.
            token = match[1] if delimiter.groups else match[0]
            if token and image.fullmatch(token):
                found["image"] += 1
            elif token and audio.fullmatch(token):
                found["audio"] += 1
        return found

    for kind, path in (("image", "/picture.png"), ("audio", "/sound.wav")):
        if not getattr(inputs, kind + "_enabled"):
            continue
        for what, messages, number in media_questions(kind, path):
            for context in SWITCHES if chat.can_think else ({},):
                try:
                    before = render(old.jinja_prompt_template, parts(messages), add_generation_prompt=True, **context)
                except (TemplateError, ValueError, LookupError, ArithmeticError):
                    continue
                found = counts(before)
                if found[kind] != number or sum(found.values()) != number:
                    continue
                mode = f", thinking {'on' if context['enable_thinking'] else 'off'}" if context else ""
                chat.check_part(what + mode, messages, context, kind, number, counts)


class TextOriginal(CopySections):
    keep_notes = True
    needs_gpu = False

    def __init__(self, container, original, template=None, past="prompt"):
        from .model import check_chat, read_template

        template = read_template(template)
        about = [s for s in container.sections if s.kind == ABOUT]
        tokens = [s for s in container.sections if "Tokenizer" in s.kind]
        if len(tokens) != 1 or tokens[0].kind != line_ends.KIND:
            raise Refused(f"OLD needs one {line_ends.KIND} tokenizer, so use a file made with the model command.")
        if len(about) != 1:
            raise Refused("OLD needs one set of chat settings, so use a file with one LlmMetadataProto section.")
        about, tokens = about[0], tokens[0]
        old = pack.notes_about_model(ABOUT, container.data(about))
        self.kind = old.llm_model_type.WhichOneof("model_type")
        if self.kind not in metadata.TYPES:
            raise Refused(f"This tool cannot describe OLD's model type {self.kind or '(missing)'}, so use a file of type {', '.join(metadata.TYPES)}.")
        if not old.max_num_tokens:
            raise Refused("OLD gives no room for tokens, so use a file with a positive max_num_tokens.")
        before = container.data(tokens)
        progress.step("reading the model settings and tokenizer")
        self.source = find_model(original, text_only=True)
        folder = self.source.folder
        rows = table_rows(container)
        check_settings(self.source, container.system, rows)
        self.config = small_config(rows, old.max_num_tokens)
        if importlib.util.find_spec("litert_lm") is None:
            raise Unusable("Checking the chat template needs LiteRT-LM, so install the project requirements.")
        with reading_the_source():
            after = metadata.Tokenizer(folder, rows).section()
        changed = tokenizer_changes(before, after, rows)  # before the runtime reads this tokenizer
        one_question = "--one-question" in graph_words(container.system).split()
        with reading_the_source(ANOTHER if template else SOURCE):
            self.sections, self.notes, self.chat = metadata.describe(folder, self.config, template, self.kind, past=past, one_question=one_question)
        check_media(self.chat, old)
        try:
            self.sentence, _ = check_chat(self, folder, template, self.kind)
        except MediaError:
            raise
        except Unusable:
            raise Unusable("The runtime check could not finish, so check the installation and try again.") from None
        except Refused as why:
            reason = str(why).removeprefix("The released runtime can not use the chat template: ")
            reason = re.split(r"\.\s", reason, maxsplit=1)[0].rstrip(".").replace(";", ",")
            cure = ANOTHER if template else "give --original a revision with a compatible template"
            raise Refused(f"{reason}. The released runtime cannot use the new chat template, so {cure}.") from None
        if template:
            self.notes.insert(0, OWN)
        data = renewed(old, self.sections[0][2], self.kind, pack.oldest_runtime(container))
        new = metadata.LlmMetadata.FromString(data)
        if after != self.sections[2][2]:
            after = self.sections[2][2]
            changed = tokenizer_changes(before, after, rows)
        self.runtime = new.min_runtime_version
        self.changes = [*differences(old, new), *changed]
        if "stop tokens" in self.changes:
            names = {i: word for word, i in line_ends.unpack(before)[1].items()}
            self.notes.extend(lost_stops(old, new, names))
        self.thoughts = new.supports_thinking
        self.calls = new.supports_function_calling
        if not self.changes and container.data(about) != data:
            self.changes.append("chat metadata encoding")
        super().__init__(container, {about: data, tokens: after})

    def report(self):
        changed = bool(self.changes)
        needs = {"output_bytes": self.output_bytes() if changed else 0}
        if changed:
            half = any(s.items.get("products") == "fp16" for s in self.container.sections)
            needs["with_test"] = test_space(self.container, needs["output_bytes"], half, half)
        return {
            "tool": tool(), "versions": versions(), "taken": False, "asked_for": [TEXT],
            "changed": changed, "rewrite": "text" if changed else "none", "why_not": None if changed else SAME,
            "original": self.source.as_dict(), "model_type": self.kind, "max_num_tokens": self.config.cache,
            "meant_for": {"oldest_runtime": self.runtime}, "warnings": [WARNING], "look_at": self.notes,
            "text": {"changes": self.changes, "template": self.sentence, "weights_compared": False},
            "needs": needs,
        }

    def words(self, report, why=False):
        yield f"model     {self.source.in_words()}"
        if self.changes == ["chat metadata encoding"]:
            yield "what      Nothing that changes a reply. Only the notes are written in another way."
        else:
            yield "what      " + ("Changes to " + ", ".join(self.changes) + "." if self.changes else SAME)
        if "thoughts" in self.changes:
            yield "thoughts  " + ("The runtime separates thoughts from replies." if self.thoughts else "The runtime leaves thoughts in replies.")
        if "tool calls" in self.changes:
            yield "tools     " + ("The runtime returns tool calls with names and arguments." if self.calls else "The runtime leaves tool calls in the text.")
        yield f"template  {self.sentence}"
        yield f"runtime   LiteRT-LM {self.runtime} or later"
        yield from ("look at   " + note.replace("; ", ". ") for note in self.notes)
        yield f"weights   {WARNING}"

    def where(self, path):
        return {"sections": section_list(self.container, Container(path)), "weights": [], "not_carried": []}

    def test(self, old, new, name, gpu, threads, report, *, no_gpu=False):
        return test_written(old, new, name, gpu, threads, report, no_gpu=no_gpu, answers_only=True)
