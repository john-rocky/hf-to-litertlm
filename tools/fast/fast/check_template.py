"""Asks the released runtime itself, before the weights are loaded, whether it writes the prompts of the chat template.

Its template engine is not the one of the transformers library: `none is iterable` is true there, and a text has no method title. What
the template of the file writes in Python therefore says too little. So a model of one small layer is written, with the tokenizer and the
template of the new file, and the runtime writes every conversation with it."""
import importlib.util
import json
import sys
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import forms, metadata, pack, read_hf
from .chat_template import ASSISTANT, parts, render
from .check_original import in_own_process, lacks_room
from .decoder import write_graph
from .errors import Refused, Unusable
from .record import Config, Matrix
from .thought_rewind import outcome, rewind_failure

SMALL = dict(layers=1, hidden=16, heads=1, kv_heads=1, head_dim=16, ffn=16, prefill_input="tokens", decode_input="tokens")
LENGTHS = 16, 4, 1


class MediaError(Refused):
    """Keep the case and the template's full explanation when renewing a file."""


class Ones(Matrix):
    """A matrix of ones; nobody asks this model for an answer."""

    def __init__(self, shape):
        self.shape = shape if len(shape) == 2 else (1, *shape)
        self.bits = 8 if len(shape) == 2 else 32

    def codes(self, start, count):
        return np.ones((count or self.shape[0], self.shape[1]), "i1" if self.bits == 8 else "<f4").tobytes()

    def scales(self, start, count):
        return np.ones(count or self.shape[0], "<f4").tobytes()


def small_config(vocab, cache):
    return Config(**SMALL, vocab=vocab, cache=cache, theta=10000.0, norm_eps=1e-6)


@contextmanager
def small_model(folder, config, template, kind="generic_model", sections=None, *, past="prompt"):
    """The path of a model of one small layer with this tokenizer, this template and this name of the type."""
    small = small_config(config.vocab, config.cache)
    with tempfile.TemporaryDirectory(prefix="fast-template-") as place:
        path = Path(place) / "small.litertlm"
        form, _ = forms.choose(small, "llama", 8, None, None, [])
        weights = {name: Ones(shape) for name, shape in read_hf.shapes(small).items()}
        if sections is None:
            sections = metadata.describe(folder, small, template, kind, past=past)[0]
        pack.write_file(path, write_graph(small, form, LENGTHS), weights, sections)
        yield path


@lru_cache(maxsize=1)
def reply_texts(vocab, tokenizer, replies):
    """Run the file's own tokenizer without loading the author's weights."""
    config = Config(**SMALL, vocab=vocab, cache=512, theta=10000., norm_eps=1e-6)
    meta = metadata.LlmMetadata(max_num_tokens=config.cache)
    meta.llm_model_type.generic_model.SetInParent()
    meta.stop_tokens.add().token_ids.ids.append(0)
    sections = [("LlmMetadataProto", {}, meta.SerializeToString()), ("HF_Tokenizer_Zlib", {}, tokenizer)]
    with small_model(None, config, None, sections=sections) as path:
        texts, error = in_own_process(__name__, path, "replies", data=json.dumps(replies))
    if error:
        raise Refused(f"LiteRT-LM could not read the reply marks with this tokenizer. {error}")
    return texts


def sample_options(plan):
    """Reuse the checked metadata when ordinary questions cannot exercise this template."""
    if getattr(plan.chat, "one_question", False) or getattr(plan.chat, "example", None):
        return {"sections": [s for s in plan.sections if s[0] != "ExecutorMetadataProto"]}
    return {}


def tokens_of(folder, config, template, texts, *, sections=None):
    """The tokens of each text, as the runtime reads it with the tokenizer of the model."""
    if importlib.util.find_spec("litert_lm") is None:
        raise Unusable("Text rounding needs LiteRT-LM to tokenize the sample. Install the project requirements or use --no-test --rounding plain.")
    with small_model(folder, config, template, sections=sections) as path:
        found, error = in_own_process(__name__, path, "tokens", data=json.dumps(texts))
    if error:
        raise Unusable(f"The released runtime can not read a text with the tokenizer of the model: {error}. Take --rounding plain.")
    return found


def check_template(folder, config, template, chat, kind="generic_model", *, sections=None, passage=None):
    """Check selected runtime renderings against normalized local prompts. Returns a sentence for the user; whether that is true for conversations with
    a tool as well, which alone are no reason to refuse the model; and the first talk with a tool and thoughts that the runtime writes in another way.
    With a named type the runtime takes calls out of an answer, declared or not, so there one other prompt with a tool refuses the type."""
    named = kind != metadata.TYPES[0]
    if importlib.util.find_spec("litert_lm") is None:
        if named:
            raise Unusable(f"--type {kind} needs LiteRT-LM: only the runtime can say whether it writes the prompts of this model. Install the project requirements.")
        return "not asked, because litert-lm is not installed: whether the runtime writes the prompts of this chat template as its author does", True, None
    if sections is None and (chat.one_question or chat.example is not None):
        sections = metadata.describe(folder, small_config(config.vocab, config.cache), template, kind,
                                     one_question=chat.one_question, example=chat.example, past="author" if chat.prompt_end else "prompt")[0]
    with small_model(folder, config, template, kind, sections=sections, past="author" if chat.prompt_end else "prompt") as path:
        cases = chat.cases()
        # A switch can change only a tool prompt, and only the first turn may list the tools.
        with_tools, thoughts = (chat.tool_cases(every=True), chat.thought_cases(every=named)) if named or chat.offers_tools else ([], [])
        data = {"prompts": [(messages, context) for _, messages, context, _ in cases + with_tools + thoughts]}
        if passage is not None:
            from .check_text import TEXT
            data["passage"] = TEXT
        if again := chat.read_again():
            data.update(again=again, marks=chat.thought, template=chat.template)
        if chat.behind_mark:
            data.update(finished=[chat.user, ASSISTANT], template=chat.template)
        result, error = in_own_process(__name__, path, data=json.dumps(data))
    if error:
        if getattr(config, "dash", False):
            raise Refused("The released runtime could not apply the built-in one-page template for Unlimited-OCR-2.")
        error = error.partition("Failed to apply template: ")[2] or error
        raise Refused(f"The released runtime can not use the chat template: {error}. Give another one with --template FILE.")
    if passage is not None:
        passage.extend(result.pop())
    written, stop, *skips = result
    if chat.behind_mark and len(skips) > 1 and skips[1] != (wanted := render(chat.template, parts([chat.user, ASSISTANT]), add_generation_prompt=False)):
        raise Refused(f"The released runtime ends a finished talk with {skips[1][-60:]!r}, and the local check expected {wanted[-60:]!r}. Give another chat template with --template FILE.")
    for (what, messages, _, wanted), got in zip(cases, written):
        if got != wanted:
            if getattr(config, "dash", False):
                raise MediaError("The released runtime changed the built-in one-page prompt for Unlimited-OCR-2.")
            if isinstance(messages[-1]["content"], list):
                reason = f"The template says “{got['error']}”" if isinstance(got, dict) else "The runtime writes a different prompt"
                raise MediaError(f"{reason} for {what}. Give a compatible template with --template FILE.")
            raise Refused(f"The released runtime writes the chat template in another way. For {what} it writes {got[:150]!r}, and the local check expected {wanted[:150]!r}. Give another one with --template FILE.")
    behind = len(cases) + len(with_tools)
    same = [chat.tool_prompt(messages, context, wanted) for _, messages, context, wanted in with_tools] == written[len(cases) : behind]
    other = next((what for (what, *_, wanted), got in zip(thoughts, written[behind:]) if got != wanted), None)
    if other and not chat.can_think:
        same = False  # there is no switch that a user could turn
    if named and not (same and other is None):
        raise Refused(f"--type {kind} is not for this model: the runtime writes its prompts with a tool in another way than the chat template's author. Leave --type out.")
    rewind = outcome(stop, again, chat.excluded(again), skips[0] if skips else [])
    if stop:
        raise Refused(f"{rewind} Give another one with --template FILE.")
    tools = f", and {len(with_tools)} more with a tool" if with_tools and same else ""
    rewind = ". " + rewind if rewind else ""
    warning = "\nlook at   " + chat.mark_warning if chat.mark_warning else ""
    return f"the released runtime writes all {len(cases)} normalized test prompts as expected{tools} on a one-layer model{rewind}{warning}", same, other


def as_handed_over(message):
    """The answer of a tool in the form in which the Python package of the runtime hands it over."""
    return parts([message])[0] if message["role"] == "tool" else message



def prompt_writer(engine, lm):
    class Given(lm.Tool):
        """A tool that is only described; nothing calls it here."""

        def __init__(self, description):
            self.description = description

        def get_tool_description(self):
            return self.description

        def execute(self, param):
            return None

    def write(messages, context, template=None):
        thinking = lm.ThinkingConfig(context["enable_thinking"]) if "enable_thinking" in context else None
        tools, messages = [Given(x) for x in context.get("tools", [])], [as_handed_over(m) for m in messages]
        extra = {k: v for k, v in context.items() if k not in ("tools", "enable_thinking")}
        with engine.create_conversation(messages=messages[:-1], thinking_config=thinking, extra_context=extra or None,
                                        tools=tools or None, chat_template=template) as talk:
            return talk.render_message_to_string(messages[-1])

    return write


def runtime_stop(engine, lm, cases, marks, template, prompt_end=None):
    """The first of these talks in which the two texts of the runtime itself do not fit. Its call for a text always asks for an answer too, so a line in front of the template takes that back."""
    write = prompt_writer(engine, lm)
    finished = "{% set add_generation_prompt = false %}" + template

    def prompt(messages, ask, context):
        return write(messages, context, template if ask else finished)

    short = []
    for case in cases:
        try:
            if stop := rewind_failure([case], marks, prompt, (), prompt_end):
                return stop, short
        except RuntimeError as error:
            if not lacks_room(error):
                return f"Template error for {case[0]} in the thought check. {error}", short
            short.append(case[0])
    return None, short


def stored_template(path):
    """Use the channels actually written, even when testing a template override."""
    from .container import Container
    from .reply_channels import stored_prompt_end

    box = Container(path)
    meta = metadata.LlmMetadata.FromString(bytes(box.data(next(s for s in box.sections if s.kind == "LlmMetadataProto"))))
    return meta.jinja_prompt_template, stored_prompt_end(meta)


def tokenizer_pipe(engine, lm):
    """Keep the tokenizer open for the changing prompts and replies of ask."""
    from .reply_channels import thinking_options

    for line in sys.stdin:
        action, value = json.loads(line)
        try:
            if action == "check":
                template, think, question = value
                with engine.create_conversation(chat_template=template, **thinking_options(lm, think)) as talk:
                    result = talk.render_message_to_string(parts([{"role": "user", "content": question}])[0])
            else:
                result = getattr(engine, action)(value)
        except (RuntimeError, ValueError, UnicodeError):
            print(json.dumps({"error": True}), flush=True)
        else:
            print(json.dumps({"value": result}), flush=True)


def main(path, what="prompts"):
    import litert_lm as lm

    if what in ("tokens", "detokenize", "replies"):
        with tempfile.TemporaryDirectory(prefix="fast-template-") as cache, lm.Engine(path, backend=lm.Backend.CPU(thread_count=1), max_num_tokens=512, cache_dir=cache) as engine:
            read = engine.tokenize if what == "tokens" else engine.detokenize
            rows = json.load(sys.stdin)
            if what == "replies":
                rows = [engine.tokenize(row) for row in rows]
            print(json.dumps([read(row) for row in rows]))
        return
    if what == "tokenizer":
        with lm.Engine(path, backend=lm.Backend.CPU(thread_count=1), max_num_tokens=512, cache_dir=str(Path(path).parent)) as engine:
            tokenizer_pipe(engine, lm)
        return

    data = json.load(sys.stdin)
    prompts = []
    with tempfile.TemporaryDirectory(prefix="fast-template-") as cache, lm.Engine(path, backend=lm.Backend.CPU(thread_count=1), max_num_tokens=512, cache_dir=cache) as engine:
        write = prompt_writer(engine, lm)
        for messages, context in data["prompts"]:
            try:
                prompts.append(write(messages, context))
            except RuntimeError as error:
                if context.get("tools"):
                    prompts.append(f"an error, {error}")
                elif isinstance(messages[-1]["content"], list) and "Failed to apply template: " in str(error):
                    prompts.append({"error": str(error).partition("Failed to apply template: ")[2]})
                else:
                    raise
        stop, short = None, []
        if data.get("again"):
            stop, short = runtime_stop(engine, lm, data["again"], data["marks"], data["template"], stored_template(path)[1])
        ended = [write(data["finished"], {}, "{% set add_generation_prompt = false %}" + data["template"])] if data.get("finished") else []
        tokens = []
        if "passage" in data:
            try:
                tokens.append(engine.tokenize(data["passage"]))
            except (RuntimeError, ValueError, UnicodeError):
                tokens.append([])
    print(json.dumps([prompts, stop, short, *ended, *tokens]))


if __name__ == "__main__":
    main(*sys.argv[1:])
