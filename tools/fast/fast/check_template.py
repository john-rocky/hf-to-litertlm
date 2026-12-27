"""Asks the released runtime itself, before the weights are loaded, whether it writes the prompts of the chat template.

Its template engine is not the one of the transformers library: `none is iterable` is true there, and a text has no method title. What
the template of the file writes in Python therefore says too little. So a model of one small layer is written, with the tokenizer and the
template of the new file, and the runtime writes every conversation with it."""
import importlib.util
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import forms, metadata, pack, read_hf
from .chat_template import parts
from .check_original import in_own_process
from .decoder import write_graph
from .errors import Refused, Unusable
from .record import Config, Matrix

SMALL = dict(layers=1, hidden=16, heads=1, kv_heads=1, head_dim=16, ffn=16, prefill_input="tokens", decode_input="tokens")
LENGTHS = 16, 4, 1


class Ones(Matrix):
    """A matrix of ones; nobody asks this model for an answer."""

    def __init__(self, shape):
        self.shape = shape if len(shape) == 2 else (1, *shape)
        self.bits = 8 if len(shape) == 2 else 32

    def codes(self, start, count):
        return np.ones((count or self.shape[0], self.shape[1]), "i1" if self.bits == 8 else "<f4").tobytes()

    def scales(self, start, count):
        return np.ones(count or self.shape[0], "<f4").tobytes()


@contextmanager
def small_model(folder, config, template, kind="generic_model"):
    """The path of a model of one small layer with this tokenizer, this template and this name of the type."""
    small = Config(**SMALL, vocab=config.vocab, cache=config.cache, theta=10000.0, norm_eps=1e-6)
    with tempfile.TemporaryDirectory(prefix="fast-template-") as place:
        path = Path(place) / "small.litertlm"
        form, _ = forms.choose(small, "llama", 8, None, None, [])
        weights = {name: Ones(shape) for name, shape in read_hf.shapes(small).items()}
        pack.write_file(path, write_graph(small, form, LENGTHS), weights, metadata.describe(folder, small, template, kind)[0])
        yield path


def tokens_of(folder, config, template, texts):
    """The tokens of each text, as the runtime reads it with the tokenizer of the model."""
    if importlib.util.find_spec("litert_lm") is None:
        raise Unusable("Text rounding needs LiteRT-LM to tokenize the sample. Install the project requirements or use --no-test --rounding plain.")
    with small_model(folder, config, template) as path:
        found, error = in_own_process(__name__, path, "tokens", data=json.dumps(texts))
    if error:
        raise Unusable(f"The released runtime can not read a text with the tokenizer of the model: {error}. Take --rounding plain.")
    return found


def check_template(folder, config, template, chat, kind="generic_model"):
    """Refuses a template that the runtime writes in another way than its author. Returns a sentence for the user; whether that is true for conversations with
    a tool as well, which alone are no reason to refuse the model; and the first talk with a tool and thoughts that the runtime writes in another way.
    With a named type the runtime takes calls out of an answer, declared or not, so there one other prompt with a tool refuses the type."""
    named = kind != metadata.TYPES[0]
    if importlib.util.find_spec("litert_lm") is None:
        if named:
            raise Unusable(f"--type {kind} needs LiteRT-LM: only the runtime can say whether it writes the prompts of this model. Install the project requirements.")
        return "not asked, because litert-lm is not installed: whether the runtime writes the prompts of this chat template as its author does", True, None
    with small_model(folder, config, template, kind) as path:
        cases = chat.cases()
        with_tools, thoughts = (chat.tool_cases(every=named), chat.thought_cases(every=named)) if named or chat.offers_tools else ([], [])
        written, error = in_own_process(__name__, path, data=json.dumps([(messages, context) for _, messages, context, _ in cases + with_tools + thoughts]))
    if error:
        error = error.partition("Failed to apply template: ")[2] or error
        raise Refused(f"The released runtime can not use the chat template: {error}. Give another one with --template FILE.")
    for (what, _, _, wanted), got in zip(cases, written):
        if got != wanted:
            raise Refused(f"The released runtime writes the chat template in another way. For {what} it writes {got[:150]!r}, and the author's library {wanted[:150]!r}. Give another one with --template FILE.")
    behind = len(cases) + len(with_tools)
    same = [wanted for *_, wanted in with_tools] == written[len(cases) : behind]
    other = next((what for (what, *_, wanted), got in zip(thoughts, written[behind:]) if got != wanted), None)
    if other and not chat.can_think:
        same = False  # there is no switch that a user could turn
    if named and not (same and other is None):
        raise Refused(f"--type {kind} is not for this model: the runtime writes its prompts with a tool in another way than the chat template's author. Leave --type out.")
    tools = f", and {len(with_tools)} more with a tool" if with_tools and same else ""
    return f"the released runtime writes all {len(cases)} prompts of the chat template as its author does{tools}; asked with a model of one small layer", same, other


def as_handed_over(message):
    """The answer of a tool in the form in which the Python package of the runtime hands it over."""
    return parts([message])[0] if message["role"] == "tool" else message


def main(path, what="prompts"):
    import litert_lm as lm

    if what == "tokens":
        with tempfile.TemporaryDirectory(prefix="fast-template-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), max_num_tokens=512, cache_dir=cache) as engine:
            print(json.dumps([engine.tokenize(text) for text in json.load(sys.stdin)]))
        return

    class Given(lm.Tool):
        """A tool that is only described; nothing calls it here."""

        def __init__(self, description):
            self.description = description

        def get_tool_description(self):
            return self.description

        def execute(self, param):
            return None

    prompts = []
    with tempfile.TemporaryDirectory(prefix="fast-template-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), max_num_tokens=512, cache_dir=cache) as engine:
        for messages, context in json.load(sys.stdin):
            thinking = lm.ThinkingConfig(context["enable_thinking"]) if "enable_thinking" in context else None
            tools, messages = [Given(x) for x in context.get("tools", [])], [as_handed_over(m) for m in messages]
            try:
                with engine.create_conversation(messages=messages[:-1], thinking_config=thinking, tools=tools or None) as talk:
                    prompts.append(talk.render_message_to_string(messages[-1]))
            except RuntimeError as error:
                if not tools:
                    raise
                prompts.append(f"an error, {error}")
    print(json.dumps(prompts))


if __name__ == "__main__":
    main(*sys.argv[1:])
