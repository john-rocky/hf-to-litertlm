"""The places of a prompt chunk that hold no token.

The runtime cuts a prompt into chunks of a few fixed lengths. The first one always has an empty place, because every call keeps its last token for the
next one, and on a GPU the last chunk may have many. The runtime writes a token into them: the one that the notes about the model name as pad_token, and
token 0 where they name none (LiteRT-LM, llm_litert_compiled_model_executor.cc and engine_settings.cc, the same from 0.19.0 to 0.21.0). Attention does not
look there. A layer that keeps a state from token to token would take these tokens in, so the graphs of Qwen 3.5 and LFM2 leave them out, and they know
them by their number. Both have to mean the same token.

    fact(container, skim)     one sentence where they do not, else None
"""
from types import SimpleNamespace

import numpy as np

from .check_inplace import ABOUT, PROMPT
from .check_text import Vocabulary
from .old_graph import constant
from .pack import notes_about_model


def fact(container, skim):
    if (known := known_by(skim)) is None or (written := written_there(container))[0] in (known, None):
        return None
    token, named = written
    why = f"names the token {token} for it" if named else "names none for it (pad_token), so the runtime writes the token 0 there"
    return (
        f"The prompt graphs of this file know an empty place of a chunk by the token {known}, and the file {why}. So the layers that keep a state take "
        "each empty place for a token of the prompt: one in the first chunk of every prompt, and on a GPU all those that the last chunk leaves. This tool copies the notes as they are."
    )


def unnamed(container, decode):
    """The sentence for a new graph, which knows the empty places by the mask, where the old single-token graph leaves out a token that the file does not name."""
    from . import gated_delta, short_conv

    operators = decode.graph.operators
    makers = {t: o for o in operators for t in o.outputs}

    def left_out(flag):
        while (o := makers.get(flag)) and o.kind in ("RESHAPE", "CAST"):
            flag = o.inputs[0]
        if o and o.kind == "NOT_EQUAL" and o.inputs[0] is decode.inputs.get("tokens") and constant(decode.graph, o.inputs[1]) and (numbers := o.inputs[1].values()).size == 1:
            return int(numbers.reshape(-1)[0])

    # A flag enters the block of linear attention, or multiplies what enters its convolution.
    flags = [o.inputs[6] for o in operators if o.kind == gated_delta.NAME and len(o.inputs) == 7]
    flags += [x for o in operators if o.kind == short_conv.NAME and (row := makers.get(o.inputs[0])) and row.kind == "MUL" for x in row.inputs]
    tokens = set(map(left_out, flags)) - {None}
    if not tokens or written_there(container)[1]:
        return None
    return (f"The linear attention of this file leaves out the token {min(tokens)}, and the file names no padding token (pad_token). "
            "The new graph takes this token like any other, so the replies to a text that holds it can differ.")


def known_by(skim):
    """The token by which a prompt graph knows an empty place, or None if it does not compare its tokens with one."""
    for name, call in skim.signatures.items():
        tokens = [t for port, t in call.inputs if port in ("tokens", "token_ids")]
        for op in call.graph.operators if name.startswith(PROMPT) and tokens else ():
            if op.code in ("EQUAL", "NOT_EQUAL") and tokens[0] in op.inputs:
                graph = skim.model.signature(name).graph
                others = [graph.tensors[t] for t in op.inputs if t != tokens[0]]
                if len(others) == 1 and constant(graph, others[0]) and (numbers := others[0].values()).size == 1:
                    return int(numbers.reshape(-1)[0])
    return None


def written_there(container):
    """(the token that the runtime writes into an empty place, whether the file names it). (None, True) where the name says nothing here."""
    about = next((s for s in container.sections if s.kind == ABOUT), None)
    notes = about and notes_about_model(about.number, container.data(about))
    if not notes or not notes.HasField("pad_token"):
        return 0, False
    if notes.pad_token.token_ids.ids:
        return notes.pad_token.token_ids.ids[0], True
    others = {(s.kind, s.model_type): np.frombuffer(container.data(s), "u1") for s in container.sections if "Tokenizer" in s.kind}
    words = Vocabulary(SimpleNamespace(others=lambda: others))
    return {**words.numbers, **words.special}.get(notes.pad_token.token_str), True
