"""Unlimited-OCR keeps the prompt and the last 128 tokens of the answer."""
from dataclasses import dataclass

import numpy as np

from .graph import BOOL, INT32, OP, filled, tfl
from .places import summed
from .record import ExpertConfig


@dataclass(frozen=True)
class Unlimited(ExpertConfig):
    decode_causal: bool = False  # The GPU must use the mask.
    answer_window = 128

    @property
    def place_ports(self):
        return f"kv_cache_k_{self.layers}", f"kv_cache_v_{self.layers}"

    @property
    def draft_start(self):
        return self.layers + 1


def mark(call):
    """The extra cache holds ones for a decode call and zeros for a prompt call."""
    g, c = call.g, call.c
    if call.form.cache != "operator" or call.form.mask != "bool":
        raise ValueError("the answer window needs the cache operator and a boolean mask")
    line = g.cast(g.reshape(call.input_pos, [1, 1, call.t, 1]))
    zero = g.op(OP.MUL, [line, g.constant([0]*4, [1, 1, 1, 4])], [1, 1, call.t, 4])
    flag = g.add(zero, g.number(int(call.decode)))
    score = summed(call, flag, zero)
    if not call.decode:
        return
    # The first decode call reads the last prompt token. A slot belongs to the
    # answer only if both it and its predecessor came from decode.
    shape = g.shapes[call.mask]
    previous = g.concat([g.number(0, [1]*4), g.slice(score, [0]*4, [1, 1, 1, c.cache-1])], 3)
    prompt = g.op(OP.EQUAL, [g.multiply(previous, score), g.number(0)], shape, BOOL)
    # Earlier answers are part of the next prompt. Find its last token,
    # ignoring stale cache entries beyond this call.
    slots = g.constant(np.arange(c.cache), shape, INT32)
    current = g.reshape(call.input_pos, [1]*4)
    used = g.op(OP.LESS_EQUAL, [slots, current], shape, BOOL)
    candidates = g.op(OP.LOGICAL_AND, [prompt, used], shape, BOOL)
    indices = g.select(candidates, slots, g.constant([0], [1]*4, INT32))
    last = g.op(OP.ARG_MAX, [indices, g.integers([3])], [1]*3, INT32, filled(tfl.ArgMaxOptionsT(), outputType=INT32))
    prompt = g.op(OP.LESS_EQUAL, [slots, g.reshape(last, [1]*4)], shape, BOOL)
    before = g.subtract(current, g.constant([c.answer_window], [1]*4, INT32))
    recent = g.op(OP.GREATER, [slots, before], shape, BOOL)
    see = g.op(OP.LOGICAL_OR, [prompt, recent], shape, BOOL)
    call.mask = g.op(OP.LOGICAL_AND, [call.mask, see], shape, BOOL)


class Trial:
    """Decode starts on the last prompt token. A follow-up adds another prompt after a short answer."""
    def __init__(self, c, slots, decode, follow_up=False):
        self.c, self.slots, self.decode = c, slots, decode
        self.answer = 8 if follow_up else 2

    def before(self, name):
        shape = (self.c.cache, 4) if name == self.c.place_ports[0] else (4, self.c.cache)
        state = np.zeros((1, 1, *shape))
        if self.decode and name == self.c.place_ports[0]:
            state[0, 0, 1:self.slots[0]] = 1
            if self.answer > 2:
                # Slots 2 and 3 hold the previous answer. Prefill wrote slots 4 to 6.
                state[0, 0, 4:self.answer-1] = 0
        return state

    def visible(self, allowed):
        if not self.decode:
            return allowed
        mask = allowed.copy()
        mask[:, self.answer:max(self.answer, self.slots[0]+1-self.c.answer_window)] = False
        return mask

    def behind(self, name):
        state = self.before(name)
        if self.decode and name == self.c.place_ports[0]:
            state[0, 0, self.slots] = 1
        return state
