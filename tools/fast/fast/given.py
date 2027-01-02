"""The numbers of a graph that follow from what the runtime gives alone: positions, masks, the slots in use. No weights, no run.

    Given(signature).value(tensor, first)       for a few new tokens that go to the slots from `first` on

What the runtime gives was read in LiteRT-LM 0.21.0 (runtime/executor/litert_compiled_model_executor_utils.cc)."""
from dataclasses import dataclass

import numpy as np

from .errors import Refused, Unusable
from .old_graph import NUMPY, constant
from .simulate import COMPUTE

PLACES, CONTEXT, WINDOW = ("input_pos", "positions"), ("mask", "attn_mask"), ("local_mask", "attn_mask_local", "local_attn_mask")  # names of inputs
RANGE = "param_tensor"


@dataclass(frozen=True)
class Open:
    most: int | None = None
    prime: int | None = None  # the one in a graph that has already been written

    def __str__(self):
        return "open" if self.most is None else f"open:{self.most}"


def context_for(length):
    """The request to use when reading a checkpoint again for an existing graph."""
    most = opened(length)
    return Open(most, length) if most != length else length


def opened(length):
    """The length that a graph has once it is opened. A prime from 11 on is only a place holder: the runtime puts the length that is asked for
    in its place, never a longer one, and by itself the multiple of 256 below (magic_number_configs_helper.cc of LiteRT-LM)."""
    if length < 11 or any(length % n == 0 for n in range(2, int(length**0.5) + 1)):
        return length
    return length // 256 * 256 or 1 << length.bit_length() - 1


def place_holder(longest):
    """The length to write for a graph that opens with whatever an app asks for, up to this multiple of 256."""
    return next(n for n in range(longest + 1, longest + 256) if opened(n) == longest)


def largest_room(length):
    """The longest context that an app can ask for. In a file with a place holder that is a little more than the multiple of 256 that it opens with by itself."""
    return length if opened(length) == length else length // 4 * 4


def by_itself(length, asked):
    """The context that a file opens with when nobody names one. For a place holder the runtime takes the length `asked` that the metadata names, or 4,096
    where they name none, as long as the graph allows it (engine_settings.cc and magic_number_configs_helper.cc of LiteRT-LM). Attention wants a multiple of four."""
    whole, asked = opened(length), asked or 4096
    return asked if whole != length and 0 < asked < length and asked % 4 == 0 else whole


def before(graph, *kinds):
    """The ids of all tensors from which an operator of these kinds follows."""
    found = set()
    for o in reversed(graph.operators):
        if o.kind in kinds or any(id(t) in found for t in o.outputs):
            found |= {id(t) for t in o.inputs}
    return found


class Given:
    """The graph of a signature with its tokens, its slots, and the values that need nothing but the runtime."""

    def __init__(self, signature):
        self.graph, self.inputs = signature.graph, signature.inputs
        self.ports = {id(t): name for name, t in self.inputs.items()}
        self.maker = {id(t): o for o in self.graph.operators for t in o.outputs}
        positions, mask = (self.inputs.get(a) or self.inputs.get(b) for a, b in (PLACES, CONTEXT))
        self.tokens, self.slots = int(np.prod(positions.shape)) if positions else 0, mask.shape[-1] if mask else 0
        self.count, self.numbers = min(self.tokens or 1, 5), {}  # so many tokens are new, also in a longer prompt
        self.known = {id(t) for name, t in self.inputs.items() if name in (*PLACES, *CONTEXT, *WINDOW, RANGE)}
        for o in self.graph.operators:  # and what follows from these inputs alone
            if o.kind in COMPUTE and any(id(t) in self.known for t in o.inputs) and all(id(t) in self.known or self.small(t) for t in o.inputs):
                self.known |= {id(t) for t in o.outputs}

    def small(self, tensor):
        return constant(self.graph, tensor) and tensor.type in NUMPY and np.prod(tensor.shape) <= 1 << 20

    def value(self, tensor, first):
        """The numbers of a tensor. None where they follow from more than the runtime gives."""
        if (id(tensor), first) not in self.numbers and (id(tensor) in self.known or self.small(tensor)):
            o = self.maker.get(id(tensor))
            try:
                out = COMPUTE[o.kind](o, *(self.value(t, first) for t in o.inputs)) if o else self.given(tensor, first)
            except (AttributeError, IndexError, TypeError, ValueError, Refused, Unusable):
                out = None  # an operator that simulate does not know in this form
            out = out if isinstance(out, (list, tuple)) else [out]
            self.numbers |= {(id(t), first): x for t, x in zip(o.outputs if o else [tensor], out)}
        return self.numbers.get((id(tensor), first))

    def given(self, tensor, first):
        """What the runtime puts into an input, or the numbers of a constant."""
        name, shape, end = self.ports.get(id(tensor)), tensor.shape, first + self.count
        if name == RANGE:
            return np.reshape([first, end, end, 0, 0, 0, 0], shape)
        if name in PLACES:  # a prompt that is too short for its graph is filled up with 0
            return np.where(np.arange(self.tokens) < self.count, first + np.arange(self.tokens), 0).reshape(shape)
        if name in CONTEXT + WINDOW:
            row, slot = np.ogrid[: shape[-2], : shape[-1]]
            sees = (row < self.count) & (slot <= first + row)
            if name in WINDOW and shape[-1] == self.slots:
                sees &= slot > 0  # a window that has moved on. In a ring the slots of the old tokens are used again
            return np.broadcast_to(sees if tensor.type == "BOOL" else np.where(sees, 0.0, -45824.0), shape)
        return tensor.values()
