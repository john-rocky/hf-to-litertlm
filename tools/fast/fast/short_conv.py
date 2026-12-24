"""Whether a kernel for odml.short_conv_step computes what the operators in its body do.

The composite mixes every token with the few before it, each number of a token by itself, and keeps the last tokens for the next call. The
kernel of LiteRT for a GPU (ml_drift_delegate/delegate/composite/short_conv_step_kernel.cc) goes by the attributes and the inputs and never
reads the body. `kernel` is its definition. It is compared with the body on random numbers, in 64 bits, and what its parser demands of the
sizes (short_conv_step_parser.cc) is checked first."""
import numpy as np

from . import gated_delta
from .errors import Refused

NAME = "odml.short_conv_step"
# What the parser reads, and what it takes for an attribute that is not there. It ignores any other name, without a word.
ATTRIBUTES = {"conv_L_cache": 3, "is_gated": True, "use_silu": False, "channels_last": True, "num_heads": 0, "residual_scale": 0.0}
LENGTHS = range(2, 9)  # of the convolution, which the kernel takes
GAP = 1e-9  # of the largest number. Both sides compute in 64 bits, from the same constants of 32
KNOWN = set()  # the kinds of layers that were computed with every number of real tokens


def attributes(given):
    """All attributes, also those that are not there."""
    if unknown := set(given) - set(ATTRIBUTES):
        raise wrong(f"its attribute {min(unknown)}, which this tool does not know")
    a = ATTRIBUTES | dict(given)
    if a["conv_L_cache"] not in LENGTHS or not a["channels_last"] or a["num_heads"] or a["residual_scale"]:
        raise wrong(f"its attributes are {dict(given)}, and this tool knows a convolution of 2 to 8 tokens without weights from the graph and without a sum behind it")
    return a


def check(folded):
    """Raises Refused where the kernel would refuse the operator, or compute something else than its body."""
    body, a, have = folded.body, attributes(folded.attributes), folded.constants
    kinds, tokens = sizes(a, body.inputs, body.outputs)
    if [c is not None for c in have] != [kind in ("weight", "bias") for kind in kinds]:
        raise wrong("its weights have to be constants, and nothing else")
    if set(folded.unread) - {2}:  # the weights may stand in the body in another form
        raise wrong("its body does not read one of its inputs")
    kind = str(([(o.kind, o.body is not None and [i.kind for i in body.model.graph(o.body).operators]) for o in body.operators], [t.shape for t in body.inputs], a))
    counts = {tokens, (tokens + 1) // 2, 0} if "count" in kinds else {tokens}
    for real in {(tokens + 1) // 2} & counts or counts if kind in KNOWN else counts:  # the layers of a kind differ in their weights only
        random = np.random.default_rng(real)
        x = [random.standard_normal(t.shape) if c is None else c.reshape(t.shape).astype("f8") for t, c in zip(body.inputs, have)]
        if "count" in kinds:
            x[kinds.index("count")] = np.full(body.inputs[kinds.index("count")].shape, real)
        for name, y, want in zip(("result", "new state"), gated_delta.compute(body, x, operators=OPERATORS), kernel(a, **dict(zip(kinds, x))), strict=True):
            if y.shape != want.shape or not np.abs(y - want).max() <= GAP * np.abs(want).max():
                raise wrong(f"its body and its kernel disagree about the {name}")
    KNOWN.add(kind)


def wrong(why):
    return Refused(f"A kernel for {NAME} would not compute what the operators in its place did: {why}.")


def sizes(a, ins, outs):
    """What the parser demands. Returns (what every input is, tokens of a call)."""
    if not 3 <= len(ins) <= 5 or len(outs) != 2 or any(t.type != "FLOAT32" for t in (*ins[:3], *outs)) or any(len(t.shape) != 3 for t in ins[:3]):
        raise wrong("the number, the types or the axes of its inputs or results")
    kinds, (_, tokens, _), (_, kept, width) = ["x", "state", "weight"], ins[0].shape, ins[1].shape
    fits = [(1, tokens, width * (3 if a["is_gated"] else 1)), (1, a["conv_L_cache"] - 1, width), (1, a["conv_L_cache"], width)]
    if [t.shape for t in ins[:3]] != fits or [t.shape for t in outs] != [(1, tokens, width), (1, kept, width)] or not tokens or not width:
        raise wrong("the sizes of its inputs or results")
    for t in ins[3:]:
        kind = "count" if t.type == "INT32" and np.prod(t.shape) == 1 else "bias" if t.type == "FLOAT32" and t.shape[-1:] == (width,) and np.prod(t.shape) == width else None
        if kind is None or kind in kinds:
            raise wrong("an input that is neither the number of real tokens nor what is added to the result")
        kinds.append(kind)
    return kinds, tokens


def kernel(a, x, state, weight, count=None, bias=None):
    """The definition. x [1, T, H], or [1, T, 3 H] where two parts of it are gates; state [1, L - 1, H]; weight [1, L, H]."""
    width, tokens = state.shape[2], x.shape[1]
    before, behind, inner = (x[0][:, k * width : (k + 1) * width] for k in range(3)) if a["is_gated"] else (1.0, 1.0, x[0])
    padded = np.concatenate([state[0], before * inner])
    y = sum(weight[0, k] * padded[k : k + tokens] for k in range(a["conv_L_cache"])) + (0.0 if bias is None else bias.reshape(-1))
    y = y / (1 + np.exp(-y)) if a["use_silu"] else y
    real = tokens if count is None else min(max(int(count.reshape(-1)[0]), 0), tokens)
    return [(behind * y)[None], padded[real : real + state.shape[1]][None]]


def depthwise(o, x, w, bias=0.0):
    """A filter for every number of a token, along the tokens: x [1, tokens, 1, numbers], w [1, length, 1, numbers]."""
    plain = o.option(0, "b"), o.option(1), o.option(2), o.option(3), o.option(4, "b"), o.option(5, "i", 1), o.option(6, "i", 1)
    if plain != (1, 1, 1, 1, 0, 1, 1) or x.shape[2] != 1 or w.shape[::2] != (1, 1) or w.shape[3] != x.shape[3]:
        raise Refused("The body of a composite holds a convolution of a kind that this tool does not know.")
    count = x.shape[1] - w.shape[1] + 1
    return sum(x[:, k : k + count] * w[0, k, 0] for k in range(w.shape[1])) + bias


OPERATORS = gated_delta.OPERATORS | {"DEPTHWISE_CONV_2D": depthwise}
