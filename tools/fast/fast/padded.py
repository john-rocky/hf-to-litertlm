"""A prompt that is shorter than its graph, and the token behind it.

The runtime takes the prompt graph that is long enough and fills it up: token 0, and rows of the mask that are false everywhere
(LiteRT-LM 0.21.0: GetOptimizedPrefillWorkGroups, InitializeAttentionMask). What the graph computes for these rows is of no use, but it goes
into the cache, and it has to be a number: a product of attention reads some slots behind the last one, and nothing times "no number" is
"no number". A softmax over slots that are all hidden gives that as soon as the score of a hidden slot is minus infinity, and in 16 bits,
in which most GPUs compute, -1e30 is minus infinity. No run on a CPU shows it, so a new graph is run once more here with every result
rounded to 16 bits. Bodies of composite operators are left alone: only a CPU runs them, and a GPU has kernels of its own in their place.
An old graph is not run that way: what it loses to the rounding is no fault of the new one, and the many small operators in which some
files spell out linear attention lose a tenth in a deep model.
"""
import numpy as np

from . import convolutions, progress
from .errors import Refused
from .lengths import settled
from .prove import HIDDEN, LIMIT, SMALL, Slots, cache, difference, keeping_history, prompt_tokens
from .reference import decoder
from .simulate import half, random, run

HALF = 0.1  # largest difference in 16 bits; Qwen2.5-1.5B with its 28 layers has 0.001, and a wrong graph gives no number at all
HIDDEN_HALF = -45824.0  # what the runtime puts into a mask of numbers when it computes in 16 bits


def prove_padded(prompt, decode, config, weights, stand_in, kernels=None, limit=LIMIT, hidden=-np.inf, front=None, old=False, single=False, rounded=True):
    """Runs a prompt graph with some real tokens in front of empty rows, then decode with the cache that it leaves. Both graphs have the
    same cache length. Returns the largest differences (in full, for a new graph also in 16 bits); raises Refused where they are too large.
    An `old` graph may tell the empty rows by their token number, which no real token has. A new one has to go by the mask. With `single` it also runs with
    one real token: most rows of a convolution's state are then still those of the tokens before. In 16 bits the numbers have to stay close if a
    GPU computes the file that way (`rounded`). If the file asks for 32 bits, they only have to be numbers."""
    if single:
        _follow(prompt, decode, config, weights, stand_in, kernels, hidden, limit, False, front, old, real=1)
    # Both runs compare with the same unrounded decoder on the same tokens.
    reference = []
    ways = [(limit, False)] if old else [(limit, False), (max(HALF, limit) if rounded else np.inf, True)]
    return tuple(_follow(prompt, decode, config, weights, stand_in, kernels, hidden, *way, front, old, reference) for way in ways)


def _follow(prompt, decode, c, weights, stand_in, kernels, hidden, limit, in_half, front=None, old=False, reference=None, real=None):
    t = prompt.inputs["input_pos"].shape[0]
    real, start = real or t // 2 + 1, 3  # so many tokens of the prompt are real, and they stand behind three slots that are filled
    if t < 2 or start + t >= c.cache:
        return 0.0
    if c.conv_layers:
        real = min(real, t - 1)
    count = real + 1  # and one more, which decode reads
    allowed = np.arange(c.cache)[None] <= np.arange(start, start + count)[:, None]
    tokens, reserved = prompt_tokens(prompt, c, count)
    pad = 0
    if reserved is not None and (old or not any(o.kind == convolutions.NAME for o in prompt.graph.operators)):
        pad = reserved  # an old graph may know the empty places by their token
    elif c.conv_layers:
        tokens[real - 1] = reserved or 0  # a new one has to go by the mask, also where a real token has that number
    vectors = weights("embed").take(tokens) if "tokens" in {*prompt.inputs, *decode.inputs} else random("embeddings", (count, c.input_width or c.hidden)) * SMALL
    where = f"{prompt.name} with {real} tokens, then {decode.name}{', in 16 bits' if in_half else ''}"

    initial = Slots(c, None)

    def one(signature, first, tokens_of, filled, held):
        """The outputs of a graph by name. It reads `filled` tokens from `first` on; the rest of its rows are empty."""
        progress.part(f"{signature.name}{', in 16 bits' if in_half else ''}")
        size, rows = signature.inputs["input_pos"].shape[0], slice(first, first + filled)
        mask = np.zeros((size, c.cache), bool)
        mask[:filled] = allowed[rows]
        fill = lambda x, blank=0: np.concatenate([x[rows], np.full((size - filled, *x.shape[1:]), blank, x.dtype)])
        at = start + first
        given = {
            "input_pos": fill(np.arange(start, start + count)),
            "param_tensor": np.array([at, at + filled, at + filled, 0, 0, 0, 0]),
            "tokens": fill(tokens_of, pad),
            "embeddings": fill(vectors) if "tokens" not in signature.inputs else None,
        }
        names, inputs = {id(p): name for name, p in signature.inputs.items()}, []
        for port in signature.graph.inputs:
            name = names[id(port)]
            if name.startswith("kv_cache_"):
                value = held[name] if held else initial.port(name, port)()
            elif name == "mask":
                value = mask if port.type == "BOOL" else np.where(mask, 0.0, HIDDEN_HALF if in_half else HIDDEN)
            else:
                value = given[name]
            value = value.reshape(settled(port.shape, value.size, port.model.unsure))
            inputs.append(half(value) if in_half else value)
        out = run(signature.graph, inputs, stand_in, kernels, half_width=in_half, copied=front.operators(signature) if front else ())
        found = {id(p): v for p, v in zip(signature.graph.outputs, out, strict=True)}
        found = {name: found[id(p)] for name, p in signature.outputs.items()}
        for name, value in found.items():
            if not np.isfinite(value).all():
                raise Refused(f"The graph leaves something that is no number in {name}, so every later token is lost ({where}).")
        return found

    with np.errstate(all="ignore"):
        held = one(prompt, 0, tokens, real, None)
        found = one(decode, real, tokens, 1, {n: v for n, v in held.items() if n.startswith("kv_cache_")})
    keys = lambda i, q: cache(f"kv_cache_k_{i}", (1, c.kv_heads, c.cache, c.head_dim))()[0]
    values = lambda i: cache(f"kv_cache_v_{i}", (1, c.kv_heads, c.head_dim, c.cache))()[0].swapaxes(1, 2)
    if reference:
        layers, scores = reference
    else:
        places = np.arange(start, start + count)
        h, handed = front.values(vectors, places) if front else (vectors, {})
        progress.part(f"{decode.name}{', in 16 bits' if in_half else ''}, the plain decoder")
        hidden, outside = hidden if isinstance(hidden, tuple) else (hidden, None)
        plain = decoder(c, weights, h, places, places, allowed, keys, values, hidden, outside, history=initial.history, last_only=True, **handed)
        *layers, scores = progress.counted(keeping_history(plain, c, real), c.layers, "layer")
        if reference is not None:
            reference.extend((layers, scores))
    if c.linear_heads:
        # A cache update may also write the unused slots behind the live range.
        # Compare every live slot, both before and after the token that follows.
        for i in range(c.layers):
            if i in c.conv_layers:
                continue
            for kind, expected in zip("kv", layers[i], strict=True):
                name = f"kv_cache_{kind}_{i}"
                first = (keys(i, None) if kind == "k" else values(i))[:, :start]
                first = half(first) if in_half else first
                for outputs, at in ((held, real), (found, count)):
                    state = outputs[name][0]
                    if kind == "v":
                        state = state.swapaxes(1, 2)
                    gap = difference(state[:, start : start + at], expected[:, :at])
                    if not np.array_equal(state[:, :start], first) or not gap <= limit:
                        raise Refused(f"The live slots of {name} are wrong after {at} tokens ({where}, difference {gap:.1e}).")
    for i in c.conv_layers:
        name = c.states(i)[0] if c.linear_heads else f"kv_cache_c_{i}"
        rows = layers[i][0] if c.linear_heads else layers[i]
        for outputs, at in ((held, real), (found, count)):
            state = convolutions.history(c, outputs[name])[0]
            first = at - real if c.linear_heads else at
            gap = difference(state, rows[first : first + c.conv_length - 1])
            if not gap <= limit:
                raise Refused(f"The convolution state {name} is wrong after {at} tokens ({where}, difference {gap:.1e}).")
            if c.linear_heads:
                matrix = c.states(i)[1]
                gap = difference(outputs[matrix][0], layers[i][1 if at == real else 2])
                if not gap <= limit:
                    raise Refused(f"The running state {matrix} is wrong after {at} tokens ({where}, difference {gap:.1e}).")
    d = difference(found["logits"].reshape(-1), scores[-1])
    if not d <= limit:
        raise Refused(f"The scores of the next token are wrong behind a prompt that is shorter than its graph ({where}, difference {d:.1e}).")
    return d
