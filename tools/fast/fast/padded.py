"""A prompt that is shorter than its graph, and the token behind it.

The runtime takes the prompt graph that is long enough and fills it up: token 0, and rows of the mask that are false everywhere
(LiteRT-LM 0.21.0: GetOptimizedPrefillWorkGroups, InitializeAttentionMask). What the graph computes for these rows is of no use, but it goes
into the cache, and it has to be a number: a product of attention reads some slots behind the last one, and nothing times "no number" is
"no number". A softmax over slots that are all hidden gives that as soon as the score of a hidden slot is minus infinity, and in 16 bits,
in which most GPUs compute, -1e30 is minus infinity. No run on a CPU shows it, so the graphs are run once more here with every result
rounded to 16 bits. Bodies of composite operators are left alone: only a CPU runs them, and a GPU has kernels of its own in their place.
"""
import numpy as np

from . import progress
from .errors import Refused
from .prove import HIDDEN, LIMIT, SMALL, cache, difference
from .reference import decoder
from .simulate import half, random, run

HALF = 0.1  # largest difference in 16 bits; Qwen2.5-1.5B with its 28 layers has 0.001, and a wrong graph gives no number at all
HIDDEN_HALF = -45824.0  # what the runtime puts into a mask of numbers when it computes in 16 bits


def prove_padded(prompt, decode, config, weights, stand_in, kernels=None, limit=LIMIT, hidden=-np.inf, front=None):
    """Runs a prompt graph with some real tokens in front of empty rows, then decode with the cache that it leaves. Both graphs have the
    same cache length. Returns the largest differences (in full, in 16 bits); raises Refused where they are too large."""
    return tuple(_follow(prompt, decode, config, weights, stand_in, kernels, hidden, *way, front) for way in ((limit, False), (max(HALF, limit), True)))


def _follow(prompt, decode, c, weights, stand_in, kernels, hidden, limit, in_half, front=None):
    t = prompt.inputs["input_pos"].shape[0]
    real, start = t // 2 + 1, 3  # so many tokens of the prompt are real, and they stand behind three slots that are filled
    if t < 2 or start + t >= c.cache:
        return 0.0
    count = real + 1  # and one more, which decode reads
    allowed = np.arange(c.cache)[None] <= np.arange(start, start + count)[:, None]
    tokens = np.abs(random("tokens", count) * 1000).astype(np.int64) % c.vocab
    vectors = weights("embed").take(tokens) if "tokens" in {*prompt.inputs, *decode.inputs} else random("embeddings", (count, c.input_width or c.hidden)) * SMALL
    where = f"{prompt.name} with {real} tokens, then {decode.name}{', in 16 bits' if in_half else ''}"

    def one(signature, first, tokens_of, filled, held):
        """The outputs of a graph by name. It reads `filled` tokens from `first` on; the rest of its rows are empty."""
        progress.part(f"{signature.name}{', in 16 bits' if in_half else ''}")
        size, rows = signature.inputs["input_pos"].shape[0], slice(first, first + filled)
        mask = np.zeros((size, c.cache), bool)
        mask[:filled] = allowed[rows]
        fill = lambda x: np.concatenate([x[rows], np.zeros((size - filled, *x.shape[1:]), x.dtype)])
        at = start + first
        given = {
            "input_pos": fill(np.arange(start, start + count)),
            "param_tensor": np.array([at, at + filled, at + filled, 0, 0, 0, 0]),
            "tokens": fill(tokens_of),
            "embeddings": fill(vectors) if "tokens" not in signature.inputs else None,
        }
        names, inputs = {id(p): name for name, p in signature.inputs.items()}, []
        for port in signature.graph.inputs:
            name = names[id(port)]
            if name.startswith("kv_cache_"):
                value = held[name] if held else cache(name, port.shape)()
            elif name == "mask":
                value = mask if port.type == "BOOL" else np.where(mask, 0.0, HIDDEN_HALF if in_half else HIDDEN)
            else:
                value = given[name]
            inputs.append(half(value.reshape(port.shape)) if in_half else value.reshape(port.shape))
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
    places = np.arange(start, start + count)
    h, handed = front.values(vectors, places) if front else (vectors, {})
    progress.part(f"{decode.name}{', in 16 bits' if in_half else ''}, the plain decoder")
    *_, scores = progress.counted(decoder(c, weights, h, places, places, allowed, keys, values, hidden, **handed), c.layers, "layer")
    d = difference(found["logits"].reshape(-1), scores[-1])
    if not d <= limit:
        raise Refused(f"The scores of the next token are wrong behind a prompt that is shorter than its graph ({where}, difference {d:.1e}).")
    return d
