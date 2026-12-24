"""Shows that a graph computes the decoder that a Config describes.

The graph is run with stand-in weights, a random mask, a random cache and random input, and every number that it writes into the
cache, and the scores of the next token, are compared with the plain decoder of reference.py. A matrix taken for another one, a
wrong size, a wrong scale, a wrong epsilon or an operator that was overlooked changes these numbers. No weight of the model is read.

What this can not show: that a GPU's kernel for a composite does what the body of the composite does.
"""
import zlib

import numpy as np

from . import progress
from .errors import Differs, Refused
from .reference import decoder
from .simulate import StandIn, gain, random, run

LIMIT = 1e-11  # largest difference, relative to the largest number; both sides compute in 64 bits, and a right graph stays below 1e-12
PASSING = 1e-7  # the same for a graph whose norm on q and k only lets the numbers pass: each layer changes them by about 1e-10, and that adds up
SMALL = 0.03  # the hidden state is kept this small so that the epsilon of a norm counts
HIDDEN = -0.7 * float(np.finfo("f4").max)  # what the runtime puts into a mask of 32-bit numbers (litert_compiled_model_executor_utils.cc)
LOWEST = -50000.0  # the lowest score that a graph has to take for what it is: below what real models reach, above the lowest number in 16 bits
APART = 60  # so far from the number that hides a slot, a score decides alone; nearer than about 45 the softmax mixes both


class Weights:
    """Stand-ins by name. Two names of the same numbers, such as a tied table and head, get the same stand-in."""

    def __init__(self, shapes, same=None):
        self.shapes, self.same, self.made = shapes, same or {}, {}

    def __call__(self, name):
        name = self.same.get(name, name)
        if name not in self.made:
            rows, columns = self.shapes[name]
            size = SMALL if name == "embed" or name.endswith((".o", ".down")) else 1.0
            self.made[name] = gain(name, columns) if rows == 1 else StandIn(name, (rows, columns), size)
        return self.made[name]


NOISE = np.random.default_rng(0).standard_normal(1_000_003)  # a prime length: no two rows of a cache get the same numbers


def cache(name, shape):
    """What the cache holds before: NOISE over and over, from another place for each name. It is made when it is asked for, because all
    layers together would fill the memory, and it is asked for often, so new random numbers each time would take most of a proof."""
    first, count = zlib.crc32(name.encode()) % NOISE.size, int(np.prod(shape))
    if first + count <= NOISE.size:  # the same numbers without copying all of NOISE
        return lambda: NOISE[first : first + count].reshape(shape).copy()
    return lambda: np.resize(np.concatenate([NOISE[first:], NOISE[:first]]), shape)


def difference(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)) if a.shape == b.shape else np.inf


class Slots:
    """What the cache holds before, with a key in slot 0 that is made so large that the scores of this slot reach LOWEST.

    Real models have heads whose best score is below -10,000 (Qwen2.5-1.5B, layer 0). A graph that hides a slot with a number like -10,000
    then reads the hidden slots instead. With small keys nobody would see that. A graph for a GPU can not take any number it likes: in
    16 bits there is none below -65,504 but minus infinity, and a softmax over nothing else is no number.
    `alone` marks the tokens that see nothing but slot 0. Without it the key stays as it is.
    `hidden` is the number that a graph hides with. Where a score of slot 0 falls next to it by chance, the softmax of the two magnifies the
    rounding of 64 bits by up to 10,000, in every such layer again (K2 Horizon 7B, two layers: 1e-15 becomes 1e-11). The key is then made a
    little smaller."""

    def __init__(self, config, alone, hidden=-np.inf):
        self.config, self.alone, self.hidden, self.sizes = config, alone, hidden, {}

    def keys(self, layer, q=None):
        """[key heads, slots, width]. The first call for a layer brings q, and sets the size of the key in slot 0."""
        c = self.config
        k = cache(f"kv_cache_k_{layer}", (1, c.kv_heads, c.cache, c.head_dim))()[0]
        if self.alone is None:
            return k
        if layer not in self.sizes:
            scores = np.einsum("htd,hd->ht", q, np.repeat(k[:, 0], c.heads // c.kv_heads, axis=0))
            seen = scores[:, self.alone] if self.alone.any() else scores
            strongest = seen.flat[np.abs(seen).argmax()]
            size = np.sign(strongest) * LOWEST / np.abs(scores).max()
            if np.isfinite(self.hidden):
                distance = lambda s: min(np.abs(seen * size * s - self.hidden).min(), APART)
                size *= max(np.linspace(1, 0.9, 41), key=distance)  # the largest size that is far enough, else the one that is farthest
            self.sizes[layer] = size
        k[:, 0] *= self.sizes[layer]
        return k

    def values(self, layer):
        c = self.config
        return cache(f"kv_cache_v_{layer}", (1, c.kv_heads, c.head_dim, c.cache))()[0].swapaxes(1, 2)

    def port(self, name, shape):
        """The value of an input of a graph; it is made when the graph asks for it."""
        layer = int(name.rsplit("_", 1)[1])
        if name.startswith("kv_cache_k_"):
            return lambda: self.keys(layer).reshape(shape)
        return cache(name, shape)


def prove(signature, config, weights, stand_in, start, kernels=None, limit=LIMIT, hidden=-np.inf, used=False, full=False, front=None):
    """Compares one signature with the reference; its tokens begin at position `start`. Returns the largest difference.

    The position may lie behind the end of the cache. The tokens are then written into its last slots, as DYNAMIC_UPDATE_SLICE does.

    weights(name) gives the stand-in of a name, stand_in(tensor) that of a constant of the graph. `hidden` is the score that the graph gives
    to a slot that may not be read; a right graph takes one that no score can reach.
    With `used` the mask shows no slot behind the last token, as in the runtime.
    With `full` every token sees all slots up to its own, as in a text, and slot 0 is one like the others. A graph that shuts out the
    first slots by itself is noticed so.
    `front`: for a model whose layers get more than the vector of a token and its position, what they get (front.py).
    Raises Refused with the first place where the two differ.
    """
    c, t = config, signature.inputs["input_pos"].shape[0]
    positions = np.arange(start, start + t)
    slots = np.arange(t) + min(start, c.cache - t)
    allowed = random("mask", (t, c.cache)) > 0
    allowed[np.arange(t), slots] = True
    alone = np.arange(t) % 2 == 1 if t > 1 else np.array([start == 1])
    if full:
        allowed, alone = np.arange(c.cache) <= slots[:, None], None
    elif 0 in slots:
        alone[:] = False
    else:  # some tokens see nothing but slot 0, and from the others it is hidden
        allowed[:, 0] = alone
        allowed[alone, 1:] = False
    before = Slots(c, alone, hidden)
    if used:
        allowed[:, slots[-1] + 1 :] = False
    given = {
        "input_pos": positions,
        "param_tensor": np.array([start, start + t, start + t, 0, 0, 0, 0]),
        "embeddings": random("embeddings", (t, c.input_width or c.hidden)) * SMALL,
        "tokens": np.abs(random("tokens", t) * 1000).astype(np.int64) % c.vocab,
    }
    h = weights("embed").take(given["tokens"]) if "tokens" in signature.inputs else given["embeddings"]
    h, handed = front.values(h, positions) if front else (h, {})
    progress.part(f"{signature.name}, the plain decoder")
    port_names = {id(p): name for name, p in signature.inputs.items()}
    inputs = []
    for port in signature.graph.inputs:
        name = port_names[id(port)]
        if name.startswith("kv_cache_"):
            inputs.append(before.port(name, port.shape))
        elif name == "mask":
            inputs.append((allowed if port.type == "BOOL" else np.where(allowed, 0.0, HIDDEN)).reshape(port.shape))
        else:
            inputs.append(given[name].reshape(port.shape))
    plain = decoder(c, weights, h, positions, slots, allowed, before.keys, before.values, hidden, **handed)
    *layers, scores = progress.counted(plain, c.layers, "layer")
    others = np.setdiff1d(np.abs(random("slots", 97) * c.cache).astype(int) % c.cache, slots)
    names = {id(p): name for name, p in signature.outputs.items()}
    worst, seen = 0.0, set()

    def watch(tensor, value):
        nonlocal worst
        name = names.get(id(tensor))
        if name is None:
            return
        seen.add(name)
        if name == "logits":
            d, place = difference(value.reshape(-1, c.vocab)[-1], scores[-1]), "The scores of the next token"
        else:
            which, layer = name[len("kv_cache_")], int(name.rsplit("_", 1)[1])
            value = value[0] if which == "k" else value[0].swapaxes(1, 2)
            held = (before.keys if which == "k" else before.values)(layer)
            d = difference(value[:, slots], layers[layer][which == "v"])
            d = max(d, difference(value[:, others], held[:, others]))
            place = f"The {'keys' if which == 'k' else 'values'} of layer {layer}"
        worst = max(worst, d)
        if not d <= limit:
            raise Differs(f"{place} are not computed in the way that this tool can write (signature {signature.name}, difference {d:.1e}).", d)

    progress.part(signature.name)
    run(signature.graph, inputs, stand_in, kernels, watch, keep=False, copied=front.operators(signature) if front else ())
    if missing := set(signature.outputs) - seen:
        raise Refused(f"The signature {signature.name} does not compute {sorted(missing)[0]}.")
    return worst
