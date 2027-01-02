"""Shows that a graph computes the decoder that a Config describes.

The graph is run with stand-in weights, a random mask, a random cache and random input, and every number that it writes into the
cache, and the scores of the next token, are compared with the plain decoder of reference.py. A matrix taken for another one, a
wrong size, a wrong scale, a wrong epsilon or an operator that was overlooked changes these numbers. No weight of the model is read.

What this can not show: that a GPU's kernel for a composite does what the body of the composite does.
"""
import zlib
from copy import copy
from itertools import islice

import numpy as np

from . import bailing, convolutions, half_products, kv_cache, places, progress
from .errors import Differs, Refused
from .lengths import settled
from .mamba_step import small_steps
from .reference import decoder
from .simulate import StandIn, gain, random, run

LIMIT = 1e-11  # largest difference, relative to the largest number; both sides compute in 64 bits, and a right graph stays below 1e-12
PASSING = 1e-7  # the same for a graph whose norm on q and k only lets the numbers pass: each layer changes them by about 1e-10, and that adds up
SMALL = 0.03  # the hidden state is kept this small so that the epsilon of a norm counts
QUIET = 1 / 64  # so much less than in other models do most layers add to it where layers keep states of their own (see Weights.quiet)
HIDDEN = -0.7 * float(np.finfo("f4").max)  # what the runtime puts into a mask of 32-bit numbers (litert_compiled_model_executor_utils.cc)
LOWEST = -50000.0  # the lowest score that a graph has to take for what it is: below what real models reach, above the lowest number in 16 bits
APART = 60  # so far from the number that hides a slot, a score decides alone; nearer than about 45 the softmax mixes both


class Weights:
    """Stand-ins by name. Two names of the same numbers, such as a tied table and head, get the same stand-in.

    `on_q` makes the stand-ins smaller that hold the factor of the scores in some files: the gain of the norm on q, or the matrix of q where there
    is no such norm. With scores ten times as large as in a real model every layer magnifies the rounding of 64 bits, by a million after 48 layers."""

    def __init__(self, shapes, same=None, on_q=1.0):
        self.shapes, self.same, self.made = shapes, same or {}, {}
        self.lookup_power = 0
        self.on_q, self.holds_q = on_q, ".qn" if any(name.endswith(".qn") for name in shapes) else ".q"
        self.low = {}

    def lookup(self):
        """The graph sees the packed table. The reference sees the processor's vectors."""
        matrix = self("embed")
        if self.lookup_power:
            matrix = copy(matrix)
            matrix.columns = np.ldexp(matrix.columns, self.lookup_power)
        return matrix

    def quiet(self, config):
        """The same for a model with layers that keep a state. They multiply numbers that all come from the hidden state, and with stand-ins that add as much
        as the token table gives, the rounding of 16 bits grows from layer to layer: a right graph of LFM2.5-2.6B was off by a third, and so was the plain decoder.
        So all layers but the last one of each kind add little. A layer that adds nothing at all is still seen, in the scores: of each kind one adds as much as ever."""
        found, ends = copy(self), (".attn_post_norm", ".ffn_post_norm") if config.extra_norms else (".o", ".down")
        last = {(i in config.conv_layers, i in config.window_layers): i for i in range(config.layers)}
        size = SMALL * QUIET if config.extra_norms else QUIET  # a gain behind a layer is about 1 where the matrices of others are SMALL
        found.low = {f"{i}{end}": size for i in range(config.layers) if i not in last.values() for end in ends}
        found.made = {name: numbers for name, numbers in self.made.items() if name not in found.low}
        return found

    def __call__(self, name):
        name = self.same.get(name, name)
        if name not in self.made:
            rows, columns = self.shapes[name]
            if name == "position":
                rows, columns = 1, rows * columns
            size = SMALL if name == "embed" or name.endswith((".o", ".down", ".mo")) else self.on_q if name.endswith(self.holds_q) else 1.0
            size *= self.low.get(name, 1.0)
            gate = name.endswith((".head_gate", ".shared_gate", ".a", ".b", ".dt"))
            self.made[name] = gain(name, columns) * size if rows == 1 and not gate else StandIn(name, (rows, columns), size)
        return self.made[name]


NOISE = np.random.default_rng(0).standard_normal(1_000_003)  # a prime length: no two rows of a cache get the same numbers


def cache(name, shape):
    """What the cache holds before: NOISE over and over, from another place for each name. It is made when it is asked for, because all
    layers together would fill the memory, and it is asked for often, so new random numbers each time would take most of a proof."""
    first, count = zlib.crc32(name.encode()) % NOISE.size, int(np.prod(shape))
    if first + count <= NOISE.size:  # the same numbers without copying all of NOISE
        return lambda: NOISE[first : first + count].reshape(shape).copy()

    def fill():
        # Write just the requested rows. resize would rotate the whole
        # sequence first and allocate an integer number of periods.
        x = np.empty(count, NOISE.dtype)
        start = NOISE.size - first
        whole, tail = divmod(count - start, NOISE.size)
        x[:start] = NOISE[first:]
        x[start:count-tail].reshape(whole, NOISE.size)[:] = NOISE
        x[count-tail:] = NOISE[:tail]
        return x.reshape(shape)

    return fill


def difference(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)) if a.shape == b.shape else np.inf


def unchanged(value, held, slots):
    """Compare every slot outside the write, without copying a whole cache."""
    step = max(1, (1 << 20) // max(1, held.shape[0] * held.shape[2]))
    worst = 0.
    for first, stop in ((0, slots[0]), (slots[-1] + 1, held.shape[1])):
        for start in range(first, stop, step):
            part = slice(start, min(start + step, stop))
            a, b = value[:, part], held[:, part]
            if not np.array_equal(a, b):
                gap = difference(a, b)
                if not np.isfinite(gap):
                    return np.inf
                worst = max(worst, gap)
    return worst


def keeping_history(plain, c, start):
    """Keep the rows that can reach a state. A view would hold all projected tokens of every layer until the proof ends."""
    for i, result in enumerate(plain):
        if (c.linear_heads or c.mamba_heads) and i in c.conv_layers:
            rows, *rest = result
            yield rows[start:].copy(), *rest
        else:
            yield result


class References:
    """Completed plain runs belonging to one set of stand-ins, local to a proof.

    Only the graph-independent side is saved. Charge the entire backing array
    for a view and keep at most 384 MiB of arrays and keys per process.
    """

    def __init__(self, weights):
        self.weights = weights
        self.entries = {}
        self.left = 384 << 20

    def save(self, key, layers, sizes):
        def space(x):
            if isinstance(x, tuple):
                return sum(map(space, x))
            while isinstance(x.base, np.ndarray):
                x = x.base
            return x.nbytes

        size = sum(map(space, layers)) + sum(len(x) for x in key if isinstance(x, bytes))
        if size > 384 << 20:
            return
        while size > self.left:
            self.left += self.entries.pop(next(iter(self.entries)))[0]
        self.entries[key] = size, layers, sizes.copy()
        self.left -= size


def prompt_tokens(signature, c, count, draw=""):
    """Draw real tokens. Where layers keep a state, some old graphs reserve one token number for the
    empty suffix. That number is exercised as padding in prove_padded."""
    ids = np.abs(random("tokens" + draw, count) * 1000).astype(np.int64) % c.vocab
    padding = None
    if c.mamba_heads:
        from .mamba import padding_token

        padding = padding_token(signature)
    elif c.conv_layers:
        for op in signature.graph.operators:
            if op.kind == "NOT_EQUAL" and op.inputs[0] is signature.inputs.get("tokens"):
                padding = int(op.inputs[1].values().item())
                break
    if getattr(c, "dash", False):
        ids[ids == c.page_id] = 0  # page marks are supplied explicitly in the decode trials
    if padding is not None:
        ids[ids == padding] = (padding + 1) % c.vocab
    return ids, padding


class Slots:
    """What the cache holds before, with a key in the slot `low` that is made so large that the scores of this slot reach LOWEST.

    Real models have heads whose best score is below -10,000 (Qwen2.5-1.5B, layer 0). A graph that hides a slot with a number like -10,000
    then reads the hidden slots instead. With small keys nobody would see that. A graph for a GPU can not take any number it likes: in
    16 bits there is none below -65,504 but minus infinity, and a softmax over nothing else is no number.
    `alone` marks the tokens that see nothing but this slot. Without it the key stays as it is.
    `hidden` is the number that a graph hides with, or the two of them. Where a score of this slot falls next to it by chance, the softmax of the
    two magnifies the rounding of 64 bits by up to 10,000, in every such layer again (K2 Horizon 7B, two layers: 1e-15 becomes 1e-11). The key
    is then made a little smaller.
    `split`: the cache of Ling, whose rows are read as keys and as values. `half`: products in 16 bits follow, where no number is above 65,504.
    Such a row then stays below that as a value. The run of the same graph in 64 bits, which comes first, has the large one.
    `draw`: another word gives other numbers."""

    def __init__(self, config, alone, hidden=-np.inf, low=0, split=False, half=False, draw=""):
        self.split, self.half, self.draw = split, half, draw
        self.config, self.alone, self.low, self.sizes = config, alone, low, {}
        self.hidden = np.array([n for n in np.atleast_1d(hidden) if np.isfinite(n)])

    def noise(self, name, shape):
        return cache(name + self.draw, shape)

    def keys(self, layer, q=None):
        """[key heads, slots, width]. The first call for a layer brings q, and sets the size of the key in the slot `low`."""
        c = self.config
        k = self.noise(f"kv_cache_k_{layer}", (1, c.kv_heads, c.cache, c.width_at(layer)))()[0]
        if c.kv_scales:
            return kv_cache.rounded(k, c.kv_scales[layer][0])
        if self.alone is None:
            return k
        if layer not in self.sizes:
            scores = np.einsum("htd,hd->ht", q, np.repeat(k[:, self.low], c.heads_at(layer) // c.kv_heads, axis=0))
            seen = scores[:, self.alone] if self.alone.any() else scores
            strongest = seen.flat[np.abs(seen).argmax()]
            size = np.sign(strongest) * LOWEST / np.abs(scores).max()
            if self.hidden.size:
                distance = lambda s: min(np.abs(np.subtract.outer(seen * size * s, self.hidden)).min(), APART)
                size *= max(np.linspace(1, 0.9, 41), key=distance)  # the largest size that is far enough, else the one that is farthest
            if self.split and self.half:
                size *= min(1, 1e4 / np.abs(k[:, self.low] * size).max())
            self.sizes[layer] = size
        k[:, self.low] *= self.sizes[layer]
        return k

    def values(self, layer):
        if self.split:
            return self.keys(layer)
        c = self.config
        v = self.noise(f"kv_cache_v_{layer}", (1, c.kv_heads, c.width_at(layer), c.cache))()[0].swapaxes(1, 2)
        return kv_cache.rounded(v, c.kv_scales[layer][1]) if c.kv_scales else v

    def history(self, layer):
        c = self.config
        if c.mamba_heads:
            conv, state = c.states(layer)
            return self.noise(conv, (4, c.channels))(), self.noise(state, c.mamba_state)()
        if c.linear_heads:
            conv, state = c.states(layer)
            return self.noise(conv, (c.conv_length - 1, c.channels))(), self.noise(state, (c.linear_heads, c.key_width, c.linear_value))()
        return self.noise(f"kv_cache_c_{layer}", (c.conv_length - 1, c.hidden))()

    def index_keys(self, layer):
        return cache(f"kv_cache_k_idx_{layer}", (self.config.cache, self.config.head_dim))()

    def port(self, name, tensor, fused=False):
        """The value of an input of a graph; it is made when the graph asks for it."""
        c, layer = self.config, int(name.rsplit("_", 1)[1])
        if getattr(c, "dash", False) and "_idx_" in name:
            return lambda: (self.index_keys(layer).T if name.startswith("kv_cache_v") else self.index_keys(layer))[None, None]
        if c.mamba_heads and name.startswith("kv_cache_m"):
            if name == c.states(layer)[1]:
                return lambda: matrix_order(self.history(layer)[1], c, fused)[None]
            return lambda: self.history(layer)[0][-3:][None] if fused else self.history(layer)[0].T[None]
        if c.linear_heads and layer in c.conv_layers:
            if name == c.states(layer)[1]:
                return lambda: self.history(layer)[1][None]
            return lambda: self.history(layer)[0][None] if tensor.shape[-1] == c.channels else self.history(layer)[0].T[None]
        if name.startswith("kv_cache_c_"):
            return lambda: self.history(layer)[None] if tensor.shape[-1] == c.hidden else self.history(layer).T[None]
        if self.split:
            if name.startswith("kv_cache_k_"):
                return lambda: bailing.cache_piece(c, "k", self.keys(layer))[None]
            return lambda: bailing.cache_piece(c, "v", self.keys(layer)).swapaxes(1, 2)[None]
        shape = settled(tensor.shape, c.kv_heads * c.cache * c.width_at(layer), tensor.model.unsure)
        if tensor.type == "INT8":
            return lambda: kv_cache.codes(self.noise(name, shape)(), kv_cache.scale(tensor))
        if name.startswith("kv_cache_k_"):
            return lambda: self.keys(layer).reshape(shape)
        return self.noise(name, shape)


def matrix_order(x, c, fused):
    return x.swapaxes(-1, -2) if c.mamba_heads and not fused else x


def prove(signature, config, weights, stand_in, start, kernels=None, limit=LIMIT, hidden=-np.inf, used=False, full=False, front=None, references=None,
          follow_up=False, prefix=False, previous_mark=None):
    """Compares one signature with the reference; its tokens begin at position `start`. Returns the largest difference.

    The position may lie behind the end of the cache. The tokens are then written into its last slots, as DYNAMIC_UPDATE_SLICE does.

    weights(name) gives the stand-in of a name, stand_in(tensor) that of a constant of the graph. `hidden` is the score that the graph gives
    to a slot that may not be read; a right graph takes one that no score can reach. A pair is this score and the number that the graph adds to the
    scores outside a window, see `outside` in reference.py.
    With `used` the mask shows no slot behind the last token, as in the runtime.
    With `full` every token sees all slots up to its own, as in a text, and no slot is unlike the others. A graph that shuts out the
    first slots by itself is noticed so, and a window that is a slot longer or shorter. Where layers have a window, every second token sees only
    the first slot of it, whose score is so low, and all slots in front of it: the window has to hide these, whatever the scores are.
    `previous_mark` names a response marker already in the DASH cache.
    `front`: for a model whose layers get more than the vector of a token and its position, what they get (front.py).
    `references` keeps the plain decoder's results for equal trials. The graph always runs, including every cache comparison.
    Raises Refused with the first place where the two differ.
    """
    c, t = config, signature.inputs["input_pos"].shape[0]
    hidden, outside = hidden if isinstance(hidden, tuple) else (hidden, None)
    positions = np.arange(start, start + t)
    slots = np.arange(t) + min(start, c.cache - t)
    allowed = random("mask", (t, c.cache)) > 0
    allowed[np.arange(t), slots] = True
    if c.window:  # some graphs hide what lies as far behind a token as well; the runtime lets no token see a later one, so both kinds are right
        allowed &= np.arange(c.cache) < positions[:, None] + c.window
    alone = np.arange(t) % 2 == 1 if t > 1 else np.array([start in (1, c.window)])
    low = max(0, slots[-1] - c.window + 1) if c.window else 0  # the first slot that lies in the windows of all these tokens
    if full:
        allowed = np.arange(c.cache) <= slots[:, None]
        alone = alone if c.window and low not in slots and alone.any() else None
    elif low in slots:
        alone[:] = False
    if alone is not None and low not in slots:  # some tokens see nothing but the slot `low`, and from the others it is hidden
        allowed[alone] = full & (np.arange(c.cache) <= positions[alone, None] - c.window)
        allowed[:, low] = alone
    split = bailing.split_cache(c, signature)
    half = split and half_products.mixed(signature.graph) and not getattr(signature.graph.model, "copy_casts", False)
    before = Slots(c, alone, hidden if outside is None else (hidden, outside), low, split, half)
    if used:
        allowed[:, slots[-1] + 1 :] = False
    supplied = allowed
    if prefix:  # the old graph takes the live end instead of the supplied mask
        allowed = np.arange(c.cache)[None, :] <= positions[:, None]
    given = {
        "input_pos": positions,
        "param_tensor": np.array([start, start + t, start + t, 0, 0, 0, 0]),
        "embeddings": random("embeddings", (t, places.width(c))) * SMALL,
        "tokens": prompt_tokens(signature, c, t)[0],
    }
    if c.layer_width:
        given["per_layer_embeddings"] = random("groups", (t, c.layers, c.layer_width))
    tokens = "tokens" in signature.inputs
    told = places.Trial(c, positions, slots, allowed, answers=t if tokens or signature.name == "decode" else 0) if c.places else None
    visible = allowed
    if getattr(c, "dash", False):
        from .check_ocr_dash import Trial
        if follow_up:
            given["tokens"] = np.array([c.page_id])
        told = Trial(c, slots, signature.name == "decode", given["tokens"] if tokens else None, previous_mark)
    elif c.place_ports and not c.places:
        from .ocr_window import Trial
        told = Trial(c, slots, signature.name == "decode", follow_up)
        visible = told.visible(allowed)
    key = saved = None
    if references is not None and references.weights is weights and front is None and told is None:
        # Embeddings are drawn deterministically by shape. The effective mask,
        # including the low-slot challenge, matters even at identical positions.
        key = (c, split, half, limit, hidden, outside, positions.tobytes(), slots.tobytes(), low,
               None if alone is None else alone.tobytes(), np.packbits(allowed).tobytes(),
               given["tokens"].tobytes() if tokens else None)
        saved = references.entries.get(key)
    lazy = c.linear_heads and signature.graph.model.unsure
    if saved is not None:
        _, layers, scales = saved
        before.sizes.update(scales)
    else:
        h = weights("embed").take(given["tokens"]) if tokens else given["embeddings"]
        h, handed = front.values(h, positions) if front else (h, {})
        if c.layer_width:
            handed["groups"] = given["per_layer_embeddings"]
        if getattr(c, "dash", False):
            handed.update(page_start=told.start, page_count=told.count, index_keys=before.index_keys)
        if c.places:
            handed.update(told.reference())
            h = h[:, : c.hidden]
            given["embeddings"] = told.inputs(h)
        plain = decoder(c, weights, h, positions, slots, visible, before.keys, before.values, hidden, outside,
                        history=before.history, last_only=True, proof=True, small_steps=small_steps(c, signature.graph), **handed)
        plain = progress.counted(keeping_history(plain, c, t), c.layers, "layer")
        layers = []

    def through(i):
        """A trial cache length can make a reshape ambiguous in the very first attention.
        In that case compute the reference only as far as the graph can run."""
        if i >= len(layers):
            progress.part(f"{signature.name}, the plain decoder")
            layers.extend(plain if i == c.layers else islice(plain, i + 1 - len(layers)))
            if key is not None and len(layers) == c.layers + 1:
                references.save(key, layers, before.sizes)
            progress.part(signature.name)

    fused = c.mamba_heads and signature.inputs[c.states(c.conv_layers[0])[0]].shape[1] == 3

    def cache_input(name, port):
        if name in c.place_ports:
            return lambda: told.before(name)
        value = before.port(name, port, fused)
        if lazy and (name.startswith("kv_cache_k_") or split and name.startswith("kv_cache_v_")):
            def keys():
                # The reference sets the scale of the low slot just after yielding k and v.
                through(int(name.rsplit("_", 1)[1]) + 1)
                return value()

            return keys
        return value

    port_names = {id(p): name for name, p in signature.inputs.items()}
    inputs = []
    for port in signature.graph.inputs:
        name = port_names[id(port)]
        if name.startswith("kv_cache_"):
            inputs.append(cache_input(name, port))
            continue
        x = given[name] if name != "mask" else supplied if port.type == "BOOL" else np.where(supplied, 0.0, HIDDEN)
        inputs.append(x.reshape(settled(port.shape, x.size, port.model.unsure)))
    if not lazy:
        through(c.layers)
    others = np.setdiff1d(np.abs(random("slots", 97) * c.cache).astype(int) % c.cache, slots)
    names = {id(p): name for name, p in signature.outputs.items()}
    worst, seen = 0.0, set()

    def watch(tensor, value):
        nonlocal worst
        name = names.get(id(tensor))
        if name is None:
            return
        seen.add(name)
        if name in c.place_ports:
            if not np.array_equal(value, told.behind(name)):
                raise Differs(f"The places of the tokens are not kept in {name} as this tool writes them (signature {signature.name}).", np.inf)
            return
        if lazy:
            through(c.layers if name == "logits" else int(name.rsplit("_", 1)[1]) + 1)
        if name == "logits":
            got, wanted = value.reshape(-1, c.vocab)[-1], layers[-1][-1]
            if getattr(c, "dash", False):
                from .check_ocr_dash import checked_scores
                got, wanted = checked_scores(got, wanted)
            d, place = difference(got, wanted), "The scores of the next token"
        elif (c.linear_heads or name.startswith("kv_cache_m")) and (layer := int(name.rsplit("_", 1)[1])) in c.conv_layers:
            if name == c.states(layer)[0]:
                rows = convolutions.history(c, value)[0]
                d = difference(rows, layers[layer][0][-len(rows):])
                place = f"The convolution rows of layer {layer}"
            else:
                d = difference(matrix_order(value[0], c, fused), layers[layer][2])
                place = f"The running matrices of layer {layer}"
        elif name.startswith("kv_cache_c_"):
            layer = int(name.rsplit("_", 1)[1])
            d = difference(convolutions.history(c, value)[0], layers[layer][t:])
            place = f"The convolution rows of layer {layer}"
        else:
            which, layer = name[len("kv_cache_")], int(name.rsplit("_", 1)[1])
            value = value[0] if which == "k" else value[0].swapaxes(1, 2)
            if tensor.type == "INT8":
                value = value.astype("f8") * kv_cache.scale(tensor)
            if getattr(c, "dash", False) and "_idx_" in name:
                held = before.index_keys(layer)[None]
                expected = layers[layer][2][None]
            else:
                held = (before.keys if which == "k" else before.values)(layer)
                expected = layers[layer][3] if c.parallel_attention else layers[layer]
                expected = expected[which == "v"]
            if split:
                held = bailing.cache_piece(c, which, held)
                expected = bailing.cache_piece(c, which, expected)
            d = difference(value[:, slots], expected)
            if others.size:  # a prompt can fill the whole cache
                d = max(d, difference(value[:, others], held[:, others]))
            d = max(d, unchanged(value, held, slots))
            place = f"The {'keys' if which == 'k' else 'values'} of layer {layer}"
        worst = max(worst, d)
        if not d <= limit:
            raise Differs(f"{place} are not computed in the way that this tool can write (signature {signature.name}, difference {d:.1e}).", d)

    progress.part(signature.name)
    run(signature.graph, inputs, stand_in, kernels, watch, keep=False, copied=front.operators(signature) if front else ())
    through(c.layers)  # a prompt without logits still runs the entire reference
    if missing := set(signature.outputs) - seen:
        raise Refused(f"The signature {signature.name} does not compute {sorted(missing)[0]}.")
    return worst
