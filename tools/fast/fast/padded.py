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

from . import bailing, convolutions, progress, places
from .half_products import LIMIT as HALF, mixed
from .errors import Refused
from .lengths import settled
from .prove import HIDDEN, LIMIT, SMALL, Slots, difference, keeping_history, matrix_order, prompt_tokens
from .reference import decoder
from .simulate import half, random, run

DEEP = 48  # from this layer on, a row in the state of a linear attention counts against the root mean square of all rows in 16 bits
FAR = 0.5  # as far may a single number of a cache be off in 16 bits; a slot with something else in it gives about 1
HIDDEN_HALF = -45824.0  # what the runtime puts into a mask of numbers when it computes in 16 bits


def prove_padded(prompt, decode, config, weights, stand_in, kernels=None, limit=LIMIT, hidden=-np.inf, front=None, old=False, single=False, rounded=True):
    """Runs a prompt graph with some real tokens in front of empty rows, then decode with the cache that it leaves. Both graphs have the
    same cache length. Returns the largest differences (in full, for a new graph also in 16 bits); raises Refused where they are too large.
    An `old` graph may tell the empty rows by their token number, which no real token has. A new one has to go by the mask. With `single` it also runs with
    one real token: most rows of a convolution's state are then still those of the tokens before. In 16 bits the numbers have to stay close if a
    GPU computes the file that way (`rounded`). If the file asks for 32 bits, they only have to be numbers."""
    if single:
        _follow(prompt, decode, config, weights, stand_in, kernels, hidden, limit, False, front, old, real=1)
    if config.mamba_heads or config.places and (config.vectors_between or config.decode_input == "embeddings"):
        _follow(prompt, decode, config, weights, stand_in, kernels, hidden, limit, False, front, old, split=True)
    # Both runs compare with the same unrounded decoder on the same tokens.
    reference = []
    ways = [(limit, False)]
    if not (old or config.blocks and config.mamba_heads or mixed(prompt.graph)):
        ways.append((max(HALF, limit) if rounded else np.inf, True))
    if prompt.inputs["input_pos"].shape[0] == 2 and not config.conv_layers and config.cache >= 3:
        # Keep the full two-token trial as well as trying one blank row.
        for way in ways:
            _follow(prompt, decode, config, weights, stand_in, kernels, hidden, *way, front, old, reference, real=2)
        reference.clear()
    return tuple(_follow(prompt, decode, config, weights, stand_in, kernels, hidden, *way, front, old, reference) for way in ways)


def _follow(prompt, decode, c, weights, stand_in, kernels, hidden, limit, in_half, front=None, old=False, reference=None, real=None, split=False):
    t = prompt.inputs["input_pos"].shape[0]
    # Decode reuses the first blank slot. Move the trial towards the start
    # when three earlier slots would leave too little room for the prompt.
    start = min(3, c.cache - max(t, (real or 1) + 1) - int(split))
    if start < 0:
        if split or t == c.cache == 1:  # no room for consecutive calls
            return 0.0
        raise Refused(f"The prompt {prompt.name} does not fit in the cache.")
    real = (real or min(t // 2 + 1, max(1, t - 1))) + int(split)
    count = real + 1  # and one more, which decode reads
    allowed = np.arange(c.cache)[None] <= np.arange(start, start + count)[:, None]
    tokens, reserved = prompt_tokens(prompt, c, count)
    pad = 0
    if reserved is not None and (old or not any(o.kind == convolutions.NAME for o in prompt.graph.operators)):
        pad = reserved  # an old graph may know the empty places by their token
    elif c.conv_layers:
        tokens[real - 1] = reserved or 0  # a new one has to go by the mask, also where a real token has that number
    vectors = weights("embed").take(tokens) if "tokens" in {*prompt.inputs, *decode.inputs} else random("embeddings", (count, c.input_width or c.hidden)) * SMALL
    told = places.Trial(c, np.arange(start, start + count), np.arange(start, start + count), allowed, answers=1) if c.places else None
    if told and (c.vectors_between or split):
        told.pictures()
    where = f"{prompt.name} with {real} tokens, then {decode.name}{', in 16 bits' if in_half else ''}"

    initial = Slots(c, None, split=bailing.split_cache(c, prompt))
    if initial.split != bailing.split_cache(c, decode):
        raise Refused("Prompt and decode must agree on the compressed cache layout.")
    running = c.linear_heads or c.mamba_heads
    fused = c.mamba_heads and prompt.inputs[c.states(c.conv_layers[0])[0]].shape[1] == 3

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
        if told and "tokens" not in signature.inputs:  # behind the real tokens lie the numbers of an earlier picture
            given["embeddings"] = fill(told.inputs(vectors))
            given["embeddings"][filled:, -places.COLUMNS:] = 99.0
        names, inputs = {id(p): name for name, p in signature.inputs.items()}, []
        for port in signature.graph.inputs:
            name = names[id(port)]
            if name.startswith("kv_cache_"):
                if held:
                    value = held[name]
                elif name in c.place_ports:
                    value = told.before(name) if told else np.zeros(port.shape)
                else:
                    value = initial.port(name, port, fused)()
            elif name == "mask":
                value = mask if port.type == "BOOL" else np.where(mask, 0.0, HIDDEN_HALF if in_half else HIDDEN)
            else:
                value = given[name]
            value = value.reshape(settled(port.shape, value.size, port.model.unsure))
            inputs.append(half(value) if in_half else value)
        # Cache bodies take their start from input_pos. A GPU instead reads the
        # live range, whose end advances by the filled rows only.
        ports = {"odml.cache_update": 2, "odml.runtime_bmm": 2, "odml.sdpa_transposed": 4}
        ranges = {op.inputs[i] for op in signature.graph.operators if (i := ports.get(op.kind)) is not None and len(op.inputs) > i} if not old else set()
        ranges.discard(signature.inputs.get("param_tensor"))

        def check(tensor, value):
            if tensor in ranges:
                ranges.remove(tensor)
                if (value.size != 7 or not np.array_equal(value.flat[:3], given["param_tensor"][:3])
                        or value.flat[3] not in (0, filled) or value.flat[4:].any()):
                    raise Refused(f"The live range of the cache disagrees with param_tensor ({where}).")

        out = run(signature.graph, inputs, stand_in, kernels, watch=check if ranges else None, half_width=in_half,
                  copied=front.operators(signature) if front else ())
        if ranges:
            raise Refused(f"The live range of the cache was not computed ({where}).")
        found = {id(p): v for p, v in zip(signature.graph.outputs, out, strict=True)}
        found = {name: found[id(p)] for name, p in signature.outputs.items()}
        for name, value in found.items():
            if not np.isfinite(value).all():
                raise Refused(f"The graph leaves something that is no number in {name}, so every later token is lost ({where}).")
        return found

    with np.errstate(all="ignore"):
        first = one(prompt, 0, tokens, 1, None) if split else None
        held = one(prompt, int(split), tokens, real - int(split), first)
        found = one(decode, real, tokens, 1, {n: v for n, v in held.items() if n.startswith("kv_cache_")})
    if told and c.decode_input == "embeddings":
        # A reply reuses the first blank slot. Check both live prefixes, including the picture ends.
        for outputs, length in ((held, real), (found, count)):
            for name, axis in zip(c.place_ports, (2, 3), strict=True):
                prefix = np.arange(start + length)
                expected = told.behind(name, length)
                if not np.array_equal(outputs[name].take(prefix, axis), expected.take(prefix, axis)):
                    raise Refused(f"The picture positions in {name} are wrong after {length} tokens ({where}).")
    keys, values = initial.keys, initial.values
    if reference:
        layers, scores = reference
    else:
        at_places = np.arange(start, start + count)
        h, handed = front.values(vectors, at_places) if front else (vectors, {})
        if told:
            handed.update(told.reference())
        progress.part(f"{decode.name}{', in 16 bits' if in_half else ''}, the plain decoder")
        hidden, outside = hidden if isinstance(hidden, tuple) else (hidden, None)
        plain = decoder(c, weights, h, at_places, at_places, allowed, keys, values, hidden, outside,
                        history=initial.history, last_only=True, proof=True, **handed)
        *layers, scores = progress.counted(keeping_history(plain, c, real), c.layers, "layer")
        if reference is not None:
            reference.extend((layers, scores))
    apart = _apart if in_half else lambda got, want, deep=False: difference(got, want)
    if running:
        # A cache update may also write the unused slots behind the live range.
        # Compare every live slot, both before and after the token that follows.
        for i in range(c.layers):
            if c.blocks and c.blocks[i] in "-E" or i in c.conv_layers and not c.parallel_attention:
                continue
            for kind, expected in zip("kv", layers[i][3] if c.parallel_attention else layers[i], strict=True):
                name = f"kv_cache_{kind}_{i}"
                first = (keys(i, None) if kind == "k" else values(i))[:, :start]
                if initial.split:
                    first = bailing.cache_piece(c, kind, first)
                    expected = bailing.cache_piece(c, kind, expected)
                first = half(first) if in_half and not c.kv_scales else first
                # A cache-only prompt can omit the only half-width projection.
                # Each mixed call converts its incoming cache to float32.
                for signature, outputs, at in ((prompt, held, real), (decode, found, count)):
                    if not c.kv_scales and mixed(signature.graph) and not signature.graph.model.copy_casts:
                        first = first.astype("f4")
                    state = outputs[name][0]
                    if kind == "v":
                        state = state.swapaxes(1, 2)
                    if c.kv_scales:
                        state = state.astype("f8") * c.kv_scales[i][kind == "v"]
                    gap = apart(state[:, start : start + at], expected[:, :at])
                    if not np.array_equal(state[:, :start], first) or not gap <= limit:
                        raise Refused(f"The live slots of {name} are wrong after {at} tokens ({where}, difference {gap:.1e}).")
    for i in c.conv_layers:
        name = c.states(i)[0] if running else f"kv_cache_c_{i}"
        rows = layers[i][0] if running else layers[i]
        for outputs, at in ((held, real), (found, count)):
            state = convolutions.history(c, outputs[name])[0]
            first = at - real if running else at
            end = first + (4 if c.mamba_heads else c.conv_length - 1)
            gap = apart(state, rows[end - len(state) : end])
            if not gap <= limit:
                raise Refused(f"The convolution state {name} is wrong after {at} tokens ({where}, difference {gap:.1e}).")
            if running:
                matrix = c.states(i)[1]
                gap = apart(matrix_order(outputs[matrix][0], c, fused), layers[i][1 if at == real else 2], i >= DEEP and bool(c.linear_heads))
                if not gap <= limit:
                    raise Refused(f"The running state {matrix} is wrong after {at} tokens ({where}, difference {gap:.1e}).")
    d = difference(found["logits"].reshape(-1), scores[-1])
    if not d <= limit:
        raise Refused(f"The scores of the next token are wrong behind a prompt that is shorter than its graph ({where}, difference {d:.1e}).")
    return d


def _apart(got, want, deep=False):
    """How far a cache is off in 16 bits. The rounding of layer after layer can add up in a single token: in a right graph of 24 layers one token
    of 129 was off by a fifth and the middle one by less than a hundredth, with the scores as close as ever. So the cache counts as a whole,
    and so does a head, row or channel that loses a large part of its signal. In a right graph of 64 layers, with one set
    of random weights, rows of the state of a linear attention in layers 50, 52 and 60 were off by more than the close line allows, with the
    whole state off by 4 %. So from layer DEEP on, a row there counts against the root mean square of all rows. A single lost row below half
    of that is not seen there; the layers before keep the close line."""
    if got.shape != want.shape:
        return np.inf
    got, want = got.astype("f8"), want.astype("f8")
    error, signal = np.square(got - want), np.square(want)
    tiny = np.finfo("f4").tiny
    whole = np.sqrt(error.sum() / max(signal.sum(), tiny))

    # A missing channel can be cheap in the whole cache. Compare its energy over
    # the rows too. A nearly silent group may be off by as much as the whole cache: of
    # the many rows in the matrices of a linear attention, some can lie close to zero.
    def local(axes, part=HALF / FAR):
        power = signal.sum(axis=axes)
        floor = max(power.mean() * part**2, tiny)
        return np.sqrt((error.sum(axis=axes) / np.maximum(power, floor)).max())

    worst = max(difference(got, want), local(-1, 1 if deep else HALF / FAR), local(tuple(range(want.ndim - 1))))
    if want.ndim == 3:
        worst = max(worst, local((1, 2)))
    return max(whole, worst * HALF / FAR)
