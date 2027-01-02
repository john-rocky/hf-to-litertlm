"""The decoder that a Config describes, written out in numpy, one plain line for each step.

It is the measure for the graphs: an old graph is understood when it gives the same numbers as this with the same stand-in weights,
and a new graph is right when it does so too.
"""
import numpy as np

from . import sinks
from .basis import changed
from .errors import Refused
from .graph import erf, frequencies
from .proof_math import sigmoid

def arrays(x):
    """Select operations locally so a proof in another thread still runs on numpy."""
    if isinstance(x, (np.ndarray, np.generic)):
        return np
    from . import tensor_ops
    return tensor_ops


def silu(x):
    """Use a stable derivative even where exp(-x) overflows in the plain formula."""
    if arrays(x) is not np:
        return arrays(x).silu(x)
    with np.errstate(over="ignore"):  # an infinite divisor gives the right 0
        if x.dtype == np.float32 and x.size >= 65536:
            divisor = np.negative(x)
            np.exp(divisor, out=divisor)
            divisor += 1
            return np.divide(x, divisor, out=divisor)
        return x / (1 + np.exp(-x))


ACTIVATIONS = {
    "silu": silu,
    "gelu": lambda x: 0.5 * x * (1 + (erf if isinstance(x, np.ndarray) else arrays(x).erf)(x / 2**0.5)),
    "gelu_tanh": lambda x: 0.5 * x * (1 + arrays(x).tanh((2 / np.pi)**.5 * (x + .044715 * x**3))),
    "relu2": lambda x: arrays(x).maximum(x, 0.) ** 2,
}


def norm(x, gain, epsilon, groups=1, by_sum=False, centered=False):
    """RMS norm, or, `centered`, a layer norm without a bias. `by_sum`: the graph multiplies the sum of the squares by 1 / n, and it holds 1 / n in 32 bits."""
    parts = x.reshape(*x.shape[:-1], groups, -1)
    if centered:
        parts = parts - parts.mean(-1, keepdims=True)
    squares = parts * parts
    mean = squares.sum(-1, keepdims=True) * float(np.float32(1 / parts.shape[-1])) if by_sum else squares.mean(-1, keepdims=True)
    return (parts / arrays(x).sqrt(mean + epsilon)).reshape(x.shape) * gain


def turn(x, cosine, sine):
    """Rotary positions on [heads, tokens, width]. With cosine and sine of n pairs, number i of a head is paired with number i + n, and
    the numbers from 2 n on stay as they are."""
    xp = arrays(x)
    if cosine.shape[-1] == x.shape[-1]:  # one number for each of both halves
        a, b = xp.split(x, 2, axis=-1)
        return x * cosine + xp.concatenate([-b, a], axis=-1) * sine
    n = cosine.shape[-1]
    a, b, rest = x[..., :n], x[..., n : 2 * n], x[..., 2 * n :]
    return xp.concatenate([a * cosine - b * sine, b * cosine + a * sine, rest], axis=-1)


def alibi(c, slots):
    """Extra heads take the odd powers from the next larger set of slopes."""
    from .quantize import to_bfloat16

    count = 2 ** int(np.log2(c.heads))
    head = np.arange(c.heads)
    base = np.exp2(np.where(head < count, -8 / count, -4 / count)).astype("f4")
    powers = np.where(head < count, head + 1, 2 * (head - count) + 1)
    slopes = np.power(base, powers, dtype="f4")[:, None]
    keys = np.asarray(slots, "f4")
    if c.alibi == "bloom":
        return slopes * keys
    # Falcon rounds both operands and their product before scaling the scores.
    bias = to_bfloat16(to_bfloat16(keys) * to_bfloat16(slopes))
    return bias / np.float32(c.head_dim ** .5)


def rotations(c, weight, positions, in_32_bits=False, stored=True):
    """Two pairs (cosine, sine) for these positions: by theta, and for the layers that turn by numbers of their own.

    `in_32_bits`: the angle is rounded once, as a graph rounds it. At position 32,767 that moves a head by up to 0.002.
    `stored`: the frequencies and the gain are rounded before any arithmetic, as a graph stores them. A text is read without that before a
    rounding: with it, some weights would be rounded otherwise than in earlier versions of this tool."""

    def computed(row, factor):
        row = np.asarray(row, np.float32 if stored else np.float64)
        factor = float(np.float32(factor)) if stored else factor
        angle = positions[:, None].astype(np.float64) * row
        angle = angle.astype(np.float32).astype(np.float64) if in_32_bits else angle
        return np.cos(angle) * factor, np.sin(angle) * factor

    by_theta = computed(frequencies(c.theta, c.turned or c.head_dim), 1.0)
    if c.tables:  # these numbers hold the factor already
        tables = [weight(n) for n in ("cos", "sin")]
        if positions.max() >= len(tables[0]):
            raise Refused(f"The table for the rotation of the heads ends at position {len(tables[0])}, before the end of the context.")
        return by_theta, tuple(t[positions][:, : len(c.frequencies) or by_theta[0].shape[1]] for t in tables)
    return by_theta, computed(c.frequencies, c.rope_gain) if c.frequencies else by_theta


def before_a_text(c):
    """What the layers without an ordinary attention hold before the first token, as `history` of decoder() wants it."""
    if c.mamba_heads:
        return lambda layer: (np.zeros((3, c.channels), "f4"), np.zeros(c.mamba_state, "f4"))
    if not c.linear_heads:
        return lambda layer: np.zeros((c.conv_length - 1, c.hidden), "f4")
    state = c.linear_heads, c.linear_width if c.parts else c.key_width, c.linear_value
    return lambda layer: (np.zeros((c.conv_length - 1, c.channels), "f4"), np.zeros(state, "f4"))


def linear_parts(c, weight, x, p, previous, epsilon, by_series=None):
    """The inputs to the recurrence, with or without a question axis before the tokens."""
    width = c.key_width

    xp = arrays(x)
    projected = changed(weight, x, c.basis)
    channels = (xp.concatenate([weight(p + part).times(x) for part in "qkv"], -1) if c.query_rank or c.channels_apart
                else weight(p + "channels").times(projected))
    w = weight(p + "filter").reshape(4, c.channels)
    if previous is None:
        rows, mixed = None, channels * w[-1]
    else:
        rows = xp.concatenate([previous, channels], axis=-2)
        first, tokens = previous.shape[-2] - 3, x.shape[-2]
        mixed = sum(rows[..., first + i : first + i + tokens, :] * part for i, part in enumerate(w))
    k_width = c.linear_keys * width
    epsilon = c.unit_eps or epsilon
    q, k, v = xp.split(ACTIVATIONS["silu"](mixed), [k_width, 2 * k_width], axis=-1)

    def heads(y, query):
        y = y.reshape(*x.shape[:-1], c.linear_keys, width)
        scale = float(np.float32(width ** -0.5))
        if c.linear_mean:
            y = y / xp.sqrt((y * y).mean(-1, keepdims=True) + epsilon / width)
            y = y * (1 / width if query else scale)
        else:
            y = y / xp.sqrt((y * y).sum(-1, keepdims=True) + epsilon)
            if query:
                y = y * scale
        return xp.repeat(y, c.linear_heads // c.linear_keys, axis=-2)

    q, k = heads(q, True), heads(k, False)
    v = v.reshape(*x.shape[:-1], c.linear_heads, c.linear_value)
    b = c.beta_scale / (1 + xp.exp(-weight(p + "b").times(x)))
    if c.query_rank:
        from .kimi_delta import retention
        return rows, projected, (q, k, v, b, retention(c, weight, x, p))
    a = weight(p + "a").times(x) + weight(p + "a_bias")
    rate = -xp.exp(weight(p + "a_log")) if c.log_rate else weight(p + "rate")
    from .mamba_step import steps
    keep = xp.exp(rate * steps(xp, a, c.channels_apart if by_series is None else by_series))
    return rows, projected, (q, k, v, b, keep)


def linear_out(c, weight, p, y, projected, epsilon):
    y = norm(y, weight(p + "out_norm"), c.read_eps or epsilon)
    if c.query_rank:
        return y.reshape(*projected.shape[:-1], -1) / (1 + np.exp(-weight(p + "output_gate").times(projected)))
    z_input = projected * weight(p + "z_gain") if c.z_gain else projected
    return y.reshape(*projected.shape[:-1], -1) * ACTIVATIONS["silu"](weight(p + "z").times(z_input))


def linear(c, weight, x, p, initial, epsilon, ends=None, proof=False, by_series=None):
    """Convolve the projected channels, then read the updated matrix of each value head. Its states are the rows of the convolution, and the matrices in
    front of the last token and behind it, or with `ends` {how many tokens were read: the matrices}."""
    from .gated_delta import update
    # The fast proof factors decay out of each dot product. This requires one rate per head.
    if proof and not c.query_rank and len(x) > 16 and c.linear_value >= 64:
        from .proof_math import corrections as update

    previous, state = initial
    rows, projected, inputs = linear_parts(c, weight, x, p, previous, epsilon, by_series)
    if arrays(x) is not np:
        q, k, v, take, keep = inputs
        t = x.shape[-2]
        bounds = {t - 1, t} if ends is None else ends
        y, states = arrays(x).scan(k.unsqueeze(-2), q, v.unsqueeze(-2), take.unsqueeze(-1), keep, state, bounds)
        found = (rows, states[t - 1], states[t]) if ends is None else (rows, states)
        return found, linear_out(c, weight, p, y, projected, epsilon)
    # Independent readings share the projections. Each has its own recurrent state.
    if x.ndim == 3:
        scans = [_linear_scan(update, row, s, ends) for row, s in zip(zip(*inputs), state)]
        y = np.stack([a for a, _ in scans])
        states = {i: np.stack([saved[i] for _, saved in scans]) for i in scans[0][1]}
    else:
        y, states = _linear_scan(update, inputs, state, ends)
    t = x.shape[-2]
    found = (rows, states[t - 1], states[t]) if ends is None else (rows, states)
    return found, linear_out(c, weight, p, y, projected, epsilon)


def _linear_scan(update, inputs, state, ends):
    # Keep both ends for the proof of a short prompt followed by one token.
    t = len(inputs[0])
    at, results, states = 0, [], {0: state}
    for end in sorted({t - 1, t, *(ends or ())} - {0}):
        y, state = update(*(z[at:end] for z in inputs), state)
        at, states[end] = end, state
        results.append(y)
    return np.concatenate(results), states


def shared_product(x, cache, keys=False):
    """One matrix product per query head. Broadcast each contiguous cache matrix over the heads that share it.
    Keep the token axis separate so each product has the same shape and summation order as with repeated rows."""
    if arrays(x) is not np:
        return arrays(x).attention(x, cache, keys)
    rows = np.ascontiguousarray(cache)
    grouped = x.reshape(len(cache), -1, *x.shape[1:])
    product = grouped @ (rows.swapaxes(1, 2) if keys else rows)[:, None]
    return product.reshape(len(x), *product.shape[2:])


def text_attention(q, k, v, allowed):
    """Full texts have no preceding cache. Reuse a short stack of score
    matrices for the softmax. Keep the two BLAS products per head and the
    full row length for the reduction, including the masked zeros."""
    n = q.shape[1]
    limit = 1 << 18  # one MiB of float32 scores
    if len(q) * n * n <= limit:
        # Small questions fit together. Broadcasting over shared heads
        # avoids a Python loop over them.
        scores = shared_product(q, k, keys=True)
        softmax(scores, ~allowed)
        return shared_product(scores, v)

    share = len(q) // len(k)
    step = min(share, limit // (n * n) or 1)
    scores = np.empty((step, n, n), q.dtype)
    masked = ~allowed
    result = np.empty(q.shape, q.dtype)
    for head, (keys, values) in enumerate(zip(k, v)):
        keys, values = np.ascontiguousarray(keys), np.ascontiguousarray(values)
        for i in range(0, share, step):
            part = slice(head * share + i, head * share + min(i + step, share))
            block = scores[:min(step, share - i)]
            np.matmul(q[part], keys.T, out=block)
            softmax(block, masked)
            np.matmul(block, values, out=result[part])
    return result


def softmax(scores, masked):
    np.copyto(scores, -np.inf, where=masked)
    scores -= scores.max(-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(-1, keepdims=True)


def decoder(config, weight, h, positions, slots, allowed, keys, values, hidden=-np.inf, outside=None, given=None, between=None, in_32_bits=False, history=None,
            last_only=False, attention=np.float64, ends=None, stand=None, batch=None, behind=None, by_layer=False, between_norm="norm", between_layers=False,
            stored=True, proof=False, layers=None, carry=None, observe=None, on_best=None, page_start=None, index_keys=None, small_steps=None,
            page_count=None, groups=None):
    """Yield each layer's cache updates, including attention keys and values, convolution history, and recurrent state where applicable.
    With a batch, update caches in place and yield logits only for batch.read, possibly zero rows.
    Otherwise yield logits for all input tokens, or just the final ones: last_only=True for one, a number for so many.

    weight(name)  the stand-in of a matrix, or the numbers of a gain
    h             [tokens, hidden], or [pieces, tokens, hidden] for a tensor reading with keys and values both None
    slots         where in the cache the tokens go
    allowed       [tokens, cache], true where a slot may be read
    keys, values  keys(layer, q) and values(layer) give [key heads, cache, width], what the cache holds before. q [heads, tokens, width] is what the
                  scores are made with. Pass None for both when the input fills the entire cache in order.
    history       history(layer) gives the preceding rows of a * c, oldest first
    hidden        the score of a slot that may not be read
    outside       what is added to the score of a slot outside the window of a layer; None: such a slot is one that may not be read
    given         cosine and sine [tokens, width] where the Config says that they come from outside, or that a picture's tokens stand at places of their own
    between       {layer: [tokens, hidden]}, what is added to the hidden state behind a layer
    between_norm  the original gain while reading text when the head has absorbed the final gain
    in_32_bits, stored   see rotations
    attention     the kind of number that it is computed in; 32 bits are enough, and twice as fast, where nothing is compared
    on_best       observe the best visible score of each row before softmax subtracts it
    proof         allow blocked recurrence and tiled SiLU for the stand-in comparisons
    ends          see linear()
    stand         the positions of the tokens that the slots hold, where a slot has not the number of its token's position
    batch         a group of independent texts, with their own caches and positions, for ask
    by_layer      yield the hidden state after each layer too, so several texts can share one layer in memory
    layers        a range of visits for independent full texts. Yield the hidden state instead of logits. carry holds loop state across visits.
    between_layers  pause before each layer instead of yielding caches that the text reader discards
    behind(layer, h) is called with the hidden state that a layer hands on: a draft model reads some of them
    observe(layer, k, v) sees the keys and values before rounding and may return the rounded rows to use
    """
    if config.parts:
        from .pass_reference import decoder as looped
        yield from looped(config, weight, h, slots, allowed, keys, values, hidden, history, last_only, ends, in_32_bits, behind, by_layer, layers, carry, observe)
        return
    c, t = config, len(positions)
    epsilon = float(np.float32(c.norm_eps))
    unit = lambda x, name: norm(x, weight(name), epsilon, by_sum=c.mean_by_sum)

    def stream(x, name):
        post = c.post_norm_eps and name.endswith((".attn_post_norm", ".ffn_post_norm"))
        eps = float(np.float32(c.post_norm_eps)) if post else epsilon
        y = norm(x, weight(name), eps, c.norm_groups, c.mean_by_sum, c.centered_norms)
        return y + weight(name + "_bias") if c.layer_norm_bias else y

    xp = arrays(h)
    waves = rotations(c, weight, positions, in_32_bits, stored)
    if xp is np:
        by_theta, by_own = ([x.astype(attention) for x in pair] for pair in waves)
    else:
        by_theta, by_own = ([h.new_tensor(x.astype("f4")) for x in pair] for pair in waves)
    if c.layer_width:
        caches = {}
        projected = weight("layer_projection").times(h).reshape(t, c.layers, c.layer_width)
        groups = (unit(projected * c.projection_scale, "projection_norm") + groups) * c.group_scale
    dash = getattr(c, "dash", False)
    if dash:
        from .check_ocr_dash import coordinates, router
        by_own = coordinates(positions, c.head_dim, page_start)
        page_count = int(page_start is not None) if page_count is None else page_count
        matched_page = page_start if page_count == 1 else None
    heads = lambda x, n: x.reshape(*h.shape[:-1], n, c.width_at(layer)).swapaxes(-3, -2)
    if layers is None or layers.start == 0:
        if c.learned_positions:
            h = h + weight("position").reshape(-1, c.hidden)[positions]
        h = h * c.embed_scale
        if c.embed_norm:
            h = norm(h, 1., epsilon)
        if c.table_norm:
            h = stream(h, "table_norm")
    if batch is None:
        stand = np.arange(allowed.shape[1]) if stand is None else stand
        if c.alibi:
            position_bias = alibi(c, stand)[:, None, :]
            if xp is not np:
                position_bias = h.new_tensor(position_bias)
        near = stand > positions[:, None] - c.window if c.window_layers or xp is not np else None
        if xp is not np:
            allowed, near = (xp.torch.as_tensor(a, device=h.device) for a in (allowed, near))
    for layer in range(c.layers) if layers is None else layers:
        if between_layers:
            yield
        p = f"{layer}."
        x = h if c.norms_behind else stream(h, p + "in_norm")
        if c.blocks and c.blocks[layer] in "-E":
            if not between_layers:
                yield ()
            a = None
            if layer not in c.expert_layers or not c.mixture.inside:
                up = weight(p + "up").times(x)
                a = weight(p + "down").times(xp.maximum(up, 0) ** 2)
                del up
            if layer in c.expert_layers:
                chosen = weight(p + "moe")(x)
                x = None
                if callable(chosen):
                    yield
                    chosen = chosen()
                a = chosen if a is None else a + chosen
                del chosen
            h = h + a
            x = a = None
            if behind:
                behind(layer, h)
            if by_layer:
                yield h
            continue
        if c.mamba_heads and layer in c.conv_layers:
            from .mamba_step import plain

            states, y = plain(c, weight, x, p, history(layer), epsilon, ends, small_steps)
            if c.parallel_attention:
                other = weight(p + "mo").times(y)
            else:
                if not between_layers:
                    yield states
                a = weight(p + "o").times(y)
        if c.linear_heads and layer in c.conv_layers:
            states, y = linear(c, weight, x, p, history(layer), epsilon, ends, proof, small_steps) if batch is None else batch.linear(layer, x, p, epsilon)
            if not between_layers:
                yield states
            a = weight(p + "o").times(changed(weight, y, c.basis))
        elif layer in c.conv_layers and not c.mamba_heads:
            left, gate, right = xp.split(weight(p + "abc").times(x), 3, axis=-1)
            w = weight(p + "filter").reshape(c.conv_length, c.hidden)
            if batch is None:
                rows = xp.concatenate([history(layer), left * right], axis=-2)
                if not between_layers:
                    yield rows
                if xp is np:
                    y = np.stack([(w * rows[..., i : i + c.conv_length, :]).sum(-2) for i in range(t)], axis=-2)
                else:
                    y = (rows.unfold(-2, c.conv_length, 1) * w.T).sum(-1)
            else:
                y = batch.convolve(layer, left * right, w)
            a = weight(p + "o").times(gate * y)
        elif c.parallel_attention or layer not in c.conv_layers:
            x = changed(weight, x, c.basis)

            def row(n):
                projected = weight(p + n).times(x)
                return projected + weight(p + n + "_bias") if c.qkv_bias else projected

            shared_cache = c.layer_width and c.owners[layer] != layer
            if shared_cache:
                q = heads(row("q"), c.heads)
                k, v = None, None
            elif c.latent or c.query_rank:
                from .latent import plain
                q, k, v = plain(c, weight, x, p, by_own)
            else:
                q, k, v = heads(row("q"), c.heads_at(layer)), heads(row("k"), c.kv_heads), heads(row("v"), c.kv_heads)
            if c.qk_norm == "whole":  # over all heads at once
                q, k = (heads(unit(x.swapaxes(-3, -2).reshape(*h.shape[:-1], -1), p + n), x.shape[-3]) for x, n in ((q, "qn"), (k, "kn")))
            if c.unit_qk:
                q, k = norm(q, 1., epsilon), norm(k, 1., epsilon)
            elif c.qk_norm == "before":
                q = unit(q, p + "qn")
                if not shared_cache:
                    k = unit(k, p + "kn")
                    if c.layer_width:
                        v = norm(v, 1., epsilon)
            if not c.latent and not c.query_rank and layer not in c.unrotated:
                waves = given if c.given_rotation or c.places and given else by_own if not c.frequency_layers or layer in c.frequency_layers else by_theta
                q = turn(q, *waves)
                if not shared_cache:
                    k = turn(k, *waves)
            if c.qk_norm == "after":
                q, k = unit(q, p + "qn"), unit(k, p + "kn")
            rounded = observe(layer, k, v) if observe else None
            if rounded is not None:
                k, v = rounded
            elif c.kv_scales and batch is None:
                from .kv_cache import rounded_pair
                k, v = rounded_pair(c.kv_scales[layer], k, v)
            scale = c.unrotated_q_scale or c.q_scale if layer in c.unrotated else c.q_scale
            if c.inverse_layer_scale:
                scale = float(np.float32(scale) / np.float32(layer + 1))
            if batch is not None:
                a = batch.attend(layer, q * scale, k, v)
            else:
                if dash:
                    idx, bias = router(c, x, weight, layer, waves, positions, slots, stand, matched_page, index_keys)
                    if not between_layers:
                        yield k, v, idx
                elif not between_layers:
                    yield (*states, (k, v)) if c.parallel_attention else () if shared_cache else (k, v)
                if shared_cache:
                    all_k, all_v = caches[c.owners[layer]]
                elif keys is None:
                    all_k, all_v = k, v
                    if xp is np and attention == np.float32:
                        all_k, all_v = np.asarray(k, "f4"), np.asarray(v, "f4")
                else:
                    all_k, all_v = keys(layer, q * scale), values(layer)
                    all_k[..., slots, :], all_v[..., slots, :] = k, v
                if c.layer_width and layer in c.owners[layer + 1:]:
                    caches[layer] = all_k, all_v

                def attend(queries, keys, values, offset=None):
                    scores = shared_product(queries * scale, keys, keys=True)
                    if c.alibi:
                        scores = scores + position_bias
                    if offset is not None:
                        scores = scores + offset
                    if layer not in c.window_layers:
                        scores = xp.where(allowed, scores, hidden)
                    elif c.position_window:
                        scores = xp.where(near & ((stand <= positions[:, None]) if xp is np else allowed), scores, hidden)
                    elif outside is None:
                        scores = xp.where(allowed & near, scores, hidden)
                    else:
                        scores = xp.where(allowed, scores, hidden) + xp.where(near, 0.0, outside)
                    if c.sinks:
                        return shared_product(sinks.probabilities(scores, weight(p + "sinks").reshape(-1, 1, 1), on_best), values)
                    best = xp.amax(scores, -1, keepdims=True)
                    if on_best is not None:
                        on_best(best)
                    scores = xp.exp(scores - best)
                    return shared_product(scores / scores.sum(-1, keepdims=True), values)

                # Keep only one square array of scores at a time across readings.
                if dash:
                    if q.ndim == 4:
                        a = np.stack([attend(*reading) for reading in zip(q, all_k, all_v, bias)])
                    else:
                        a = attend(q, all_k, all_v, bias)
                elif (xp is np and keys is None and attention == np.float32 and q.ndim == 3 and q.dtype == np.float32
                        and q.shape[1:] == all_k.shape[1:] == all_v.shape[1:]
                        and layer not in c.window_layers and not c.sinks and not c.alibi and hidden == -np.inf and on_best is None):
                    a = text_attention(q * scale, all_k, all_v, allowed)
                elif xp is np and q.ndim == 4:
                    a = np.stack([attend(*reading) for reading in zip(q, all_k, all_v)])
                else:
                    a = attend(q, all_k, all_v)
            if c.latent or c.query_rank:
                a = a[..., :c.kv_rank if c.query_rank else c.latent.rank]
            if c.head_gates:
                z = weight(p + "head_gate").times(x).swapaxes(-2, -1)[..., None]
                a = a * xp.logaddexp(0., z) if c.head_activation == "softplus" else a / (1 + xp.exp(-z))
            a = a.swapaxes(-3, -2).reshape(*h.shape[:-1], -1)
            if c.channel_gates:
                a = a / (1 + xp.exp(-weight(p + "channel_gate").times(x)))
            a = weight(p + "o").times(changed(weight, a, c.basis))
            if c.o_bias:
                a = a + weight(p + "o_bias")
            if c.parallel_attention:
                a = a + other
        if c.parallel_mlp:
            x = stream(h, p + "post_norm")
        h = h + (stream(a, p + "attn_post_norm") if c.norms_behind or c.extra_norms else a)
        # Many pieces can wait together for experts. Release the attention and recurrent arrays first.
        states = other = rows = left = right = gate = y = all_k = all_v = q = k = v = a = None
        if c.blocks:
            x = None
            if behind:
                behind(layer, h)
            if by_layer:
                yield h
            continue
        if not c.side_by_side and not c.parallel_mlp:
            x = h if c.norms_behind else stream(h, p + "post_norm")
        x = changed(weight, x, c.basis)
        separate = layer in c.shared_layers and not (c.mixture and c.mixture.inside)
        if layer not in c.expert_layers or separate:
            if c.ungated:
                up = weight(p + "up").times(x)
                y = ACTIVATIONS[c.activation](up + weight(p + "up_bias") if c.mlp_bias else up)
            elif separate and c.activation == "relu2":
                y = ACTIVATIONS[c.activation](weight(p + "up").times(x))
            else:
                gate = weight(p + "gate").times(x)
                if c.mlp_bias:
                    gate = gate + weight(p + "gate_bias")
                scaled = gate * c.gate_scale if c.mamba_heads else gate
                active = sigmoid(scaled, silu=True) if proof and c.activation == "silu" else ACTIVATIONS[c.activation](scaled)
                up = weight(p + "up").times(x)
                y = active * (up + weight(p + "up_bias") if c.mlp_bias else up)
                up = None
                scaled = active = None
            a = weight(p + "down").times(changed(weight, y, c.basis))
            if c.mlp_bias:
                a = a + weight(p + "down_bias")
            if c.down_scale != 1:
                a = a * c.down_scale
            gate = y = None
        if layer in c.expert_layers:
            chosen = weight(p + "moe")(x)
            if separate and layer in c.gated_shared:
                a = a / (1 + xp.exp(-weight(p + "shared_gate").times(x)))
            x = None
            if callable(chosen):  # the answer comes when every piece of a text has asked, see text_inputs.py
                yield
                chosen = chosen()
            if separate:
                chosen = chosen + a
            a = chosen
            chosen = None
        h = h + (stream(a, p + "ffn_post_norm") if c.norms_behind or c.extra_norms else a)
        if c.layer_width:
            gate = ACTIVATIONS["gelu_tanh"](weight(p + "layer_gate").times(h))
            contribution = weight(p + "layer_out").times(gate * groups[:, layer])
            h = (h + stream(contribution, p + "layer_norm")) * c.factors[layer]
        if layer in c.norms_between:
            h = stream(h, between_norm)
            if c.back_between:
                h = h + weight("back").times(h)
        # Text-only calls on a picture decoder have no DeepStack additions.
        if layer in c.vectors_between and not (c.places and given is None and between is None):
            h = h + between[layer]
        if by_layer:
            yield h
        if behind:
            behind(layer, h)
        x = a = None
    if layers is not None and layers.start < c.layers:
        yield h
        return
    # A proof compares the last row. The others can take gigabytes for a long prompt.
    if batch is not None:
        h = h[batch.read]
        if not len(h):
            yield np.empty((0, c.vocab), "f4")
            return
    h = stream(h[..., -int(last_only):, :] if last_only else h, "norm")
    if c.back_at_head:
        h = h + weight("back").times(h)
    head = weight("head")
    logits = head.times(changed(weight, h, c.basis))
    if (c.head_bias or c.logit_cap) and getattr(head, "deferred", False):
        yield logits
        return
    # Calibration may capture only the head input and score the vocabulary later.
    if c.head_bias and getattr(logits, "ndim", 0) and logits.shape[-1]:
        logits = logits + weight("head_bias")
    logits = logits * c.logit_scale
    if dash and isinstance(logits, np.ndarray) and logits.size:
        # A tiled head may only collect its inputs and return a scalar.
        if not page_count:
            logits[..., 1] = -np.inf
        elif page_count > 1:
            logits[..., :1] = logits[..., 2:] = -np.inf
    if c.layer_width and c.cap:
        logits = c.cap * xp.tanh(logits * float(np.float32(1 / c.cap)))
    yield c.logit_cap * xp.tanh(logits / c.logit_cap) if c.logit_cap else logits
