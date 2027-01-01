"""One visit to each layer of a looped decoder, with separate histories for every visit."""
import numpy as np

from .passes import FF, FULL
from .reference import arrays, norm, shared_product, silu


def scan(k, q, v, take, keep, initial, ends):
    """Three writes for each read. Only the first write ages the old state."""
    if arrays(k) is not np:
        xp = arrays(k)
        repeat = v.shape[-3] // k.shape[-3]
        return xp.scan(xp.repeat(k, repeat, axis=-3), xp.repeat(q, repeat, axis=-2), v, take, keep, initial, ends)
    t, heads, _, width = v.shape[-4:]
    repeat = heads // k.shape[-3]
    k, q = np.repeat(k, repeat, axis=-3), np.repeat(q, repeat, axis=-2)
    state = initial.astype(np.result_type(k, v, initial), copy=True)
    y = np.empty((*v.shape[:-4], t, heads, width), dtype=state.dtype)
    change = np.empty_like(state)
    saved = {0: initial}
    for i in range(t):
        state *= keep[..., i, :, None, None]
        for j in range(3):
            key = k[..., i, :, j, :]
            delta = (v[..., i, :, j, :] - (key[..., None, :] @ state)[..., 0, :]) * take[..., i, :, j, None]
            np.multiply(key[..., None], delta[..., None, :], out=change)
            state += change
        y[..., i, :, :] = (q[..., i, :, None, :] @ state)[..., 0, :]
        if i + 1 in ends:
            saved[i + 1] = state.copy()
    return y, saved


def linear(c, weight, fc, x, p, initial, ends, published):
    xp, shape = arrays(x), x.shape[:-1]
    t, h, k, d = x.shape[-2], c.linear_heads, c.linear_keys, c.linear_width
    rows = xp.concatenate([initial[0], fc("vkq", x)], axis=-2)
    taps = weight(p + "filter").reshape(4, -1)
    u = sum(rows[..., i:i+t, :] * tap for i, tap in enumerate(taps))
    v, keys = xp.split(silu(u), [3*h*c.linear_value], axis=-1)
    v = v.reshape(*shape, h, 3, -1)
    keys = keys.reshape(*shape, k, 4, d)
    keys = keys / xp.sqrt((keys * keys).sum(-1, keepdims=True) + 1e-6)
    ab = fc("ab", x).reshape(*shape, h, 4)
    a, take = ab[..., 0], 1 / (1 + xp.exp(-ab[..., 1:]))
    if published:
        # Match the approximation only in comparisons of graph arithmetic.
        y = xp.exp(-xp.abs(a))
        b, m = map(float, np.float32([8.8756, 5.3719]))
        decay = xp.minimum(a, 0) - y * (b + y) / (b + m * y)
    else:
        decay = -xp.logaddexp(0, -a)
    keep = xp.exp(weight(p + "fade") * decay)
    y, states = scan(keys[..., :3, :], keys[..., 3, :] / d**0.5, v, take, keep, initial[1], {t-1, t} if ends is None else ends)
    z = fc("z", x)
    y = norm(y.reshape(*shape, -1) * silu(z), weight(p + "out_norm"), c.norm_eps, k)
    return ((rows, states[t-1], states[t]) if ends is None else (rows, states)), fc("out", y)


def attention(c, fc, x, layer, slots, allowed, keys, values, hidden, observe=None):
    xp, shape, d = arrays(x), x.shape[:-1], c.head_dim
    a, b = c.heads*d, c.kv_heads*d
    q, k, v = (u.reshape(*shape, -1, d).swapaxes(-3, -2) for u in xp.split(fc("qkv", x), [a, a+b], axis=-1))
    rounded = observe(layer, k, v) if observe else None
    if rounded is not None:
        k, v = rounded
    elif c.kv_scales:
        from .kv_cache import rounded_pair
        k, v = rounded_pair(c.kv_scales[layer], k, v)
    q = q * c.q_scale
    if keys is None:
        all_k, all_v = k, v
    else:
        all_k, all_v = keys(layer, q), values(layer)
        all_k[..., slots, :], all_v[..., slots, :] = k, v
    share = c.heads // c.kv_heads
    grouped = xp is np and q.ndim == 3
    scores = shared_product(q, all_k, keys=True) if grouped else q @ xp.repeat(all_k, share, axis=-3).swapaxes(-2, -1)
    scores = xp.where(allowed, scores, hidden)
    scores = xp.exp(scores - xp.amax(scores, -1, keepdims=True))
    scores = scores / scores.sum(-1, keepdims=True)
    y = shared_product(scores, all_v) if grouped else scores @ xp.repeat(all_v, share, axis=-3)
    return (k, v), fc("o", y.swapaxes(-3, -2).reshape(*shape, -1))


def decoder(c, weight, h, slots, allowed, keys, values, hidden, history, last_only, ends, published, behind=None, by_layer=False, layers=None, carry=None,
            observe=None):
    xp = arrays(h)
    if xp is not np:
        allowed = xp.torch.as_tensor(allowed, device=h.device)
    if carry:
        base, state, u = (carry[k] for k in ("base", "state", "u"))
    for j in range(len(c.order)) if layers is None else layers:
        i = c.order[j]
        p, part = f"{j}.", c.parts[i]
        repeated = c.first <= j < c.layers - c.last

        def fc(role, x):
            y = weight(p + role).times(x)
            if role in ("ab", "reduce", "expand", "update") or j >= c.layers - c.last and role in ("up", "qkv", "vkq", "z"):
                y = y + weight(p + role + "_bias")
            return y

        if c.starts(j):
            if j == c.first:
                base = state = h
            u = h = state + base
            if j != c.first:
                h = norm(h, weight(p + "entry_norm"), c.norm_eps) + weight(p + "entry_beta") + base * weight(p + "input_mix")
        x = norm(h, weight(p + "in_norm"), c.norm_eps)
        if repeated:
            x = x + fc("expand", fc("reduce", x) * weight(p + "control"))
        if part == FF:
            cache, y = (), fc("down", xp.square(xp.maximum(fc("up", x), 0)))
        elif part == FULL:
            cache, y = attention(c, fc, x, j, slots, allowed, keys, values, hidden, observe)
        else:
            cache, y = linear(c, weight, fc, x, p, history(j), ends, published)
        h = h + (y * weight(p + "gate_gain") if repeated else y)
        if behind:
            behind(j, h)
        tapped = h
        if c.ends(j):
            beta = weight(p + "step") / (1 + xp.exp(-fc("update", u)))
            state = h = state + beta * (h - state)
        if carry is not None and repeated:
            carry.update(base=base, state=state, u=u)
        yield cache
        del cache
        if by_layer:
            yield tapped
    if layers is not None and layers.start < c.layers:
        yield h
        return
    yield weight("head").times(norm(h[..., -int(last_only):, :] if last_only else h, weight("norm"), c.norm_eps))
