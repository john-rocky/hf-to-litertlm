"""Array operations for the plain decoder. Imported only for tensors."""
from .optional_torch import torch

RUN = 32  # tokens whose writes are solved together

if torch is not None:
    concatenate = torch.cat
    sqrt = torch.sqrt
    exp = torch.exp
    square = torch.square
    silu = torch.nn.functional.silu
    where = torch.where
    stack = torch.stack
    einsum = torch.einsum
    tanh = torch.tanh
    erf = torch.erf
    maximum = torch.clamp_min
    abs = torch.abs
    minimum = torch.clamp_max


def logaddexp(zero, x):
    return torch.logaddexp(x.new_tensor(zero), x)


def attention(x, cache, keys):
    """Broadcast over the query heads of each key head, including any leading batch."""
    rows = cache.transpose(-1, -2) if keys else cache
    grouped = x.reshape(*x.shape[:-3], cache.shape[-3], -1, *x.shape[-2:])
    return (grouped @ rows.unsqueeze(-3)).flatten(-4, -3)


def fading(keep):
    """[..., tokens] of what each token keeps, in 32 bits. (all that is kept up to a token, what is left at token i of token j's write)"""
    log = keep.clamp_min(1e-30).log().cumsum(-1)
    return log.exp(), (log.unsqueeze(-1) - log.unsqueeze(-2)).clamp_max(0).exp().tril()


def scan(k, q, v, take, keep, state, ends):
    """Delta writes for many tokens. A write takes off what lies at its key, so all writes of a run together are the answer of one triangular system."""
    t, writes, saved, out = q.shape[-3], k.shape[-2], {0: state}, []
    if t == 1 or q.device.type == "mps":  # one token after the other
        for i in range(t):
            state = state * keep[..., i, :, None, None]
            for j in range(writes):
                key = k[..., i, :, j, :]
                delta = (v[..., i, :, j, :] - (key.unsqueeze(-2) @ state).squeeze(-2)) * take[..., i, :, j, None]
                state = state + key.unsqueeze(-1) * delta.unsqueeze(-2)
            out.append((q[..., i, :, None, :] @ state).squeeze(-2))
            if i + 1 in ends:
                saved[i + 1] = state
        return stack(out, -3), saved
    k, v, take, q, keep = k.transpose(-4, -3), v.transpose(-4, -3), take.transpose(-3, -2), q.transpose(-3, -2), keep.transpose(-2, -1)
    cuts = sorted({*range(0, t, RUN), *(e for e in ends if 0 < e < t), t})
    for a, b in zip(cuts, cuts[1:]):
        key, new, part = k[..., a:b, :, :].flatten(-3, -2), v[..., a:b, :, :].flatten(-3, -2), take[..., a:b, :].flatten(-2)
        whole, left = fading(keep[..., a:b])
        seen = left.repeat_interleave(writes, -1) * part.unsqueeze(-2)
        system = ((key @ key.mT) * seen.repeat_interleave(writes, -2)).tril(-1)
        start = whole.unsqueeze(-1)
        new = new - start.repeat_interleave(writes, -2) * (key @ state)
        new = torch.linalg.solve_triangular(system, new, upper=False, unitriangular=True)
        ask = q[..., a:b, :]
        out.append(start * (ask @ state) + ((ask @ key.mT) * seen) @ new)
        state = start[..., -1:, :] * state + key.mT @ (new * seen[..., -1, :].unsqueeze(-1))
        if b in ends:
            saved[b] = state
    return torch.cat(out, -2).transpose(-3, -2), saved


def selective(step, rate, u, b, query, state, ends):
    """The state-space recurrence state = exp(step rate) state + b (step u), and query state behind each token.
    step [..., tokens, heads], u [..., tokens, heads, width], b and query [..., tokens, heads, states], state [..., heads, states, width]."""
    t, saved, out = step.shape[-2], {0: state}, []
    keep = exp(step * rate).transpose(-2, -1)
    u, b, query = (x.transpose(-3, -2) for x in (step.unsqueeze(-1) * u, b, query))
    cuts = sorted({*range(0, t, RUN), *(e for e in ends if 0 < e < t), t})
    for i, j in zip(cuts, cuts[1:]):
        whole, left = fading(keep[..., i:j])
        out.append(whole.unsqueeze(-1) * (query[..., i:j, :] @ state) + ((query[..., i:j, :] @ b[..., i:j, :].mT) * left) @ u[..., i:j, :])
        state = whole[..., -1, None, None] * state + b[..., i:j, :].mT @ (u[..., i:j, :] * left[..., -1, :].unsqueeze(-1))
        if j in ends:
            saved[j] = state
    return torch.cat(out, -2).transpose(-3, -2), saved


def split(x, sizes, axis):
    return torch.tensor_split(x, sizes, dim=axis)


def repeat(x, times, axis):
    return torch.repeat_interleave(x, times, dim=axis)


def amax(x, axis, keepdims):
    return torch.amax(x, axis, keepdims)

