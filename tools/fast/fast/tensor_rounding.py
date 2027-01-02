"""Text rounding on tensors. The column recurrence runs on all candidates and rows at once, and on several matrices with sums of their own."""
import numpy as np
from .optional_torch import torch

from . import by_inputs as rule, row_limits
from .errors import Unusable
from .quantize import LEAST, LEAST_BLOCK_SCALE


class Inputs:
    """Reverse Cholesky of the damped sums, [columns, columns] or one for each of several matrices. Only column energies go to numpy for the stable block ordering."""

    def __init__(self, h, block, doubt, half=False, minimum=LEAST_BLOCK_SCALE):
        self.block, self.half, self.minimum = block, half, float(minimum)
        h, device = h if h.dim() == 3 else h[None], h.device
        self.root, found = torch.empty_like(h), []
        for one, root, energy in zip(h, self.root, h.diagonal(dim1=1, dim2=2).cpu().numpy()):
            raised = rule.Inputs.arrange_diagonal(self, energy, doubt)
            order = torch.from_numpy(self.order).to(device).flip(0)
            a = one.index_select(0, order).index_select(1, order)
            a.diagonal().copy_(torch.from_numpy(raised).to(device).flip(0))
            root.copy_(factor(a))
            found.append((self.size, self.order, self.blocks))
        self.size, self.order, self.blocks = (torch.from_numpy(np.stack(x)).to(device) for x in zip(*found))
        self.parts, self.clips, self.factors = (torch.from_numpy(x).to(device)[:, None] for x in (rule.PARTS, rule.CLIPS, rule.FACTORS))


def factor(a):
    """Retry a failed single precision factor in double. Metal has no double tensors."""
    device = a.device
    if device.type != "mps":
        root, info = torch.linalg.cholesky_ex(a)
        if not info.item() and torch.isfinite(root.diagonal()).all():
            return root.flip((0, 1))
        del root
    try:
        root = torch.linalg.cholesky(a.cpu().double() if device.type == "mps" else a.double())
    except torch.linalg.LinAlgError:
        raise Unusable("Could not factor the matrix of input statistics for text rounding. Retry with --rounding plain.") from None
    return root.float().flip((0, 1)).to(device)


def stored(x, minimum):
    """Round scales to the eight significant bits the runtime retains."""
    if x.device.type == "mps":
        bits = x.contiguous().view(torch.int32)
        x = ((bits + 0x7fff + ((bits >> 16) & 1)) & -65536).view(torch.float32)
    else:
        x = x.bfloat16().float()
    return x.clamp_min(minimum)


def try_scales(w, owed, root, scale, step=rule.STEP):
    """w and owed [matrices, columns, rows], scale [matrices, tries, rows]. Update a small panel column by column. Pass its errors to the remaining columns by one product."""
    count, n = w.shape[:2]
    left = owed[:, :, None].expand(count, n, *scale.shape[1:]).clone(memory_format=torch.contiguous_format)
    codes, error = torch.empty_like(left), torch.zeros_like(scale)
    lost = left.new_empty((count, min(n, step), *scale.shape[1:]))
    for a in range(0, n, step):
        z = min(a + step, n)
        for j in range(a, z):
            diagonal, x = root[:, j, j, None, None], w[:, j, None]
            q, d = codes[:, j], lost[:, j - a]
            torch.div(left[:, j], diagonal, out=q)
            q.neg_().add_(x).div_(scale).round_().clamp_(-8, 7)
            torch.mul(q, scale, out=d).sub_(x)
            error.add_((d * diagonal + left[:, j]).square())
            if j + 1 < z:
                left[:, j+1:z].addcmul_(d[:, None], root[:, j, j+1:z, None, None])
        if z < n:
            left[:, z:].flatten(2).baddbmm_(root[:, a:z, z:].mT, lost[:, :z-a].flatten(2))
    return codes, error


def best_of(w, owed, root, scales, step=rule.STEP):
    codes, cost = try_scales(w, owed, root, scales, step)
    least, at = cost.min(1, keepdim=True)
    best = codes.gather(2, at[:, None].expand(-1, w.shape[1], -1, -1)).squeeze(2)
    return best, scales.gather(1, at)[:, 0], least[:, 0]


def round_block(w, owed, root, inputs):
    wanted = (w - owed / root.diagonal(dim1=1, dim2=2)[:, :, None]).abs().amax(1, keepdim=True)
    tried = stored(wanted.clamp_min(float(LEAST)) / 7 * inputs.parts, inputs.minimum)
    codes, scale, least = best_of(w, owed, root, tried)
    goal = root.mT @ w - owed
    for _ in range(rule.FITS):
        seen = root.mT @ codes
        size = seen.square().sum(1)
        fitted = torch.where(size > 0, (seen * goal).sum(1) / size.clamp_min(float(LEAST)), scale)
        fitted = stored(fitted, inputs.minimum)
        other, error = try_scales(w, owed, root, fitted[:, None])
        better = error[:, 0] < least
        codes = torch.where(better[:, None], other[:, :, 0], codes)
        scale, least = torch.where(better, fitted, scale), torch.where(better, error[:, 0], least)
    return codes, scale


def whole_rows(w, inputs):
    """The diagonal chooses a clip. The full product decides among its three neighbours."""
    floor = float(LEAST_BLOCK_SCALE)
    plain = (w.abs().amax(2) / 7).clamp_min(floor)
    adjust = lambda x: stored(x, inputs.minimum) if inputs.half else x.clamp_min(floor)
    scales = adjust(plain[:, None] * inputs.clips)
    costs = []
    for scale in scales.unbind(1):
        d = (w / scale[..., None]).round_().clamp_(-8, 7)
        costs.append((d.mul_(scale[..., None]).sub_(w).square_() @ inputs.size[..., None]).squeeze(2))
    best = scales.gather(1, torch.stack(costs, 1).argmin(1, keepdim=True))
    tried = adjust(best * inputs.factors)
    codes, scale, _ = best_of(w.mT.contiguous(), torch.zeros_like(w.mT), inputs.root, tried, 32)
    return codes.mT.to(torch.int8), scale[..., None]


def search_rows(w, inputs):
    """Signed codes and scales in file order, for the rows of one matrix or of as many as `inputs` has sums for."""
    if w.dim() == 2:
        return tuple(x[0] for x in search_rows(w[None], inputs))
    block, root = inputs.block, inputs.root
    turned = lambda x, order: x.gather(2, order[:, None].expand(-1, x.shape[1], -1))
    w = turned(w, inputs.order)
    if not block:
        q, scales = whole_rows(w, inputs)
        return turned(q, inputs.order.argsort(1)), scales
    owed, codes = torch.zeros_like(w), torch.empty_like(w, dtype=torch.int8)
    scales = w.new_empty((*w.shape[:2], inputs.blocks.shape[1]))
    n, step = w.shape[2], rule.BATCH * block
    for a in range(0, n, step):
        z = min(a + step, n)
        lost = w.new_empty((*w.shape[:2], z - a))
        for i in range(a, z, block):
            here = slice(i, i + block)
            q, s = round_block(w[:, :, here].mT.contiguous(), owed[:, :, here].mT.contiguous(), root[:, here, here], inputs)
            codes[:, :, here], scales[:, :, i // block] = q.mT, s
            d = lost[:, :, i-a:i-a+block] = q.mT * s[..., None] - w[:, :, here]
            if i + block < z:
                owed[:, :, i+block:z].baddbmm_(d, root[:, here, i+block:z])
        if z < n:
            owed[:, :, z:].baddbmm_(lost, root[:, a:z, z:])
    return turned(codes, inputs.order.argsort(1)), turned(scales, inputs.blocks.argsort(1))


def round_rows(w, inputs):
    codes, scales = search_rows(w, inputs)
    x, q, s = (a.cpu().numpy() for a in (w, codes, scales))
    if w.dim() == 2:
        row_limits.protect(x, q, s, inputs)
    else:
        for matrix, rows, steps in zip(x, q, s):
            row_limits.protect(matrix, rows, steps, inputs)
    return torch.from_numpy(q).to(w.device), torch.from_numpy(s).to(w.device)


def packed(w, inputs, name, *, run=False):
    """Cross back to the file writer just once per run of rows, with two numbers a byte."""
    codes, scales = search_rows(w, inputs) if run else round_rows(w, inputs)
    codes = ((codes[..., ::2] & 15) | (codes[..., 1::2] << 4)).cpu().numpy().view("u1")
    return codes, row_limits.stored_scales(scales.cpu().numpy(), inputs, name)
