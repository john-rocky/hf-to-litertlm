"""The arithmetic of tune_steps.Matrix with each matrix read once or twice, not thirty times. PyTorch's compiler joins the operations into kernels of a CUDA card."""
from .optional_torch import torch

from .tune_steps import UNIT, learned


def whole(u):
    return torch.clamp(torch.floor((u.float() + UNIT // 2) / UNIT), -8, 7)



def weight(u, s, gain, block):
    return (whole(u).view(*s.shape, -1) * learned(s, gain, block)[..., None]).view(u.shape).to(torch.bfloat16)


def update(u, m, rows, cols, s, gain, first, second, grad, block, b, fix, rate, gain_rate):
    """Every number of Matrix.update, in the same order. The four last come as tensors, made once a step: a new one in each call would wait for the card."""
    g = (grad.float().view(*s.shape, -1) * learned(s, gain, block)[..., None]).view(u.shape)
    by_row = (g * whole(u)).sum(1)
    first.lerp_(by_row, .1)
    second.mul_(.99).add_(by_row.square() * .01)
    gain.sub_(gain_rate / b * first / ((second / fix).sqrt() + 1e-30))
    square = g.square()
    rows.lerp_(square.mean(1), .01)
    cols.lerp_(square.mean(0), .01)
    down = (rows / fix).clamp_min(1e-36).sqrt()
    across = (cols / rows.mean().clamp_min(1e-36)).clamp_min(1e-10).sqrt()
    mean = m.float() + .1 * (g - m.float())
    m.copy_(mean)
    move = (mean / (b * down[:, None]) / across[None]).clamp(-3, 3) * (rate * UNIT)
    u.copy_((u.float() - (move + torch.rand_like(move)).floor()).clamp(-8 * UNIT - 1023, 7 * UNIT + 1023))


def compiled(device):
    """Both as kernels, one a shape of matrix. None where the compiler cannot make them: the plain arithmetic then does the same work more slowly."""
    try:
        import triton  # noqa: F401
        torch._dynamo.config.recompile_limit = 64
        both = tuple(torch.compile(f, dynamic=False, fullgraph=True) for f in (weight, update))
        z = lambda *shape: torch.zeros(shape, device=device)
        u, s, one = z(8, 16).short(), z(8, 1) + 1, torch.ones((), device=device)
        both[1](u, z(8, 16).bfloat16(), z(8), z(16), s, z(8), z(8), z(8), z(8, 16).bfloat16(), 0, one, one, one, one)
        both[0](u, s, z(8), 0).cpu()
        return both
    except Exception as why:  # noqa: BLE001 - a missing part of the compiler can show as almost any error
        print(f"kernels   PyTorch's compiler makes none here ({type(why).__name__}). The training takes the plain arithmetic, which is slower", flush=True)
        return None
