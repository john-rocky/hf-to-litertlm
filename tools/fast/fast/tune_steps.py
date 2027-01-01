"""One product at a time. Save its input, reconstruct its weight, consume its gradient before returning upstream."""
from .optional_torch import torch

from .quantize import LEAST_BLOCK_SCALE

UNIT = 2048  # steps of the hidden numbers in one whole number


def stored(x):
    """Block scales round to eight significant bits, then go through the file's half precision."""
    x = x.clamp_min(LEAST_BLOCK_SCALE)
    if x.device.type == "mps":
        step = torch.exp2(torch.floor(torch.log2(x)) - 7)
        x = torch.round(x / step) * step
    else:
        x = x.bfloat16()
    return x.half().float()


def learned(s, gain, block):
    """The scales with the factor of their row, as the file holds them. A GPU raises a smaller one than the least, so none goes below it."""
    s = s * gain.exp()[:, None]
    return stored(s) if block else s.clamp_min(LEAST_BLOCK_SCALE)


class Matrix:
    """At rest signed bytes and scales. While it learns, each row has a factor for all its scales, and with `begin(original)` fixed point numbers
    take the place of the bytes. Layers that share it learn it together, from the sum of their gradients."""

    joined = products = None  # on a CUDA card the joined kernels of tune_joined, and 16 bits for the products

    def __init__(self, codes, scales, block, readers=1):
        self.block, self.readers = block, readers
        self.state = dict(codes=codes, scales=scales)
        self.move, self.waiting = None, []

    def begin(self, original=None, start=1.):
        state = self.state
        s = state["scales"]
        state.update((name, torch.zeros_like(s[:, 0])) for name in ("gain", "first", "second"))
        if original is None:
            return
        codes = state.pop("codes")
        residual = original.view(*s.shape, -1).div(s[..., None]).view_as(codes)
        residual.sub_(codes).clamp_(-.49, .49).mul_(start).add_(codes)
        u = residual.mul_(UNIT).round_().short()
        moment = torch.float16 if u.device.type == "mps" else torch.bfloat16
        state.update(u=u, m=torch.zeros_like(u, dtype=moment), rows=torch.zeros_like(s[:, 0]), cols=torch.zeros_like(u[0], dtype=torch.float32))

    def whole(self):
        if "codes" in self.state:
            return self.state["codes"]
        return self.state["u"].float().add_(UNIT // 2).div_(UNIT).floor_().clamp_(-8, 7)

    def scale(self):
        s = self.state["scales"]
        if "gain" not in self.state:
            return s
        return learned(s, self.state["gain"], self.block)

    def finish(self):
        self.state = dict(codes=self.whole().to(torch.int8), scales=self.scale())
        self.move = None

    def weight(self, dtype):
        if self.joined and "u" in self.state:
            s = self.state
            return self.joined[0](s["u"], s["scales"], s["gain"], self.block or 0).to(dtype)
        codes, scale = self.whole().float(), self.scale()
        codes.view(*scale.shape, -1).mul_(scale[..., None])
        return codes.to(dtype)

    def learn(self, part, update):
        """The gradients of all readers come before the numbers move."""
        self.waiting.append(part)
        if len(self.waiting) == self.readers:
            total, self.waiting = sum(self.waiting[1:], self.waiting[0]), []
            update(total)

    def turn(self, by_row):
        """Adam on the logarithm of each row's factor."""
        t, _, gain_rate, _ = self.move
        state = self.state
        a = state["first"].lerp_(by_row, .1)
        v = state["second"].mul_(.99).addcmul_(by_row, by_row, value=.01)
        state["gain"].addcdiv_(a, (v / (1 - .99**t)).sqrt_().add_(1e-30), value=-gain_rate / (1 - .9**t))

    def update(self, grad):
        """Straight-through slope, with a factored second moment for the whole numbers."""
        t, rate, _, numbers = self.move
        state = self.state
        if self.joined:
            self.joined[1](*(state[k] for k in ("u", "m", "rows", "cols", "scales", "gain", "first", "second")), grad, self.block or 0, *numbers)
            return
        scale = self.scale()
        grad = grad.float()
        grad.view(*scale.shape, -1).mul_(scale[..., None])
        self.turn((grad * self.whole()).sum(1))
        b, fix = 1 - .9**t, 1 - .99**t
        square = grad.square()
        rows = state["rows"].lerp_(square.mean(1), .01)
        cols = state["cols"].lerp_(square.mean(0), .01)
        del square
        down = (rows / fix).clamp_min_(1e-36).sqrt_()
        across = (cols / rows.mean().clamp_min(1e-36)).clamp_min_(1e-10).sqrt_()
        first = state["m"].float()
        if "size" in state:
            first.mul_(state["size"])
        first.lerp_(grad, .1)
        if state["m"].dtype == torch.float16:
            state["size"] = first.abs().amax().clamp_min(1e-30)
            state["m"].copy_(first / state["size"])
        else:
            state["m"].copy_(first)
        first.div_(b * down[:, None]).div_(across[None]).clamp_(-3, 3).mul_(rate * UNIT)
        # Stochastic rounding keeps moves below one unit unbiased.
        first.add_(torch.rand_like(first)).floor_()
        u = state["u"]
        u.copy_(first.neg_().add_(u).clamp_(-8 * UNIT - 1023, 7 * UNIT + 1023))


class Product(torch.autograd.Function if torch is not None else object):
    """The hidden stream keeps its 32 bits. On a CUDA card the products have 16, and so do the inputs that wait for the way back.
    A matrix whose whole numbers rest keeps its result instead: the slope of a row's factor is the sum of result times gradient."""

    @staticmethod
    def forward(ctx, x, matrix):
        ctx.matrix = matrix
        y = x.to(matrix.products or x.dtype)
        result = torch.nn.functional.linear(y, matrix.weight(y.dtype))
        if matrix.move:
            ctx.save_for_backward(y if "u" in matrix.state else result)
        return result.to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        matrix = ctx.matrix
        g = grad.to(matrix.products or grad.dtype)
        previous = (g @ matrix.weight(g.dtype)).to(grad.dtype)
        if matrix.move:
            kept, = ctx.saved_tensors
            if "u" in matrix.state:
                matrix.learn(g.flatten(0, -2).T @ kept.flatten(0, -2), matrix.update)
            else:
                matrix.learn((grad * kept).flatten(0, -2).sum(0), matrix.turn)
        return previous, None
