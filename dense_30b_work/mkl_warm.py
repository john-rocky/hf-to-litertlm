"""Warm up vector math on one thread before the first parallel PyTorch call."""
import torch

_n = torch.get_num_threads()
torch.set_num_threads(1)
for _d in (torch.float32, torch.float64):
    _x = torch.rand(5000, dtype=_d) * 0.5 + 0.25
    for _f in (torch.cos, torch.sin, torch.tan, torch.exp, torch.expm1, torch.log, torch.log1p, torch.log2, torch.log10, torch.tanh, torch.sigmoid,
               torch.erf, torch.erfc, torch.sqrt, torch.rsqrt, torch.acos, torch.asin, torch.atan, torch.sinh, torch.cosh):
        _f(_x)
    torch.pow(_x, 1.7)
    torch.softmax(_x, 0)
    torch.nn.functional.gelu(_x)
    torch.nn.functional.silu(_x)
torch.set_num_threads(_n)
