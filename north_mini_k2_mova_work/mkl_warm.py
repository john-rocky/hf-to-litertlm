"""mkl_warm.py: import this right after torch, before any other torch call, on a CPU without AVX2 (seen on a Xeon E5-2620 v2).

Why: when the first vector-maths call of a process (cos, sin, exp, ...) runs on several threads at once, MKL sometimes picks its AVX-512 kernel
(mkl_vml_kernel_sCos_Z0, sExp_Z0) and the process dies with an illegal instruction. Measured there with torch 2.15.0+cpu,
one fresh process per trial: first call on 12 threads, 36 of 300 died; one small call on one thread before it, 0 of 1,200 died
(cos, sin, exp). MKL_ENABLE_INSTRUCTIONS=AVX does not help (it died too). A fork or a new process needs the import again.
"""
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
