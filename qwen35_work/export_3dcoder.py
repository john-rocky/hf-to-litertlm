"""Run the v0200 low-memory exporter with independently quantizable Z, B and A."""
import os

import torch
from torch import nn


class SeparateProjections(nn.Module):
    """Keep the native block's single [z | b | a] activation input."""

    def __init__(self, fused):
        super().__init__()
        assert isinstance(fused, nn.Linear) and fused.bias is None
        assert tuple(fused.weight.shape) == (4160, 2560)
        # Contiguous, disjoint row ranges in the upstream fused matrix. Use
        # separate Linear scopes so the recipe can exclude exactly B and A.
        rows = fused.weight.detach().split((4096, 32, 32), dim=0)
        for name, weight in zip(("in_proj_z", "in_proj_b", "in_proj_a"), rows, strict=True):
            layer = nn.Linear(2560, len(weight), bias=False, device="meta")
            layer.weight = nn.Parameter(weight, requires_grad=False)
            setattr(self, name, layer)

    def forward(self, x):
        return torch.cat((self.in_proj_z(x), self.in_proj_b(x), self.in_proj_a(x)), dim=-1)


def main():
    assert os.environ["PYTHONHASHSEED"] == "0"
    import export_hf_lowmem
    from litert_torch.generative.export_hf.model_ext.qwen3_5 import exportable_module as em
    from litert_torch.generative.export_hf.model_ext.qwen3_5 import patch as qp

    upstream = qp.apply_qwen3_5_model_patches

    def apply(model, *args, **kwargs):
        changes = upstream(model, *args, **kwargs)
        modules = [m for m in model.modules() if getattr(m, "in_proj_zba", None) is not None]
        if len(modules) != 24:
            raise RuntimeError(f"expected 24 native ZBA projections, found {len(modules)}")
        for m in modules:
            m.in_proj_zba = SeparateProjections(m.in_proj_zba)
        export_hf_lowmem._emit({"ev": "separate_zba", "layers": len(modules)})
        return changes

    # The low-memory helper patches the export after this hook is installed.
    qp.apply_qwen3_5_model_patches = apply
    em.qwen3_5_patch.apply_qwen3_5_model_patches = apply
    export_hf_lowmem.main(native_quantizer=True)


if __name__ == "__main__":
    main()
