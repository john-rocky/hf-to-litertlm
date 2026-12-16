"""Dense expert projections for the stock Granite MoE GPU export."""
from contextlib import contextmanager
import os
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


class GraniteGPUExperts(nn.Module):
    def __init__(self, experts):
        super().__init__()
        num_experts, hidden, intermediate = experts.down_proj.shape
        self.num_experts = num_experts
        self.act_fn = experts.act_fn
        self.gate_up = nn.Parameter(experts.gate_up_proj.detach().reshape(-1, hidden), requires_grad=False)
        self.down = nn.Parameter(experts.down_proj.detach().permute(1, 0, 2).reshape(
            hidden, num_experts * intermediate), requires_grad=False)
        self.register_buffer("expert_ids", torch.arange(num_experts, dtype=torch.float32).view(1, -1, 1))

    def forward(self, hidden_states, indices, weights):
        # TOPK_V2 produces int32. Keep its selected IDs (including its tie
        # decisions). For integral IDs, max(1 - |i - e|, 0) is the indicator.
        ids = indices.int().float().unsqueeze(1)
        selected = (1 - (ids - self.expert_ids).abs()).relu()
        mix = (selected * weights.unsqueeze(1)).sum(dim=-1, keepdim=True)
        tokens = hidden_states.shape[0]
        gate_up = F.linear(hidden_states, self.gate_up).reshape(tokens, self.num_experts, -1)
        gate, up = gate_up.chunk(2, dim=-1)
        activated = self.act_fn(gate) * up * mix
        return F.linear(activated.reshape(tokens, -1), self.down)


EXACT_TOPK_ENV = "HF2L_GRANITE_EXACT_TOPK"


@contextmanager
def granite_gpu_export(exact_topk=None):
    """Patch the stock export for the Granite GPU route.

    By default the decoder keeps the native TOPK_V2 indices, as the device-tested
    file did. exact_topk=True (or HF2L_GRANITE_EXACT_TOPK=1 when it is None)
    instead inlines granite_topk.SourceTopK after each router TOPK_V2, so expert
    choices on tied router scores equal torch.topk's. That replay adds about
    2,500 operators per router.
    """
    if exact_topk is None:
        exact_topk = os.environ.get(EXACT_TOPK_ENV) == "1"
    from bundle_types import is_llm_decoder
    from litert_lm_builder import litertlm_builder as lm
    from litert_torch.generative.export_hf.core import export_lib
    from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeMoE

    load = export_lib.load_model

    def load_fused(model_path, export_config, *args, **kwargs):
        export_config.moe_exports_implementation = "eager"
        source = load(model_path, export_config, *args, **kwargs)
        for block in source.model.modules():
            if isinstance(block, GraniteMoeMoE):
                block.experts = GraniteGPUExperts(block.experts)
        return source

    add_model = lm.LitertLmFileBuilder.add_tflite_model

    def add_granite_model(builder, tflite_model_path, model_type, **kwargs):
        if is_llm_decoder(model_type):
            if exact_topk:
                from pathlib import Path
                from granite_topk import rewrite_router_indices

                routed = Path(tflite_model_path).with_suffix(".routed.tflite")
                rewrite_router_indices(tflite_model_path, routed)
                tflite_model_path = str(routed)
            kwargs["prefer_activation_type"] = "fp32"
        return add_model(builder, tflite_model_path, model_type, **kwargs)

    with (patch.object(lm.LitertLmFileBuilder, "add_tflite_model", add_granite_model),
          patch.object(export_lib, "load_model", load_fused)):
        yield
