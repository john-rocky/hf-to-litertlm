"""Dense expert projections for the stock Granite MoE GPU export."""
from contextlib import contextmanager
from functools import wraps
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


@contextmanager
def granite_gpu_export():
    from litert_lm_builder import litertlm_builder as lm
    from litert_torch.backend.composite import StableHLOCompositeBuilder
    from litert_torch.generative.export_hf.core import export_lib
    from litert_torch.generative.export_hf.core.external_emb.exportable_module import (
        LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder as Decoder)
    from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeMoE

    load = export_lib.load_model

    def load_fused(model_path, export_config, *args, **kwargs):
        export_config.moe_exports_implementation = "eager"
        source = load(model_path, export_config, *args, **kwargs)
        for block in source.model.modules():
            if isinstance(block, GraniteMoeMoE):
                block.experts = GraniteGPUExperts(block.experts)
        return source

    mark_inputs = StableHLOCompositeBuilder.mark_inputs

    def mark_gpu_inputs(builder, *inputs):
        marked = mark_inputs(builder, *inputs)
        if builder.name in {"odml.cache_update", "odml.runtime_bmm"}:
            # Parameter 2 stays INT32 on the native composite boundary. Only
            # its zero-valued sum in the CPU decomposition needs a float.
            return (*marked[:2], marked[2].float(), *marked[3:])
        return marked

    decode = Decoder.forward

    @wraps(decode)
    def padded_decode(*args, **kwargs):
        output = decode(*args, **kwargs)
        # The phone sampler reads logits in groups of four channels.
        logits = output["logits"]
        padding = -logits.shape[-1] % 4
        if padding:
            tail = logits.new_full((*logits.shape[:-1], padding), -1e4)
            output["logits"] = torch.cat((logits, tail), dim=-1)
        return output

    add_model = lm.LitertLmFileBuilder.add_tflite_model

    def add_granite_model(builder, tflite_model_path, model_type, **kwargs):
        if model_type == lm.TfLiteModelType.PREFILL_DECODE:
            kwargs["prefer_activation_type"] = "fp32"
        return add_model(builder, tflite_model_path, model_type, **kwargs)

    with (patch.object(Decoder, "forward", padded_decode),
          patch.object(lm.LitertLmFileBuilder, "add_tflite_model", add_granite_model),
          patch.object(export_lib, "load_model", load_fused),
          patch.object(StableHLOCompositeBuilder, "mark_inputs", mark_gpu_inputs)):
        yield
