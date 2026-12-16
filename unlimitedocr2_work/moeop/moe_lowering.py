"""Lower the PyTorch placeholder op to a LiteRT moe custom op."""

from flatbuffers import flexbuffers
from litert_converter.mlir import ir
from litert_torch.backend import lowerings
from litert_torch.backend.lowerings import utils as lowering_utils
import torch


def moe_custom_options(num_experts, num_active, model_dim, hidden_dim, weight_type):
    return bytes(flexbuffers.Dumps({
        "num_experts": int(num_experts), "num_active_experts": int(num_active), "model_dim": int(model_dim),
        "hidden_dim": int(hidden_dim), "activation": "silu", "weight_type": weight_type,
        "renormalized_top_weights": True}))


@torch.library.custom_op("kimi::moe_silu", mutates_args=())
def moe_silu(src: torch.Tensor, top_w: torch.Tensor, top_i: torch.Tensor, w_gate: torch.Tensor,
             w_ff1: torch.Tensor, w_lin: torch.Tensor, per_expert_scale: torch.Tensor, num_experts: int,
             num_active: int, model_dim: int, hidden_dim: int) -> torch.Tensor:
    # Export supplies placeholders. The graft supplies the expert weights after conversion.
    return torch.zeros_like(src)


@moe_silu.register_fake
def _moe_silu_fake(src, top_w, top_i, w_gate, w_ff1, w_lin, per_expert_scale, num_experts, num_active,
                   model_dim, hidden_dim):
    return torch.empty_like(src)


@lowerings.lower(torch.ops.kimi.moe_silu)
def _moe_silu_lower(lctx, src, top_w, top_i, w_gate, w_ff1, w_lin, per_expert_scale, num_experts, num_active,
                    model_dim, hidden_dim):
    opts = moe_custom_options(num_experts, num_active, model_dim, hidden_dim, "fp32")
    op = ir.Operation.create(
        "tfl.custom", results=lowering_utils.node_meta_to_ir_types(lctx.node),
        operands=[src, top_w, top_i, w_gate, w_ff1, w_lin, per_expert_scale],
        attributes={"custom_code": ir.StringAttr.get("moe"),
                    "custom_option": ir.Attribute.parse(f'#tfl<const_bytes: "0x{opts.hex()}">')})
    return op.results[0]
