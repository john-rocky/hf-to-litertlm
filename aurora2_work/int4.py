"""Dynamic int4 fully connected projections for Aurora2's top-one routed experts."""
import mmap
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class FusedExperts(nn.Module):
    """Stack expert rows for gate/up and concatenate down projections by column."""
    def __init__(self, w13, w2):
        super().__init__()
        self.count, hidden, intermediate = w2.shape
        self.gate_up = nn.Linear(hidden, self.count * 2 * intermediate, bias=False, device="meta")
        self.down = nn.Linear(self.count * intermediate, hidden, bias=False, device="meta")
        self.gate_up.weight = nn.Parameter(w13.reshape(-1, hidden), requires_grad=False)
        self.down.weight = nn.Parameter(w2.transpose(0, 1).reshape(hidden, -1), requires_grad=False)

    def forward(self, x, weights, ids):
        gate, up = self.gate_up(x).reshape(x.shape[0], self.count, -1).chunk(2, dim=-1)
        # Integer iota equality lowers to a BOOL ONE_HOT. Expert IDs are exact in float32.
        selected = ids.float() == torch.arange(self.count, dtype=torch.float32, device=x.device)
        values = (F.silu(gate) * up) * selected.unsqueeze(-1)
        return self.down(values.flatten(1)) * weights


def prepare_int4(model):
    model.reset_history_on_start = True
    for block in model.blocks:
        block.fused_experts = FusedExperts(block.w13.weight, block.w2.weight)
        del block.w13, block.w2


def check_expert_fcs(path, cfg):
    """Both live expert projections must use native blockwise INT4 in each block."""
    from ai_edge_litert import schema_py_generated as fb

    e, h, d = (cfg[k] for k in ("num_experts", "d_model", "ffn_dim"))
    expected_shapes = {(e * 2 * d, h), (h, e * d)}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = fb.Model.GetRootAs(data)
        counts = {}
        for i in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(i)
            graph = model.Subgraphs(sig.SubgraphIndex())
            seen = Counter()
            for j in range(graph.OperatorsLength()):
                op = graph.Operators(j)
                code = model.OperatorCodes(op.OpcodeIndex())
                if max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) != fb.BuiltinOperator.FULLY_CONNECTED:
                    continue
                w = graph.Tensors(op.Inputs(1))
                shape = tuple(w.ShapeAsNumpy())
                if shape not in expected_shapes:
                    continue
                q = w.Quantization()
                if (w.Type() != fb.TensorType.INT4 or not q
                        or q.DetailsType() != fb.QuantizationDetails.BlockwiseQuantization):
                    raise ValueError(f"expected blockwise INT4 expert weight: {w.Name()!r} {shape}")
                details = fb.BlockwiseQuantization()
                details.Init(q.Details().Bytes, q.Details().Pos)
                scales = graph.Tensors(details.Scales())
                codes = model.Buffers(w.Buffer())
                scale_data = model.Buffers(scales.Buffer())
                rows, cols = shape
                if (details.BlockSize() != 32 or scales.Type() != fb.TensorType.FLOAT16
                        or tuple(scales.ShapeAsNumpy()) != (rows, cols // 32)
                        or (codes.DataLength() or codes.Size()) != rows * cols // 2
                        or (scale_data.DataLength() or scale_data.Size()) != rows * cols // 16
                        or graph.Tensors(op.Inputs(0)).Type() != fb.TensorType.FLOAT32
                        or graph.Tensors(op.Outputs(0)).Type() != fb.TensorType.FLOAT32):
                    raise ValueError(f"missing constant INT4 block-32 expert parameters: {w.Name()!r}")
                seen[shape] += 1
            counts[sig.SignatureKey().decode()] = seen
        for name, n in (("decode", cfg["n_layers"]), ("prefill_4", cfg["n_layers"] - 1)):
            if counts.get(name) != {shape: n for shape in expected_shapes}:
                raise ValueError(f"{name}: unexpected expert FC counts {counts.get(name)}")


def expert_quantizer(path, *, qat_embedding):
    from litert_quantizer import qtyping, quantizer

    recipe = Path(__file__).resolve().parents[1] / "recipes/aurora2_int4_experts.json"
    qt = quantizer.Quantizer(path)
    qt.load_quantization_recipe(str(recipe))
    if qat_embedding:
        # LittleBit stores six independently scaled groups in each 192-wide token row.
        qt.add_dynamic_config(".*", qtyping.TFLOperationName.EMBEDDING_LOOKUP, 4,
                              qtyping.QuantGranularity.BLOCKWISE_32)
    return qt


def quantize_experts(path, output, cfg, *, qat_embedding=False):
    from convert import install_int4_scale_floor
    from quant_recipes import legacy_quantization

    report = {"decisions": {}}
    install_int4_scale_floor(report)
    qt = expert_quantizer(path, qat_embedding=qat_embedding)
    with legacy_quantization():
        qt.quantize(serialize_to_path=str(output))
    check_expert_fcs(output, cfg)
    return report["decisions"]["int4_scale_floor"]
