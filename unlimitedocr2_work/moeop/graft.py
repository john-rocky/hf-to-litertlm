"""Fill the exported MoE slots with checkpoint weights shared across signatures."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from litert_quantizer import model_modifier as mm, qtyping
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize as nmm
from litert_quantizer.transformations import quantize_tensor as qt
from litert_quantizer.transformations import transformation_utils as tu
from litert_quantizer.utils import tfl_flatbuffer_utils as tfu

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def placeholder_sites(model):
    """Find each projection's tensor indices from its four-element marker."""
    sites = {}
    for si, sg in enumerate(model.subgraphs):
        for op in sg.operators:
            if tfu.get_custom_code(model.operatorCodes[op.opcodeIndex]) != "moe":
                continue
            if len(op.inputs) != 7:
                raise ValueError(f"Expected seven placeholder inputs in subgraph {si}")
            for slot in range(3):
                ti = int(op.inputs[3 + slot])
                data = tfu.get_tensor_data(sg.tensors[ti], model.buffers)
                if data is None or data.size != 4 or not np.all(data == data.reshape(-1)[0]):
                    raise ValueError(f"Expected a four-element marker for input {3 + slot} in subgraph {si}")
                value = float(data.reshape(-1)[0])
                layer = int(value // 1000)
                if abs(value - (1000 * layer + 10 * slot)) > 1e-3:
                    raise ValueError(f"Marker value {value} does not match slot {slot}")
                sites.setdefault((layer, slot), []).append((si, ti))
    return sites


def expert_quant_params(weights):
    """Use one symmetric int8 scale per output row and expert."""
    cfg = qtyping.TensorQuantizationConfig(
        num_bits=8, symmetric=True, granularity=qtyping.QuantGranularity.CHANNELWISE,
        dtype=qtyping.TensorDataType.INT, quantized_dimensions=(0, 1))
    op_info = qtyping.OpInfo(
        op=None, op_name=qtyping.TFLOperationName.CUSTOM_OP, subgraph_op_index=0,
        op_quant_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=cfg, compute_precision=qtyping.ComputePrecision.INTEGER))
    return nmm.get_tensor_quant_params(op_info, cfg, weights)


def graft(src, dst, floating=False):
    model = tfu.read_model(tfu.get_model_content(src))
    sites = placeholder_sites(model)
    expected = range(1, 2 if Path(src).name.startswith("probe") else 12)
    assert set(sites) == {(i, j) for i in expected for j in range(3)}
    checkpoint = Path(os.environ["MODEL"])
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    seen = set()
    with ExitStack() as stack:
        shards = {}

        def get(name):
            shard = weight_map[name]
            if shard not in shards:
                shards[shard] = stack.enter_context(safe_open(checkpoint / shard, framework="pt"))
            return shards[shard].get_tensor(name)

        for (layer, slot), uses in sorted(sites.items()):
            assert len(uses) == len({sg for sg, _ in uses}) == (1 if layer == 11 else 2)
            name = PROJECTIONS[slot]
            prefix = f"model.layers.{layer}.mlp.experts."
            w = torch.stack([get(f"{prefix}{e}.{name}.weight") for e in range(64)], 1)
            w = w.unsqueeze(2).contiguous().float().numpy()
            assert w.shape == ((1280, 64, 1, 896) if slot == 2 else (896, 64, 1, 1280))
            params = None if floating else expert_quant_params(w)
            origin, bids = {}, set()
            for si, ti in uses:
                sg = model.subgraphs[si]
                t = sg.tensors[ti]
                t.shape = list(w.shape)
                assert t.buffer not in seen
                bids.add(t.buffer)
                if floating:
                    model.buffers[t.buffer].data = w.reshape(-1).view(np.uint8)
                else:
                    qt.quantize_tensor(tu.TransformationInput(
                        tensor_id=ti, model=model, subgraph=sg, producer=-1, consumers=[],
                        quant_params=params, buffer_origin=origin))
            assert len(bids) == 1
            seen.update(bids)
            print(layer, name, w.shape, uses, bids, flush=True)
            del origin, w, params
    shards.clear()
    modifier = mm.ModelModifier(model)
    if not floating:
        model = modifier._update_quantized_moe_ops(model)
    modifier._serialize_model(model, mm._PackedBufferData(model), serialize_to_path=dst)
    print(dst, Path(dst).stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--float", action="store_true", dest="floating")
    kind.add_argument("--int8", action="store_false", dest="floating")
    parser.set_defaults(floating=False)
    args = parser.parse_args()
    graft(args.source, args.destination, args.floating)
