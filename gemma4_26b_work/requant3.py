"""Requantize the float decoder. R8 uses blockwise INT4 with FLOAT16 scales
and a channelwise INT8 override for the router projections.
"""
import argparse
import atexit
from collections import Counter
import json
import mmap
from pathlib import Path

import numpy as np
from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uniform
from litert_quantizer.transformations import quantize_tensor, transformation_utils
from litert_quantizer.transformations.quantize_tensor import qtyping, _get_multi_axis_block_shape
from litert_torch.generative.export_hf.core import quantization

totals = Counter(floor_calls=0, floor_raised=0, multi_axis_tensors=0, multi_axis_values=0,
                 quantized_files=0)
floor = np.float32(2**-14)


stock_scale = uniform.tensor_zp_scale_from_min_max


def floored(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs):
    zp, scale = stock_scale(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs)
    if num_bits == 4 and uniform.is_blockwise(granularity):
        if not symmetric:
            raise ValueError('Asymmetric blockwise int4 outside scale floor implementation')
        low = scale < floor
        raised = int(np.count_nonzero(low))
        totals['floor_calls'] += 1
        totals['floor_raised'] += raised
        if raised:
            scale = np.maximum(scale, floor)
    return zp, scale


uniform.tensor_zp_scale_from_min_max = floored


def _perform_multi_axis_quantization(
    transformation_input: transformation_utils.TransformationInput,
) -> qtyping.QuantizationParametersT:
  """Perform multi-axis quantization and fill the quantization parameters.

  Multi-axis quantization is stored as `BlockwiseQuantization` with a
  `block_shape` that gives the block extent along every dimension.

  Args:
    transformation_input: Input structure that contains all information needed
      for the transformation.

  Returns:
    The quantization parameters.
  """
  quant_params = transformation_input.quant_params
  assert isinstance(quant_params, qtyping.UniformQuantParams)
  assert quant_params.quantized_dimensions is not None
  tensor = transformation_input.subgraph.tensors[transformation_input.tensor_id]
  tensor_shape = [int(dim) for dim in tensor.shape]
  block_shape = _get_multi_axis_block_shape(
      tensor_shape, quant_params.quantized_dimensions, quant_params.block_size
  )
  scale = quant_params.scale.astype(np.float32)
  expected_scale_shape = tuple(
      (dim + block - 1) // block
      for dim, block in zip(tensor_shape, block_shape)
  )
  if scale.shape != expected_scale_shape:
    raise ValueError(
        f"Scale shape {scale.shape} of tensor {tensor.name.decode()} does not"
        f" match the expected shape {expected_scale_shape} for block_shape"
        f" {block_shape}."
    )

  half = scale.astype(np.float16)
  if not np.array_equal(half.astype(np.float32), scale):
    raise ValueError(f"FLOAT16 round trip failed for {tensor.name.decode()}_scales")
  totals["multi_axis_tensors"] += 1
  totals["multi_axis_values"] += int(half.size)

  flatbuffer_quantization = qtyping.QuantizationParametersT()
  flatbuffer_quantization.detailsType = (
      qtyping.QuantizationDetails.BlockwiseQuantization
  )
  blockwise_details = qtyping.BlockwiseQuantizationT()
  blockwise_details.scales = transformation_utils.add_new_constant_tensor(
      tensor.name + b"_scales",
      half,
      qtyping.TensorType.FLOAT16,
      transformation_input.subgraph,
      transformation_input.model,
  )
  # Multi-axis quantization only supports symmetric quantization where zero
  # points are 0, so this points to -1 (no separate zero-point tensor).
  blockwise_details.zeroPoints = -1
  blockwise_details.blockShape = block_shape
  # Also set `block_size` for readers that ignore `block_shape`. It can only
  # express blocks that run along the last dimension.
  blockwise_details.blockSize = (
      block_shape[-1] if all(block == 1 for block in block_shape[:-1]) else 0
  )
  flatbuffer_quantization.details = blockwise_details
  return flatbuffer_quantization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--form", required=True, choices=("F", "G", "H", "I", "R8"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    atexit.register(lambda: print("PATCH_TOTALS", json.dumps(totals, sort_keys=True), flush=True))
    quantize_tensor._perform_multi_axis_quantization = _perform_multi_axis_quantization
    recipe = quantization._LOCAL_QUANTIZATION_RECIPES["dynamic_wi4b32_moe_afp32"]()
    if args.form == "G":
        custom, = (entry for entry in recipe
                   if entry["operation"] == quantization.recipe_lib.TFLOperationName.CUSTOM_OP)
        weight = custom["op_config"]["weight_tensor_config"]
        assert weight["granularity"] == quantization.qtyping.QuantGranularity.BLOCKWISE_32
        weight["granularity"] = quantization.qtyping.QuantGranularity.BLOCKWISE_64
    if args.form in ("H", "I"):
        b64 = quantization.qtyping.QuantGranularity.BLOCKWISE_64
        b128 = quantization.qtyping.QuantGranularity.BLOCKWISE_128
        assert len(recipe) == 2, recipe
        for entry in recipe:
            weight = entry["op_config"]["weight_tensor_config"]
            assert weight["granularity"] == quantization.qtyping.QuantGranularity.BLOCKWISE_32
            experts = entry["operation"] == quantization.recipe_lib.TFLOperationName.CUSTOM_OP
            weight["granularity"] = b128 if (args.form == "I" and not experts) else b64
        if args.form == "I":
            # A later entry that matches wins. The shared MLP's down_proj has input width 2112 = 64 x 33, so it stays
            # at 64; a regex that matched nothing would leave it at 128 and the quantizer would stop on it.
            default, = (entry for entry in recipe if entry["operation"] == "*")
            down = json.loads(json.dumps(default))
            down["regex"] = r"FusedGemma4TextMLP_mlp/torch\.nn\.modules\.linear\.Linear_down_proj"
            down["operation"] = quantization.recipe_lib.TFLOperationName.FULLY_CONNECTED
            down["op_config"]["weight_tensor_config"]["granularity"] = b64
            recipe.append(down)
    if args.form == "R8":
        # A later entry that matches wins (as form I's down_proj entry). Only the router's FC weight is matched.
        default, = (entry for entry in recipe if entry["operation"] == "*")
        router = json.loads(json.dumps(default))
        router["regex"] = r"Gemma4TextRouter_router/torch\.nn\.modules\.linear\.Linear_proj"
        router["operation"] = quantization.recipe_lib.TFLOperationName.FULLY_CONNECTED
        weight = router["op_config"]["weight_tensor_config"]
        weight["num_bits"] = 8
        weight["granularity"] = quantization.qtyping.QuantGranularity.CHANNELWISE
        recipe.append(router)
    print("RECIPE", json.dumps(recipe, default=str), flush=True)
    with args.source.open("rb") as src:
        mapping = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ)
    qt = quantization.quantizer_lib.Quantizer(memoryview(mapping))
    qt.load_quantization_recipe(recipe)
    qt.quantize(serialize_to_path=str(args.output))
    totals["quantized_files"] += 1


if __name__ == "__main__":
    main()
