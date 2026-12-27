"""The command line of litert-torch, with a floor under the scales of 4-bit weights.

A block of 32 weights that are all zero, or nearly, would get a 16-bit scale of 0, or one below 2^-14, the smallest normal number of that
kind. Here the scale of such a block is at least 2^-14, and the weights are rounded with the scale as it is after that. Weights of 8 bits pass unchanged."""
import numpy as np
from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as quantize
from litert_torch.cli import main

LEAST = np.float32(2.0**-14)
scale_of = quantize.tensor_zp_scale_from_min_max


def floored(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs):
    zero_point, scale = scale_of(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs)
    if num_bits == 4 and quantize.is_blockwise(granularity):
        if not symmetric:
            raise ValueError("4-bit weights with a zero point are not made for this floor")
        scale = np.maximum(scale, LEAST).astype(scale.dtype)
    return zero_point, scale


quantize.tensor_zp_scale_from_min_max = floored
main()
