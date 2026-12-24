"""The recipes of the two files, for quant.py (whole graphs) and quant_layers.py (one tensor at a time).

w8      every FULLY_CONNECTED (lm_head too) int8, one min-max scale per output channel; token table int8 per token.
w4bN    every layer's FULLY_CONNECTED int4, one scale per N weights (float16 scales, floor 2^-14); lm_head and the
        token table stay int8 as in w8. OCTAV estimates the clipping range.
all4bN  the same layers, and lm_head and the token table in the same int4 blocks."""
import threading

import numpy as np
from quantizer_compat import AlgorithmName, recipe, uniform_quantize_tensor as uqt
from litert_quantizer.recipe import QuantGranularity, TFLOperationName as Op

LM_HEAD = r"(decode_logits_output|Linear_lm_head)"
TABLE = r"^(?!.*RopeTable)"  # every lookup but 0.9B's cos and sin, which stay float32
from policy_block import BLOCK  # noqa: E402
FLOORED = [0]
_orig, _lock = uqt.tensor_zp_scale_from_min_max, threading.Lock()


def _clamp(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs):
    zp, scale = _orig(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs)
    if num_bits == 4 and uqt.is_blockwise(granularity):
        with _lock:
            FLOORED[0] += int(np.count_nonzero(scale < 2**-14))
        scale = np.maximum(scale, np.float32(2**-14))
    return zp, scale


uqt.tensor_zp_scale_from_min_max = _clamp


def policy(form, algo="octav"):
    key = {"octav": AlgorithmName.OCTAV, "minmax": AlgorithmName.MIN_MAX_UNIFORM_QUANT}[algo]
    if form == "w8":
        rules = recipe.dynamic_wi8c_afp32(operation_name=Op.FULLY_CONNECTED)
    else:
        gran = {32: QuantGranularity.BLOCKWISE_32, 128: QuantGranularity.BLOCKWISE_128}[BLOCK[form]]
        rules = recipe._dynamic_wix_afp32(num_bits=4, granularity=gran, algorithm_key=key, operation_name=Op.FULLY_CONNECTED)
        if form.startswith("all4"):
            return rules + recipe._dynamic_wix_afp32(num_bits=4, granularity=gran, algorithm_key=key, regex=TABLE,
                                                     operation_name=Op.EMBEDDING_LOOKUP)
        rules = rules + recipe.dynamic_wi8c_afp32(regex=LM_HEAD, operation_name=Op.FULLY_CONNECTED)
    return rules + recipe.dynamic_wi8c_afp32(regex=TABLE, operation_name=Op.EMBEDDING_LOOKUP)
