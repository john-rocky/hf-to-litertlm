"""Check actual op selection and clipping, independent of recipe serialization."""
import sys
from pathlib import Path

import numpy as np
from litert_quantizer import qtyping, recipe, recipe_manager
from litert_quantizer.algorithm_manager import AlgorithmName
from litert_quantizer.algorithms.uniform_quantize import octav

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quant_recipes import legacy_quantization


def test_dynamic_wildcards_skip_moe():
    op = qtyping.TFLOperationName
    for make in (recipe.dynamic_wi8_afp32, recipe.dynamic_wi4_afp32, recipe.dynamic_wi4b32_afp32):
        manager = recipe_manager.RecipeManager()
        manager.load_quantization_recipe(make())
        before = manager.get_quantization_configs(op.CUSTOM_OP, "moe")
        with legacy_quantization():
            assert manager.get_quantization_configs(op.CUSTOM_OP, "moe")[0] == AlgorithmName.NO_QUANTIZE
            assert manager.get_quantization_configs(op.FULLY_CONNECTED, "fc")[0] == AlgorithmName.MIN_MAX_UNIFORM_QUANT
        assert manager.get_quantization_configs(op.CUSTOM_OP, "moe") == before


def test_octav_int4_clipping_step():
    # One outlier and 31 in-range samples at the initial bound of 1.
    x = np.array([[2.] + [0.5] * 31], dtype=np.float32)
    original = octav._guess_clipping_with_octav
    with legacy_quantization():
        clip = octav._guess_clipping_with_octav(x, 4, 1, max_iterations=1, exponent_divisor=3., mid_riser=False)
        np.testing.assert_allclose(clip, [[2 / (1 + 31 / 768)]], rtol=1e-6)
    assert octav._guess_clipping_with_octav is original
