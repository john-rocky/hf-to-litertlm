"""Shared LiteRT quantization recipes."""
from contextlib import contextmanager
import hashlib
import json


def named_recipe_sha256(name):
    """Hash the canonical JSON of a recipe resolved in this environment."""
    from litert_quantizer import recipe as recipe_lib

    canon = json.dumps(getattr(recipe_lib, name)(), sort_keys=True, default=str)
    return hashlib.sha256(canon.encode()).hexdigest()


def fp16_recipe():
    """Store weights as float16 for every supported op and compute in float."""
    from litert_quantizer import qtyping, recipe_manager
    from litert_quantizer.algorithm_manager import AlgorithmName

    manager = recipe_manager.RecipeManager()
    manager.add_quantization_config(
        regex=".*",
        operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=qtyping.TensorQuantizationConfig(
                num_bits=16, dtype=qtyping.TensorDataType.FLOAT),
            compute_precision=qtyping.ComputePrecision.FLOAT,
        ),
        algorithm_key=AlgorithmName.FLOAT_CASTING,
    )
    return manager.get_quantization_recipe()


@contextmanager
def legacy_quantization():
    """Restrict wildcard recipes to the ops and OCTAV noise term used in 0.9."""
    from unittest.mock import patch
    from litert_quantizer import default_policy, qtyping
    from litert_quantizer.algorithms.uniform_quantize import octav

    guess = octav._guess_clipping_with_octav

    def clip(x, bits, *args, **kwargs):
        # This flag in the clipping estimator alone selects 2**(bits-1)
        # steps (1/768 at symmetric int4). Leave the actual codebook alone.
        if bits in (4, 8):
            kwargs["mid_riser"] = True
        return guess(x, bits, *args, **kwargs)

    # RecipeManager checks the registered policy when resolving "*" for
    # each op. In 0.12 CUSTOM_OP is the new "moe" materializer.
    with (patch.dict(default_policy.DEFAULT_CONFIG_CHECK_POLICY, {qtyping.TFLOperationName.CUSTOM_OP: []}),
          patch.object(octav, "_guess_clipping_with_octav", clip)):
        yield


def quantize_vision_int8(src, dst):
    """Apply the same dynamic policy to separately exported vision graphs."""
    from litert_quantizer import quantizer, recipe

    with legacy_quantization():
        quantizer.Quantizer(src, recipe.dynamic_wi8_afp32()).quantize().export_model(dst)
