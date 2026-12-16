"""Quantization shared by the converter and standalone reproduction scripts."""
from contextlib import nullcontext
from importlib import import_module

try:
    from litert_quantizer import algorithm_manager, qtyping, quantizer, recipe, recipe_manager
except ModuleNotFoundError as exc:
    if exc.name != "litert_quantizer":
        raise
    from ai_edge_quantizer import algorithm_manager, qtyping, quantizer, recipe, recipe_manager

    legacy = True
    legacy_quantization = nullcontext
else:
    legacy = False
    if __package__:
        from .quant_recipes import legacy_quantization
    else:
        from quant_recipes import legacy_quantization

AlgorithmName = algorithm_manager.AlgorithmName


def quantizer_module(name):
    """Load a low-level module belonging to the selected quantizer."""
    return import_module(f".{name}", quantizer.__package__)


# Scale patches must reach the same module object as the selected exporter.
uniform_quantize_tensor = quantizer_module("algorithms.uniform_quantize.uniform_quantize_tensor")


def fp16_recipe():
    """Store weights as float16 for every supported op and compute in float."""
    if not legacy:
        if __package__:
            from .quant_recipes import fp16_recipe as current_recipe
        else:
            from quant_recipes import fp16_recipe as current_recipe
        return current_recipe()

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


class Quantizer(quantizer.Quantizer):
    """Resolve wildcard ops and OCTAV bounds under the original policy."""

    def quantize(self, *args, **kwargs):
        with legacy_quantization():
            return super().quantize(*args, **kwargs)


def quantize_dynamic_int8(src, dst, *, overwrite=False):
    qt = Quantizer(src, recipe.dynamic_wi8_afp32())
    qt.quantize().export_model(dst, overwrite=overwrite)


def export_bundle(**options):
    """Use the original export signature in historical reproduction environments."""
    if legacy:
        from litert_torch.generative.export_hf.export import export
    else:
        from bundle_types import export_bundle as export
    return export(**options)


def recovery_modules():
    return (import_module(".algorithms.uniform_quantize.dequantized_weight_recovery", quantizer.__package__),
            import_module(".algorithms.utils.common_utils", quantizer.__package__))


def checkout_export():
    """Import export_hf from the pinned family checkout (115a136) or the wheel.

    The checkout imports the old package in translate_recipe and export_lib
    even for a float export. Limit the alias to those imports. The imported
    modules retain their references to the selected quantizer and recipes.
    """
    import sys

    alias = "ai_edge_quantizer"
    temporary = not legacy and alias not in sys.modules
    if temporary:
        sys.modules[alias] = sys.modules[quantizer.__package__]
    try:
        from litert_torch.generative.export_hf.export import export
        return export
    finally:
        if temporary:
            del sys.modules[alias]
