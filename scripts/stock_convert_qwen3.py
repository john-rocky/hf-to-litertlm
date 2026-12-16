"""Stock Qwen3-1.7B export with the converter’s compatibility settings.
int4 = blockwise-128 + OCTAV via recipe.json (the only non-default choice)."""
from bundle_types import export_bundle as export
export(
    model="src_models/qwen3-1.7b",
    output_dir="out/qwen3-1.7b-stock",
    quantization_recipe="qwen3_int4_block128_octav.json",
    prefill_lengths=[128],
    cache_length=4096,
    trust_remote_code=True,
)
print("STOCK_EXPORT_DONE")
