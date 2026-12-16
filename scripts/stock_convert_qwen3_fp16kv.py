from bundle_types import export_bundle as export
export(model="src_models/qwen3-1.7b", output_dir="out/qwen3-1.7b-fp16kv-c8k",
       quantization_recipe="qwen3_int4_block32_octav.json",
       prefill_lengths=[128], cache_length=8192, trust_remote_code=True)
print("STOCK_EXPORT_DONE")
