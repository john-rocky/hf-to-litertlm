"""Apply the public int8 fully connected recipe with MoE placeholders excluded."""

import json
from pathlib import Path
import sys

sys.path.insert(0, "original")
import quant_decoder as qd
from ai_edge_quantizer import quantizer

src, dst = sys.argv[1:]
recipe = qd.recipe("int8", 32) + [
    dict(regex=".*", operation="CUSTOM_OP", algorithm_key="no_quantize", op_config={})]
print(json.dumps(recipe), flush=True)
quantizer.Quantizer(src, recipe).quantize().export_model(dst, overwrite=True)
result = qd.census(dst)
assert set(result["signatures"]) == {"prefill_280", "decode"}
for key, sig in result["signatures"].items():
    print(key, sig["ops"], sig["fc_weights"])
    assert sig["ops"]["CUSTOM:moe"] == (10 if key == "prefill_280" else 11)
Path("decoder_census.json").write_text(json.dumps(result, indent=2))
