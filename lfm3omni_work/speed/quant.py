"""Use the published all-INT8 rule on fused scopes without making a heap copy of the FP32 graph."""
import json
import mmap
from pathlib import Path

from litert_quantizer import quantizer, recipe

from audit import verify

report = json.loads(Path("records/C-float.json").read_text())
verify(report, "C", "float")
rules = recipe.dynamic_wi8_afp32()
print("dynamic_wi8_afp32", rules)
print("All FC scopes including fused projections and vocabulary head", len(report["weights"]))
out = Path("C/model.tflite")
with Path("C/float/model.tflite").open("rb") as source:
    mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY)
    converter = quantizer.Quantizer(mapping, rules)
    converter.quantize(serialize_to_path=str(out), enable_progress_bar=False, enable_progress_report=False)
print(out, out.stat().st_size)
Path("C/recipe.json").write_text(json.dumps(dict(recipe="dynamic_wi8_afp32", rules=str(rules)), indent=2))
