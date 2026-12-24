"""quant.py FLOAT.tflite OUT.tflite w8|w4b32|w4b128 [octav|minmax]: a whole float graph through the library (policy.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy import FLOORED, policy  # noqa: E402
from quantizer_compat import Quantizer  # noqa: E402

src, dst, form = sys.argv[1:4]
rules = policy(form, (sys.argv[4:] or ["octav"])[0])
print(form, rules, flush=True)
Path(dst).unlink(missing_ok=True)
Quantizer(src, rules).quantize(serialize_to_path=dst)
print("QUANTIZED", dst, Path(dst).stat().st_size, "floored block scales", FLOORED[0])
