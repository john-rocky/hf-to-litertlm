"""Compare the Hub repository's run_dexter.py, on the rebuilt files, with the author's policy on the 12 screenshots.

    python check_cpu.py PACKAGE_FOLDER      (run in the work folder, which holds oracle/)

A screenshot passes when the point is at most 2 px from the reference, the action and the status are the same, and every
logit is within 0.01.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import run_dexter as dex  # noqa: E402

runner, passed = dex.Runner(), 0
for path in sorted(Path("oracle").glob("??.npz")):
    info = path.with_suffix(".json")
    args = dex.parser().parse_args(["--screenshot", str(path.with_suffix(".jpg")), "--history", str(info),
                                    "--instruction", json.loads(info.read_text())["instruction"]])
    out = runner.predict(args)
    with np.load(path) as ref:
        px = float(np.linalg.norm(out["xy"].astype(np.float64) - ref["xy"]))
        logit = max(float(np.abs(out[k] - ref[k]).max()) for k in ("gesture", "status"))
        same = all(out[k].argmax() == ref[k].argmax() for k in ("gesture", "status"))
    ok = px <= 2 and logit <= 0.01 and same
    passed += ok
    print(f"{path.stem} {px:.4f} px, logits {logit:.5f}, labels {'equal' if same else 'DIFFERENT'}: {'PASS' if ok else 'FAIL'}", flush=True)
print(f"{passed}/12 passed")
sys.exit(passed != 12)
