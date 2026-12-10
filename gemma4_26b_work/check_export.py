"""Check that the export patched exactly the full-attention layers."""
import json
import re
import sys

with open(sys.argv[1]) as source:
    config = json.load(source)
layers = config.get("text_config", config)["layer_types"]
expected = [i for i, kind in enumerate(layers) if kind == "full_attention"]

found = []
installed = False
with open(sys.argv[2], errors="replace") as log:
    for line in log:
        if " KVEQV_PATCHED " in line:
            installed = True
        match = re.search(r" KVEQV (\d+) q ", line)
        if match:
            found.append(int(match[1]))
            print(line.rstrip())

if not installed or len(expected) != 5 or sorted(found) != expected:
    raise SystemExit(f"KVEQV_PATCHED={installed}, patched layers {found}, expected {expected}")
