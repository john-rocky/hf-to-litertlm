"""Verify the decode graph and hash the packed file and its decoder section."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

bundle, logs = map(Path, sys.argv[1:])
with (logs / "graph-ops.jsonl").open() as source:
    signature = json.loads(next(source))["signature"]
    operators = json.loads(next(source))["count"]
if signature != "decode" or operators.get("COMPOSITE:odml.qkv_norm_rope") != 30:
    raise SystemExit(f"Unexpected composite count for {signature}: {operators}")

with (logs / "fc.jsonl").open() as source:
    weights = [json.loads(line) for line in source]
shapes = Counter(tuple(w["shape"]) for w in weights)
if (len(weights), shapes[10240, 2816], shapes[9216, 2816], shapes[128, 2816]) != (151, 5, 0, 30):
    raise SystemExit(f"Unexpected decode FC shapes: {shapes}")
for weight in weights:
    dtype = "INT8" if weight["shape"] == [128, 2816] else "INT4"
    if weight["dtype"] != dtype:
        raise SystemExit(f"FC {weight['op']} has {weight['dtype']} weights, expected {dtype}")

with (logs / "structure.json").open() as source:
    sections = json.load(source)["sections"]
decoder, = (s for s in sections if s["type"] == "TFLiteModel")
tokenizer, = (s for s in sections if s["type"] == "HF_Tokenizer_Zlib")
if decoder["model_type"] != "tf_lite_prefill_decode" or not tokenizer["matches_reference"]:
    raise SystemExit("Unexpected decoder section or tokenizer content")
if decoder["min_int4_block_scale"] != 2**-14 or decoder["scale_buffers_below_floor"] != 0:
    raise SystemExit("Unexpected INT4 block scales")

offset, length = decoder["offset"], decoder["size"]
size = bundle.stat().st_size
if offset != 5603328 or length != 14228727328 or offset + length != size:
    raise SystemExit(f"Unexpected decoder extent: offset={offset} length={length} file_size={size}")
full_hash = hashlib.sha256()
decoder_hash = hashlib.sha256()
with bundle.open("rb") as source:
    full_hash.update(source.read(offset))
    for block in iter(lambda: source.read(64 << 20), b""):
        full_hash.update(block)
        decoder_hash.update(block)
digest = decoder_hash.hexdigest()
print(f"{bundle}\t{size}\t{full_hash.hexdigest()}\t{digest}")
if digest != "f5b95f5ff2b7def17fe0ac70833a4b942d3f06c85e6a2f6be7c66740a4a953e4":
    raise SystemExit("Decoder SHA-256 differs from the reference")
