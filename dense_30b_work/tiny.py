"""Write a three-layer random checkpoint. Use build.sh with TINY=1."""
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

os.environ["TINY_MODEL"] = "1"
from common import LAYER, MODELS, REST, family, shapes  # noqa: E402

name, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
m = MODELS[name]
dst.mkdir(parents=True)
for p in src.iterdir():
    if p.is_file():
        shutil.copyfile(p, dst / p.name)
cfg = json.loads((src / "config.json").read_text())
cfg.update(hidden_size=m["hidden"], intermediate_size=m["mlp"], num_attention_heads=m["heads"], num_key_value_heads=m["kv"], num_hidden_layers=3, vocab_size=m["vocab"])
if "head_dim" in cfg:
    cfg["head_dim"] = m["head_dim"]
if family(name) == "k2":
    cfg["mlp_only_layers"] = [0, 1, 2]
if (cfg.get("pad_token_id") or 0) >= m["vocab"]:  # the small vocabulary ends before it
    cfg["pad_token_id"] = None
(dst / "config.json").write_text(json.dumps(cfg, indent=1))
rng, s = np.random.default_rng(0), shapes(name)
keys = {f"model.layers.{i}.{k}.weight": s[k] for i in range(3) for k in LAYER}
keys |= dict(zip(REST, ([m["vocab"], m["hidden"]], [m["hidden"]], [m["vocab"], m["hidden"]])))
head, body, off = {"__metadata__": {"format": "pt"}}, [], 0
for k, shape in keys.items():
    x = rng.standard_normal(shape, np.float32) * (0.05 if len(shape) == 2 else 0.1) + (0 if len(shape) == 2 else 1)
    b = (x.view(np.uint32) >> 16).astype("<u2").tobytes()
    head[k] = dict(dtype="BF16", shape=list(shape), data_offsets=[off, off + len(b)])
    off += len(b)
    body.append(b)
text = json.dumps(head).encode()
text += b" " * (-len(text) % 8)
(dst / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(body))
(dst / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map={k: "model.safetensors" for k in keys})))
print("TINY", dst, off)
