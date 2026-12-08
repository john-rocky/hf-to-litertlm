#!/usr/bin/env python3
"""The author's transcripts: qwen-asr's Qwen3ASRModel (the model card's usage: no forced language, max_new_tokens 256),
float32 on the CPU, one clip at a time, over a fixture folder (ko/make_fixture.py).

    python ko/author_qwen_asr.py <model_dir> <fixture_dir> <out.json>   # in a venv with qwen-asr and torch
"""
import json
import os
import sys
import time

import torch

model_dir, fix, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
import qwen_asr
from qwen_asr import Qwen3ASRModel
model = Qwen3ASRModel.from_pretrained(model_dir, dtype=torch.float32, device_map="cpu", max_inference_batch_size=1,
                                      max_new_tokens=256)
meta = json.load(open(os.path.join(fix, "meta.json")))
rows = []
t0 = time.time()
for c in meta["clips"]:
    r = model.transcribe(audio=os.path.join(fix, c["path"]))
    rows.append({"name": c["name"], "text": r[0].text, "language": getattr(r[0], "language", None)})
    print(c["name"], repr(r[0].text)[:100], flush=True)
json.dump({"qwen_asr": getattr(qwen_asr, "__version__", "?"), "model": model_dir, "seconds": round(time.time() - t0, 1),
           "clips": rows}, open(out, "w"), ensure_ascii=False, indent=1)
