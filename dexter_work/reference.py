"""Run the author's PyTorch policy (fp32, CPU) on the 12 screenshots.

Writes oracle/NN.npz (inputs, point and logits of each step) and the constant tables the exporter and the runner read:
tables/frame.npz, tables/fovea.npz and tables/inv.npy. Preprocessing and forward pass are the author's own code.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from dexter_model.episode import format_task_prompt
from dexter_model.prefix import compute_native_image_size
from dexter_server.config import PROMPT_DEVICE
from dexter_server.runner import Fire, ModelRunner, PixelSize
from safetensors.torch import load_file

root = Path("oracle")
Path("tables").mkdir(exist_ok=True)
rerun = "--verify" in sys.argv  # compare with the saved arrays instead of writing them
r = ModelRunner.load(Path("weights").resolve(), "cpu", (PixelSize(1920, 1080),))
p = r.backend.policy
print("loaded", set(v.dtype for v in p.parameters()), flush=True)
if any(v.dtype != torch.float32 for v in p.parameters()):
    p.float()
    p.load_state_dict(
        load_file("weights/pretrained_model/model.safetensors"), strict=True
    )
m = p.model
b = m.vlm_with_expert
size = compute_native_image_size(1080, 1920, b.pixel_stats, b.max_image_pixels)
print("native", size, b.pixel_stats, r.backend.action_stats)
assert all(v.dtype == torch.float32 for v in p.parameters())
orig = m.predict_heads
prep = b.prepare_one_image


def capture_patch(image):
    flat, grid, const = prep(image)
    name = "fovea" if image.shape[-1] == 672 else "frame"
    data[name + "_patches"] = flat
    if i == 0 and not rerun:
        np.savez(
            "tables/" + name + ".npz", **{k: v.numpy() for k, v in vars(const).items()}
        )
    return flat, grid, const


def capture(h, prefix):
    out = orig(h, prefix)
    data.update(
        inputs_embeds=prefix.embs,
        position_ids=prefix.position_ids[:, 0],
        head_hidden=h[0, -4:],
        heatmap=out.pointer.heatmap[0],
        prompt_mask=prefix.prompt_mask,
        image_mask=prefix.image_mask,
        crop_mask=prefix.image_is_crop,
        status=out.status[0],
        gesture=out.gesture[0],
    )
    return out


b.prepare_one_image = capture_patch
m.predict_heads = capture
report = []
for i, filename in enumerate(sorted(root.glob("??.json"))):
    start = time.monotonic()
    info = json.loads(filename.read_text())
    task = format_task_prompt(info["instruction"], PROMPT_DEVICE, 1920, 1080)
    fire = Fire(
        [filename.with_suffix(".jpg").read_bytes()] * 2,
        info["states"],
        info["times"],
        0,
        task,
    )
    frames, states = r.read_fire(fire)
    batch = r.backend.prepare_batch(
        [frames], [states], [fire.task], obs_times_B=[fire.times]
    )
    data = vars(batch.layout).copy()
    data["state"] = batch.batch["observation.state"]
    actions, timing, raw, pointer, status = r.backend.run_prepared(batch)
    xy = pointer[0] * np.array([1920, 1080], np.float32)
    arrays = {k: v.numpy() for k, v in data.items()}
    arrays.update(
        xy=xy, instruction=np.asarray(info["instruction"]), prompt=np.asarray(task)
    )
    if i == 0:
        print(
            {k: v.shape for k, v in arrays.items()},
            arrays["token_ids"],
            arrays["state"][0, 0],
        )
        if not rerun:
            np.save("tables/inv.npy", b.language_model.rotary_emb.inv_freq.numpy())
    path = filename.with_suffix(".npz")
    if not rerun:
        np.savez(path, **arrays)
    with np.load(path) as saved:
        diff = [
            k
            for k, v in arrays.items()
            if saved[k].dtype != v.dtype
            or saved[k].shape != v.shape
            or saved[k].tobytes() != v.tobytes()
        ]
    l, t, u, d = info["box"]
    row = dict(
        id=filename.stem,
        xy=xy.tolist(),
        inside=bool(l <= xy[0] <= u and t <= xy[1] <= d),
        length=arrays["segment"].size,
        prompt=int(arrays["prompt_lengths"][0]),
        different=diff,
        seconds=time.monotonic() - start,
    )
    print(row, timing, flush=True)
    report.append(row)
assert len(report) == 12
(root / ("repeat.json" if rerun else "summary.json")).write_text(
    json.dumps(report, indent=2)
)
