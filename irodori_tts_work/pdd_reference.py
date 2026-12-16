"""PyTorch adaptations from the dena-ai 2-step and 4-step model cards (MIT)."""

import math

import torch


def pdd_schedule(steps):
    grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
    grid[0], grid[-1] = 1.0, 0.0
    return grid.float()[:: 128 // steps]


@torch.inference_mode()
def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
    steps = model.out_proj.out_features // 32
    x = initial_noise.float()
    context = model.project_context(conditions) if use_context_kv_cache else None
    times = pdd_schedule(steps).to(x.device)
    for i in range(steps):
        t = times[i].expand(x.shape[0]).to(model.dtype)
        out = model.velocity(x.to(model.dtype), t, conditions, latent_mask, context_kv=context)
        velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
        x = x + (times[i + 1] - times[i]) * velocity
    return x.to(model.dtype)


def install(steps):
    import irodori_tts.checkpoint as checkpoint
    import irodori_tts.generation as generation

    class PDDModel(checkpoint.TextToLatentRFDiT):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            out = self.out_proj
            self.out_proj = torch.nn.Linear(out.in_features, steps * out.out_features)

    checkpoint.TextToLatentRFDiT = PDDModel
    generation.sample_euler_rf_cfg = sample_pdd
