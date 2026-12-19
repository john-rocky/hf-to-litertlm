"""Restrict the Lightning pickle, then bind it only to an explicit model class."""


def checked_model(path, cls, allowed):
    import torch

    # Older Lightning checkpoints store torch.__version__ as a str subclass.
    with torch.serialization.safe_globals([*allowed, torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    meta = checkpoint["pyannote.audio"]
    arch = meta["architecture"]
    if arch != {"module": cls.__module__, "class": cls.__name__}:
        raise ValueError(f"expected {cls.__name__}, unsupported architecture {arch}")
    hp = checkpoint.get("hyper_parameters") or {}
    if hp.get("num_channels", 1) != 1 or hp.get("sample_rate", 16000) != 16000 or "task" in hp:
        raise ValueError("only mono 16 kHz checkpoints are supported")
    model = cls(**hp)
    counters = {
        f"{name}.num_batches_tracked" for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) and layer.track_running_stats
    }
    state = checkpoint["state_dict"]
    for k, v in state.items():
        if type(v) is not torch.Tensor or v.is_quantized:
            raise ValueError(f"quantized or invalid tensor {k}")
        if k in counters:
            if v.dtype != torch.int64 or v.ndim != 0 or v.item() < 0:
                raise ValueError(f"invalid tensor for BatchNorm counter {k}")
        elif v.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"quantized or invalid tensor {k}: {v.dtype}")
        if not torch.isfinite(v).all():
            raise ValueError(f"nonfinite tensor {k}")
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(state, strict=True)
    return model.float().eval()
