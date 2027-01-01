"""Where `model` reads and rounds by text when nobody names a device: on a GPU that PyTorch can use here, else on the processor."""
import shutil
import sys
from pathlib import Path

from .optional_torch import torch


WITHOUT_TORCH = ("the processor. With PyTorch the GPU of this computer does the rounding by text in much less time: "
                 "uv run --with torch fast.py model ...")


def usable():
    """The name of the GPU that PyTorch can use on this computer, or None."""
    if torch is None:
        return None
    try:
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else None
    except (AttributeError, OSError, RuntimeError):
        return None


def silent_gpu():
    """A GPU that this tool could use if PyTorch were there."""
    return torch is None and (sys.platform == "darwin" or Path("/proc/driver/nvidia/version").exists() or shutil.which("nvidia-smi") is not None)


def settle(a):
    """Put a name in place of `auto`. Only a device that the tool chose itself may change later."""
    a.device_chosen = getattr(a, "device", "cpu") == "auto"
    if not a.device_chosen:
        return
    a.device = "cpu"
    if getattr(a, "no_gpu", False) or getattr(a, "loops", None):
        a.room = None
        return
    if a.rounding != "text" or a.bits != 4 or getattr(a, "torch_cpu", False):
        return
    if getattr(a, "layers_from", None):
        from .layers_from import device_of

        a.device = device_of(a.layers_from) or "cpu"  # the layers have to come from the same device
        return
    a.device = usable() or "cpu"
    if a.device != "cpu":
        print(f"device    {a.device}, chosen for the rounding by text. --device cpu takes the processor", flush=True)
    elif silent_gpu():
        print(f"device    {WITHOUT_TORCH}", flush=True)


def unfit(config, a):
    """Why a device that the tool chose does not suit this model. A named device has checks of its own."""
    if config.query_rank or config.sinks:
        return "the router of this model needs it"
    if getattr(a, "kv_cache", None) and config.parts:
        return "the 8-bit cache of this model is measured there"
    if config.mixture:
        return "the experts of this model have not been rounded on a GPU with counted answers yet. --device cuda or --device mps still takes the GPU"


def processor(a, why):
    """Leave the GPU if the tool chose it. Returns whether the processor goes on."""
    if not getattr(a, "device_chosen", False) or a.device == "cpu":
        return False
    a.device, a.room = "cpu", None
    print(f"device    the processor, because {why}", flush=True)
    return True
