"""PyTorch is optional until a tensor reader or training run is requested."""
from functools import wraps

from .errors import Unusable

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


def require():
    if torch is None:
        raise Unusable("This operation needs PyTorch. Add --with torch to uv run.")


def no_grad(function):
    if torch is not None:
        return torch.no_grad()(function)

    @wraps(function)
    def unavailable(*args, **kwargs):
        require()

    return unavailable
