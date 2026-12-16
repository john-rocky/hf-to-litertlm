"""Export the predictor's vocabulary argmax directly as a LiteRT INT32 index."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import torch
from litert_torch.backend import jax_bridge, lowerings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tfl_ops import torch_tfl  # noqa: F401 (register tfl.gather)


@torch.library.custom_op("qwen3_tts::book_argmax", mutates_args=())
def book_argmax(scores: torch.Tensor) -> torch.Tensor:
    return scores.argmax(dim=-1).to(torch.int32)


@book_argmax.register_fake
def _(scores):
    return scores.new_empty(scores.shape[:-1], dtype=torch.int32)


@lowerings.lower(torch.ops.qwen3_tts.book_argmax)
@jax_bridge.wrap
def _book_argmax(scores):
    return jax.lax.argmax(scores, scores.ndim - 1, jnp.int32)
