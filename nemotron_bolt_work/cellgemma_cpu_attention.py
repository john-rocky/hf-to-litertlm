"""Read only the trained local window during single-token CPU attention."""
from functools import partial

import torch
from litert_converter.mlir.dialects import stablehlo
from litert_torch.backend import lowerings
from litert_torch.backend.lowerings import utils
from litert_torch.generative.export_hf.core.attention import transposed_attention
from transformers import AttentionInterface


@torch.library.custom_op("cellgemma::window_slice", mutates_args=())
def window_slice(x: torch.Tensor, start: torch.Tensor, axis: int, width: int) -> torch.Tensor:
    return torch.narrow(x, axis, int(start.item()), width).clone()


@window_slice.register_fake
def _window_slice_fake(x, start, axis, width):
    return x.narrow(axis, 0, width).clone()


@lowerings.lower(torch.ops.cellgemma.window_slice)
def _window_slice_lower(lctx, x, start, axis, width):
    sizes = list(x.type.shape)
    starts = [utils.splat(0, start.type.element_type)] * len(sizes)
    starts[axis] = start
    sizes[axis] = width
    return stablehlo.dynamic_slice(x, starts, sizes)


def windowed_attention(module, query, key, value, attention_mask, *, use_slice=False, **kwargs):
    if query.shape[2] == 1 and module.layer_type == "sliding_attention":
        # Keep the full KV state and its update path. Keys outside this interval
        # already have zero softmax probability in the full masked calculation.
        width = min(module.sliding_window, key.shape[kwargs["k_ts_idx"]])
        pos = kwargs["position_ids"].reshape(())
        start = torch.clamp(pos - width + 1, min=0)
        if use_slice:
            start = start.to(torch.int32)
            key = window_slice(key, start, kwargs["k_ts_idx"], width)
            value = window_slice(value, start, kwargs["v_ts_idx"], width)
            attention_mask = window_slice(attention_mask, start, -1, width)
        else:
            indices = start + torch.arange(width, dtype=pos.dtype, device=pos.device)
            key = torch.index_select(key, kwargs["k_ts_idx"], indices)
            value = torch.index_select(value, kwargs["v_ts_idx"], indices)
            attention_mask = torch.index_select(attention_mask, -1, indices)
        # The shortened operands already describe the local window. Use the
        # ordinary CPU BMM, which takes their actual extents.
        kwargs["apply_gpu_composites"] = False
        kwargs["use_sdpa_composite"] = False
    return transposed_attention(module, query, key, value, attention_mask, **kwargs)


def enable_windowed_decode(use_slice=False):
    AttentionInterface.register("lrt_transposed_attention", partial(windowed_attention, use_slice=use_slice))
