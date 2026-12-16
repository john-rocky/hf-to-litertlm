"""Torch-TFL decompositions and native ops used by the custom exporters."""
try:
    import litert_torch.backend.torch_tfl as torch_tfl
except ModuleNotFoundError as exc:
    if exc.name != "litert_torch.backend.torch_tfl":
        raise
    from litert_torch.backend.experimental import torch_tfl

_ops = torch_tfl._ops
tfl_gather = _ops.tfl_gather
tfl_topk_v2 = _ops.tfl_topk_v2
tfl_embedding_lookup = _ops.tfl_embedding_lookup
custom_op_with_fake = _ops.custom_op_with_fake
