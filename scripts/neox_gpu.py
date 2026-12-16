"""GPT-NeoX adaptations for the stock GPU decoder exporter."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch


def bounded_layer_norm(module, x):
    # Halving keeps even the difference of opposite finite extrema in range.
    # Divide before the first sum, and bound each square in the variance by 1.
    half = x * 0.5
    mean = (half * (1.0 / x.shape[-1])).sum(-1, keepdim=True)
    centered = half - mean
    eps_root = 0.5 * module.eps ** 0.5
    scale = centered.abs().amax(-1, keepdim=True).clamp_min(eps_root)
    unit = centered / scale
    # Include epsilon in the same units. At a constant row this term is one.
    epsilon = (scale.pow(-1.) * eps_root).square()
    normalized = unit * torch.rsqrt(unit.square().mean(-1, keepdim=True) + epsilon)
    return normalized * module.weight + module.bias


def bounded_attention(query, key, value, *, mask, scale, param_tensor, is_global,
                      head_size, k_ts_idx, v_ts_idx, use_sdpa_composite, **kwargs):
    from litert_torch.generative.export_hf.experimental.composites.runtime_batched_matmul import runtime_bmm

    # Pythia's pre-mask QK scores can exceed 65504 even after the usual
    # 1/sqrt(head_size) scale. Keep them in 1/32 units until they are centered.
    if mask.dtype != torch.bool or (k_ts_idx, v_ts_idx) != (2, 3) or use_sdpa_composite:
        raise ValueError("GPT-NeoX GPU attention requires a boolean mask and transposed runtime matmuls")
    scores = runtime_bmm(query * (scale / 32), key, param_tensor, is_global=is_global)
    peak = torch.where(mask, scores, -65504.).amax(-1, keepdim=True)
    # Halving both operands keeps even the subtraction in range. Values
    # below -128 after centering have zero probability in fp32 and fp16.
    centered = (scores * 0.5 - peak * 0.5).clamp(-2., 0.) * 64.
    probs = torch.where(mask, centered, -65504.).softmax(-1)
    return runtime_bmm(probs, value, param_tensor, is_global=is_global, is_src=True)


def vectorize_constants(model):
    """Use one-element vectors for scalar broadcast operands on mobile GPUs."""
    from ai_edge_litert import schema_py_generated as fb

    b = fb.BuiltinOperator
    elementwise = {b.ADD, b.SUB, b.MUL, b.DIV, b.GREATER, b.MAXIMUM, b.MINIMUM, b.POW, b.SELECT_V2}
    for graph in model.subgraphs:
        scalars = set()
        for op in graph.operators:
            kind = model.operatorCodes[op.opcodeIndex].builtinCode
            for index in op.inputs:
                if index < 0 or len(graph.tensors[index].shape):
                    continue
                tensor = graph.tensors[index]
                storage = model.buffers[tensor.buffer]
                if (kind not in elementwise or not (storage.size or storage.data is not None)
                        or any(not len(graph.tensors[o].shape) for o in op.outputs)):
                    raise ValueError(f"unexpected scalar in GPT-NeoX GPU graph {graph.name}, op {kind}")
                scalars.add(index)
        for index in scalars:
            graph.tensors[index].shape = [1]
            if graph.tensors[index].shapeSignature is not None:
                graph.tensors[index].shapeSignature = [1]


@contextmanager
def neox_gpu_export():
    from litert_torch.generative.export_hf.core import export_lib
    from litert_torch.generative.export_hf.experimental.composites import sdpa

    load_model = export_lib.load_model

    def load(model_path, export_config, *args, **kwargs):
        source = load_model(model_path, export_config, *args, **kwargs)
        tokenizer = Path(model_path) / "tokenizer.json"
        if tokenizer.is_file():
            export_config.tokenizer_path_override = str(tokenizer)
        config = source.text_model_config
        # NeoX uses multi-head attention. The generic cache builder expects
        # this explicit field even when every query head has its own KV head.
        config.num_key_value_heads = config.num_attention_heads
        head = source.model.get_output_embeddings()
        padding = -head.out_features % 4
        if padding:
            head.weight = torch.nn.Parameter(torch.nn.functional.pad(head.weight.detach(), (0, 0, 0, padding)))
            head.out_features += padding
        return source

    with (patch.object(export_lib, "load_model", load),
          patch.object(torch.nn.LayerNorm, "forward", bounded_layer_norm),
          patch.object(sdpa, "scaled_dot_product_attention_transposed", bounded_attention)):
        yield
