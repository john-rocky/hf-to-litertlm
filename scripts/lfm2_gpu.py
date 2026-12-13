"""Export the channels-first short-convolution ABI of LiteRT-LM v0.19.0."""


def short_conv(module, hidden, layer, positions, valid):
    import torch
    from litert_torch.backend.composite import StableHLOCompositeBuilder
    from litert_torch.backend.experimental.torch_tfl._ops import tfl_gather

    taps = module.L_cache
    if not 2 <= taps <= 4:
        raise ValueError("LiteRT-LM v0.19.0 GPU short_conv_step requires 2 to 4 taps")
    history = taps - 1
    projected = module.in_proj(hidden * valid.reshape(1, -1, 1))
    # At step zero, flush stale history with L-1 zeros. On continuation
    # put those unused slots at the end. This keeps the actual state input
    # exclusively at operand 1, even when a Session reuses dirty buffers.
    reset = positions[:1] == 0
    zeros = projected.new_zeros((1, history, projected.shape[-1]))
    sequence = torch.where(reset, torch.cat((zeros, projected), dim=1),
                           torch.cat((projected, zeros), dim=1))
    count = valid.float().sum().reshape(1).int() + reset.int() * history

    builder = StableHLOCompositeBuilder(name="odml.short_conv_step", attr={"conv_L_cache": taps})
    weight = module.conv.weight
    bias = module.conv.bias
    operands = (sequence, layer.conv_states, weight)
    if bias is None:
        sequence, state, weight, count = builder.mark_inputs(*operands, count)
    else:
        sequence, state, weight, bias, count = builder.mark_inputs(*operands, bias, count)

    b, c, x = sequence.chunk(3, dim=-1)
    padded = torch.cat((state, (b * x).transpose(1, 2)), dim=-1)
    width = projected.shape[-1] // 3
    activation = torch.nn.functional.conv1d(padded, weight, bias, groups=width)
    y = c * activation.transpose(1, 2)
    cols = count + torch.arange(history, dtype=torch.int32, device=hidden.device)
    # Copy just the selected history. Multiplying discarded NaNs by zero propagates them.
    next_state = tfl_gather(padded, cols, axis=2)
    y, layer.conv_states = builder.mark_outputs(y, next_state)
    layer.short_conv_activation = y
    return module.out_proj(torch.where(reset, y[:, history:], y[:, :-history]))

def prefill_with_activation(forward):
    """Retain both native results when the final layer computes only state."""
    from functools import wraps

    @wraps(forward)
    def prefill(self, *args, **kwargs):
        result = forward(self, *args, **kwargs)
        layer = result["kv_cache"].layers[-1]
        if hasattr(layer, "short_conv_activation"):
            result["short_conv_activation"] = layer.short_conv_activation
        return result

    return prefill


def remove_prefill_activation(decoder):
    """The activation must survive composite outlining, but is internal at runtime."""
    for sig in decoder.signatureDefs:
        for arg in sig.outputs:
            if arg.name == b"short_conv_activation":
                sig.outputs.remove(arg)
                graph = decoder.subgraphs[sig.subgraphIndex]
                graph.outputs = [index for index in graph.outputs if index != arg.tensorIndex]
                break


def fold_short_conv_filters(model):
    """Keep constant depthwise filters eligible for the original CPU kernel."""
    from collections import defaultdict
    import numpy as np
    from ai_edge_litert import schema_py_generated as fb

    # Outlining turns the constant filter into formal argument 2. Fold its
    # layout operations only when all calls to that body pass the same buffer.
    filters = defaultdict(set)
    for sig in model.signatureDefs:
        graph = model.subgraphs[sig.subgraphIndex]
        for op in graph.operators:
            opts = op.builtinOptions2
            if getattr(opts, "name", None) == b"odml.short_conv_step":
                filters[opts.decompositionSubgraphIndex].add(graph.tensors[op.inputs[2]].buffer)

    for index, buffers in filters.items():
        if len(buffers) != 1:
            continue
        body = model.subgraphs[index]
        weight = body.inputs[2]
        source = buffers.pop()
        raw = model.buffers[source].data
        if raw is None or body.tensors[weight].type != fb.TensorType.FLOAT32:
            continue
        constants = {weight: source}
        operators = []
        for op in body.operators:
            kind = model.operatorCodes[op.opcodeIndex].builtinCode
            first = op.inputs[0]
            if first not in constants or kind not in (fb.BuiltinOperator.RESHAPE, fb.BuiltinOperator.TRANSPOSE):
                operators.append(op)
                continue
            buffer = constants[first]
            if kind == fb.BuiltinOperator.TRANSPOSE:
                perm = model.buffers[body.tensors[op.inputs[1]].buffer].data
                if perm is None:
                    operators.append(op)
                    continue
                value = np.frombuffer(model.buffers[buffer].data, dtype="<f4").reshape(body.tensors[first].shape)
                folded = fb.BufferT()
                folded.data = value.transpose(np.frombuffer(perm, dtype="<i4")).copy().view(np.uint8).ravel()
                buffer = len(model.buffers)
                model.buffers.append(folded)
            constants[op.outputs[0]] = body.tensors[op.outputs[0]].buffer = buffer
        body.operators = operators
