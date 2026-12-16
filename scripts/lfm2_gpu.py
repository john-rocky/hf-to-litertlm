"""Export the channels-last short-convolution ABI of LiteRT-LM v0.20.1."""


def short_conv(module, hidden, layer, positions, valid):
    import torch
    from litert_torch.generative.export_hf.experimental.composites.short_conv import apply_short_conv_step

    taps = module.L_cache
    if not 2 <= taps <= 4:
        raise ValueError("LiteRT-LM GPU short_conv_step requires 2 to 4 taps")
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

    # The native composite keeps state and filters channels-last and gathers
    # just the valid history, so stale NaNs cannot leak into a fresh session.
    y, layer.conv_states = apply_short_conv_step(
        sequence, layer.conv_states, module.conv.weight, module.conv.bias,
        num_valid_tokens=count, conv_L_cache=taps)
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
