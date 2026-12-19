"""Three-axis positions for the Qwen3.5 external-embedding decoder."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F


def image_channels(rows, cols):
    """Row-major metadata after the spatial merge, one row per soft token."""
    side = max(rows, cols)
    return torch.tensor([[[min(i, side), i // cols, i % cols, int(i >= side)]
                          for i in range(rows * cols)]], dtype=torch.float32)


def positions(raw, channels, carry):
    """Return [raw, time, height, width] and the next call's offset."""
    p = raw.float()
    # Slot zero is live even at a restart. Later zero positions can still
    # contain embedding data from an earlier prefill.
    if p.shape[1] > 1:
        valid = torch.cat((torch.ones_like(p[:, :1], dtype=torch.bool), p[:, 1:] > 0), dim=1)
        channels = torch.where(valid.unsqueeze(-1), channels, 0.)
    u, row, col, inc = channels.float().split(1, dim=-1)
    # A new session reuses the same cache buffers. Only the first position
    # determines whether to discard the offset, even with a zero-filled tail.
    carry = carry * (p[:, :1] > 0).float()
    length = p.shape[1]
    # Lift the mask as a constant. Tracing tril can leave an iota in the graph.
    lower = torch.tensor([[1.] * i + [0.] * (length - i) for i in range(length)],
                         device=p.device, dtype=p.dtype)
    delta = inc.squeeze(-1)
    before = (lower * delta[:, None, :]).sum(-1)
    t = p - (carry + before) - u.squeeze(-1)
    return (torch.stack((p, t, t + row.squeeze(-1), t + col.squeeze(-1))),
            carry + delta.sum(-1, keepdim=True))


def rotary(self, x, position_ids):
    # Interleaved M-RoPE starts with time, replacing every third frequency
    # within each spatial section. The remaining frequencies stay temporal.
    inv = self.inv_freq.float()
    owner = [0] * inv.shape[0]
    for axis in (1, 2):
        for i in range(axis, min(len(owner), 3 * self.mrope_section[axis]), 3):
            owner[i] = axis
    masks = torch.tensor([[float(i == axis) for i in owner] for axis in range(3)],
                         dtype=inv.dtype, device=inv.device)
    freqs = (position_ids.float().unsqueeze(-1) * (masks * inv)[:, None, None, :]).sum(0)
    emb = torch.cat((freqs, freqs), dim=-1)
    return ((emb.cos() * self.attention_scaling).to(x.dtype),
            (emb.sin() * self.attention_scaling).to(x.dtype))


@contextmanager
def install():
    """Limit the wider signatures and cache layout to this decoder export."""
    from litert_torch.generative.export_hf.core.cache import LiteRTLMLinearAttentionCacheLayer as Linear
    from litert_torch.generative.export_hf.core.external_emb import exportable_module as ext
    from litert_torch.generative.export_hf.model_ext.qwen3_5 import patch as hybrid

    create = Linear.create_from_config
    text_forward = hybrid.PatchedQwen3_5TextModel.forward
    embedder = ext.LiteRTExportableModuleForEmbedder
    lookup = embedder.forward

    def make_layer(cls, model_config, layer_index, export_config, **kwargs):
        layer = create(model_config, layer_index, export_config, **kwargs)
        if layer_index == model_config.layer_types.index("linear_attention"):
            layer.conv_states = F.pad(layer.conv_states[0], (0, 0, 0, 1))
        return layer

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None, **kwargs):
        first = self.config.layer_types.index("linear_attention")
        layer = kwargs["past_key_values"].layers[first]
        state = layer.conv_states[0]
        layer.conv_states = state[:, :-1, :]
        ids, carry = positions(position_ids, inputs_embeds[:, :, -4:], state[:, -1:, :1].squeeze(-1))
        # Channel zero still drives the original restart and padding guards.
        result = text_forward(self, input_ids=input_ids, position_ids=ids,
                              inputs_embeds=inputs_embeds[:, :, :-4], **kwargs)
        extra = F.pad(carry.unsqueeze(-1), (0, state.shape[-1] - 1))
        layer.conv_states = torch.cat((layer.conv_states[0], extra), dim=1)
        return result

    def embed(self, token_ids):
        return {"embeddings": F.pad(lookup(self, token_ids)["embeddings"], (0, 4))}

    def widen(original):
        def get_input(self, *args, **kwargs):
            inputs, dynamic = original(self, *args, **kwargs)
            inputs["embeddings"] = F.pad(inputs["embeddings"], (0, 4))
            return inputs, dynamic
        return get_input

    with ExitStack() as stack:
        for cls in (ext.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
                    ext.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder):
            stack.enter_context(patch.object(cls, "_get_input", widen(cls._get_input)))
        stack.enter_context(patch.object(embedder, "forward", embed))
        stack.enter_context(patch.object(Linear, "create_from_config", classmethod(make_layer)))
        stack.enter_context(patch.object(hybrid.PatchedQwen3_5TextModel, "forward", forward))
        stack.enter_context(patch.object(hybrid.PatchedQwen3_5TextRotaryEmbedding, "forward", rotary))
        yield
