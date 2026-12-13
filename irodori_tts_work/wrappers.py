"""Static tensor interfaces and export-only equivalents of upstream operations."""
import math

from environment import CAPTION_LEN, HOP, REF_FRAMES, TEXT_LEN

import torch
from torch import nn
from torch.nn import functional as F

from irodori_tts.conditions import Conditions
from irodori_tts.duration_predictor import DURATION_MAX_LOG_RATE
from irodori_tts.layers import masked_mean, patch_sequence_with_mask, precompute_freqs_cis
from irodori_tts.model import _prepend_masked_mean_token

PREFIX_WIDTH = 375
SPEAKER_WIDTH = 189


def safe_first_key(mask):
    return torch.cat((mask[:, :1] | ~mask.any(dim=1, keepdim=True), mask[:, 1:]), dim=1)


class PaddedModernBert(nn.Module):
    def __init__(self, module, width):
        super().__init__()
        self.backbone = module.backbone
        self.backbone.config._attn_implementation = "eager"
        positions = torch.arange(width)
        # Transformers 5.12.1 includes both endpoints of the sliding window.
        self.register_buffer("local", (positions[:, None] - positions[None, :]).abs()
                             <= self.backbone.config.sliding_window)
        with torch.no_grad():
            for name in ("full_attention", "sliding_attention"):
                cos, sin = self.backbone.rotary_emb(torch.empty(1), positions[None], name)
                self.register_buffer(name + "_cos", cos)
                self.register_buffer(name + "_sin", sin)

    def forward(self, input_ids, mask):
        bert = self.backbone
        hidden = bert.embeddings(input_ids=input_ids)
        allowed = mask[:, None, None, :]
        local_allowed = allowed & self.local[None, None]
        # Padded queries farther than the local window from all real keys are discarded.
        # Use a finite blocking value so those rows stay finite through softmax.
        full_mask = torch.where(allowed, 0.0, -1e9)
        local_mask = torch.where(local_allowed, 0.0, -1e9)
        for layer in bert.layers:
            if layer.attention_type == "full_attention":
                embedding = (self.full_attention_cos, self.full_attention_sin)
                attention = full_mask
            else:
                embedding = (self.sliding_attention_cos, self.sliding_attention_sin)
                attention = local_mask
            hidden = layer(hidden, attention_mask=attention, position_embeddings=embedding)
        return bert.final_norm(hidden) * mask[:, :, None]


class TextEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = PaddedModernBert(model.pretrained_text_backbone, TEXT_LEN)
        self.projector = model.text_encoder
        self.norm = model.text_norm

    def forward(self, ids, mask):
        return self.norm(self.projector(self.backbone, ids, safe_first_key(mask)) * mask[:, :, None])


class CaptionEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = PaddedModernBert(model.pretrained_caption_backbone, CAPTION_LEN)
        self.voice_projector, self.style_projector = model.caption_encoder, model.style_encoder
        self.voice_norm, self.style_norm = model.caption_norm, model.style_norm

    def forward(self, voice_ids, voice_mask, style_ids, style_mask):
        masks = torch.cat((voice_mask, style_mask), dim=0)
        hidden = self.backbone(torch.cat((voice_ids, style_ids), dim=0), safe_first_key(masks))
        outputs = {}
        for i, name in enumerate(("voice", "style")):
            projector = getattr(self, name + "_projector")
            state = hidden[i:i + 1]
            result = projector.projector(state)
            result = result + projector.residual_down(F.silu(
                projector.residual_up(projector.residual_norm(state))
            ))
            outputs[name] = getattr(self, name + "_norm")(result * masks[i:i + 1, :, None])
        return outputs


class DurationPredictor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.predictor = model.duration_predictor
        self.register_buffer("positions", torch.arange(TEXT_LEN, dtype=torch.int32))

    def forward(self, text, text_mask, speaker_summary, has_speaker, voice, voice_mask,
                style, style_mask, silent, unit, scope_source):
        dp = self.predictor
        speaker = torch.where(has_speaker[:, None], speaker_summary, dp.null_speaker[None])
        voice = masked_mean(voice, voice_mask)
        style = masked_mean(style, style_mask)
        h = dp.token_input_proj(text)
        for block in dp.token_blocks:
            h = block(h, speaker, voice, style)
        h = h[0]
        frames = F.softplus(dp.token_out_proj(dp.token_out_norm(h)).squeeze(-1))
        alpha = dp.scope_rate_out_proj(dp.scope_rate_norm(h)).squeeze(-1)
        # Indices address the right-padded token sequence. -1 means no enclosing scope.
        rates = alpha[scope_source.clamp_min(0)]
        rates = torch.where(scope_source >= 0, rates, 0.0).sum(-1).clamp(-DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE)
        frames = torch.where(text_mask[0] & ~silent, frames * rates.exp(), 0.0)
        membership = (self.positions[:, None] == unit[None, :]).to(h.dtype)
        count = membership.sum(1).clamp_min(1.0)
        mean = (membership @ h) / count[:, None]
        share = F.softplus(dp.unit_out_proj(dp.unit_out_norm(mean)).squeeze(-1)) / count
        frames = frames + torch.where(unit >= 0, share[unit.clamp_min(0)], 0.0)
        return torch.log1p(frames.sum().clamp_min(0.0)).reshape(1)


def attention(q, k, v, allowed):
    q, k, v = (value.transpose(1, 2) for value in (q, k, v))
    scores = torch.matmul(q * (q.shape[-1] ** -0.5), k.transpose(-1, -2))
    weights = torch.softmax(torch.where(allowed, scores, -1e9), dim=-1)
    return torch.matmul(weights, v).transpose(1, 2)


def rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


def half_rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-2)
    return torch.cat((rotate(a, cos, sin), b), dim=-2)


def joint_attention(self, x, conditions, mask, context_kv=None):
    # The export binds one precomputed pair per target and prefix position.
    target_cos, target_sin, prefix_cos, prefix_sin = context_kv
    shape = (*x.shape[:2], self.heads, self.head_dim)
    q = half_rotate(self.q_norm(self.wq(x).reshape(shape)), target_cos, target_sin)
    k = half_rotate(self.k_norm(self.wk(x).reshape(shape)), target_cos, target_sin)
    keys, values = [k], [self.wv(x).reshape(shape)]
    for name in ("text", "speaker", "voice", "style", "prefix"):
        state = getattr(conditions, name)
        label = "latent" if name == "prefix" else name
        key = self.k_norm(getattr(self, "wk_" + label)(state).unflatten(-1, shape[-2:]))
        if name == "prefix":
            key = half_rotate(key, prefix_cos, prefix_sin)
        keys.append(key)
        values.append(getattr(self, "wv_" + label)(state).unflatten(-1, shape[-2:]))
    allowed = torch.cat((mask, conditions.text_mask, conditions.speaker_mask,
                         conditions.voice_mask, conditions.style_mask, conditions.prefix_mask), 1)
    y = attention(q, torch.cat(keys, 1), torch.cat(values, 1), safe_first_key(allowed)[:, None, None, :])
    return self.wo(y.reshape_as(x) * torch.sigmoid(self.gate(x)))


class DiTVelocity(nn.Module):
    def __init__(self, model, frames):
        super().__init__()
        self.cfg = model.cfg
        self.cond_module = model.cond_module
        self.delta_cond_module = model.delta_cond_module
        self.in_proj, self.blocks = model.in_proj, model.blocks
        self.out_norm, self.out_proj = model.out_norm, model.out_proj
        for block in self.blocks:
            block.attention.forward = joint_attention.__get__(block.attention)
        self.register_buffer("offsets", torch.arange(frames, dtype=torch.int32)[None])
        dim = self.cfg.model_dim // self.cfg.num_heads
        inv = 10000.0 ** (-torch.arange(0, dim, 2).float() / dim)
        angle = torch.arange(1500).float()[:, None] * inv
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def forward(self, x_t, t, latent_mask, text, text_mask, speaker, speaker_mask, voice, voice_mask,
                style, style_mask, prefix, prefix_mask, prefix_positions, target_start):
        from irodori_tts.layers import get_timestep_embedding
        cond = Conditions(text, text_mask, speaker, speaker_mask, voice, voice_mask, style,
                          style_mask, prefix, prefix_mask, prefix_positions, target_start)
        target_positions = (target_start[:, None] + self.offsets).clamp(0, 1499)
        prefix_positions = prefix_positions.clamp(0, 1499)
        rotary = (self.cos[target_positions][:, :, None], self.sin[target_positions][:, :, None],
                  self.cos[prefix_positions][:, :, None], self.sin[prefix_positions][:, :, None])
        time = self.cond_module(get_timestep_embedding(t, self.cfg.timestep_embed_dim))[:, None]
        x = self.in_proj(x_t)
        for block in self.blocks:
            x = block(x, time, cond, latent_mask, rotary)
        return self.out_proj(self.out_norm(x)) * latent_mask[:, :, None]


def speaker_attention(self, x, key_mask, freqs_cis):
    cos, sin = freqs_cis
    shape = (*x.shape[:2], self.heads, self.head_dim)
    q = rotate(self.q_norm(self.wq(x).reshape(shape)), cos, sin)
    k = rotate(self.k_norm(self.wk(x).reshape(shape)), cos, sin)
    v = self.wv(x).reshape(shape)
    y = attention(q, k, v, safe_first_key(key_mask)[:, None, None, :])
    return self.wo(y.reshape_as(x) * torch.sigmoid(self.gate(x)))


class SpeakerEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.speaker_encoder
        self.norm = model.speaker_norm
        self.patch_size = model.cfg.speaker_patch_size
        cos_sin = precompute_freqs_cis(self.encoder.head_dim, math.ceil(REF_FRAMES / self.patch_size))
        self.register_buffer("cos", cos_sin.real.contiguous()[None, :, None])
        self.register_buffer("sin", cos_sin.imag.contiguous()[None, :, None])
        for block in self.encoder.blocks:
            block.attention.forward = speaker_attention.__get__(block.attention)

    def forward(self, latents, mask):
        patched, patch_mask = patch_sequence_with_mask(latents, mask, self.patch_size)
        valid = patch_mask[:, :, None]
        x = self.encoder.in_proj(patched) / 6.0 * valid
        for block in self.encoder.blocks:
            x = block(x, patch_mask, (self.cos, self.sin)) * valid
        states, state_mask = _prepend_masked_mean_token(self.norm(x), patch_mask)
        return {"states": states, "mask": state_mask}


def fold_weight_norm(module):
    for layer in module.modules():
        if nn.utils.parametrize.is_parametrized(layer, "weight"):
            nn.utils.parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
        elif hasattr(layer, "weight_g") and hasattr(layer, "weight_v"):
            nn.utils.remove_weight_norm(layer)


def snake_forward(self, x):
    return x + (self.alpha + 1e-9).reciprocal() * (self.alpha * x).sin().square()


def prepare_codec(module):
    from dacvae.nn.layers import Snake1d
    fold_weight_norm(module)
    for layer in module.modules():
        if isinstance(layer, Snake1d):
            layer.forward = snake_forward.__get__(layer)


def crop_tail(x, samples):
    return torch.where(torch.arange(x.shape[-1], dtype=torch.int32) < samples, x, 0.0)


def codec_layers(layers, x, valid):
    from dacvae.model.dacvae import ResidualUnit
    for layer in layers:
        if isinstance(layer, ResidualUnit):
            y, _ = codec_layers(layer.block, x, valid)
            x = y + layer.shortcut(x, y)
        else:
            x = layer(x)
            if isinstance(layer, nn.Conv1d):
                # All used layers use length-preserving padding or integral downsampling.
                valid = valid // layer.stride[0]
                x = crop_tail(x, valid)
            elif isinstance(layer, nn.ConvTranspose1d):
                valid = valid * layer.stride[0]
                x = crop_tail(x, valid)
    return x, valid


class DACVAEDecoder(nn.Module):
    def __init__(self, codec):
        super().__init__()
        decoder = codec.decoder
        layers = [codec.quantizer.out_proj, decoder.model[0]]
        for block in decoder.model[1:]:
            layers.extend(layer for i, layer in enumerate(block.block) if i // block._chunk_size % 2 == 0)
        # The upstream watermark passthrough runs pre with its last convolution replaced by Identity.
        layers.extend(decoder.wm_model.encoder_block.pre[:-1])
        self.layers = nn.ModuleList(layers)
        prepare_codec(self.layers)

    def forward(self, latents, valid_frames):
        z = crop_tail(latents.transpose(1, 2).contiguous(), valid_frames)
        audio, _ = codec_layers(self.layers, z, valid_frames)
        return audio


class DACVAEEncoder(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.layers = nn.ModuleList()
        from dacvae.model.dacvae import EncoderBlock
        for layer in codec.encoder.block:
            self.layers.extend(layer.block if isinstance(layer, EncoderBlock) else [layer])
        self.layers.append(codec.quantizer.in_proj)
        prepare_codec(self.layers)

    def forward(self, waveform, valid_frames):
        x = crop_tail(waveform, valid_frames * HOP)
        stats, _ = codec_layers(self.layers, x, valid_frames * HOP)
        mean, _ = stats.chunk(2, dim=1)
        return mean.transpose(1, 2).contiguous()
