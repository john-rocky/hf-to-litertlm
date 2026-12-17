"""Fixed shape streaming PyTorch modules. The caller keeps and masks K/V state."""

import json

import torch
from host import MASK_VALUE
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm
from transformers.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASREncoderConfig
from transformers.models.qwen3_asr.modeling_qwen3_asr import (
    Qwen3ASREncoder,
    SinusoidsPositionEmbedding,
)

N = 4
HISTORY = 128


def init(module, weights, prefix):
    module.load_state_dict(
        {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}, assign=True, strict=True
    )
    return module.float().eval().requires_grad_(False)


def attn(qry, k, v, mask):
    score = (qry @ k.transpose(1, 2)) * (qry.shape[-1] ** -0.5)
    context = (score + mask).softmax(dim=-1) @ v
    return context.transpose(0, 1).reshape(qry.shape[1], -1)


class Encoder(nn.Module):
    def __init__(self, cfg, w):
        super().__init__()
        with torch.device("meta"):
            a = Qwen3ASREncoder(cfg)
            # The publisher stores both projector layers under the audio tower.
            a.proj1 = nn.Linear(cfg.d_model, cfg.d_model)
            a.proj2 = nn.Linear(cfg.d_model, cfg.output_dim)
        a.positional_embedding = SinusoidsPositionEmbedding(6, 1024)
        self.a = init(a, w, "thinker.audio_tower.")

    def forward(self, mel, kv, mask):
        a = self.a
        x = mel.reshape(1, 1, 128, 48)
        for conv in [a.conv2d1, a.conv2d2, a.conv2d3]:
            x = F.gelu(conv(x))
        x = a.conv_out(x.permute(0, 3, 1, 2).reshape(6, 7680)) + a.positional_embedding(6)
        out = []

        def heads(t):
            return t.reshape(6, 16, 64).transpose(0, 1)

        for i, layer in enumerate(a.layers):
            h = layer.self_attn_layer_norm(x)
            s = layer.self_attn
            query = heads(s.q_proj(h))
            k = heads(s.k_proj(h))
            v = heads(s.v_proj(h))
            out.extend([k, v])
            context = attn(query, torch.cat([kv[2 * i], k], 1), torch.cat([kv[2 * i + 1], v], 1), mask)
            x = x + s.out_proj(context)
            x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))
        return a.proj2(F.gelu(a.proj1(a.ln_post(x)))), torch.stack(out)


class Block(nn.Module):
    def __init__(self, cfg, w, b):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(b * N, (b + 1) * N):
            with torch.device("meta"):
                layer = Qwen3DecoderLayer(cfg, i)
            self.layers.append(init(layer, w, f"thinker.model.layers.{i}."))

    def forward(self, x, kv, mask, cos, sin):
        length = x.shape[0]

        def rotary(t):
            return t * cos + torch.cat([-t[:, :, 64:], t[:, :, :64]], -1) * sin

        def expand(t):
            return t[:, None].expand(8, 2, HISTORY + length, 128).reshape(16, HISTORY + length, 128)

        out = []
        for i, layer in enumerate(self.layers):
            h = layer.input_layernorm(x)
            s = layer.self_attn
            query = rotary(s.q_norm(s.q_proj(h).reshape(length, 16, 128)).transpose(0, 1))
            k = rotary(s.k_norm(s.k_proj(h).reshape(length, 8, 128)).transpose(0, 1))
            v = s.v_proj(h).reshape(length, 8, 128).transpose(0, 1)
            out.extend([k, v])
            ctx = attn(
                query, expand(torch.cat([kv[2 * i], k], 1)), expand(torch.cat([kv[2 * i + 1], v], 1)), mask
            )
            x = x + s.o_proj(ctx)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x, torch.stack(out)


class Head(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm = init(Qwen3RMSNorm(2048), w, "thinker.model.norm.")
        with torch.device("meta"):
            head = nn.Linear(2048, 151936, bias=False)
        self.head = init(head, w, "thinker.lm_head.")

    def forward(self, x):
        return self.head(self.norm(x))


def prepare(snapshot, name):
    w = load_file(snapshot / "model.safetensors")
    thinker = json.loads((snapshot / "config.json").read_text())["thinker_config"]

    # Only layer dimensions and activations are used. The host supplies RoPE.
    def config(cls, key):
        values = thinker[key]
        return cls(**{k: values[k] for k in cls.__annotations__ if k in values})

    z = torch.zeros

    # The exported signature accepts additive masks. Trace with empty history.
    def causal(width):
        mask = z(1, width, HISTORY + width)
        mask[..., :HISTORY] = MASK_VALUE
        mask[..., HISTORY:] = torch.triu(torch.full((width, width), MASK_VALUE), 1)
        return mask

    if name == "audio":
        mask = z(1, 1, 102)
        mask[..., :96] = MASK_VALUE
        return Encoder(config(Qwen3ASREncoderConfig, "audio_config"), w), {
            "encode": (z(128, 48), z(48, 16, 96, 64), mask)
        }
    if name == "head":
        return Head(w), {"head": (z(1, 2048),)}
    if name == "embed":
        module = nn.Embedding.from_pretrained(w["thinker.model.embed_tokens.weight"].float())
        return module, {"embed": (z(8, dtype=torch.int32),)}
    return Block(config(Qwen3Config, "text_config"), w, int(name[-1])), {
        key: (z(width, 2048), z(2 * N, 8, HISTORY, 128), causal(width), z(1, width, 128), z(1, width, 128))
        for key, width in [("prefill", 8), ("decode", 1)]
    }
