"""MOSS Nano RLFQ and four causal, cached decoder stages (48 kHz stereo to mono)."""

import json

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .graphs import Weights

CHUNK = 4


def pointwise_weights(w, prefix):
    # WeightNorm on the output dimension of a 1x1 convolution.
    g, v = [w[prefix + ".parametrizations.weight.original" + str(i)].float() for i in range(2)]
    return (g * (v / torch.linalg.vector_norm(v, dim=(1, 2), keepdim=True))).squeeze(-1)


class Stage(Weights):
    def __init__(self, state, cfg, patch, first, last):
        super().__init__(state)
        self.patch, self.first, self.last = patch, first, last
        self.layers, self.heads = cfg["num_layers"], cfg["num_heads"]
        self.width = cfg["d_model"]
        self.dim = self.width // self.heads

    def rvq(self, codes):
        out = 0
        for i in range(self.books):
            p = f"book{i}."
            x = F.embedding(codes[:, i], self.weight(p + "table"))
            out = out + F.linear(x, self.weight(p + "weight"), self.weight(p + "bias"))
        return F.linear(out, self.weight("rvq.weight"), self.weight("rvq.bias"))

    def rotate(self, x, cosine, sine):
        real, imag = x[..., ::2], x[..., 1::2]
        return torch.stack((real * cosine - imag * sine, imag * cosine + real * sine), dim=-1).reshape_as(x)

    def forward(self, frames, cache, mask, cosine, sine):
        x = self.rvq(frames) if self.first else frames
        x = x.reshape(x.shape[0], -1, self.patch).transpose(1, 2).reshape(-1, x.shape[1] // self.patch)
        x = self.linear(x, "input_proj")
        rows = []
        for i in range(self.layers):
            p = f"transformer.layers.{i}."

            def norm(x, name):
                return F.layer_norm(
                    x, (self.width,), self.weight(p + name + ".weight"), self.weight(p + name + ".bias"), 1e-5
                )

            h = self.linear(norm(x, "norm1"), p + "self_attn.in_proj")
            q, k, v = h.reshape(-1, 3, self.heads, self.dim).permute(1, 2, 0, 3).unbind()
            q, k = self.rotate(q, cosine, sine), self.rotate(k, cosine, sine)
            rows.extend((k, v))
            off = i * 2 * self.heads
            keys = torch.cat((cache[off : off + self.heads], k), dim=1)
            vals = torch.cat((cache[off + self.heads : off + 2 * self.heads], v), dim=1)
            scores = torch.bmm(q * self.dim**-0.5, keys.transpose(1, 2)) + mask
            h = torch.bmm(scores.softmax(-1), vals).transpose(0, 1).reshape(-1, self.width)
            x = x + self.linear(h, p + "self_attn.out_proj") * self.weight(p + "layer_scale_1.scale")
            h = F.gelu(self.linear(norm(x, "norm2"), p + "ffn.0"))
            x = x + self.linear(h, p + "ffn.2") * self.weight(p + "layer_scale_2.scale")
        x = self.linear(x, "output_proj")
        if self.last:
            # The final 240-sample patch contains interleaved left and right.
            x = x.reshape(-1, 2).mean(-1)
        return x, torch.cat(rows)


def export_codec(src, out):
    from .export import convert

    cfg = json.loads((src / "config.json").read_text())
    sequence = cfg["decoder_kwargs"]
    if (cfg["quantizer_type"], cfg["number_channels"], cfg["downsample_rate"]) != ("rlfq", 2, 3840):
        raise ValueError("expected the 48 kHz MOSS Nano interleaved RLFQ")
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {v for k, v in index.items() if k.startswith(("decoder.", "quantizer."))}
    w = {}
    for filename in sorted(shards):
        w.update(load_file(src / filename))
    samples, rate, stages = CHUNK, cfg["sample_rate"] / cfg["downsample_rate"], []
    for idx in range(1, len(sequence), 2):
        name = f"decoder.{idx}."
        state = {k[len(name) :]: t for k, t in w.items() if k.startswith(name)}
        stage_cfg, patch = sequence[idx], sequence[idx - 1]["patch_size"]
        books = cfg["quantizer_kwargs"]["num_quantizers"]
        if idx == 1:
            for i in range(books):
                prefix = f"quantizer.quantizers.{i}."
                state[f"book{i}.table"] = w[prefix + "codebook.weight"]
                state[f"book{i}.weight"] = pointwise_weights(w, prefix + "out_proj")
                state[f"book{i}.bias"] = w[prefix + "out_proj.bias"]
            state["rvq.weight"] = pointwise_weights(w, "quantizer.output_proj")
            state["rvq.bias"] = w["quantizer.output_proj.bias"]
            frames = torch.zeros(samples, books, dtype=torch.int32)
        else:
            frames = torch.zeros(samples, patch * stage_cfg["input_dimension"])
        samples *= patch
        rate *= patch
        module = Stage(state, stage_cfg, patch, idx == 1, idx == len(sequence) - 2)
        module.books = books
        context = round(rate * stage_cfg["context_duration"])
        cache = torch.zeros(2 * module.layers * module.heads, context - 1, module.dim)
        mask = torch.zeros(1, samples, context - 1 + samples)
        rope = torch.zeros(1, samples, module.dim // 2)
        filename = f"codec_{idx // 2}.tflite"
        convert(module, (frames, cache, mask, rope, rope.clone()), out / filename)
        stages.append(dict(file=filename, chunk=samples, context=context, period=stage_cfg["max_period"]))
    return dict(chunk=CHUNK, samples_per_frame=cfg["downsample_rate"], stages=stages)
