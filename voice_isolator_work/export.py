"""Fixed spectral forwards adapted from Inworld AI's model.py and streaming.py
(Copyright 2026 Inworld AI, Apache-2.0). Replace mutable streaming caches with
explicit tensor arguments and return the decoder predictions before look-ahead.
"""
import argparse
import sys
from pathlib import Path

import torch
from inworld.voice_isolation import load_model, model

from host import BINS, BLOCK, CACHE, DELAY, STATE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class Spectral(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.net = network
        self.streaming = network.config.causal
        if self.streaming:
            if network.lookahead_frames != DELAY or network.config.attention_window_frames != CACHE:
                raise ValueError("Unexpected realtime configuration")
            self.register_buffer("delay", network.lookahead_embedding(network.lookahead_index).detach())
            cos, sin = model.rope_tables(CACHE + BLOCK, 64, "cpu", torch.float32)
            self.register_buffer("cos", cos)
            self.register_buffer("sin", sin)

    def attention(self, block, rows, mask, keys, values):
        time = block.time_transformer
        attn = time.attn
        qkv = attn.qkv(time.norm1(rows)).view(46, BLOCK, 3, 8, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        keys = torch.cat((keys, k), 2)
        values = torch.cat((values, v), 2)
        # RoPE depends only on relative position. The newest frame always
        # occupies the last slot, including when the cache is partially empty.
        q = model.apply_rope(q, self.cos[CACHE:], self.sin[CACHE:])
        k = model.apply_rope(keys, self.cos, self.sin)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, values, attn_mask=mask)
        out = model.exclusive(out, v).transpose(1, 2).reshape_as(rows)
        rows = rows + attn.proj(out)
        rows = rows + time.ffn(time.norm2(rows))
        band = block.band_transformer(rows.transpose(0, 1))
        return band, keys[:, :, BLOCK:], values[:, :, BLOCK:]

    def forward(self, spectrum, *state):
        net = self.net
        components = spectrum.permute(0, 2, 1, 3)
        x = torch.stack([enc(components[:, :, a:b].flatten(2))
                         for (a, b), enc in zip(net.edges, net.encoders)], 1)
        x = x + net.band_embedding[None, :, None]
        if not self.streaming:
            for block in net.blocks:
                x = block(x, False)
            return net.denoise_decoder(x)

        x = x + self.delay
        updated = []
        for i, block in enumerate(net.blocks):
            rows = x[0]
            pair = state[1 + 2 * i:3 + 2 * i]
            if isinstance(block, model.DualPathAttention):
                band, keys, values = self.attention(block, rows, state[0], *pair)
                updated.extend((keys, values))
            else:
                time = block.time_mamba
                forward, carried = time.forward_blocks(rows, pair)
                updated.extend(carried)
                band = (rows + time.norm(time.output_proj(forward + rows))).transpose(0, 1)
                band = band + block.freq_mamba(band)
            x = band.transpose(0, 1).unsqueeze(0)
        return (net.denoise_decoder(x), *updated)


def export(checkpoint, dest):
    import litert_torch

    network = load_model(str(checkpoint), "cpu")
    module = Spectral(network).eval()
    frames = BLOCK if module.streaming else 101
    inputs = [torch.zeros(1, BINS, frames, 2)]
    if module.streaming:
        inputs.append(torch.zeros(BLOCK, CACHE + BLOCK))
        inputs.extend(torch.zeros(shape) for shape in STATE)
    with torch.no_grad():
        litert_torch.convert(module, tuple(inputs)).export(str(dest))


def quantize(source, dest):
    from quantizer_compat import quantizer, recipe

    converter = quantizer.Quantizer(source, recipe.dynamic_wi8_afp32())
    converter.quantize().export_model(dest, overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    (quantize if args.quantize else export)(args.source, args.dest)
