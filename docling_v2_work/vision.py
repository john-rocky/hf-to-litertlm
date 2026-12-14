"""Single 512px tile, with the three encoder taps packed alongside its final features."""
import json
from pathlib import Path
import sys
import tempfile

import litert_torch
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "qwen35vl_work")]
from docling_v2_work.quantization import calibration_orders
from docling_v2_work.vision_graph import prepare_graph
from export_qwen35vl_decoder import quant_wi8fc
from vision_quant_ab import quant_fp16


class ScaledLayerNorm(torch.nn.Module):
    """Shift the exponent before LayerNorm squares large residuals."""

    def __init__(self, norm, scale):
        super().__init__()
        self.norm = norm
        self.scale = scale
        self.eps = norm.eps / scale ** 2

    def forward(self, x):
        scaled = x / self.scale
        if x.dtype == torch.float16:
            centered = scaled - scaled.mean(dim=-1, keepdim=True)
            variance = centered.square().mean(dim=-1, keepdim=True)
            # A constant row normalizes to zero for any positive denominator.
            denominator = torch.where(variance == 0, 1.0, variance + self.eps)
            return centered * denominator.rsqrt() * self.norm.weight + self.norm.bias
        # Keep the exporter's float32 reduction order and affine folding.
        # prepare_graph guards the equivalent primitive decomposition.
        return torch.nn.functional.layer_norm(
            scaled, self.norm.normalized_shape, self.norm.weight, self.norm.bias, self.eps)


class BoundedTanhGELU(torch.nn.Module):
    def forward(self, x):
        # At ±16 the tanh is exactly ±1 in float32. Keep the cubic in
        # range and restore the positive linear tail.
        middle = torch.nn.functional.gelu(x.clamp(-16, 16), approximate="tanh")
        return torch.where(x > 16, x, middle)


def prepare_vision(tower):
    # The residuals first overflow a half square on entry to block 6.
    # Powers of two also protect a half-precision sum before the mean.
    for index, layer in enumerate(tower.encoder.layers):
        layer.mlp.activation_fn = BoundedTanhGELU()
        if index >= 6:
            layer.layer_norm1 = ScaledLayerNorm(layer.layer_norm1, 8)
            layer.layer_norm2 = ScaledLayerNorm(layer.layer_norm2, 8)
    tower.post_layernorm = ScaledLayerNorm(tower.post_layernorm, 256)
    connector = tower.connector
    for merger, scale in zip(connector.coarse.deepstack_mergers[1:], (8, 16), strict=True):
        merger.layer_norm = ScaledLayerNorm(merger.layer_norm, scale)
    connector.ln_mid = ScaledLayerNorm(connector.ln_mid, 64)
    connector.ln_out = ScaledLayerNorm(connector.ln_out, 4)


class Encoder(torch.nn.Module):
    def __init__(self, tower, processor):
        super().__init__()
        self.tower = tower
        self.register_buffer("mean", torch.tensor(processor["image_mean"]))
        self.register_buffer("std", torch.tensor(processor["image_std"]))

    def forward(self, images):
        pixels = ((images - self.mean) / self.std).permute(0, 3, 1, 2)
        last, taps = self.tower.encode(pixels)
        return torch.cat([last, *taps], dim=-1)


class Connector(torch.nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.connector = tower.connector
        self.width = tower.config.hidden_size

    def forward(self, features):
        last, *taps = features.split(self.width, dim=-1)
        main, deepstack = self.connector(last.contiguous(), taps)
        return torch.cat([main, *deepstack], dim=-1).unsqueeze(0)


def main(snapshot, out, orders):
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
    processor = json.loads((snapshot / "processor_config.json").read_text())["image_processor"]
    original_processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    torch.save(calibration_orders(model, original_processor), orders)
    tower = model.model.vision_model
    del model
    prepare_vision(tower)
    encoder = Encoder(tower, processor).eval()
    adapter = Connector(tower).eval()
    images = torch.zeros(1, tower.config.image_size, tower.config.image_size, 3)
    with torch.no_grad():
        features = encoder(images)
        for name, module, sample, quantize, suffix in [
            ("vision_encoder", encoder, images, quant_fp16, "fp16"),
            ("vision_adapter", adapter, features, quant_wi8fc, "int8"),
        ]:
            raw = str(out / f"{name}.tflite")
            litert_torch.convert(module, (sample,)).export(raw)
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                quantized = str(Path(tmp) / f"{name}_{suffix}.tflite")
                quantize(raw, quantized)
                prepare_graph(quantized, out / f"{name}_{suffix}.tflite", encoder=name == "vision_encoder",
                              layers=tower.config.num_hidden_layers, taps=len(tower.config.deepstack_visual_indexes))
            if tower.config.out_hidden_size == 2048:
                Path(raw).unlink()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
