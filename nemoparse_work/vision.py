"""Fixed 1024 x 1280 C-RADIO ViT-H and document connector."""
import torch
from safetensors import safe_open

from .graph import Graph, OP

VIT = "encoder.model_encoder.radio_model.model."
PATCHES = 80 * 64
TOKENS = PATCHES + 8


def patch_embedding(g):
    p = VIT + "patch_generator."
    x = g.input("pixel_values", [1, 3, 1280, 1024])
    x = g.reshape(x, 3, 80, 16, 64, 16)
    x = g.reshape(g.transpose(x, 1, 3, 0, 2, 4), PATCHES, 768)
    x = g.linear(x, p + "embedder", bias=False)
    # At inference CPE interpolates a square, then crops the upper left.
    pos = torch.from_numpy(g.weights.get_tensor(p + "pos_embed"))
    square = torch.nn.functional.interpolate(
        pos.view(1, 128, 128, 1280).permute(0, 3, 1, 2),
        size=(80, 80), mode="bilinear", align_corners=True)
    pos = square[:, :, :, :64].permute(0, 2, 3, 1).reshape(PATCHES, 1280)
    x = g.add(x, g.const(pos.numpy()))
    return g.cat([g.const(g.weights.get_tensor(p + "cls_token.token")), x], 0)


def block(g, x, index):
    p = VIT + f"blocks.{index}."
    qkv = g.linear(g.norm(x, p + "norm1"), p + "attn.qkv")
    qkv = g.transpose(g.reshape(qkv, TOKENS, 48, 80), 1, 0, 2)
    # Compute two whole heads at a time. Each score tensor is 210 MB
    # instead of 1.68 GB, with the full receptive field for every query.
    chunks = []
    for head in range(0, 16, 2):
        q, k, v = [g.slice(qkv, [i + head, 0, 0], [2, TOKENS, 80]) for i in (0, 16, 32)]
        chunks.append(g.attention(q, k, v))
    y = g.reshape(g.transpose(g.cat(chunks, 0), 1, 0, 2), TOKENS, 1280)
    x = g.add(x, g.linear(y, p + "attn.proj"))
    y = g.linear(g.norm(x, p + "norm2"), p + "mlp.fc1")
    y = g.op(OP.GELU, [y], options="Gelu")
    return g.add(x, g.linear(y, p + "mlp.fc2"))


def connector(g):
    x = g.input("features", [TOKENS, 1280])
    summary = g.reshape(g.slice(x, [0, 0], [3, 1280]), 1, 3840)
    summary = g.norm(g.linear(summary, "encoder.sum_proj"), "encoder.layer_norm3")
    y = g.slice(x, [8, 0], [PATCHES, 1280])
    w = g.weights.get_tensor("encoder.conv1.weight").squeeze(-1)
    y = g.norm(g.linear(y, "encoder.conv1", g.matrix(w)), "encoder.layer_norm1")
    # Stride four in width, with no overlap. Reorder OIHW to OHWI.
    w = g.weights.get_tensor("encoder.conv2.weight").transpose(0, 2, 3, 1).reshape(1024, 4096)
    y = g.linear(g.reshape(y, 1280, 4096), "encoder.conv2", g.matrix(w), bias=False)
    y = g.norm(y, "encoder.layer_norm2")
    return g.reshape(g.cat([y, summary], 0), 1, 1281, 1024)


def export_vision(source, out, int8):
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(source / "model.safetensors", framework="np") as weights:
        for first in range(0, 32, 4):
            g = Graph(weights, int8)
            x = patch_embedding(g) if first == 0 else g.input("features", [TOKENS, 1280])
            for index in range(first, first + 4):
                x = block(g, x, index)
            g.write(out / f"vision_encoder_{first:02}.tflite", x)
        g = Graph(weights, int8)
        g.write(out / "vision_adapter.tflite", connector(g))
