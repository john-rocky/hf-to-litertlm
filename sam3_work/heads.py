"""Export the fixed-size feature pyramid, DETR and mask head with LiteRT Torch."""
from pathlib import Path
import sys

import litert_torch
from flatbuffer import name_io
from segment import stages as pipeline
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Sam3Model
from transformers.models.sam3.modeling_sam3 import box_cxcywh_to_xyxy, inverse_sigmoid


class Pyramid(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.levels = model.vision_encoder.neck.fpn_layers[:3]

    def forward(self, backbone):
        x = backbone.reshape(1, 72, 72, 1024).permute(0, 3, 1, 2)
        return tuple(layer(x) for layer in self.levels)


def padding_bias(valid):
    return (1.0 - valid[:, None, None, :]) * -1e9


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = model.detr_encoder.layers
        pos = model.vision_encoder.neck.position_encoding((1, 256, 72, 72), "cpu", torch.float32)
        self.register_buffer("pos", pos.flatten(2).transpose(1, 2).contiguous())

    def forward(self, coarse, text, valid):
        x = coarse.flatten(2).transpose(1, 2)
        for layer in self.layers:
            x = layer(x, text, self.pos, padding_bias(valid))
        return x, self.pos


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.detr_decoder
        self.scorer = model.dot_product_scoring

    def forward(self, vision, pos, text, valid):
        d = self.decoder
        ref = d.reference_points.weight[None].sigmoid()
        hidden = torch.cat((d.presence_token.weight, d.query_embed.weight))[None]
        refs = []
        for layer in d.layers:
            refs.append(ref)
            query_pos = d.ref_point_head(d.position_encoding.encode_boxes(ref))
            rpb = F.pad(d._get_rpb_matrix(ref, (72, 72)), (0, 0, 1, 0))
            hidden = layer(hidden, query_pos, text, vision, pos, padding_bias(valid), rpb)
            queries = d.output_layer_norm(hidden[:, 1:])
            ref = (d.box_head(queries) + inverse_sigmoid(ref)).sigmoid()
        presence = d.presence_head(d.presence_layer_norm(hidden[:, :1])).squeeze(-1)
        presence = presence.clamp(-d.clamp_presence_logit_max_val, d.clamp_presence_logit_max_val)
        logits = self.scorer(queries.unsqueeze(0), text, valid)[0, :, :, 0]
        return queries, box_cxcywh_to_xyxy(ref), logits, presence, torch.stack(refs)


class MaskHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.mask = model.mask_decoder

    def forward(self, fine, middle, vision, queries, text, valid):
        m = self.mask
        update, _ = m.prompt_cross_attn(m.prompt_cross_attn_norm(vision), text, text, padding_bias(valid))
        pixel = m.pixel_decoder([fine, middle, (vision + update).transpose(1, 2).reshape(1, 256, 72, 72)])
        instance = m.instance_projection(pixel)
        masks = m.mask_embedder(queries) @ instance.flatten(2)
        return masks.reshape(1, 200, 288, 288), m.semantic_projection(pixel)


# Preserve the full key axis. Chunk global query rows to bound the CPU runner's working set.
def attention(module, query, key, value, attention_mask=None, **kwargs):
    def split(x):
        return x.view(1, -1, module.num_attention_heads, module.head_dim).transpose(1, 2)
    q = split(module.q_proj(query)) * module.scaling
    k = split(module.k_proj(key)).transpose(-1, -2)
    v = split(module.v_proj(value))
    pieces = []
    stride = 288 if key.shape[1] == 5184 else query.shape[1]
    for start in range(0, query.shape[1], stride):
        part = q[:, :, start:start + stride]
        scores = part @ k
        if attention_mask is not None:
            scores = scores + attention_mask
        pieces.append(scores.softmax(-1) @ v)
    result = torch.cat(pieces, dim=2).transpose(1, 2).reshape(1, query.shape[1], -1)
    return module.o_proj(result), None


def export(snapshot, output, selected=None):
    from types import MethodType
    from transformers.models.sam3.modeling_sam3 import Sam3Attention
    model = Sam3Model.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32).eval()
    for module in model.modules():
        if isinstance(module, Sam3Attention):
            module.forward = MethodType(attention, module)
    text, valid = (1, 32, 256), (1, 32)
    vision = (1, 5184, 256)
    queries = (1, 200, 256)
    interfaces = {name: (inputs, outputs) for name, inputs, outputs in pipeline()}
    stages = [
        ("pyramid", Pyramid, [(1, 1, 5184, 1024)]),
        ("encoder", Encoder, [(1, 256, 72, 72), text, valid]),
        ("decoder", Decoder, [vision, vision, text, valid]),
        ("mask", MaskHead, [(1, 256, 288, 288), (1, 256, 144, 144), vision, queries, text, valid]),
    ]
    output.mkdir(parents=True, exist_ok=True)
    for name, wrapper, shapes in stages:
        if selected and selected != name:
            continue
        print("Export", name, flush=True)
        module = wrapper(model).eval()
        args = tuple(torch.ones(shape) for shape in shapes)
        with torch.no_grad():
            graph = litert_torch.convert(module, args)
        graph.export(str(output / (name + ".tflite")))
        inputs, outputs = interfaces[name]
        name_io(output / (name + ".tflite"), inputs, outputs)
        print(name, inputs, outputs, flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
