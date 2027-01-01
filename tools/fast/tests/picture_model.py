"""Small sharded Mistral checkpoints with RGB pictures and a byte vocabulary."""
import json
import struct

import numpy as np

from tests import latent_model
from tests.original_settings import BASE, OWN
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import shapes

VISION = dict(model_type="pixtral", hidden_size=32, intermediate_size=64, head_dim=8,
              num_hidden_layers=2, num_channels=3, patch_size=14, num_attention_heads=4,
              image_size=1540, hidden_act="silu", rope_parameters=dict(rope_type="default", rope_theta=563.))
PROCESSOR = dict(image_token="[CELL]", image_break_token="[LINE]", image_end_token="[LAST]",
                 spatial_merge_size=2, patch_size=14, processor_class="PixtralProcessor",
                 image_processor=dict(image_mean=[.41, .47, .5], image_std=[.25, .31, .29], patch_size=14,
                                      image_processor_type="PixtralImageProcessorFast"))
TEMPLATE = """{{- bos_token -}}
{%- macro render_content(content) -%}
    {%- if content is string -%}{{ content }}
    {%- else -%}
        {%- for block in content -%}
            {%- if block.type == "image" -%}{{ '[CELL]' }}
            {%- else -%}{{ block.text }}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}
{%- if tools -%}{{ tools | tojson }}{%- endif -%}
{%- for m in messages -%}
    {%- if m.role == 'user' -%}{{ '[INST]' }}
        {%- if m.content is not string and m.content | length == 2 and m.content[1].type == 'image' -%}
            {{- render_content([m.content[1], m.content[0]]) -}}
        {%- else -%}{{ render_content(m.content) }}
        {%- endif -%}{{ '[/INST]' }}
    {%- else -%}
        {{- render_content(m.content) -}}
        {%- for tool in m.tool_calls | default([]) -%}
            {{- '[TOOL_CALLS]' ~ tool.function.name ~ '[ARGS]' ~ (tool.function.arguments | tojson) -}}
        {%- endfor -%}
        {%- if m.role == 'assistant' -%}{{ eos_token }}{%- endif -%}
    {%- endif -%}
{%- endfor -%}"""


def pictures(vision=VISION, text=64):
    d, f, p = (vision[key] for key in ("hidden_size", "intermediate_size", "patch_size"))
    sizes = {"vision_tower.patch_conv.weight": (d, 3, p, p), "vision_tower.ln_pre.weight": (d,),
             "multi_modal_projector.norm.weight": (d,), "multi_modal_projector.linear_1.weight": (text, d),
             "multi_modal_projector.linear_2.weight": (text, text),
             "multi_modal_projector.patch_merger.merging_layer.weight": (d, 4*d)}
    for i in range(vision["num_hidden_layers"]):
        layer = f"vision_tower.transformer.layers.{i}."
        sizes.update({layer + f"attention.{name}_proj.weight": (d, d) for name in "qkvo"})
        sizes.update({layer + f"feed_forward.{name}_proj.weight": (f, d) for name in ("gate", "up")})
        sizes[layer + "feed_forward.down_proj.weight"] = (d, f)
        sizes[layer + "attention_norm.weight"] = sizes[layer + "ffn_norm.weight"] = (d,)
    rng = np.random.default_rng(358)
    return {name: (rng.uniform(.8, 1.2, size) if len(size) == 1 else
                   rng.normal(0., .7 / np.sqrt(np.prod(size[1:])), size)).astype("<f4")
            for name, size in sizes.items()}


def save(folder, data):
    index = {}
    for i in (0, 1):
        header, body = {}, bytearray()
        shard = f"part-{i}.safetensors"
        for name in list(data)[i::2]:
            kind, a = data[name]
            header[name] = dict(dtype=kind, shape=a.shape, data_offsets=[len(body), len(body) + a.nbytes])
            body.extend(a.tobytes())
            index[name] = shard
        raw = json.dumps(header).encode()
        (folder / shard).write_bytes(struct.pack("<Q", len(raw)) + raw + body)
    (folder / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))


def checkpoint(folder, kind="ministral3", vision=VISION, processor=PROCESSOR, template=TEMPLATE, static=True):
    names = ("<unk>", "<s>", "</s>", "<pad>", processor["image_end_token"], processor["image_token"],
             processor["image_break_token"], "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]")
    added = [dict(id=i, content=word, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False)
             for i, word in enumerate(names)]
    path = folder / "tokenizer.json"
    path.write_text(json.dumps(dict(added_tokens=added[:3])))
    byte_tokenizer(path)
    tokenizer = json.loads(path.read_text())
    vocab = tokenizer["model"]["vocab"]
    vocab.update({word: i+len(names)-3 for word, i in vocab.items() if i >= 3})
    vocab.update({w:i for i, w in enumerate(names)})
    path.write_text(json.dumps(tokenizer | dict(added_tokens=added)))
    (folder / "tokenizer_config.json").write_text(json.dumps(dict(bos_token="<s>", eos_token="</s>", pad_token="<pad>")))
    (folder / "chat_template.jinja").write_text(template)
    (folder / "processor_config.json").write_text(json.dumps(processor))
    if kind == "mistral4":
        inner = latent_model.settings(kind) | dict(vocab_size=len(vocab), rms_norm_eps=1e-6)
        dims = dict(latent_model.shapes(inner))
    else:
        inner = {k:v for k,v in (BASE | OWN[kind]).items() if v is not None}
        inner.update(model_type=kind, tie_word_embeddings=True, vocab_size=len(vocab), rms_norm_eps=1e-5)
        dims = shapes(kind)
        dims.pop("lm_head.weight")
        dims["model.embed_tokens.weight"] = (len(vocab), 64)
    config = dict(model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"],
                  text_config=inner, vision_config=vision, image_token_index=5, multimodal_projector_bias=False,
                  projector_hidden_act="gelu", spatial_merge_size=2, vision_feature_layer=-1)
    if static:
        config["quantization_config"] = dict(quant_method="fp8", weight_block_size=None, activation_scheme="static",
                                             modules_to_not_convert=["model.vision_tower", "model.multi_modal_projector", "lm_head"])
    (folder / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(42)
    data = {}
    for name, shape in dims.items():
        name = "language_model." + name
        if static and name.endswith(("_proj.weight", "_proj_with_mqa.weight", "_proj")):
            codes = rng.integers(32, 63, shape, dtype="u1")
            codes += rng.integers(2, size=shape, dtype="u1") * 128
            data[name] = "F8_E4M3", codes
            group = (shape[0], 1, 1) if len(shape) == 3 else ()
            data[name + "_scale_inv"] = "BF16", np.full(group, 0x3d80, "<u2")
            prefix = name + "_" if group else name.removesuffix("weight")
            data[prefix + "activation_scale"] = "BF16", np.full(shape[:-2], 0x3f80, "<u2")
        else:
            data[name] = "F32", rng.normal(1. if len(shape) == 1 else 0., .065, shape).astype("<f4")
    for name, value in pictures(vision).items():
        data[name] = "BF16", (value.view("<u4") >> 16).astype("<u2")
    save(folder, data)
    return config, data
