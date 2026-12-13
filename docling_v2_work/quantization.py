"""Group similarly sized decoder inputs before applying the Qwen VLM wi8fc recipe."""
import torch
from torch import nn
from torch.nn import functional as F

GROUP_WIDTH = 128


def projections(layer):
    # These projections consume the same input within each group.
    attn, mlp = layer.self_attn, layer.mlp
    return ((attn, ("q_proj", "k_proj", "v_proj")), (attn, ("o_proj",)),
            (mlp, ("up_proj", "gate_proj")), (mlp, ("down_proj",)))


@torch.inference_mode()
def calibration_orders(model, processor):
    """Order channels by peak magnitude on deterministic, independent inputs."""
    from PIL import Image, ImageDraw

    peaks = {}
    handles = []

    def observe(linear, key):
        def record(module, args):
            values = args[0].flatten(0, -2).abs().amax(0)
            peaks[key] = torch.maximum(peaks[key], values) if key in peaks else values
        handles.append(linear.register_forward_pre_hook(record))

    for i, layer in enumerate(model.model.text_model.layers):
        for parent, names in projections(layer):
            observe(getattr(parent, names[0]), (i, names[0]))
    observe(model.lm_head, "lm_head")

    try:
        rng = torch.Generator().manual_seed(0)
        vocab_size = model.config.text_config.vocab_size
        for limit in (min(100_000, vocab_size), vocab_size):
            model(input_ids=torch.randint(0, limit, (1, 128), generator=rng), use_cache=False)

        blank = Image.new("RGB", (512, 512), "white")
        blocks = blank.copy()
        draw = ImageDraw.Draw(blocks)
        for y in range(30, 460, 32):
            for x in range(22, 450, 53):
                draw.rectangle((x, y, x + 19 + x % 11, y + 8), fill="black")
        for image in (blank, blocks):
            content = [{"type": "image", "image": image}, {"type": "text", "text": "<doclang>"}]
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}], add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt",
            )
            model.generate(**inputs, do_sample=False, max_new_tokens=32)
    finally:
        for handle in handles:
            handle.remove()
    return {key: values.argsort(stable=True).int() for key, values in peaks.items()}


def weight_blocks(weight):
    return nn.ParameterList([nn.Parameter(block.contiguous(), requires_grad=False)
                             for block in weight.detach().split(GROUP_WIDTH, dim=1)])


class GroupedEmbedding(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.weights = weight_blocks(embedding.weight)

    def forward(self, ids):
        return torch.cat([F.embedding(ids, weight) for weight in self.weights], dim=-1)
