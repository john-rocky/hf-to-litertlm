"""Small CPU experiments. Import the optional libraries only when making a model."""
import copy
import inspect
import zlib
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .errors import Refused


def miniature(original):
    """Keep the first layers, with their original schedule. Check for lost branches separately."""
    c = copy.deepcopy(original)
    if "kda_lower_bound" in c:
        c["kda_lower_bound"] = float(c["kda_lower_bound"])
    if "text_config" in c:
        c["text_config"] = miniature(c["text_config"])
    if "vision_config" in c:
        vision = c["vision_config"]
        vision.update(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=3, image_size=64)
        if "out_hidden_size" in vision:
            vision.update(out_hidden_size=128, deepstack_visual_indexes=[0, 1, 2])
    if "text_config" not in c:
        count = min(c.get("num_hidden_layers", 5), 6)
        c.update(hidden_size=128, num_attention_heads=4, num_hidden_layers=count, vocab_size=97,
                 intermediate_size=192, max_position_embeddings=192)
        if c.get("num_key_value_heads") is not None:
            c["num_key_value_heads"] = 4 if original.get("num_key_value_heads") == original.get("num_attention_heads") else 2
        for key in ("layer_types", "mlp_layer_types", "no_rope_layers", "expert_swiglu_limit_list", "share_expert_swiglu_limit_list"):
            if c.get(key):
                c[key] = c[key][:count]
        for key in ("full_attn_idxs", "no_rope_layer_indices", "mlp_only_layers"):
            if c.get(key):
                c[key] = [i for i in c[key] if i < count]
        sizes = dict(head_dim=32, attention_head_dim=32, kv_channels=32, block_ff_dim=192,
                     shared_intermediate_size=192, shared_expert_intermediate_size=192, moe_intermediate_size=64,
                     linear_num_key_heads=1, linear_num_value_heads=2, linear_value_head_dim=32,
                     q_lora_rank=32, kv_lora_rank=32, v_head_dim=32, qk_rope_head_dim=16,
                     qk_nope_head_dim=32, qk_head_dim=48, rotary_dim=16, moe_shared_expert_intermediate_size=64)
        for key, n in sizes.items():
            if c.get(key):
                c[key] = n
        for key in ("num_local_experts", "num_experts", "n_routed_experts"):
            if c.get(key):
                c[key] = min(c[key], 16 if c.get("n_group", 1) > 1 else 4)
        if c.get("num_experts_per_tok") and c.get("n_group", 1) == 1:
            c["num_experts_per_tok"] = min(c["num_experts_per_tok"], 2)
        if c.get("sliding_window"):
            c["sliding_window"] = min(c["sliding_window"], 64)
        for key in ("rope_scaling", "rope_parameters"):
            if (r := c.get(key)) and r.get("mrope_section"):
                r["mrope_section"] = [4, 6, 6] if not r.get("partial_rotary_factor") else [1, 2, 1]
    for key in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if c.get(key) is not None:
            c[key] = [2, 3] if isinstance(c[key], list) else 0
    return c


def variations(settings):
    """Vary one setting at a time and yield None for settings that must stay fixed."""
    for k, v in settings.items():
        if isinstance(v, dict) and v and k not in ("auto_map", "id2label", "label2id"):
            for name, inner in variations(v):
                yield k + "." + name, None if inner is None else settings | {k: inner}
            continue
        if k in ("architectures", "model_type", "auto_map", "quantization_config"):
            yield k, None
            continue
        other = dict(hidden_size=160, num_attention_heads=8, num_key_value_heads=1, head_dim=64,
                     hidden_act="gelu" if v == "silu" else "silu", sliding_window=4, num_hidden_layers=1,
                     vocab_size=101, rms_norm_eps=0.01, norm_eps=0.01, max_position_embeddings=256)
        if k in other and v != other[k]:
            value = other[k]
        elif isinstance(v, bool):
            value = not v
        elif isinstance(v, int):
            value = v + 1
        elif isinstance(v, float):
            value = v * 1.5 if v else 0.1
        elif isinstance(v, list) and v:
            value = v[::-1] if v != v[::-1] else []
        else:
            yield k, {a: b for a, b in settings.items() if a != k}
            continue
        yield k, settings | {k: value}


@dataclass
class Call:
    name: str
    inputs: list
    outputs: list
    source: str = ""

    def describe(self):
        return dict(module=self.name, inputs=[list(x.shape) for x in self.inputs],
                    outputs=[list(x.shape) for x in self.outputs], source=self.source)


def difference(before, after):
    """In completion order, so a change inside a block is seen before the block itself."""
    for a, b in zip_longest(before, after):
        if a is None or b is None or a.name != b.name:
            return (b or a).name
        for x, y in zip_longest(a.inputs + a.outputs, b.inputs + b.outputs):
            if x is None or y is None or not np.array_equal(x, y):
                return a.name
    return None


def locate(module):
    method = inspect.unwrap(type(module).forward)
    if not hasattr(method, "__code__"):
        return type(module).__name__
    code = method.__code__
    return f"{Path(code.co_filename).name}:{code.co_firstlineno} {type(module).__name__}.forward"


def library(kind, vision=False):
    import transformers
    from transformers.models.auto import modeling_auto as auto

    names = auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES if vision else auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    name = names.get(kind) or auto.MODEL_MAPPING_NAMES.get(kind)
    if not name or not isinstance(name, str):
        raise Refused(f"Transformers has no single model class for {kind}.")
    return getattr(transformers, name)


def configuration(settings):
    from transformers import AutoConfig

    data = copy.deepcopy(settings)
    kind = data.pop("model_type")
    if not 0 < data.get("num_hidden_layers", 1) <= 1024:
        raise Refused("The layer count is outside the range of this experiment.")
    for key in ("auto_map", "torch_dtype", "dtype", "quantization_config", "attn_implementation"):
        data.pop(key, None)
    config = AutoConfig.for_model(kind, **data)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


def build(settings, cls, seed):
    import torch

    config = configuration(settings)
    with torch.device("meta"):
        skeleton = cls(copy.deepcopy(config))
    if sum(t.numel() for t in skeleton.state_dict().values()) > 8_000_000:
        raise Refused("The small model still needs over eight million numbers.")
    del skeleton
    torch.manual_seed(seed)
    model = cls(config).float().eval()
    # The same tensor gets the same draw even when a changed setting adds a module before it.
    with torch.no_grad():
        for name, p in model.named_parameters():
            gen = torch.Generator().manual_seed(seed + zlib.crc32(name.encode()))
            center = 1.0 if p.ndim == 1 and "norm" in name and p.mean() > 0.5 else 0.0
            p.normal_(center, 0.14 if p.ndim == 1 else 0.045, generator=gen)
        for name, p in model.named_buffers():
            if name.endswith("correction_bias"):
                p.uniform_(-0.02, 0.02)
    return model


def tensors(value):
    import torch

    if isinstance(value, torch.Tensor):
        yield value.detach().cpu().numpy().copy()
    elif isinstance(value, (tuple, list, dict)):
        for part in value.values() if isinstance(value, dict) else value:
            yield from tensors(part)


def observe(model, tokens, gradients=False):
    import torch

    calls = []

    def hook(name):
        def record(module, args, kwargs, output):
            calls.append(Call(name, list(tensors((args, kwargs))), list(tensors(output)), locate(module)))
        return record

    handles = [m.register_forward_hook(hook(k or "<model>"), with_kwargs=True) for k, m in model.named_modules()]
    try:
        with torch.set_grad_enabled(gradients):
            answer = model(input_ids=torch.tensor([tokens]), use_cache=False, return_dict=True)
            if not hasattr(answer, "logits"):
                raise Refused("The installed class returns hidden states without a language model head.")
            logits = answer.logits[0]
            if not torch.isfinite(logits).all():
                raise Refused("The class returned nonfinite logits.")
            if gradients:
                logits.square().sum().backward()
            return logits.detach().numpy().copy(), calls
    finally:
        for handle in handles:
            handle.remove()


def gaps(model, calls):
    """A module can use a child's weight directly. Check that path by differentiation."""
    import torch

    ran = {call.name for call in calls}
    missing = []
    for name, m in model.named_modules():
        if name and name not in ran and not isinstance(m, (torch.nn.ModuleList, torch.nn.ModuleDict)):
            # The Transformers convolution helper uses torch.nn.functional on the weight.
            if not isinstance(m, torch.nn.Conv1d) or m.weight.grad is None:
                missing.append(name)
    for name, p in model.named_parameters():
        if p.grad is None or not p.grad.isfinite().all() or not p.grad.count_nonzero():
            missing.append(name)
        elif ".experts." in name and p.ndim == 3:
            for i, row in enumerate(p.grad):
                if not row.count_nonzero():
                    missing.append(f"{name}[{i}]")
    return missing


def continuation(model, tokens):
    """Run the last two tokens separately, with the cache from the prefix."""
    import torch

    cache, pieces = None, []
    with torch.no_grad():
        for part in (tokens[:-2], tokens[-2:-1], tokens[-1:]):
            kwargs = {"cache": cache} if cache is not None else {}
            answer = model(input_ids=torch.tensor([part]), use_cache=True, return_dict=True, **kwargs)
            cache = getattr(answer, "cache", None)
            if cache is None:
                raise Refused("The installed class did not return a cache.")
            pieces.append(answer.logits[0].numpy())
    return np.concatenate(pieces)


def probe(settings, cls, seed, samples):
    """Compare every logit exactly. Distinguish invalid interventions from unchanged runs."""
    effects = {}
    for key, changed in variations(settings):
        if changed is None:
            effects[key] = dict(status="class or file selection")
            continue
        leaf = changed
        for part in key.split("."):
            leaf = leaf.get(part, "<omitted>")
        try:
            other = build(changed, cls, seed)
            first, moved = None, False
            for tokens, expected, calls in reversed(samples):
                actual, trace = observe(other, tokens)
                first = first or difference(calls, trace)
                if not np.array_equal(expected, actual):
                    moved = True
                    first = difference(calls, trace) or "<model>"
                    break
            effects[key] = dict(status="changed" if moved else "internal only" if first else "unchanged",
                                first=first, tried=leaf)
        except Exception as error:
            effects[key] = dict(status="rejected", reason=str(error)[:200], tried=leaf)
    return effects
