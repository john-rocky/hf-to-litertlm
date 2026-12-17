"""Apply one local PEFT adapter to an already unpacked Inkling 2 model."""

import json

import torch
from safetensors.torch import load_file, save_file

if __package__:
    from .lora_layout import (
        ATTENTION,
        LAYER,
        TINKER_SOURCE,
        broadcast_scale,
        check_pair,
        pairs,
    )
else:
    from lora_layout import (
        ATTENTION,
        LAYER,
        TINKER_SOURCE,
        broadcast_scale,
        check_pair,
        pairs,
    )


def peft_merge(model, folder, weights, ids):
    from peft import PeftModel

    wrapped = PeftModel.from_pretrained(model, str(folder), local_files_only=True).eval()
    loaded = {
        name.replace(".default.weight", ".weight"): param
        for name, param in wrapped.named_parameters()
        if ".lora_" in name
    }
    if loaded.keys() != weights.keys():
        raise ValueError(
            f"unapplied or missing adapter tensors: {sorted(loaded.keys() ^ weights.keys())[:5]}"
        )
    for key, value in loaded.items():
        if not torch.equal(value, weights[key].to(value.dtype)):
            raise ValueError(f"PEFT loaded a different value for {key}")

    def forward(net):
        return net(input_ids=torch.tensor([ids]), use_cache=False).logits.float()

    before = forward(wrapped)
    wrapped.base_model.merge_adapter(safe_merge=True)
    for module in wrapped.modules():
        if hasattr(module, "lora_A") and "default" not in module.merged_adapters:
            raise ValueError("PEFT left an unmerged LoRA layer")
    merged_forward = forward(wrapped)
    model = wrapped.base_model.unload().eval()
    actual = forward(model)
    if not torch.equal(actual, merged_forward):
        raise ValueError("unloaded model differs from PeftModel with merged weights")
    return model, dict(
        input_ids=ids,
        merged_peft_exact=True,
        unmerged_peft_exact=torch.equal(before, actual),
        max_abs_logit_difference=(before - actual).abs().max().item(),
        peft_token=before[0, -1].argmax().item(),
        merged_token=actual[0, -1].argmax().item(),
    )


def target(model, name):
    if name == "language_model.lm_head":
        return model.lm_head.weight
    match = LAYER.fullmatch(name)
    if not match:
        raise ValueError(f"unknown LoRA target {name}")
    layer = model.model.language_model.layers[int(match[1])]
    suffix = match[3]
    if match[2] == "attn" and suffix in ATTENTION:
        return layer.self_attn.get_submodule(ATTENTION[suffix]).weight
    if match[2] == "mlp.experts":
        experts = layer.mlp.experts
        if suffix in ("w1", "w3"):
            return experts.gate_up_proj.chunk(2, dim=1)[int(suffix == "w3")]
        if suffix == "w2":
            return experts.down_proj
    raise ValueError(f"unknown LoRA target {name}")


def broadcast_merge(model, modules, config):
    scale = broadcast_scale(config)
    rank = config["r"]
    checked = {}
    for name, pair in modules.items():
        weight = target(model, name)
        a, b = pair["A"], pair["B"]
        if name == "language_model.lm_head" and b.size(0) == model.config.text_config.vocab_size:
            b = b[: weight.size(0)]  # Transformers drops the padded output rows.
        check_pair(name, a.shape, b.shape, rank, weight.shape)
        checked[name] = dict(A=list(pair["A"].shape), B=list(pair["B"].shape), target=list(weight.shape))
        if weight.ndim == 3:
            if a.ndim == 2:
                a = a.unsqueeze(0)
            if b.ndim == 2:
                b = b.unsqueeze(0)
        # Bound temporary storage even for a 128-expert layer.
        for i in range(weight.size(0) if weight.ndim == 3 else 1):
            x, y, w = (
                (a, b, weight)
                if weight.ndim == 2
                else (a[i if a.size(0) > 1 else 0], b[i if b.size(0) > 1 else 0], weight[i])
            )
            # Tinker pre-scales B. Native weights use [out, in] even for square projections.
            delta = (y.float() * scale) @ x.float()
            w.copy_(w.float() + delta)
            if not torch.isfinite(w).all():
                raise ValueError(f"nonfinite merged weights in {name}")
    return model, {
        "skipped": "PEFT cannot bind original language_model keys to native module names and fused expert parameters",
        "layout": dict(
            source=TINKER_SOURCE,
            checked_factors=2 * len(checked),
            modules=checked,
            A="[experts,] rank, input",
            B="[experts,] output, rank",
            scale=scale,
        ),
    }


def save(model, folder):
    """Replace only the staging symlinks. Leave the pinned Hub snapshot untouched."""
    from huggingface_hub import split_torch_state_dict_into_shards

    config = folder / "config.json"
    cfg = json.loads(config.read_text())
    cfg.pop("quantization_config", None)
    config.unlink()
    config.write_text(json.dumps(cfg))
    for path in folder.glob("*.safetensors*"):
        path.unlink()
    state = model.state_dict()
    if any(".lora_" in k for k in state):
        raise ValueError("LoRA tensors remain after merge")
    shards = split_torch_state_dict_into_shards(state, max_shard_size="2GB")
    for file, names in shards.filename_to_tensors.items():
        save_file({k: state[k].contiguous() for k in names}, folder / file)
    if shards.is_sharded:
        index = dict(metadata=shards.metadata, weight_map=shards.tensor_to_filename)
        (folder / "model.safetensors.index.json").write_text(json.dumps(index))


@torch.no_grad()
def merge(model, work, ids):
    folder = work / "adapter"
    config = json.loads((folder / "adapter_config.json").read_text())
    weights = load_file(folder / "adapter_model.safetensors")
    modules = pairs(weights)
    if all(k.startswith("language_model.") for k in modules):
        model, check = broadcast_merge(model, modules, config)
    else:
        model, check = peft_merge(model, folder, weights, ids)
    audit = dict(applied=sorted(weights), tensor_count=len(weights), unused=[], forward=check)
    (work / "merge.json").write_text(json.dumps(audit, indent=2))
    save(model, work / "source")
    return model
