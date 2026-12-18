"""Pick float32 FC exclusions using CPU reply-token KL on a verified local checkpoint."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
import inspect
import math
from pathlib import Path
import re
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
import transformers

from int8_picked import HEAD_SCOPE, bind_stock_subgraphs, inspect_weights, picked_manifest_path, read_json, write_json
from int8_prompts import NEW_TOKENS, prompt_specs
from source_reference import load_model, native_model_type, prompt_ids, stop_ids, turn_end_all, user_message


SPLITS = ("choose", "held")
GROUPS = {
    "attention": {"q_proj", "k_proj", "v_proj", "o_proj"},
    "gate_up": {"gate_proj", "up_proj"},
    "down": {"down_proj"},
    "head": {"lm_head"},
}
SCAN_SECONDS = None  # retained for the diagnostic CLI's positional scan argument
RESCUE_LIMIT = 40
LOOKAHEAD = 10


def weight_qdq(weight):
    """Symmetric per-output-channel min-max, with an unused -128 code."""
    low, high = torch.aminmax(weight, dim=-1, keepdim=True)
    scale = torch.maximum(-low, high) / 127
    scale = torch.where(scale > 0, scale, 1)
    return (weight / scale).round_().clamp_(-127, 127).mul_(scale)


def input_qdq(inputs):
    """Asymmetric qd8 per token row, including zero in the observed range."""
    low, high = torch.aminmax(inputs, dim=-1, keepdim=True)
    low, high = low.clamp_max_(0), high.clamp_min_(0)
    width = high - low
    inverse = torch.where(width > 0, 255 / width, 1)
    zero_point = (-128 - low * inverse).round_().clamp_(-128, 127)
    return (inputs * inverse).round_().add_(zero_point).clamp_(-128, 127).sub_(zero_point).div_(inverse)


def quantized_linear(input, *, weight, bias, dynamic):
    return F.linear(input_qdq(input) if dynamic else input, weight, bias)


def lookup_qdq(input, *, forward):
    return weight_qdq(forward(input))


def quantized_embedding(input, *, module, weight):
    return F.embedding(input, weight, module.padding_idx, module.max_norm, module.norm_type,
                       module.scale_grad_by_freq, module.sparse)


LEGACY_SCOPE_PREFIX = r"(?:^|/)"
SCOPE_PATH_PREFIX = r"(?:[^/;]+/)*"


def own_scope_regex(pattern, *, biased=False):
    """Upgrade the path regex saved by version-1 sensitivity runs."""
    if not pattern.startswith(LEGACY_SCOPE_PREFIX):
        return pattern
    path = pattern.removeprefix(LEGACY_SCOPE_PREFIX)
    separator = "/" + SCOPE_PATH_PREFIX
    parent, _, leaf = path.rpartition(separator)
    if parent and leaf.endswith(("Linear_q_proj;", "Linear_k_proj;", "Linear_v_proj;", "Linear_o_proj;")):
        # scope_regex gets the parent class from this model. export_hf can
        # replace that module with its Fused variant (including Q/K norms).
        prefix, sep, attention = parent.rpartition(separator)
        attention = attention.replace(r"(?:[^/;]+\.)?", r"(?:[^/;]+\.)?(?:Fused)?", 1)
        parent = prefix + sep + attention
        path = parent + separator + leaf
    first = SCOPE_PATH_PREFIX + path
    if parent and leaf.endswith(("Linear_q_proj;", "Linear_k_proj;", "Linear_v_proj;")):
        # After a leading attention location the bias fusion puts the
        # projection first (Qwen2). Otherwise the owner comes last.
        if biased:
            return rf"^(?:{first}|{SCOPE_PATH_PREFIX}{parent};;{first})"
        last = SCOPE_PATH_PREFIX + parent + r";;(?:[^;]+;;)*" + first + r"(?:[0-9]*;)?$"
        return rf"^(?:{first}|{last})"
    return "^" + first


def scope_regex(model, name, head):
    if name == head:
        return HEAD_SCOPE
    path = name.split(".")
    # Anchor on the indexed block and retain its named children when wrappers
    # add scope components in the exported graph.
    start = next((i for i, part in enumerate(path) if part.isdecimal()), 0)
    segments = []
    for i in range(start, len(path)):
        cls = type(model.get_submodule(".".join(path[:i + 1]))).__qualname__
        segments.append(r"(?:[^/;]+\.)?" + re.escape(f"{cls}_{path[i]}"))
    return own_scope_regex(LEGACY_SCOPE_PREFIX + ("/" + SCOPE_PATH_PREFIX).join(segments) + ";",
                           biased=model.get_submodule(name).bias is not None)


class Emulation:
    def __init__(self, model, *, quantize_lookups=False):
        self.layers = {name: module for name, module in model.named_modules() if isinstance(module, nn.Linear)}
        output = model.get_output_embeddings()
        self.head = next((name for name, module in self.layers.items() if module is output), None)
        embeddings = [module for module in model.modules() if isinstance(module, nn.Embedding)]
        # A study always uses the stock lookup policy. Standalone diagnostic
        # arms can still isolate one parameter, including a tied head.
        self.embeddings = embeddings
        self.quantize_lookups = quantize_lookups
        self.weights = {}
        self.metadata = {}
        for name, layer in self.layers.items():
            leaf = "lm_head" if name == self.head else name.rsplit(".", 1)[-1]
            group = next((group for group, leaves in GROUPS.items() if leaf in leaves), None)
            self.metadata[name] = dict(group=group, shape=list(layer.weight.shape),
                                       extra_bytes=3 * layer.weight.numel(), regex=scope_regex(model, name, self.head))

        if self.head is not None:
            for name, module in model.named_modules():
                if isinstance(module, nn.Embedding) and module.weight is output.weight:
                    self.metadata[self.head]["tied_lookup"] = name
                    break

        # Estimate the stock export's weight payload. Count lookup and FC uses
        # separately, even when their source parameter is tied.
        fc_weights = {id(layer.weight): layer.weight.numel() for layer in self.layers.values()}
        lookup_weights = {id(module.weight): module.weight.numel() for module in embeddings}
        quantized_weights = fc_weights.keys() | lookup_weights.keys()
        self.weight_bytes = dict(
            int8_fc=sum(fc_weights.values()),
            int8_lookup=sum(lookup_weights.values()),
            float_other=sum(p.numel() * p.element_size() for p in model.parameters()
                            if id(p) not in quantized_weights),
        )

    @contextmanager
    def arm(self, quantized, *, float_inputs=()):
        """Swap the selected forwards for this arm without touching model parameters."""
        with torch.inference_mode(), ExitStack() as stack:
            for name, layer in self.layers.items():
                if name not in quantized:
                    continue
                if name not in self.weights:
                    # Bound scratch space for large vocabulary projections.
                    weight = torch.empty_like(layer.weight)
                    for out, rows in zip(weight.split(1024), layer.weight.split(1024), strict=True):
                        out.copy_(weight_qdq(rows))
                    self.weights[name] = weight
                forward = partial(quantized_linear, weight=self.weights[name], bias=layer.bias,
                                  dynamic=name not in float_inputs)
                stack.enter_context(patch.object(layer, "forward", forward))
            for module in self.embeddings:
                if self.head in quantized and module.weight is self.layers[self.head].weight:
                    forward = partial(quantized_embedding, module=module, weight=self.weights[self.head])
                elif self.quantize_lookups:
                    # The quantizer scales each vocabulary row independently.
                    # Only materialize rows in this prompt for an untied lookup.
                    forward = partial(lookup_qdq, forward=module.forward)
                else:
                    continue
                stack.enter_context(patch.object(module, "forward", forward))
            yield


def calibration_specs():
    """Alternate within each kind, starting with CHOOSE."""
    counts = Counter()
    rows = []
    for spec in prompt_specs():
        kind = spec["kind"]
        rows.append(dict(spec, split=SPLITS[counts[kind] % 2], max_new_tokens=NEW_TOKENS))
        counts[kind] += 1
    return rows


@torch.inference_mode()
def generate(model, tok, row):
    x = torch.tensor([row["prompt_ids"]], dtype=torch.long)
    output = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                            max_new_tokens=row["max_new_tokens"], eos_token_id=row["stop_ids"] or None)
    reply = output[0, x.shape[1]:].tolist()
    text_ids = reply[:-1] if reply and reply[-1] in row["stop_ids"] else reply
    return dict(reply_ids=reply, text=tok.decode(text_ids, skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False))


class Progress:
    def __init__(self, out, identity):
        self.out = out
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
        self.path = out / "sensitivity.json" if out is not None else None
        self.data = (read_json(self.path) if self.path and self.path.exists()
                     else dict(identity=identity, source={}, arms={}, budgets={}))
        if self.data["identity"] != identity:
            raise ValueError(f"{self.path} belongs to a different run. Use its original arguments or a new directory.")

    def save(self):
        if self.path:
            write_json(self.path, self.data)

    def run_arm(self, name, run):
        if name not in self.data["arms"]:
            start = time.monotonic()
            result = run()
            result["seconds"] = time.monotonic() - start
            self.data["arms"][name] = result
            self.save()
            metrics = " ".join(f"{split} KL={m['kl']:.6g} top1={m['top1']:.1%}"
                               for split, m in result.get("metrics", {}).items())
            print(f"{name} {result['seconds']:.2f}s {metrics}".rstrip(), flush=True)
        return self.data["arms"][name]


def source_rows(progress, model, tok, cfg, gen):
    identity = progress.data["identity"]
    if not isinstance(tok.chat_template, str) or not tok.chat_template.strip():
        raise ValueError("the tokenizer has no single chat template")
    messages = [user_message(spec["prompt"], identity.get("content_form", "string")) for spec in identity["prompts"]]
    turn_end = turn_end_all(tok, messages)
    for spec, shown in zip(identity["prompts"], messages, strict=True):
        label = spec["label"]
        if label in progress.data["source"]:
            continue
        ids = prompt_ids(tok, shown)
        if not ids:
            raise ValueError(f"{label}: the tokenizer returned an empty prompt")
        row = dict(spec, prompt_ids=ids, stop_ids=stop_ids(gen, cfg, tok.eos_token_id, turn_end))
        progress.data["source"][label] = dict(row, **generate(model, tok, row))
        progress.save()


class Study:
    splits = SPLITS

    def __init__(self, progress, model, tok, *, emulation=None):
        self.progress = progress
        self.data = progress.data
        self.model = model
        self.tok = tok
        self.emulation = emulation or Emulation(model, quantize_lookups=True)
        self.names = set(self.emulation.layers)
        self.cost = {name: item["extra_bytes"] for name, item in self.emulation.metadata.items()}
        if not self.names:
            raise ValueError("The model has no nn.Linear layers")
        self.int8_bytes = sum(self.emulation.weight_bytes.values())
        self.data.update(layers=self.emulation.metadata, estimated_int8_weight_bytes=self.int8_bytes,
                         weight_bytes_breakdown=self.emulation.weight_bytes)
        self.rows = {split: [] for split in self.splits}
        for row in self.data["source"].values():
            self.rows[row["split"]].append(row)
        self.reference = {}
        params = inspect.signature(model.forward).parameters
        self.keep_arg = next((arg for arg in ("logits_to_keep", "num_logits_to_keep") if arg in params), None)

    def distributions(self, row):
        # The last prompt token predicts the first reply token. The last reply
        # token itself has no target. A generated stop is a scored target too.
        count = len(row["reply_ids"])
        x = torch.tensor([row["prompt_ids"] + row["reply_ids"][:-1]], dtype=torch.long)
        kwargs = {self.keep_arg: count} if self.keep_arg else {}
        logits = self.model(input_ids=x, use_cache=False, **kwargs).logits[0, -count:].float()
        return logits.log_softmax(-1), logits.argmax(-1)

    @torch.inference_mode()
    def score(self, quantized, float_inputs, splits):
        for split in splits:
            for row in self.rows[split]:
                if row["label"] not in self.reference:
                    self.reference[row["label"]] = self.distributions(row)
        metrics, split_seconds = {}, {}
        with self.emulation.arm(quantized, float_inputs=float_inputs):
            for split in splits:
                start = time.monotonic()
                kl, same, tokens = 0.0, 0, 0
                for row in self.rows[split]:
                    ref_logp, ref_top = self.reference[row["label"]]
                    count = len(row["reply_ids"])
                    if quantized:
                        logp, top = self.distributions(row)
                        divergence = F.kl_div(logp, ref_logp, log_target=True, reduction="sum").item()
                        if not math.isfinite(divergence):
                            # Masked vocabulary entries with zero source probability contribute zero.
                            terms = F.kl_div(logp, ref_logp, log_target=True, reduction="none")
                            divergence = terms.masked_fill_(ref_logp.isneginf(), 0).sum().item()
                            if not math.isfinite(divergence):
                                raise ValueError(f"{row['label']}: non-finite reply-token KL")
                        kl += divergence
                        same += (top == ref_top).sum().item()
                    else:
                        same += count
                    tokens += count
                metrics[split] = dict(kl=max(0.0, kl / tokens), top1=same / tokens, tokens=tokens)
                split_seconds[split] = time.monotonic() - start
        return dict(metrics=metrics, split_seconds=split_seconds)

    def measure(self, name, quantized, *, float_inputs=(), splits=None, **details):
        def run():
            score = self.score(quantized, float_inputs, splits or self.splits)
            return dict(quantized=sorted(quantized), float_inputs=sorted(float_inputs), **score, **details)
        return self.progress.run_arm(name, run)

    def scan(self, int8, limit=SCAN_SECONDS, rescue_limit=RESCUE_LIMIT):
        choose = ("choose",)
        rise = {}
        for layer in self.emulation.layers:
            if layer not in self.cost:  # unidentifiable head, still quantized in the baseline and rescues
                continue
            arm = self.measure(f"only_int8/{layer}", {layer}, splits=choose)
            rise[layer] = choose_kl(arm)

        baseline = choose_kl(int8)
        if "scan" not in self.data:
            worst = sorted(rise, key=lambda name: (-rise[name], name))
            self.data["scan"] = dict(rise_in_kl=rise, rescue_layers=worst[:rescue_limit])
            self.progress.save()
            print(f"Measuring rescues for {len(self.data['scan']['rescue_layers'])}/{len(rise)} layers", flush=True)

        rescue = self.data["scan"]["rescue_layers"]
        fall = {}
        for layer in rescue:
            arm = self.measure(f"only_float/{layer}", self.names - {layer}, splits=choose)
            fall[layer] = baseline - choose_kl(arm)
        if self.data["scan"].get("fall_in_kl") != fall:
            self.data["scan"]["fall_in_kl"] = fall
            self.progress.save()
        return sorted(rescue, key=lambda layer: (-fall[layer] / self.cost[layer], layer))

    def select(self, budget, cap, ranked, picked, baseline):
        spent = sum(self.cost[layer] for layer in picked)
        current = baseline
        while True:
            feasible = [layer for layer in ranked if layer not in picked and self.cost[layer] <= cap - spent]
            if not feasible:
                break
            trials = []
            for layer in feasible[:LOOKAHEAD]:
                if picked:
                    arm = self.measure(f"trial/{budget}/{len(picked) + 1}/{layer}",
                                       self.names - picked - {layer}, splits=("choose",), add=layer)
                else:
                    arm = self.data["arms"][f"only_float/{layer}"]
                kl = choose_kl(arm)
                trials.append(((current - kl) / self.cost[layer], layer, kl))
            gain, layer, kl = max(trials, key=lambda trial: trial[0])
            if gain <= 0:
                break
            picked.add(layer)
            spent += self.cost[layer]
            current = kl
        return spent, current


def choose_kl(arm):
    return arm["metrics"]["choose"]["kl"]


def quantizer_recipe(layers, picked):
    from litert_quantizer import recipe, recipe_manager, qtyping
    from litert_quantizer.algorithm_manager import AlgorithmName

    manager = recipe_manager.RecipeManager()
    manager.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    for name in picked:
        manager.add_quantization_config(own_scope_regex(layers[name]["regex"]), qtyping.TFLOperationName.FULLY_CONNECTED,
                                        algorithm_key=AlgorithmName.NO_QUANTIZE)
    return manager.get_quantization_recipe()


def write_recipes(out, data):
    identity = {key: data["identity"][key] for key in ("model", "revision")}
    for key, plan in data["budgets"].items():
        path = out / f"recipe-{key}.json"
        picked = {}
        for name in plan["float_layers"]:
            layer = data["layers"][name]
            picked[name] = dict(shape=layer["shape"], regex=own_scope_regex(layer["regex"]))
            for field in ("stock_subgraphs", "tied_lookup"):
                if field in layer:
                    picked[name][field] = layer[field]
        write_json(picked_manifest_path(path), dict(identity=identity, layers=picked))
        write_json(path, quantizer_recipe(picked, picked))


def load_checkpoint(model_id, snap):
    cfg = read_json(snap / "config.json")
    if cfg.get("auto_map") and not native_model_type(cfg.get("model_type")):
        raise ValueError(f"{model_id} requires model code outside Transformers")
    if cfg.get("quantization_config") or (snap / "adapter_config.json").exists():
        raise ValueError(f"{model_id} must supply standalone, unquantized source weights")
    gen_path = snap / "generation_config.json"
    gen = read_json(gen_path) if gen_path.exists() else {}
    tok = transformers.AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
    model = load_model(snap, stop_ids(gen, cfg, tok.eos_token_id),
                       gen.get("pad_token_id", tok.pad_token_id)).cpu()
    return model, tok, cfg, gen


def load_source(progress, snap):
    """Load and populate a resumable diagnostic run without a stock export."""
    model, tok, cfg, gen = load_checkpoint(progress.data["identity"]["model"], snap)
    source_rows(progress, model, tok, cfg, gen)
    return model, tok


def measure(model_id, revision, snapshot, out, *, stock, content="string"):
    torch.set_num_threads(8)
    identity = dict(model=model_id, revision=revision, prompts=calibration_specs(), content_form=content)
    # Only the diagnostic CLI resumes earlier runs and checkpoints each trial.
    progress = Progress(None, identity)
    model, tok, cfg, gen = load_checkpoint(model_id, snapshot)
    emulation = Emulation(model, quantize_lookups=True)
    bind_stock_subgraphs(*inspect_weights(stock, bundle=True), emulation.metadata)
    source_rows(progress, model, tok, cfg, gen)
    study = Study(progress, model, tok, emulation=emulation)
    baseline = study.measure("int8", study.names)
    ranked = study.scan(baseline)
    picked = set()
    spent, _ = study.select("0.1", study.int8_bytes // 10, ranked, picked, choose_kl(baseline))
    if not picked:
        raise ValueError("no beneficial layers fit the 0.1 budget")
    study.measure("picked/0.1", study.names - picked, extra_bytes=spent)
    progress.data["budgets"]["0.1"] = dict(float_layers=sorted(picked))
    write_recipes(out, progress.data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stock", required=True, type=Path)
    parser.add_argument("--content", choices=("string", "parts"), default="string")
    args = parser.parse_args()
    import resource
    import sys

    try:
        measure(args.model, args.revision, args.snapshot, args.out, stock=args.stock, content=args.content)
    finally:
        print(f"measurement_ru_maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", file=sys.stderr)
