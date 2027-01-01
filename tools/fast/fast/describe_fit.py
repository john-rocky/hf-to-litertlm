"""Fit checkpoint layouts and arithmetic from module observations. This side runs without torch."""
import json
import re
from contextlib import contextmanager
from dataclasses import fields, replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import hf_config as hf
from . import read_hf, reference
from .errors import Refused
from .plain_experts import plain

LIMIT = 1e-4
LAYER = re.compile(r"model\.layers\.(\d+)\.(.*)")


@contextmanager
def registry(kind, proposed=None):
    """Hide the original even from read_hf. The CLI runs one experiment per process at a time."""
    with patch.dict(hf.TYPES), patch.dict(hf.DECODERS), patch.dict(hf.HYBRIDS), patch.dict(hf.WHOLES):
        hf.HYBRIDS.pop(kind, None)
        hf.WHOLES.pop(kind, None)
        for entries in (hf.TYPES, hf.DECODERS):
            entries.pop(kind, None)
            if proposed is not None:
                entries[kind] = proposed
        yield


def distance(x, y):
    if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        return float("inf")
    return float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(x))), 1e-12))


def statement(kind, entry):
    default = hf.Type(entry.name)
    parts = [repr(entry.name)]
    for field in fields(entry):
        v = getattr(entry, field.name)
        if v != getattr(default, field.name):
            parts.append(f"{field.name}={v!r}")
    return f"TYPES[{kind!r}] = Type(" + ", ".join(parts) + ")"


def paths(weights):
    return {match[2] if (match := LAYER.fullmatch(k)) else k for k in weights}


def pattern(t):
    roles = set(hf.LAYER) - {"qn", "kn", "q_bias", "k_bias", "v_bias"}
    if t.config.get("qk_norm"):
        roles |= {"qn", "kn"}
    if t.config.get("qkv_bias"):
        roles |= {"q_bias", "k_bias", "v_bias"}
    if t.config.get("norms_behind"):
        roles -= {"in_norm", "post_norm"}
    for joined in t.joined:
        roles -= set(read_hf.JOINED[joined])
    names = {**hf.ENDS, **hf.LAYER, **t.tensors}
    return {names[k] for k in roles | t.tensors.keys() | hf.ENDS.keys()} | set(t.joined.values()) | set(t.other.values())


def nearest(settings, weights):
    actual = paths(weights)
    keys = settings.keys() - hf.SILENT - hf.HANDLED

    def score(item):
        t = item[1]
        options = set(t.keys.split()) | t.must.keys() | set(t.sizes.values())
        return 4 * len(pattern(t) ^ actual) + len(keys ^ options)

    return sorted(hf.DECODERS.items(), key=score)


def gain_offset(call, gain, epsilon, centered=False):
    """A stored gain can be an increment over one. A constant gain would hide some order errors."""
    x, y = call.inputs[0], call.outputs[0]
    if x.shape != y.shape or gain.shape != x.shape[-1:]:
        return None
    for extra in (0, 1):
        if distance(y, reference.norm(x, gain + extra, epsilon, centered=centered)) <= LIMIT:
            return extra
    return None


def feed_forward(calls, weights):
    """Find a gated product even when all three matrices have unfamiliar names.

    Compare the input to the third projection to both possible orders on the shared input.
    Infer a layout only if the first dense layer has a unique match.
    """
    rows = []
    for call in calls:
        match = LAYER.fullmatch(call.name)
        if not match or match[1] != "0" or call.name + ".weight" not in weights:
            continue
        if weights[call.name + ".weight"].ndim == 2 and call.inputs and call.outputs:
            rows.append((match[2] + ".weight", call.inputs[0], call.outputs[0]))
    matches = []
    for (gate, x, g), (up, z, u) in permutations(rows, 2):
        if g.shape != u.shape or not np.array_equal(x, z):
            continue
        for down, y, _ in rows:
            if down in (gate, up) or y.shape != u.shape:
                continue
            for fn in ("silu", "gelu"):
                if distance(y, reference.ACTIVATIONS[fn](g) * u) < LIMIT:
                    matches.append((dict(gate=gate, up=up, down=down), fn))
    return matches[0] if len(matches) == 1 else None


def layout(c, name, weights, calls, effects, start):
    """Keep the neighbour's choices where the tensors agree. Fit renamed roles and fused projections locally."""
    names = paths(weights)
    tensors, joined = {}, {}
    config, other, sizes = {}, {}, {}
    mixed, by_head = "", ()
    layers = c.get("layer_types") or ()
    aliases = [start] + [t for t in hf.DECODERS.values() if t != start]

    def find(role, *extra):
        candidates = [t.tensors.get(role) for t in aliases]
        return next((n for n in [hf.LAYER.get(role), hf.ENDS.get(role), *candidates, *extra] if n in names), None)

    for role in (*hf.ENDS, *hf.LAYER, "head_gate", "attn_post_norm", "ffn_post_norm", "expert_router", "shared_gate", "expert_bias"):
        found = find(role)
        if found and found != (hf.LAYER | hf.ENDS).get(role):
            tensors[role] = found
    if find("q_bias"):
        config["qkv_bias"] = True
    if find("in_norm") and not find("post_norm"):
        config["side_by_side"] = True
    if "self_attn.out_proj.weight" in names:
        tensors["o"] = "self_attn.out_proj.weight"
    if "post_ffn_norm.weight" in names and "post_operator_norm.weight" in names:
        tensors.update(attn_post_norm="post_operator_norm.weight", ffn_post_norm="post_ffn_norm.weight")
        config["extra_norms"] = True
    elif find("ffn_post_norm"):
        if find("in_norm"):
            config["extra_norms"] = True
        else:
            config["norms_behind"] = True
    else:
        tensors.pop("attn_post_norm", None)
    if find("head_gate", "self_attn.g_proj.weight"):
        config["head_gates"] = True
        tensors["head_gate"] = find("head_gate", "self_attn.g_proj.weight")
        # read_hf normalises this spelling before matching a role.
        if c["model_type"] == "lfm3":
            tensors["head_gate"] = tensors["head_gate"].replace(".g_proj.", ".gate_proj.")
    for role, word in (("qn", "query"), ("kn", "key")):
        n = find(role, f"self_attn.{word}_layernorm.weight", f"self_attn.{role[0]}_layernorm.weight")
        if n:
            if n != hf.LAYER[role]:
                tensors[role] = n
            row = next(v for k, v in weights.items() if k.endswith("." + n))
            if role == "qn":
                config["qk_norm"] = "whole" if row.size > c["head_dim"] else start.config.get("qk_norm", "before")
                if config["qk_norm"] == "whole" and row.size == c["head_dim"]:
                    config["qk_norm"] = "before"
    for role, prefix in (("qkv", "qkv"), ("gu", "gate_up")):
        if not find(read_hf.JOINED[role][0]):
            options = [t.joined.get(role) for t in aliases]
            n = next((n for n in options if n in names), None)
            n = n or next((p for p in sorted(names) if prefix in p and p.endswith(".weight") and ".experts." not in p), None)
            if n:
                joined[role] = n
    if not find("gate") and "shared_mlp.input_linear.weight" in names:
        joined["gu"] = "shared_mlp.input_linear.weight"
        tensors["down"] = "shared_mlp.output_linear.weight"
        sizes["ffn"] = "shared_intermediate_size"
    if "norm_eps" in c:
        sizes["norm_eps"] = "norm_eps"
    if "conv" in layers:
        mixed, other = "conv", hf.CONVOLUTION.copy()
    if "linear_attention" in layers:
        mixed = "linear_attention"
        donor = next((t for t in aliases if t.mixed == mixed), None)
        if donor is None:
            raise Refused("There is no known linear attention layout.")
        other = donor.other.copy()
        config.update({k: donor.config[k] for k in ("gate_groups", "log_rate") if k in donor.config})
        if "mlp.shared_expert_gate.weight" in names:
            sizes["ffn"] = "shared_expert_intermediate_size"
            for role in ("gate", "up", "down"):
                tensors[role] = f"mlp.shared_expert.{role}_proj.weight"
            tensors["shared_gate"] = "mlp.shared_expert_gate.weight"
    if "mlp.gate.weight" in names:
        tensors["expert_router"] = "mlp.gate.weight"
    if "mlp.gate.e_score_correction_bias" in names:
        tensors["expert_bias"] = "mlp.gate.e_score_correction_bias"
    if "gu" not in joined and "expert_router" not in tensors and not all(find(r) for r in ("gate", "up", "down")):
        if discovered := feed_forward(calls, weights):
            roles, activation = discovered
            tensors.update({k: v for k, v in roles.items() if v != hf.LAYER[k]})
            if activation != "silu":
                config["activation"] = activation
    q = find("q", "self_attn.q_gate_proj.weight")
    if q and any(k.endswith("." + q) and v.shape[0] == 2 * c["head_dim"] * c["num_attention_heads"] for k, v in weights.items()):
        by_head = ("q", "channel_gate")
        config["channel_gates"] = True
        if q != hf.LAYER["q"]:
            tensors["q"] = q
    less = []
    observed = {a.name: a for a in calls}
    for role in ("in_norm", "post_norm", "qn", "kn", "norm", "ffn_post_norm", "attn_post_norm"):
        path = (hf.LAYER | hf.ENDS | tensors).get(role)
        key = next((k for k in weights if k == path or path and k.endswith("." + path)), None)
        if key and (a := observed.get(key.removesuffix(".weight"))):
            eps = c.get("norm_eps", c.get("rms_norm_eps"))
            offset = gain_offset(a, weights[key], eps)
            if offset is None and role not in ("qn", "kn"):
                offset = gain_offset(a, weights[key], eps, centered=True)
                if offset is not None:
                    config["centered_norms"] = True
            if offset == 1:
                less.append(role)
    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
    keys, must = set(), {}
    for key in c.keys() - hf.SILENT - hf.HANDLED - set(sizes.values()):
        if key in hf.GRANITE.split() or key.startswith("linear_num_") or key in (
            "num_loops", "num_experts", "num_experts_per_tok", "moe_intermediate_size", "linear_value_head_dim",
            "partial_rotary_factor", "no_rope_layers", "no_rope_layer_interval", "full_attention_interval",
            "n_routed_experts", "first_k_dense_replace", "mlp_layer_types", "routed_scaling_factor",
        ):
            keys.add(key)
        elif effects.get(key, {}).get("status") == "unchanged" and key in start.keys.split():
            keys.add(key)
        else:
            must[key] = c[key]
    way = rope.get("rope_type", rope.get("type", "default"))
    # Test the nonlinearity on its actual inputs. Some implementations ignore hidden_act.
    for call in calls:
        if call.name.endswith((".act_fn", ".activation_fn")) and call.inputs and call.outputs and "mlp" in call.name:
            for activation in ("silu", "gelu"):
                if distance(call.outputs[0], reference.ACTIVATIONS[activation](call.inputs[0])) <= LIMIT:
                    if activation != "silu":
                        config["activation"] = activation
                    break
            break
    only = {k: (c[k],) for k, allowed in hf.ONLY.items() if k in c and c[k] not in allowed}
    return hf.Type(name, " ".join(sorted(keys)), dict(sorted(must.items())), config, tensors, joined, mixed, other,
                   by_head, tuple(less), tuple(k for k in (*hf.PICTURES, "partial_rotary_factor") if k in rope),
                   sizes=sizes, only=only, ways=(way,), tied=c.get("tie_word_embeddings", False),
                   near="sliding_attention" in layers)


def checkpoint(folder, settings, weights):
    """A temporary F32 checkpoint. Preserve every name, including aliases of a tied table."""
    (folder / "config.json").write_text(json.dumps(settings))
    header, data = {}, bytearray()
    for name, a in weights.items():
        first = len(data)
        data.extend(a.astype("<f4", copy=False).tobytes())
        header[name] = dict(dtype="F32", shape=list(a.shape), data_offsets=[first, len(data)])
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (folder / read_hf.ONE).write_bytes(len(encoded).to_bytes(8, "little") + encoded + data)


class Product:
    def __init__(self, a, name, trace):
        self.a, self.name, self.trace = a, name, trace

    def times(self, x):
        y = x @ self.a.T
        self.trace[self.name] = (x, y)
        return y


def replay(model, tokens):
    c = model.config
    seen, trace, blocks = set(), {}, {}
    matrices = {k: v if isinstance(v, read_hf.Bank) else Product(v.rows(0, v.shape[0]), k, trace) for k, v in model.weights.items()}
    for k, v in model.vectors.items():
        matrices[k] = np.frombuffer(v.codes(0, 1), "<f4")

    def get(k):
        if k.endswith(".moe"):
            return lambda x: plain(c, get, k[:-3], x, stored=False)
        seen.add(k)
        return matrices[k]

    ids = np.arange(len(tokens))
    empty = lambda *args: np.zeros((c.kv_heads, len(tokens), c.head_dim), "f4")
    stream = reference.decoder(c, get, get("embed").a[tokens], ids, ids, ids[:, None] >= ids, empty, empty,
                               history=reference.before_a_text(c), attention=np.float32,
                               behind=lambda i, x: blocks.update({i: x.copy()}))
    for logits in stream:
        pass
    if unused := matrices.keys() - seen:
        raise Refused(f"The calculation skipped {sorted(unused)}.")
    return logits, trace, blocks


def projections(model, trace):
    """Reassemble the output of each source projection, before folded residual and output scales."""
    groups = {}
    for role, (x, y) in trace.items():
        w = model.weights[role]
        if role == "head" or role.endswith(".expert_router"):
            continue
        # A delta layer adds dt_bias after the module returns. Only projection biases belong here.
        bias = model.vectors.get(role + "_bias") if role.endswith((".q", ".k", ".v")) else None
        if bias:
            y = y + np.frombuffer(bias.codes(0, 1), "<f4")
        name = w.name.removesuffix(".weight")
        groups.setdefault(name, []).append((w.offset, w.run, x, y / w.factor))
    result = {}
    for name, group in groups.items():
        group.sort(key=lambda t: t[0])
        _, run, x, y = group[0]
        if run:
            heads = [part.reshape(len(x), -1, run) for _, _, _, part in group]
            y = np.stack(heads, axis=2).reshape(len(x), -1)
        elif len(group) > 1:
            y = np.concatenate([part for _, _, _, part in group], axis=-1)
        result[name] = x, y
    return result


def compare(model, sample):
    tokens, expected, calls = sample
    actual, trace, blocks = replay(model, tokens)
    score = distance(expected, actual)
    # A small down projection can hide a wrong activation.
    products = projections(model, trace)
    for i, call in enumerate(calls):
        delta = 0.
        layer = call.name.removeprefix("model.layers.")
        if layer.isdecimal():
            delta = distance(call.outputs[0][0], blocks[int(layer)])
        elif call.name in products:
            x, y = call.inputs[0], call.outputs[0]
            a, b = products[call.name]
            delta = max(distance(x.reshape(-1, x.shape[-1]), a), distance(y.reshape(-1, y.shape[-1]), b))
        if delta > LIMIT:
            return i, call.name, delta, score
    return len(calls), "logits" if score > LIMIT else "", score, score


def fit(c, entry, weights, samples, report, *, search=True):
    """Only reopen an arithmetic choice at the first failing boundary."""
    kind = c["model_type"]
    with TemporaryDirectory() as tmp:
        checkpoint(Path(tmp), c, weights)

        def trial(candidate):
            with registry(kind, candidate):
                model = read_hf.read_model(tmp)
            return model, compare(model, samples[-1])

        model, (at, module, delta, _) = trial(entry)
        if search and module and "self_attn" in module and entry.config.get("qk_norm") in ("before", "after"):
            report["retry"] = dict(module=module, field="qk_norm", error=delta if np.isfinite(delta) else None)
            option = "after" if entry.config["qk_norm"] == "before" else "before"
            alternative = replace(entry, config=entry.config | {"qk_norm": option})
            candidate, result = trial(alternative)
            if not result[1] or result[0] > at or result[0] == at and result[2] < delta:
                entry, model = alternative, candidate
                at, module, delta, _ = result
        # Without a per-layer schedule, the context is capped at the window size.
        # Also test the inferred mask past that cap, without extending the writer's limit.
        if module and "self_attn" in module and c.get("sliding_window") and not c.get("layer_types"):
            if model.config.cache > c["sliding_window"]:
                raise Refused("The inferred context exceeds the observed attention window.")
            model = replace(model, config=replace(model.config, window=c["sliding_window"],
                                                  window_layers=tuple(range(model.config.layers))))
            report["window_check"] = "All layers used a sliding window beyond the configured context limit."
        scores = []
        report["errors"] = scores
        for sample in samples:
            at, module, delta, score = compare(model, sample)
            scores.append(score if np.isfinite(score) else None)
            if module:
                report["first"] = sample[2][at].describe() if at < len(sample[2]) else dict(module=module)
                raise Refused(f"The first mismatch is at {module}. Its relative error is {delta:.6g}.")
        return entry
