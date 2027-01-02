"""Read the schedule of a Nemotron-H file and check it against the graphs.

The note distinguishes dense blocks, which have no ports. Recover dimensions from
decode. As for paired layers, the proof then uses the places of the weights.
"""
import math
from types import SimpleNamespace

import numpy as np

from . import metadata, precision
from .errors import Refused
from .read_hf import shapes
from .experts import Experts, branches
from .fields import open_graph
from .record import Mixture, NemotronConfig
from .squared_relu import Folded, recover, routed
from .stored import StoredMatrix, StoredRow


def dimensions(call, blocks, tensors):
    vocab, hidden = tensors["head"].shape
    eps = next(op.attributes["epsilon"] for op in call.graph.operators if op.kind == "odml.rms_norm")
    cache = call.inputs["mask"].shape[-1]
    heads, keys, width = 1, 1, 16
    if "*" in blocks:
        i = blocks.index("*")
        _, keys, _, width = call.inputs[f"kv_cache_k_{i}"].shape
        heads = tensors[f"{i}.o"].shape[1] // width
    ffn = tensors[f"{blocks.index('-')}.up"].shape[0] if "-" in blocks else hidden
    h, d, s, groups = 0, 16, 16, 1
    if "M" in blocks:
        i = blocks.index("M")
        _, h, s, d = call.inputs[f"kv_cache_mr_{i}"].shape
        if d == 16 and h == 5 * math.prod(tensors[f"{i}.dt_bias"].shape):
            h, d = h // 5, 80
        channels = call.inputs[f"kv_cache_mc_{i}"].shape[-1]
        groups = (channels - h * d) // (2 * s)
    expert = {}
    if "E" in blocks:
        layers = tuple(i for i, b in enumerate(blocks) if b == "E")
        parts = branches(call)
        if len(parts) != len(layers):
            raise Refused("Use one expert operator per E block.")
        mixtures = [routing(part) for part in parts]
        if len({(m, m.square) for m in mixtures}) != 1 or len({part.inside for part in parts}) != 1:
            raise Refused("Check the expert sizes and the MUL of the routed shares in every E block of decode.")
        m = mixtures.pop()
        shared = m.inside * m.width or tensors[f"{layers[0]}.up"].shape[0]
        expert = dict(activation="relu2", expert_layers=layers, mixture=m, shared_width=shared)
    return NemotronConfig(len(blocks), hidden, heads, keys, width, ffn, vocab, cache, 10000., eps,
                          prefill_input="tokens", blocks=blocks, **expert, mamba_heads=h, mamba_width=d, state_size=s,
                          groups=groups, back="back" in tensors, q_scale=float(np.float32(width ** -.5)))


def prompt_weight(model):
    for name in model.signature_names:
        if name != "decode":
            for part in branches(model.signature(name)):
                return float(part.moe.inputs[-1].values().flat[0])
    return None


def joined_input(old):
    return any(op.kind == "FULLY_CONNECTED" and op.inputs[1].name.endswith(".in_proj") for op in old.decode.graph.operators)


def short_steps(old):
    """In decode the step is transposed, or the routing factor sits inside moe."""
    ops = old.decode.graph.operators
    made = {t: op for op in ops for t in op.outputs}
    for op in ops:
        if op.kind == "custom operator gated_delta_update":
            step = made[op.inputs[3]]
            if step.kind == "GATHER":
                step = made[step.inputs[0]]
            return step.kind == "TRANSPOSE"
    if old.experts:
        part = next(iter(old.experts.parts["decode"].values()))
        shares = made[part.moe.inputs[1]]
        return (made[shares.inputs[0]] if part.inside else shares).kind == "DIV"
    live = old.decode.inputs.get("param_tensor")
    if any(op.kind == "odml.sdpa_transposed" and live in op.inputs for op in ops):
        return True
    # Two matrix products can share one mask row across all query heads.
    return (old.config.heads > old.config.kv_heads and any(op.kind == "odml.runtime_bmm" for op in ops)
            and any(op.kind == "SELECT_V2" and tuple(op.inputs[0].shape) == (1, 1, 1, old.config.cache) for op in ops))


def routing(part, square=None):
    op, a = part.moe, part.moe.attributes
    if (op.inputs[3] is not op.inputs[5] or a["activation"] != "gelu_tanh"
            or part.weights["router"].type != "INT8"):
        raise Refused("Use an 8-bit router and shared up codes for Nemotron-H.")
    product, total = part.scale()
    if not product or product.kind != "DIV":
        kind = product.kind if product else "DIV"
        raise Refused(f"Check {kind} in {part.name}. Scale only the normalized routed shares.")
    total, weight = routed(op.inputs[-1].values(), part.inside, total, lambda: prompt_weight(part.model), op.inputs[-1].name)
    if square is None:
        square = recover(op.inputs[4].values(), op.inputs[6].values(), weight)
    elif square.weight != weight and not (weight is None and isinstance(square, Folded)):
        raise Refused("Use the same expert factors in every graph.")
    if weight is None:
        total /= square.weight
    block = next((w.shape[-1] // s.shape[-1] for w, s in zip(op.inputs[3:9:2], op.inputs[4:9:2]) if s.shape[-1] > 1), 0)
    return Mixture(a["num_experts"] - part.inside, a["num_active_experts"] - part.inside, a["hidden_dim"], "sigmoid",
                   int(a["weight_type"][3:]), block, gate=False, bias=True, total=total, inside=part.inside, square=square)


def load(old):
    blocks = tuple(old.section.items["nemotron_h"])
    if not blocks or set(blocks) - set("M*-E") or not precision.fact(old.section):
        raise Refused("Check the Nemotron-H schedule and the 32-bit activation setting in the file.")
    graph = old.decode.graph
    tensors = {t.name: t for t in graph.tensors if t.place}
    try:
        c = old.config = dimensions(old.decode, blocks, tensors)
    except (ValueError, KeyError, StopIteration, ZeroDivisionError) as e:
        raise Refused(f"Check the block sizes and ports of the Nemotron-H decoder ({e}).") from None
    notes = [s for s in old.container.sections if s.kind == "ExecutorMetadataProto"]
    if len(notes) != 1 or bytes(old.container.data(notes[0])) != metadata.caches(c).SerializeToString(deterministic=True):
        raise Refused("The state buffers disagree with the Nemotron-H schedule. Rebuild the file from the original.")
    old.matrices, old.biases, rows = {}, {}, {}
    for name, size in shapes(c).items():
        layer, _, role = name.rpartition(".")
        if role.startswith("expert_") or (role in ("up", "down") and int(layer) in c.expert_layers and c.mixture.inside):
            continue
        joined = layer + ".qkv"
        runs = None
        if role in ("q", "k", "v") and joined in tensors:
            start = {"q": 0, "k": c.heads, "v": c.heads + c.kv_heads}[role] * c.head_dim
            runs = [(start, size[0])]
        if role in ("z", "channels", "dt") and layer + ".in_proj" in tensors:
            joined, gates = layer + ".in_proj", c.mamba_heads * c.mamba_width
            if tensors[joined].shape != (gates + c.channels + c.mamba_heads, c.hidden):
                raise Refused(f"Check the size of {joined} in decode.")
            runs = [({"z": 0, "channels": gates, "dt": gates + c.channels}[role], size[0])]
        tensor = tensors.get(joined if runs else name)
        row = len(size) == 1 or role == "filter"
        shape = (1, math.prod(size)) if row else size
        if tensor is None:
            raise Refused(f"The Nemotron-H schedule needs {name} in decode. Check the checkpoint and block order.")
        weight = (StoredRow if row else StoredMatrix)(graph, tensor, runs)
        if weight.shape != shape:
            raise Refused(f"Check {name} in decode. Its size must be {shape}.")
        if row:
            values = tensor.values()
            if not np.isfinite(values).all() or role == "rate" and np.any(values >= 0):
                raise Refused(f"Check {name}. Nemotron-H needs finite constants and negative rates.")
            old.biases[weight.at] = name
        old.matrices[name], rows[name] = weight, runs
    for signature in old.model.signature_names:
        call = old.model.signature(signature)
        for t in call.graph.tensors:
            if t.place and t.name in tensors and (t.name in old.matrices or t.name.endswith(".in_proj")) and t.place != tensors[t.name].place:
                raise Refused(f"Use the same {t.name} in {signature} and decode.")
    first = f"{blocks.index('*')}." if "*" in blocks else ""
    old.roles = SimpleNamespace(first=first, rows=rows)
    old.experts = old.front = None
    if c.mixture:
        old.experts = Experts(old.model, open_graph(old.container, old.section), c, branches(old.decode))
        old.matrices.update(old.experts.matrices)
    old.passes = old.in_pieces = old.is_wide = False
