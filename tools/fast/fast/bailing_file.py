"""Read a newly packed Ling model using the tensor indices of the proved graph."""
from types import SimpleNamespace

from .container import Container, Source
from .errors import Refused
from .experts import Inside
from .graph import WEIGHT
from .old_graph import Model, OUTSIDE
from .pack import JOINED
from .stored import StoredMatrix, StoredRow


def reread(path, graph, matrices):
    """Check every occurrence, including the filters in composite bodies.
    Packing appends scales but cannot renumber any tensor in the proof.
    """
    container = Container(path)
    sections = [s for s in container.sections if s.kind == "TFLiteModel" and "decode" in Model(container.source, s.begin).signature_names]
    if len(sections) != 1:
        raise Refused("Use a file with one decoder.")
    section, = sections

    def weights(group):
        name, _, other = group.partition(":")
        return container.weights_of(other.lower() or section.model_type) if name == OUTSIDE else None

    model = Model(container.source, section.begin, weights)
    proof = Model(Source(graph))
    found = {}

    def signatures(m):
        result = {}
        for name in m.signature_names:
            call = m.signature(name)
            result[name] = (next(i for i in range(len(m._subgraphs)) if m.graph(i) is call.graph),
                            {k: v.index for k, v in call.inputs.items()}, {k: v.index for k, v in call.outputs.items()})
        return result

    if signatures(proof) != signatures(model):
        raise Refused("The inputs or outputs changed during packing.")

    def edges(g):
        return [(op.kind, op.body, op.attributes, [x.index if x else -1 for x in op.inputs], [x.index for x in op.outputs])
                for op in g.operators]

    for i in range(len(proof._subgraphs)):
        before, after = proof.graph(i), model.graph(i)
        if len(after.tensors) < len(before.tensors) or edges(before) != edges(after):
            raise Refused(f"The operators of graph {i} changed during packing.")
        for t in before.tensors:
            bound = after.tensors[t.index]
            if not t.name.startswith(WEIGHT):
                if (bound.shape, bound.type) != (t.shape, t.type):
                    raise Refused(f"The size or type of tensor {t.index} changed during packing.")
                continue
            name = t.name[len(WEIGHT):]
            layer, _, role = name.rpartition(".")
            if not bound.place or bound.shape != t.shape:
                raise Refused(f"Check the stored shape and location of {name}.")
            names = [name] if name in matrices else [f"{layer}.{part}" for part in JOINED[role]]
            start = 0
            for part in names:
                target = matrices[part]
                if getattr(target, "inside", False):
                    stored = Inside(after, bound)
                elif len(t.shape) != 2 or getattr(target, "inkling", False):
                    stored = StoredRow(after, bound)
                else:
                    stored = StoredMatrix(after, bound, [(start, target.shape[0])])
                start += target.shape[0]
                other = found.setdefault(part, stored)
                if stored.shape != target.shape or not other.same_binding(stored):
                    raise Refused(f"Check the copies of {part} in the file.")
    return SimpleNamespace(model=model, matrices=found)


def part(layer, settings, default):
    if not layer:
        return default
    linear = settings["layer_types"][int(layer[1])] == "linear_attention"
    roles = {
        "self_attn.g_proj": "output_gate" if linear else "head gate", "self_attn.b_proj": "b",
        "self_attn.conv1d": "filter", "self_attn.o_norm": "norm in front of z",
        "self_attn.forget_gate.A_log": "rate", "self_attn.forget_gate.dt_bias": "a_bias",
        "self_attn.forget_gate.f_proj": "forget", "self_attn.q_a_proj": "qa", "self_attn.q_b_proj": "qb",
        "self_attn.kv_a_proj_with_mqa": "kva", "self_attn.kv_b_proj": "kvb",
        "self_attn.q_a_layernorm": "qn", "self_attn.kv_a_layernorm": "kn",
        **{f"self_attn.{k}_conv1d": f"{k} filter" for k in "qkv"},
    }
    return roles.get(layer[2], default)


def vectors(found, settings):
    """The CPU and GPU read the four filter rows in time order and the precomputed negative rate."""
    import numpy as np
    from .check_sources import Tensor

    for i, kind in enumerate(settings["layer_types"]):
        if kind != "linear_attention":
            continue
        separate = [(i, f"{k} filter") in found for k in "qkv"]
        if any(separate) and (not all(separate) or (i, "filter") in found):
            raise Refused(f"Give one joined filter or three separate filters in layer {i}.")
        if (i, "rate") not in found:
            raise Refused(f"Give the logarithm of each decay rate in layer {i}.")
        if all(separate):
            parts = [found.pop((i, f"{k} filter")) for k in "qkv"]
            data = np.concatenate([p.floats(0, len(p.data)) for p in parts]).T
            found[i, "filter"] = Tensor(data, "F32", data.shape, 1.)
        log = found[i, "rate"]
        rate = (-np.exp(log.floats(0, len(log.data)).astype("f8"))).astype("<f4")
        found[i, "rate"] = Tensor(rate, "F32", rate.shape, 1.)


def fold(found, settings):
    """The matrices beside the cache as the file should have them, from the four of the original."""
    from .check_latent import Fold
    from .record import Latent

    plain, turned, rank = (settings[k] for k in ("qk_nope_head_dim", "qk_rope_head_dim", "kv_lora_rank"))
    c = SimpleNamespace(latent=Latent(settings["q_lora_rank"], rank, plain, settings["v_head_dim"], True), heads=settings["num_attention_heads"],
                        hidden=settings["hidden_size"], turned=turned, head_dim=rank + turned)
    for i, kind in enumerate(settings["layer_types"]):
        if kind == "linear_attention":
            continue
        parts = [found.pop((i, name), None) for name in ("kvb", "qb", "kva", "o")]
        if None in parts:
            raise Refused(f"Give all matrices of the attention in layer {i}.")
        for name, role, source in zip(("qb", "kva", "o"), ("q", "kv", "o"), parts[1:], strict=True):
            found[i, name] = Fold(c, role, source, parts[0])


def positive_rates(matrices, config, form):
    """Use the positive rate only in the signatures that ask for it."""
    import numpy as np
    from .condition import Row

    joined = [parts.get("kimi_norm") == "joined" for parts in form.values()]
    if any(joined):
        for i in config.conv_layers:
            name = f"{i}.rate"
            matrices[f"{i}.positive_rate"] = Row(-np.frombuffer(matrices[name].codes(0, 1), "<f4"))
            if all(joined):
                del matrices[name]
