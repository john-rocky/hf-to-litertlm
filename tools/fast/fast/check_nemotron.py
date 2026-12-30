"""Locate Nemotron-H products by depth since the last cache, independently of tensor names."""
from copy import copy

import numpy as np

from .check_stopped import NotFinished
from .errors import Refused


def places(blocks, back):
    layer = depth = 0
    for i, block in enumerate(blocks):
        if block == "-":
            yield i, ("up",), (layer, depth + 1)
            depth += 2
            yield i, ("down",), (layer, depth)
        else:
            yield i, ("z", "channels", "dt") if block == "M" else ("q", "k", "v"), (layer, depth + 1)
            layer, depth = i + 1, 1
            yield i, ("o",), (layer, depth)
    if back:
        depth += 1
        yield None, ("back",), (layer, depth)
    yield None, ("head",), (layer, depth + 1)


def original(folder, settings, blocks):
    from .check_rounding import Tensor, _tensors
    from .nemotron import schedule

    if schedule(settings) != tuple(blocks):
        raise Refused("The block schedule differs from the original. Check config.json.")
    source, found = _tensors(folder), {}

    def take(name):
        if name.startswith("backbone."):
            other = "model." + name.removeprefix("backbone.")
            if other in source:
                if name in source:
                    raise Refused(f"The checkpoint has both {name} and {other}. Keep only one copy.")
                name = other
        if name not in source:
            raise Refused(f"The checkpoint lacks {name}. Check the original model.")
        return Tensor(*source.pop(name), 1.)

    tied = settings.get("tie_word_embeddings", False)
    found[None, "table"] = take("backbone.embeddings.weight")
    found[None, "last norm"] = take("backbone.norm_f.weight")
    found[None, "head"] = found[None, "table"] if tied else take("lm_head.weight")
    if tied:
        source.pop("lm_head.weight", None)  # read_model already checks both copies
    for i, kind in enumerate(blocks):
        layer = f"backbone.layers.{i}."
        found[i, "first norm"] = take(layer + "norm.weight")
        mixer = layer + "mixer."
        if kind != "M":
            for key in ("up", "down") if kind == "-" else "qkvo":
                found[i, key] = take(mixer + key + "_proj.weight")
            continue
        found[i, "o"] = take(mixer + "out_proj.weight")
        for key, name in (("filter", "conv1d.weight"), ("conv_bias", "conv1d.bias"), ("out_norm", "norm.weight"),
                          ("dt_bias", "dt_bias"), ("skip", "D"), ("rate", "A_log")):
            found[i, key] = take(mixer + name)
        found[i, "filter"].data = found[i, "filter"].data.T
        rate = found[i, "rate"]
        values = rate.floats(0, len(rate.data))
        with np.errstate(over="ignore"):
            rate.data, rate.brain = (-np.exp(values.astype("f8"))).astype("<f4"), False
        if not (np.isfinite(rate.data) & (rate.data < 0)).all():
            raise NotFinished(f"{mixer}A_log in the original gives an invalid rate. Replace the damaged checkpoint and try again.")
        projection = take(mixer + "in_proj.weight")
        end = found[i, "o"].data.shape[1]
        for key, rows in zip(("z", "channels", "dt"), np.split(projection.data, [end, -len(rate.data)])):
            part = found[i, key] = copy(projection)
            part.data = rows
    return found, list(source), 1, 1, tied


def gains(original, blocks):
    found = {"norm": original[None, "last norm"]}
    for i, block in enumerate(blocks):
        found[f"{i}.in_norm"] = original[i, "first norm"]
        if block == "M":
            for key in ("filter", "conv_bias", "out_norm", "dt_bias", "skip", "rate"):
                found[f"{i}.{key}"] = original[i, key]
    return found


def compare_gains(graph, signature, wanted):
    sub = graph.subgraph(signature)
    seen = set()
    for op in sub.operators:
        for i in op.inputs:
            if i < 0:
                continue
            t = sub.tensors[i]
            name = t.name.decode()
            if name in wanted:
                seen.add(name)
                weight = wanted[name]
                stored = graph.constant(t).ravel()
                if name.endswith(".rate"):
                    # A single-precision exponential is up to 3 steps off on some processors. Negative floats have consecutive bit patterns.
                    rates = weight.data.ravel()
                    if (stored.dtype != rates.dtype or stored.shape != rates.shape or not (np.isfinite(stored) & (stored < 0)).all()
                            or np.any(np.abs(stored.view("<i4").astype("i8") - rates.view("<i4")) > 3)):
                        yield f"{name} differs from the original"
                    continue
                values = weight.floats(0, len(weight.data)).ravel()
                if not np.isfinite(values).all():
                    raise NotFinished(f"{name} in the original is not finite. Replace the damaged checkpoint and try again.")
                if not np.array_equal(stored, values):
                    yield f"{name} differs from the original"
    if signature == "decode" and (missing := wanted.keys() - seen):
        yield f"the graph lacks {min(missing)}"
