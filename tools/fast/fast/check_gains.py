"""Match the norm gains and learned attention scores to the checkpoint."""
from collections import defaultdict

import numpy as np

from . import check_expert_weights
from .check_file import TYPE
from .check_stopped import NotFinished
from .product_places import sink_columns

NORM_MOVE = .1


def compare_gains(graph, signature, gains, all_of_them, spread, groups, last_input, trained=False, rank_steps=()):
    """What is wrong with the vectors that a graph multiplies by. Those of one place are compared in the order of the graph. `spread`: every gain
    of the hidden state is one number for all channels. `groups`: its norms run over so many groups of channels, each beside a row of ones."""
    sub, (inputs, outputs) = graph.subgraph(signature), graph.ports(signature)
    beside = graph.counter(signature)  # belongs to no layer
    here = {tensor: (int(name.rsplit("_", 1)[1]) + 1, 0) for name, tensor in inputs.items() if name.startswith("kv_cache") and name not in beside}
    sizes, found = {t.data.size for _, _, t in gains.values()}, defaultdict(list)
    sinks = any("gain sinks" in words for _, words, _ in gains.values())
    columns = set(sink_columns(graph, sub, graph.slots())) if sinks else set()
    rows = [(place, t.floats(0, len(t.data)).ravel()) for place, _, t in gains.values()]
    if any(not np.isfinite(x).all() for _, x in rows):
        raise NotFinished("A gain in the original is not finite. Replace the damaged checkpoint and try again.")
    equal, ones, wrong = {(place, float(x[0])) for place, x in rows if np.all(x == x[0])}, np.ones(max(sizes) // groups, "f4"), []
    for op in sub.operators:
        place, name = max((here[i] for i in op.inputs if i in here), default=(0, 0)), graph.name(op)
        stored = [i for i in op.inputs if i >= 0 and i not in here and sub.tensors[i].type == TYPE.FLOAT32 and graph.stored(sub.tensors[i]) is not None]
        norm = name in ("odml.rms_norm", "odml.qkv_norm_rope")
        sure = spread and name == "odml.rms_norm"  # what stands beside the state there is its gain, whatever the numbers are
        if name == "FULLY_CONNECTED":
            place = place[0], place[1] + 1
        elif check_expert_weights.is_moe(graph, op):
            place = place[0], 3
        elif name != "EMBEDDING_LOOKUP" and id(op) not in rank_steps:
            values = [graph.constant(sub.tensors[i]).ravel() for i in stored]
            if name == "MUL" and len(stored) == 1 and (sub.tensors[stored[0]].name or b"").endswith(b".positive_rate"):
                values = [-values[0]]
            if sure and groups > 1 and not all(np.array_equal(x, ones) for x in values):
                wrong.append(f"a norm of layer {place[0]} does not run over {groups} groups of channels with nothing but ones beside it")
            # a row of equal numbers is a scale of the graph's own, unless the original has such a gain in this place. Zeros and ones outside a norm are a mask of its own
            if id(op) in columns:
                found[0, 0] += values  # Even a row of zeros and ones is a learned sink here.
            else:
                found[place] += [x for x in values if x.size in sizes and (sure or (norm or not np.isin(x, (0, 1)).all()) and not np.all(x == x[0]) or (place, float(x[0])) in equal)]
        here.update({i: place for i in op.outputs})
    def matches(tensor, value):
        x = tensor.floats(0, len(tensor.data)).ravel()
        if not trained:
            return np.array_equal(x, value)
        return x.shape == value.shape and np.all(np.abs(x - value) <= NORM_MOVE * np.abs(x).mean())

    last = max(layer for (layer, _), *_ in gains.values())
    for place in {place for place, *_ in gains.values()}:
        wanted, there = [(words, t) for at, words, t in gains.values() if at == place], found.get(place, [])
        if place == (0, 0) and any("gain sinks" in words for words, _ in wanted):
            # Sink gains follow the first norm in layer order. Only the last is absent in a cache-only prompt.
            if "logits" not in outputs:
                wanted = wanted[:-1]
        elif not all_of_them and "logits" not in outputs and place >= last_input and len(there) < len(wanted):
            # Only the last projection and what follows it can lose gains in a cache-only prompt.
            if spread or place == last_input:  # the last key is still needed
                wanted = [w for w in wanted if not (place[0] == last or place == last_input and ("gain qn" in w[0] or "gain idx_qn" in w[0]))]
            else:
                wanted = [w for w in wanted if any(matches(w[1], x) for x in there)]
        for n, (words, tensor) in enumerate(wanted):
            if n >= len(there) or not matches(tensor, there[n]):
                wrong.append(f"{words} is not the original's")
    return wrong
