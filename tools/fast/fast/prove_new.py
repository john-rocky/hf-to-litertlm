"""Compare each generated graph signature with the reference decoder for the supplied configuration.
Use substitute weights and a numerical tolerance."""
from dataclasses import replace

import numpy as np

from . import accounted, progress
from .container import Source
from .graph import WEIGHT
from .old_graph import Model
from .operators import PASS
from .pack import JOINED
from .prove import LIMIT
from .read_lm import prove_model
from .simulate import Stacked


def stand_in_by_name(weights):
    """The stand-ins for a graph that names its weights, as decoder.write_graph makes it."""

    def stand_in(tensor):
        if not tensor.name.startswith(WEIGHT):
            return None
        name = tensor.name[len(WEIGHT) :]
        layer, _, role = name.rpartition(".")
        if name in weights.shapes and role.startswith("expert_"):
            return weights(name)
        if name in ("cos", "sin"):
            return weights(name)  # a row for every position, also where the proof has a short cache
        if role == "a_log" and name not in weights.shapes:
            return np.log(-weights(f"{layer}.rate")).astype("f4").astype("f8")
        if role == "filter" and tensor.shape[1] == 5:
            return np.pad(weights(name), (tensor.shape[-1], 0)).reshape(tensor.shape)
        parts = [weights(f"{layer}.{n}") for n in JOINED[role]] if role in JOINED else [weights(name)]
        if isinstance(parts[0], np.ndarray):
            return np.concatenate(parts).reshape(tensor.shape)
        return parts[0] if len(parts) == 1 else Stacked([(m, 0, m.shape[0]) for m in parts])

    return stand_in


def prove_graph(graph, config, weights, limit=LIMIT, front=None, rounded=True):
    """Shows that every signature of the graph `graph` (bytes) computes the decoder of `config`. Its constants have 32 bits, so the scale of q has too."""
    source = Source(graph)
    accounted.check(Model(source))
    scale = np.float32(config.q_scale)
    if config.passing_norm:  # the scale sits in a gain, and the gain is what has 32 bits
        scale = np.float32(np.float32(PASS) * scale) / np.float64(PASS)
    config = replace(config, q_scale=float(scale))
    progress.step("comparing the new graph with a plain decoder")
    front = front and front.of_new(Model(source))
    if config.conv_layers and not config.mamba_heads:
        weights = weights.quiet(config)
    return prove_model(lambda sizes: Model(source, sizes=sizes), config, weights, stand_in_by_name(weights), limit=limit, front=front, rounded=rounded)
