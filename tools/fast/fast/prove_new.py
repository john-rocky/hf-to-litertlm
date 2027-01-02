"""Compare each generated graph signature with the reference decoder for the supplied configuration.
Use substitute weights and a numerical tolerance."""
from dataclasses import replace

import numpy as np

from . import accounted, half_products, progress, gate
from .container import Source
from .errors import Refused
from .graph import WEIGHT
from .old_graph import Model
from .operators import PASS
from .pack import JOINED
from .plain_experts import Joined, prove_choices, stand_ins
from .prove import LIMIT, Weights
from .read_lm import prove_model
from .simulate import Stacked


class ExpertWeights(Weights):
    """Random numbers for a decoder with experts. A dense part beside them and several chosen experts all add to the same hidden state, so each adds less."""

    def quiet(self, config):
        found = super().quiet(config)
        for layer in config.expert_layers:
            name = f"{layer}.down"
            found.low[name] = found.low.get(name, 1.) * 0.5
        return found


def stand_in_by_name(weights):
    """The stand-ins for a graph that names its weights, as decoder.write_graph makes it."""

    def stand_in(tensor):
        if not tensor.name.startswith(WEIGHT):
            return None
        name = tensor.name[len(WEIGHT) :]
        if name == "embed" and getattr(weights, "lookup_power", 0):
            return weights.lookup()
        layer, _, role = name.rpartition(".")
        if name in weights.shapes and role.startswith("expert_"):
            if role == "expert_router" and tensor.shape[0] == weights.shapes[name][0] + 4:
                return Joined(weights(name), weights(f"{layer}.shared_gate"))
            return weights(name)
        if role == "shared_gate":
            return gate.stand_in(weights(name), tensor.shape)
        if name in ("cos", "sin"):
            return weights(name)  # a row for every position, also where the proof has a short cache
        if role == "positive_rate":
            return -weights(f"{layer}.rate").reshape(tensor.shape)
        if role == "a_log" and name not in weights.shapes:
            return np.log(-weights(f"{layer}.rate")).astype("f4").astype("f8")
        if role == "fade":
            from .pass_graph import fades

            return fades(weights(name), tensor.shape)
        if role == "filter" and 5 in tensor.shape[1:-1]:
            return np.pad(weights(name), (tensor.shape[-1], 0)).reshape(tensor.shape)
        if role in JOINED and name in weights.shapes and any(f"{layer}.{n}" in weights.shapes for n in JOINED[role]):
            raise Refused(f"The graph has both joined and separate weights for {name}.")
        parts = [weights(f"{layer}.{n}") for n in JOINED[role]] if role in JOINED and name not in weights.shapes else [weights(name)]
        if isinstance(parts[0], np.ndarray):
            return np.concatenate(parts).reshape(tensor.shape)
        return parts[0] if len(parts) == 1 else Stacked([(m, 0, m.shape[0]) for m in parts])

    return stand_in


def as_the_graph_holds_it(config):
    """The constants of a graph have 32 bits, so the scale of q has too."""
    scale = np.float32(config.q_scale)
    if config.passing_norm:  # the scale sits in a gain, and the gain is what has 32 bits
        scale = np.float32(np.float32(PASS) * scale) / np.float64(PASS)
    if config.logit_cap:
        # The graph stores the multiplier divided by the cap as one FLOAT32 constant.
        cap = float(np.float32(config.logit_cap))
        config = replace(config, logit_scale=cap * float(np.float32(config.logit_scale / config.logit_cap)), logit_cap=cap)
    return replace(config, q_scale=float(scale))


def prove_graph(graph, config, weights, limit=LIMIT, front=None, rounded=True):
    """Shows that every signature of the graph `graph` (bytes) computes the decoder of `config`."""
    if getattr(config, "sage", False):
        from .sage_reference import prove
        progress.step("comparing the new graph with the Sage-NCP reference")
        return prove(Model(Source(graph)), config, weights)
    if getattr(config, "inkling", False):
        from .inkling_proof import prove
        progress.step("comparing the new graph with the Inkling reference")
        return prove(graph, config, weights)
    if config.parts:
        from .pass_proof import prove
        progress.step("comparing the new graph with a plain decoder")
        return prove(graph, config, weights)
    source, config = Source(graph), as_the_graph_holds_it(config)
    if getattr(config, "hybrid", None):
        from .hybrid_proof import prove

        return prove(Model(source), config, weights)
    accounted.check(Model(source), front, config=config)
    progress.step("comparing the new graph with a plain decoder")
    front = front and front.of_new(Model(source))
    if config.blocks or config.mamba_heads:
        from .mamba import stand_in

        for name in weights.shapes:
            if not config.blocks and name in weights.made:
                continue  # The file reader can supply the original rates and filters.
            if name.endswith((".rate", ".dt_bias", ".filter", ".conv_bias")):
                stand_in(weights, name)
    if config.channels_apart:
        from .mamba import stand_in

        for i in config.conv_layers:
            stand_in(weights, f"{i}.rate")  # a layer forgets, as the real ones do, or the numbers grow with every token
    # With norms behind both residual branches, unit gains can amplify
    # half precision errors across many layers. Use the same trials as LFM3.
    if config.unit_qk or config.conv_layers and not config.mamba_heads:
        weights = weights.quiet(config)
    if config.mixture and config.mixture.total:
        config = replace(config, mixture=replace(config.mixture, total=float(np.float32(config.mixture.total))))
    stand_ins(config, weights)
    mixed = half_products.mixed(Model(source).signature("decode").graph, config)
    prove_choices(Model(source), config, weights, stand_in_by_name(weights), LIMIT if mixed else limit)
    if mixed:
        limit = half_products.LIMIT
    return prove_model(lambda sizes: Model(source, sizes=sizes), config, weights, stand_in_by_name(weights), limit=limit, front=front, rounded=rounded)
