"""The routed and gated shared parts of a single look-ahead layer."""

from types import SimpleNamespace

import numpy as np

from . import grouped_experts, moe_layer, plain_experts
from .expert_weights import Tables
from .moe import unpack
from .graph import OP
from .parts import Form
from .reading import numbers_of
from .reference import ACTIVATIONS


def write(call, unit, dense):
    """The dense projections already hold the gain. The router and its gate need it too."""
    g, d = call.g, call.drafter
    x = g.multiply(unit, g.weight("look.post_norm", [d.config.hidden]))
    branch = SimpleNamespace(g=g, t=1, c=d.config, form=Form())
    y = moe_layer.write(branch, "look", x)
    gate = g.each(OP.LOGISTIC, call.linear(x, "look.shared_gate", 1))
    return g.add(g.multiply(dense, gate), call.scaled(y, 1 / d.state))


def matrices(checkpoint, pool):
    from .drafter_weights import Numbers
    from .quantize import GatedRouter, LEAST_BLOCK_SCALE, Rounded

    m = checkpoint.drafter.config.mixture
    found = {"look.post_norm": Numbers(checkpoint.row("post_norm"))}
    for role in ("expert_router", "shared_gate"):
        found["look." + role] = Rounded(checkpoint.weights[role], 8, pool, least=LEAST_BLOCK_SCALE)
    if m.padded != m.experts:
        found["look.expert_router"] = GatedRouter(found["look.expert_router"])
    for role in ("expert_gate", "expert_up", "expert_down"):
        # All draft steps reuse the same three packed banks.
        tables = Tables(m, pool, 2)
        bank = checkpoint.weights[role]
        found.update(tables.tables("look." + role, bank))
        tables.get(bank)
    return found


def stand_ins(weights, config):
    """Give the look-ahead bank its own names, even when layer zero also has experts."""
    from .prove import Weights

    own = Weights({})
    plain_experts.stand_ins(config, own)
    for name in own.shapes:
        key = "look." + name[2:]
        weights.shapes[key] = own.shapes[name]
        weights.made[key] = own(name)
    weights.made["look.moe"] = own("0.moe")


def plain(config, matrices):
    """Keep the tables packed while fitting the small vocabulary and measuring the range."""
    m = config.mixture
    router = numbers_of(matrices["look.expert_router"], 0, m.experts)
    banks = {}
    for part in ("gate", "up", "down"):
        table = matrices["look.expert_" + part + "_codes"]
        banks[part] = [a.reshape(-1, m.padded, 1, a.shape[-1]) for a in table.cache.get(table.bank)]

    def answer(x):
        def rows(part, i):
            width = m.width if part == "down" else config.hidden
            return unpack(*banks[part], i, np.empty(width, x.dtype))

        return grouped_experts.grouped(x, x @ router.T, m, ACTIVATIONS[config.activation], rows, SimpleNamespace(map=map))

    return answer
