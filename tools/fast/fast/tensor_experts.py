"""The expert prior and the sums of chosen tokens. As many experts as fit are factored and rounded together."""
import numpy as np
from .optional_torch import torch

from . import expert_inputs as rule, row_limits
from .quantize import LEAST_BLOCK_SCALE, LEAST_COMMON_SCALE
from .reference import ACTIVATIONS
from .squared_relu import SQUARE
from .tensor_rounding import Inputs, packed


def mixed(own, common, shares):
    mass = shares.square().sum()
    if not mass:
        return common
    if not own.trace():
        return own
    if not common.trace():
        return own / mass
    n, c = len(shares), own.trace() / common.trace()
    return (n * own / mass + rule.PRIOR * (c / mass) * common) / (n + rule.PRIOR)


def statistics(experts, x, e, common, matrices):
    device = common.device
    act = ACTIVATIONS[experts.weights.original.config.activation]

    def hidden(rows):
        g = act(rows @ matrices[0].T)
        return g * (rows @ matrices[1].T) if experts.mixture.gate else g

    tokens, shares = experts.selected[e]
    sample = torch.from_numpy(np.linspace(0, len(x)-1, min(len(x), rule.SAMPLE), dtype=np.intp)).to(x.device)
    g = hidden(x[sample].to(device))
    prior = g.T @ g
    if not len(tokens):
        return common, prior
    tokens, shares = tokens.to(x.device), shares.to(device)
    own, down = torch.zeros_like(common), torch.zeros_like(prior)
    for start in range(0, len(tokens), rule.RUN):
        part = slice(start, start + rule.RUN)
        rows, scale = x[tokens[part]].to(device), shares[part, None]
        g = hidden(rows) * scale
        rows = rows * scale
        own.addmm_(rows.T, rows)
        down.addmm_(g.T, g)
    return mixed(own, common, shares), mixed(down, prior, shares)


def rounded(experts, common, block, pieces, saved, rows, together, near, tell):
    """Reuse the decoder's bank tensors and the ordinary writer's interleaving. `together`: experts at once. `near`: is there room for the inputs on the device?"""
    m = experts.mixture
    arrays = []
    for name, bank in zip(experts.names, experts.banks):
        dual = not m.gate and name.endswith("_up")
        arrays.append(rule.arrays_for(None, bank, name, pieces, block, m, dual))
    x = experts.x.to(common.device) if near else experts.x
    for first in range(0, m.experts, together):
        here = range(first, min(first + together, m.experts))
        matrices = [torch.stack([experts.matrix(name, e) for e in here]) for name in experts.names]
        sums = zip(*(statistics(experts, x, e, common, [w[i] for w in matrices]) for i, e in enumerate(here)))
        for h, indices in zip(sums, (range(len(matrices)-1), [len(matrices)-1])):
            dual = indices != [len(matrices)-1] and not m.gate
            floor = LEAST_COMMON_SCALE if dual else LEAST_BLOCK_SCALE
            known = [i for i, one in enumerate(h) if one.trace()]
            found = {}
            if known:
                inputs = Inputs(torch.stack([h[i] for i in known]), block, rule.DOUBT, half=True, minimum=floor)
                # Matrices that read the same inputs lie below each other.
                w = torch.cat([matrices[i][known] for i in indices], 1)
                parts = [packed(part, inputs, experts.names[indices[0]], run=True) for part in w.split(rows, 1)]
                found = dict(zip(known, zip(*(np.concatenate(items, 1) for items in zip(*parts)))))
                del w
            for n, i in enumerate(indices):
                size = matrices[i].shape[1]
                for at, e in enumerate(here):
                    if at in found:
                        result = tuple(values[n*size:(n+1)*size] for values in found[at])
                        if count := row_limits.protect(matrices[i][at].cpu().numpy(), *result, inputs):
                            saved.taken[f"{experts.names[i]} expert {e}"] = count
                    else:
                        result = rule.pack(matrices[i][at].cpu().numpy(), None, experts.names[i], block, dual)
                    for array, values in zip(arrays[i].values(), SQUARE.split(*result) if dual else result, strict=True):
                        array.put(e, values)
            if known:
                del inputs
        del matrices, sums, h
        tell(f"rounding experts of layer {experts.layer+1}, {here[-1]+1} of {m.experts}")
    for data in arrays:
        for name, array in data.items():
            saved.write(name, array.finish())
