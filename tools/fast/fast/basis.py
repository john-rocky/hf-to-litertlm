"""A shared change of basis before the large projections of a linear attention decoder.

Each input width has its own row of signs. Every block then goes through the same square
matrix. Keep both weights in full. Folding either into a quantized matrix would change it.
"""
import numpy as np

from .errors import Refused


def find(roles):
    """Set the transforms apart from the projections whose inputs they prepare."""
    flow, found, turns = roles.flow, {}, set()
    roles.signs = set()
    for product in roles.matrices:
        w = flow.tensors[product.inputs[1]]
        if w.type != "FLOAT32" or w.shape[0] != w.shape[1]:
            continue
        shape = flow.maker.get(product.inputs[0])
        times = flow.maker.get(shape.inputs[0]) if shape and shape.kind == "RESHAPE" else None
        if not times or times.kind != "MUL":
            continue
        signs = [x for x in times.inputs if x in flow.fixed and flow.size(x) >= w.shape[0]]
        if len(signs) != 1:
            continue
        x, = signs
        row = flow.tensors[x]
        width = flow.size(x)
        if width % w.shape[0] or row.shape[-1] != width or row.type != "FLOAT32" or not np.all(np.abs(row.values()) == 1):
            continue
        for name, step, value in (("basis", product, product.inputs[1]), (f"signs_{width}", times, x)):
            old = found.setdefault(name, (step, value))[1]
            if flow.tensors[old].place != flow.tensors[value].place:
                raise Refused("All projections must share one basis matrix. Projections with the same input width must also share one sign vector.")
        roles.gains.pop(times.index, None)
        roles.signs.add(times.index)
        turns.add(product.index)
    roles.matrices = [s for s in roles.matrices if s.index not in turns]
    return found


def apply(g, x, block):
    """Change the basis once for all projections of this vector."""
    shape = g.shapes[x]
    width = shape[-1]
    if width % block:
        raise ValueError("the blocks of the change of basis do not fill the vector")
    signed = g.multiply(x, g.weight(f"signs_{width}", [width]))
    rows = g.reshape(signed, [int(np.prod(shape)) // block, block])
    return g.reshape(g.linear(rows, g.weight("basis", [block, block])), shape)


def changed(weight, x, block):
    """The same change for the reference decoder."""
    if not block:
        return x
    signed = x * weight(f"signs_{x.shape[-1]}")
    return weight("basis").times(signed.reshape(-1, block)).reshape(x.shape)
