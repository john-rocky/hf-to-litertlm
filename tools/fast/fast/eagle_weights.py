"""Read the layer once. Only fc and a shared embedding cross target coordinates."""
import numpy as np

from . import spread
from .drafter_weights import Numbers, Rotation, scaled, token_names
from .errors import Refused
from .quantize import LEAST_BLOCK_SCALE, Rounded


class Taps(spread.Part):
    def rows(self, start, count):
        x = self.weight.rows(start, count)
        return spread.spread(x.reshape(3 * count, -1), self.groups).reshape(x.shape)


def rounded(checkpoint, pool, groups, turned):
    d = checkpoint.drafter
    n = d.config.hidden

    def matrix(w):
        width = w.shape[1]
        block = 32 if d.bits == 4 and width > 32 and width % 32 == 0 else 0
        return Rounded(w, d.bits, pool, block, "error", LEAST_BLOCK_SCALE)

    found = {"draft.head": matrix(checkpoint("head")), "draft.last_norm": Numbers(checkpoint.row("last_norm"))}
    fc = checkpoint("fc")
    if d.even:
        gains = ["taps_norm"] if d.even == "whole" else [f"fc_norm.{i}" for i in range(3)]
        fc = spread.Reads(fc, groups, np.concatenate([checkpoint.row(name) for name in gains]), turned=False)
    found["draft.fc"] = matrix(Taps(fc, groups) if turned else fc)
    for name in ("in_norm", "hidden_norm", "post_norm"):
        found["d0." + name] = Numbers(checkpoint.row("0." + name))
    for role in ("q", "k", "v", "o", "gate", "up", "down"):
        found["d0." + role] = matrix(checkpoint("0." + role))
    if d.has_table:
        found["draft.embed"] = matrix(checkpoint.table())
    elif turned:
        rotation = spread.spread(np.eye(n, dtype="f4"), groups)
        found["draft.unturn"] = Rounded(Rotation(rotation, fc), 8, pool, least=LEAST_BLOCK_SCALE)
    ids = checkpoint.tokens()
    names = found["draft.names"] = token_names(ids)
    if not np.array_equal(names.x.astype(int) @ [16384, 32, 512, 1], ids):
        raise Refused("The EAGLE 3 token digits disagree with d2t.")
    return scaled(d, found) if d.state != 1 else found


def load(source, base, tell):
    from .drafter import Checkpoint
    if source.read == ["pytorch_model.bin"]:
        from .torch_zip import checkpoint
        return checkpoint(source, base, tell)
    source.get_weights(tell)
    return Checkpoint(source.folder, base)
