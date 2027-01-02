"""Check the packed MoonViT graph against the original patch order and complex pairs."""
import numpy as np

from .check_pictures import attend, check, compare, filtered, opened, rounded, times
from .check_qwen_eye import norm
from .reference import ACTIVATIONS


def interpolate(table, length):
    """Interpolate one axis with the four cubic coefficients at each half-pixel center."""
    rows = []
    for i in range(length):
        p = (i + .5)*len(table)/length - .5
        j = int(np.floor(p))
        t = p - j
        a, b, c, d = table[np.clip(np.arange(j-1, j+3), 0, len(table)-1)].astype("f8")
        rows.append(b + t*(.75*(c-a) + t*(1.5*a-2.25*b+1.5*c-.75*d + t*(-.75*a+1.25*b-1.25*c+.75*d))))
    return np.stack(rows)


def reference(c, weights, rgb, stored, pool, lowest=None):
    h, w = (n // c.patch for n in rgb.shape[:2])
    table = weights["vision_tower.patch_embed.pos_emb.weight"]
    positions = interpolate(interpolate(table.swapaxes(0, 1), w).swapaxes(0, 1), h)
    x = filtered(c, weights["vision_tower.patch_embed.proj.weight"], rgb, stored)
    x += weights["vision_tower.patch_embed.proj.bias"] + positions.reshape(x.shape)
    places = np.arange(h*w)
    phase = np.stack([np.exp(1j * coord / 10000**(4*(i//2)/c.head))
                      for i, coord in enumerate([places % w, places // w]*(c.head//4))], axis=1)

    def product(rows, name):
        matrix = weights[name + ".weight"]
        return times(rows, (rounded(matrix, c.bits) if stored else matrix).T, pool) + weights[name + ".bias"]

    def paired(rows):
        pairs = rows.reshape(h*w, c.heads, c.head)
        return np.concatenate((pairs[..., ::2], pairs[..., 1::2]), -1).reshape(rows.shape)

    for i in range(c.layers):
        layer = f"vision_tower.encoder.blocks.{i}."
        y = norm(x, weights, layer + "norm0", 1e-5)
        q, k, v = np.split(product(y, layer + "wqkv"), 3, axis=1)
        full = attend(paired(q)/np.sqrt(c.head), paired(k), v, phase, c, pool, lowest, masked=False)
        x += product(full, layer + "wo")
        y = product(norm(x, weights, layer + "norm1", 1e-5), layer + "mlp.fc0")
        x += product(ACTIVATIONS["gelu_tanh"](y), layer + "mlp.fc1")
    x = norm(x, weights, "vision_tower.encoder.final_layernorm", 1e-5)
    merged = x.reshape(h//2, 2, w//2, 2, -1).transpose(0, 2, 1, 3, 4)
    cells = norm(merged, weights, "multi_modal_projector.pre_norm", 1e-5).reshape(c.cells, -1)
    inner = product(cells, "multi_modal_projector.linear_1")
    return product(ACTIVATIONS["gelu"](inner), "multi_modal_projector.linear_2")


def verify(c, weights, paths, threads):
    def checked(pool, encode):
        rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
        got = encode(images=rgb[None].astype("f4")/255)["features"]
        check(got.dtype == np.float32 and got.shape == (1, c.cells, c.text), "projected cells", c.name)
        lowest = []
        original = reference(c, weights, rgb, False, pool)
        prediction = reference(c, weights, rgb, True, pool, lowest)
        change, gap = compare(got[0], original, prediction, c.name, "picture cells", c.bits)
        return [dict(height=c.grid[0], width=c.grid[1], cells=c.cells, tokens=c.cells,
                     encoder=change, unexplained=gap, lowest_score=min(lowest))]

    return opened(paths, threads, checked)
