"""Read a page with the original matrices in float64, one independent view at a time."""
import math

import numpy as np

from .check_pictures import check, compare, opened, rounded, times
from .graph import erf
from .ocr_eye import SAM, CLIP, PATCH, PROJECT, LINE, END, CLASS, POSITIONS


def axis(x, size):
    """Interpolate along the first axis, dropping taps outside the source."""
    if len(x) == size:
        return x
    scale = len(x)/size
    rows = []
    for i in range(size):
        delta = abs(np.arange(len(x))+.5-(i+.5)*scale) / max(scale, 1)
        use = delta < 2
        d = delta[use]
        weights = np.where(d < 1, 1 - 2.5*d**2 + 1.5*d**3, 2 - 4*d + 2.5*d**2 - .5*d**3)
        rows.append(np.average(x[use], axis=0, weights=weights))
    return np.stack(rows)


def absolute(table, size):
    return axis(axis(table, size).swapaxes(0, 1), size).swapaxes(0, 1)


def overview(image, size):
    """Fit the page into a grey square, clipping after each pass."""
    dims = image.shape[:2]
    h, w = (round(n*size/max(dims)) for n in dims)
    across = axis(image.swapaxes(0, 1), w).clip(0, 1)
    page = axis(across.swapaxes(0, 1), h).clip(0, 1)
    y, x = round((size-h)/2), round((size-w)/2)
    return np.pad(page, ((y, size-h-y), (x, size-w-x), (0, 0)), constant_values=127/255)


class Reader:
    def __init__(self, c, weights, stored=False, pool=None):
        self.c, self.weights, self.stored, self.pool = c, weights, stored, pool
        self.low = np.inf

    def apply(self, x, matrix):
        a = rounded(matrix, self.c.bits) if self.stored else matrix.astype("f8")
        rows = times(x.reshape(-1, a.shape[1]), a.T, self.pool)
        return rows.reshape(*x.shape[:-1], len(a))

    def linear(self, x, name):
        return self.apply(x, self.weights[name+".weight"]) + self.weights[name+".bias"]

    def norm(self, x, name, eps=1e-6):
        y = x - x.mean(-1, keepdims=True)
        y /= np.sqrt((y*y).mean(-1, keepdims=True)+eps)
        return y*self.weights[name+".weight"] + self.weights[name+".bias"]

    def convolution(self, x, name, stride=1):
        a = self.weights[name+".weight"]
        k = a.shape[-1]
        if k == 3:
            x = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        patches = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(0, 1))[::stride, ::stride]
        return self.apply(patches.reshape(*patches.shape[:2], -1), a.reshape(len(a), -1))

    def bias(self, side, name):
        table = self.weights[name].astype("f8")
        length = 2*side-1
        if len(table) != length:
            src = (np.arange(length)+.5)*len(table)/length-.5
            table = np.stack([np.interp(src, np.arange(len(col)), col) for col in table.T], 1)
        return table[np.subtract.outer(np.arange(side), np.arange(side))+side-1]

    def attend(self, x, name, heads, side=0):
        n, d = x.shape
        qkv = self.linear(x, name+(".qkv" if side else ".qkv_proj"))
        q, k, v = qkv.reshape(n, 3, heads, -1).transpose(1, 2, 0, 3)
        if side:
            height, width = (self.bias(side, name+".rel_pos_"+axis) for axis in "hw")

        def head(i):
            query = q[i]
            if side:
                raster = query.reshape(side, side, -1)
                h = np.einsum("yxd,ykd->yxk", raster, height).reshape(n, side, 1)
                w = np.einsum("yxd,xkd->yxk", raster, width).reshape(n, 1, side)
            result = np.empty_like(query)
            low = np.inf
            for start in range(0, n, 512):
                chunk = slice(start, start+512)
                scores = query[chunk] @ k[i].T / math.sqrt(query.shape[1])
                if side:
                    grid = scores.reshape(-1, side, side)
                    grid += h[chunk] + w[chunk]
                low = min(low, scores.min())
                scores -= scores.max(1, keepdims=True)
                np.exp(scores, out=scores)
                result[chunk] = (scores / scores.sum(1, keepdims=True)) @ v[i]
            return low, result

        jobs = self.pool.map if self.pool and n >= 512 else map
        lows, values = zip(*jobs(head, range(heads)))
        self.low = min(self.low, *lows)
        return self.linear(np.hstack(values), name+(".proj" if side else ".out_proj"))

    def sam(self, pixels):
        c = self.c
        x = self.convolution(pixels, PATCH, 16) + self.weights[PATCH+".bias"]
        n, _, d = x.shape
        x += absolute(self.weights[SAM+"pos_embed"][0], n)
        for i in range(c.layers):
            p = SAM + f"blocks.{i}."
            y = self.norm(x, p+"norm1")
            size = n if i in c.global_layers else 14
            extra = -n % size
            y = np.pad(y, ((0, extra), (0, extra), (0, 0)))
            for row in range(0, n, size):
                for col in range(0, n, size):
                    square = y[row:row+size, col:col+size]
                    square[:] = self.attend(square.reshape(-1, d), p+"attn", c.heads, size).reshape(square.shape)
            x += y[:n, :n]
            y = self.linear(self.norm(x, p+"norm2"), p+"mlp.lin1")
            for part in y:
                part *= .5*(1+erf(part/math.sqrt(2)))
            x += self.linear(y, p+"mlp.lin2")
        for i in (0, 2):
            x = self.norm(self.convolution(x, SAM+f"neck.{i}"), SAM+f"neck.{i+1}")
        return self.convolution(self.convolution(x, SAM+"net_2", 2), SAM+"net_3", 2)

    def view(self, image):
        c = self.c
        cells = self.sam(image*2-1)
        vectors = cells.reshape(-1, c.clip)
        pos = self.weights[POSITIONS]
        body = absolute(pos[1:].reshape(math.isqrt(len(pos)-1), -1, c.clip), len(cells))
        x = np.vstack([self.weights[CLASS], vectors]) + np.vstack([pos[0], body.reshape(vectors.shape)])
        x = self.norm(x, CLIP+"pre_layrnorm", 1e-5)
        for i in range(c.clip_layers):
            p = CLIP + f"transformer.layers.{i}."
            x += self.attend(self.norm(x, p+"layer_norm1", 1e-5), p+"self_attn", c.clip_heads)
            y = self.linear(self.norm(x, p+"layer_norm2", 1e-5), p+"mlp.fc1")
            x += self.linear(y/(1+np.exp(-1.702*y)), p+"mlp.fc2")
        both = np.hstack([x[1:], vectors])
        return self.linear(both, PROJECT+"layers").reshape(*cells.shape[:2], c.text)

    def page(self, image):
        c = self.c
        rows = []

        def write(grid):
            for line in grid:
                rows.extend(line)
                rows.append(self.weights[LINE])

        h, w = c.grid
        if h:
            grid = image[:h*c.tile]
            tiles = [np.hstack([self.view(tile) for tile in np.hsplit(strip, w)]) for strip in np.vsplit(grid, h)]
            write(np.vstack(tiles))
            image = image[-c.size:, :c.size] if c.prepared else overview(image, c.size)
        write(self.view(image))
        rows.append(self.weights[END])
        return np.array(rows)


def verify(c, weights, paths, threads):
    def checked(pool, encode):
        label = f"{c.image[1]} by {c.image[0]} pixels"
        rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
        image = rgb.astype("f8") / 255
        got = encode(images=image[None].astype("f4"))["features"]
        check(got.dtype == np.float32 and got.shape == (1, c.slots, c.text) and np.isfinite(got).all(), "picture rows", label)
        check(np.array_equal(got[0, -1], weights[END]), "view separator", label)
        plain = Reader(c, weights, pool=pool).page(image)
        stored = Reader(c, weights, True, pool)
        predicted = stored.page(image)
        h, w = c.grid
        n, m = c.size//64, c.tile//64
        start = 0
        results = []
        for height, width, step in ((h*m, w*m, m), (n, n, n)):
            if not height:
                continue
            end = start+height*(width+1)

            def grid(x):
                return x[start:end].reshape(height, width+1, c.text)

            check(np.all(grid(got[0])[:, -1] == weights[LINE]), "learned newline", label)
            for i in range(0, height, step):
                for j in range(0, width, step):
                    part = np.s_[i:i+step, j:j+step]
                    actual, original, rounded_view = [grid(x)[part] for x in (got[0], plain, predicted)]
                    change, gap = compare(actual, original, rounded_view, label, f"cells at {i}, {j}", c.bits)
                    results.append(dict(row=i, column=j, width=step, tokens=c.slots, encoder=change,
                                        unexplained=gap, lowest_score=float(stored.low)))
            start = end
        return results

    return opened(paths, threads, checked)
