"""Read a page with the original matrices in float64, one independent view at a time."""
import math
from collections import Counter

import numpy as np

from .check_limits import HIDE_OTHERS, NEAR
from .check_pictures import check, compare, opened, rounded, times
from .errors import Refused
from .container import Source
from .graph import erf
from .old_graph import Model, constant
from .ocr_eye import SAM, CLIP, PATCH, PROJECT, LINE, END, CLASS, POSITIONS, OVERVIEW, TILE, QUERY_LAYERS, QUERY_NORM, QueryVision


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
        if not c.clip_layers:
            # The original page processor normalizes RGB before patching.
            pixels = (image - [.48145466, .4578275, .40821073]) / [.26862954, .26130258, .27577711]
            features = self.sam(pixels).reshape(-1, c.text)
            return self.linear(features, PROJECT+"layers")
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


def hidden_keys(cells):
    """Row i reads the first i + 1 rows, and in any case all the cells, which are the first half of the rows. True where it does not read a key."""
    place = np.arange(2*cells)
    return place >= np.maximum(cells, place+1)[:, None]


class QueryReader(Reader):
    """DeepSeek-OCR-2, one view after the other. The cells stand first and the learned queries behind them."""

    def scaled(self, x, name):
        return x*self.weights[name+".weight"] / np.sqrt(np.square(x).mean(-1, keepdims=True)+1e-6)

    def turned(self, x):
        """Each number of the first half of a head makes a pair with its like in the second half. The place of the row turns the pair."""
        first, second = np.split(x, 2, axis=-1)
        half = first.shape[-1]
        pairs = (first + 1j*second) * np.exp(1j*np.outer(np.arange(len(x)), self.c.theta**-(np.arange(half)/half)))
        return np.hstack([pairs.real, pairs.imag])

    def read(self, x, name):
        c, n = self.c, len(x)
        hidden = hidden_keys(n//2)
        # The file rounds the rows of q after it has multiplied them by the factor of the scores.
        factor = c.head**-.5
        matrix = self.weights[name+"q_proj.weight"]
        matrix = matrix*np.float32(factor) if self.stored else matrix.astype("f8")*factor
        q = (self.apply(x, matrix) + self.weights[name+"q_proj.bias"].astype("f8")*factor).reshape(n, -1, c.head)
        k, v = (self.linear(x, name+part+"_proj").reshape(n, -1, c.head) for part in "kv")
        result = np.empty_like(q)
        for head in range(c.query_heads):
            shared = head*c.key_heads // c.query_heads
            scores = self.turned(q[:, head]) @ self.turned(k[:, shared]).T
            self.low = min(self.low, scores[~hidden].min())
            visible = np.where(hidden, -np.inf, scores)
            best = visible.max(1, keepdims=True)
            # The graph only lowers a hidden score. What is left of it must not count beside the best one that the row reads.
            if (scores[hidden] + HIDE_OTHERS + NEAR > np.broadcast_to(best, scores.shape)[hidden]).any():
                raise Refused(f"Leave out --pictures, because the scores of {name.rstrip('.')} lie too far apart for a mask of {HIDE_OTHERS:,.0f}.")
            shares = np.exp(visible-best)
            result[:, head] = shares / shares.sum(1, keepdims=True) @ v[:, shared]
        return self.apply(result.reshape(n, -1), self.weights[name+"o_proj.weight"])

    def view(self, image):
        cells = self.sam(image*2-1)
        table = self.weights[OVERVIEW if image.shape[0] == self.c.size else TILE]
        x = np.vstack([cells.reshape(table.shape), table])
        for i in range(self.c.query_layers):
            p = QUERY_LAYERS + f"{i}."
            x = x + self.read(self.scaled(x, p+"input_layernorm"), p+"self_attn.")
            y = self.scaled(x, p+"post_attention_layernorm")
            gate, up = (self.apply(y, self.weights[p+f"mlp.{part}_proj.weight"]) for part in ("gate", "up"))
            x = x + self.apply(gate/(1+np.exp(-gate))*up, self.weights[p+"mlp.down_proj.weight"])
        return self.linear(self.scaled(x[len(table):], QUERY_NORM.removesuffix(".weight")), PROJECT+"layers")

    def page(self, image):
        c = self.c
        (h, w), t = c.grid, c.tile
        views = [self.view(image[t*i:t*(i+1), t*j:t*(j+1)]) for i in range(h) for j in range(w)]
        if h:
            image = image[h*t:, :c.size] if c.prepared else overview(image, c.size)
        return np.vstack([*views, self.view(image), self.weights[END]])


def compare_masks(c, model):
    """Every entry of every mask in a packed encoder. One wrong entry can change the numbers of a page by less than rounding does."""
    graph = model.signature("serving_default").graph
    found, maker = Counter(), {t: op for op in graph.operators for t in op.outputs}
    for softmax in (op for op in graph.operators if op.kind == "SOFTMAX"):
        before = maker.get(softmax.inputs[0])
        masks = [t for t in before.inputs if constant(graph, t)] if before and before.kind == "ADD" else []
        for mask in masks:
            keys = mask.shape[-1]
            hidden = np.tile(hidden_keys(keys//2), (c.query_heads//c.key_heads, 1))
            check(mask.shape == (1, 1, *hidden.shape) and np.array_equal(mask.values()[0, 0], np.where(hidden, HIDE_OTHERS, 0)),
                  "the mask of the learned queries", f"{keys//2} cells")
            scores = before.inputs[1] if before.inputs[0] is mask else before.inputs[0]
            product = maker.get(scores)
            shape = softmax.outputs[0].shape
            check(product and product.kind == "BATCH_MATMUL" and not product.option(0, "?") and product.option(1, "?")
                  and scores.shape == shape and not before.option(0, "b")
                  and product.inputs[0].shape == (*shape[:2], hidden.shape[0], c.head)
                  and product.inputs[1].shape == (*shape[:2], keys, c.head),
                  "the query-key product before the mask", f"{keys//2} cells")
            found[keys] += shape[1]
    # Each product counts with the key heads that it holds.
    wanted = Counter({2*n: c.views.count(n)*c.key_heads*c.query_layers for n in c.views})
    check(found == wanted, "the number of masks of the learned queries", f"{c.cells} cells")


def compare_views(c, weights, got, pool, image, label):
    """One result for each tile, and one for the overview behind them."""
    plain = QueryReader(c, weights, pool=pool).page(image)
    stored = QueryReader(c, weights, True, pool)
    predicted = stored.page(image)
    results, start = [], 0
    for i, count in enumerate(c.views):
        part = slice(start, start+count)
        start += count
        what = f"cells of tile {i}" if start < c.slots-1 else "cells of the overview"
        change, gap = compare(got[part], plain[part], predicted[part], label, what, c.bits)
        results.append(dict(row=i//max(c.grid[1], 1), column=i % max(c.grid[1], 1), width=math.isqrt(count), tokens=c.slots,
                            encoder=change, unexplained=gap, lowest_score=float(stored.low)))
    return results


def verify(c, weights, paths, threads):
    if isinstance(c, QueryVision):
        for path in paths:
            compare_masks(c, Model(Source(path)))

    def checked(pool, encode):
        label = f"{c.image[1]} by {c.image[0]} pixels"
        rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
        image = rgb.astype("f8") / 255
        got = encode(images=image[None].astype("f4"))["features"]
        check(got.dtype == np.float32 and got.shape == (1, c.slots, c.text) and np.isfinite(got).all(), "picture rows", label)
        queries = isinstance(c, QueryVision)
        if c.clip_layers or queries:
            check(np.array_equal(got[0, -1], weights[END]), "view separator", label)
        if queries:
            return compare_views(c, weights, got[0], pool, image, label)
        plain = Reader(c, weights, pool=pool).page(image)
        stored = Reader(c, weights, True, pool)
        predicted = stored.page(image)
        if not c.clip_layers:
            change, gap = compare(got[0], plain, predicted, label, "page cells", c.bits)
            return [dict(row=0, column=0, width=c.size//64, tokens=c.slots, encoder=change,
                         unexplained=gap, lowest_score=float(stored.low))]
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
