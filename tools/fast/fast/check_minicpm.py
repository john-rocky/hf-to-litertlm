"""Read each crop in raster order and compare every row of the finished encoder."""
import math
from types import SimpleNamespace

import numpy as np

from .check_pictures import check, compare, filtered, grids, inputs, opened, pixels, rounded, times
from .check_qwen_eye import norm, product
from .minicpm_eye import EYE, LAST, PATCH, TABLE, WINDOW
from .reference import ACTIVATIONS


def windows(x, h, w):
    return x.reshape(h//2, 2, w//2, 2, -1).swapaxes(1, 2).reshape(-1, 4, x.shape[-1])


def resample(c, weights, patches, h, w, stored, pool, lowest):
    """One view, without padding. MultiheadAttention stores three stacked matrices."""
    def linear(x, matrix, packed=True):
        return times(x, (rounded(matrix, c.bits) if stored and packed else matrix).T, pool)

    def normalized(x, key):
        return norm(x, weights, "resampler.ln_" + key, 1e-6)

    d = c.text
    if c.hidden != d:
        patches = linear(patches, weights["resampler.kv_proj.weight"])
    values = normalized(patches, "kv")
    queries = normalized(weights["resampler.query"].astype("f8"), "q")
    grid = np.meshgrid(np.arange(w, dtype="f4"), np.arange(h, dtype="f4"))
    omega = np.arange(d//4, dtype="f4") / (d/4)
    phases = [np.einsum("hw,d->hwd", axis, 1./10000**omega) for axis in grid]
    positions = np.concatenate([wave for p in phases for wave in (np.sin(p), np.cos(p))], -1)
    keys = values + positions.reshape(h*w, d)
    matrices = np.split(weights["resampler.attn.in_proj_weight"], 3)
    biases = np.split(weights["resampler.attn.in_proj_bias"], 3)
    heads = d//128
    def project(x, i):
        # The query projection is evaluated at full precision before storage.
        y = linear(x, matrices[i], packed=i != 0) + biases[i]
        return y.reshape(len(x), heads, -1).transpose(1, 0, 2)

    q, k, v = project(queries, 0), project(keys, 1), project(values, 2)
    scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(d//heads)
    if lowest is not None:
        lowest.append(float(scores.min()))
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    out = (probs / probs.sum(-1, keepdims=True)) @ v
    out = out.transpose(1, 0, 2).reshape(len(queries), d)
    out = product(c, weights, out, "resampler.attn.out_proj", stored, pool)
    projection = weights["resampler.proj"]
    return times(normalized(out, "post"), rounded(projection.T, c.bits).T if stored else projection, pool)


def position_ids(c, h, w):
    if c.audio:
        row, col = np.indices((h, w))
        return (row*c.side//h)*c.side + col*c.side//w

    def stepped(n, first):
        values = []
        if c.v26 and first == 0:
            step = float(np.reciprocal(np.float32(n)))
            point = lambda i: i*step
        else:
            point = lambda i: i/n
        for i in range(first, n, 8):
            base = float(np.float32(point(i)))
            values.extend(base + point(j) for j in range(min(8, n-i)))
        return np.array(values, dtype="f4")

    edges = stepped(c.side, 1)

    def coordinates(n):
        points = stepped(n, 0) if c.queries else (np.arange(n)/n).astype("f4")
        return np.digitize(points, edges)

    return np.add.outer(coordinates(h)*c.side, coordinates(w))


def reference(c, weights, rgb, stored=False, pool=None, lowest=None):
    """The original numbers, or the independently rounded weights. No padded patches."""
    h, w = (n//c.unit for n in rgb.shape[:2])
    x = filtered(SimpleNamespace(patch=c.unit, hidden=c.hidden, mean=c.mean, std=c.std, bits=c.bits), weights[PATCH+".weight"], rgb, stored)
    x += weights[PATCH+".bias"]
    x += weights[TABLE][position_ids(c, h, w).ravel()]

    def project(x, key):
        return product(c, weights, x, key, stored, pool)

    def attention(x, layer, local=False):
        a = norm(x, weights, layer+"layer_norm1", c.epsilon)
        if local:
            a = windows(a, h, w).reshape(-1, c.hidden)
            x = windows(x, h, w).reshape(-1, c.hidden)
        n = 4 if local else len(x)
        prefix = layer+"self_attn."

        def heads(k):
            name = prefix+k+"_proj"
            if k == "q" and stored:
                factor = np.float32(c.head**-.5)
                matrix = rounded(weights[name+".weight"] * factor, c.bits)
                y = times(a, matrix.T, pool) + weights[name+".bias"]*factor
            else:
                y = project(a, name)
                if k == "q":
                    y /= math.sqrt(c.head)
            return y.reshape(-1, n, c.heads, c.head).swapaxes(1, 2)

        q, k, v = map(heads, "qkv")
        out = np.empty_like(q)
        for start in range(0, n, 128):
            section = slice(start, start+128)
            scores = q[:, :, section] @ k.swapaxes(-1, -2)
            if lowest is not None:
                lowest.append(float(scores.min()))
            scores -= scores.max(-1, keepdims=True)
            probs = np.exp(scores)
            out[:, :, section] = (probs / probs.sum(-1, keepdims=True)) @ v
        return x + project(out.swapaxes(1, 2).reshape(x.shape), prefix+"out_proj")

    def merge(blocks, prefix, activation, eps):
        y = norm(blocks.reshape(-1, 4*c.hidden), weights, prefix+"pre_norm", eps)
        return project(ACTIVATIONS[activation](project(y, prefix+"linear_1")), prefix+"linear_2")

    for i in range(c.layers):
        name = EYE + f"encoder.layers.{i}."
        x = attention(x, name)
        y = norm(x, weights, name+"layer_norm2", c.epsilon)
        x += project(ACTIVATIONS["gelu_tanh"](project(y, name+"mlp.fc1")), name+"mlp.fc2")
        if i == c.insert:
            blocks = attention(x, WINDOW, True).reshape(-1, 4, c.hidden)
            x = merge(blocks, WINDOW, "gelu_tanh", c.epsilon) + blocks.mean(1)
            h, w = h//2, w//2
    x = norm(x, weights, EYE+"post_layernorm", c.epsilon)
    if c.queries:
        return resample(c, weights, x, h, w, stored, pool, lowest)
    return merge(windows(x, h, w), LAST, "gelu", 1e-6)


def shrink(image, count):
    """A cubic convolution along the first axis."""
    ratio = len(image)/count
    out = []
    for i in range(count):
        middle = (i+.5)*ratio-.5
        a, b = max(0, math.ceil(middle-2*ratio)), min(len(image), math.floor(middle+2*ratio)+1)
        t = np.abs(np.arange(a, b)-middle)/ratio
        w = np.where(t <= 1, 1 - 2.5*t**2 + 1.5*t**3, 2 - 4*t + 2.5*t**2 - .5*t**3)
        out.append(np.tensordot(w/w.sum(), image[a:b], axes=1))
    return np.array(out)


def crops(c, rgb):
    if math.prod(c.grid) == 1:
        return [rgb]
    # Fit the overview to the area of one detail tile, then round to cells.
    height, width = rgb.shape[:2]
    h = math.isqrt(height**2 // math.prod(c.grid))
    side = c.unit if c.queries else c.unit*c.factor
    th, tw = (side*max(1, round(n/side)) for n in (h, h*width//height))
    check((th//side, tw//side) == c.views[0], "overview size", c.name)
    if c.v26:
        from .check_docling import cubic
        from .ocr_eye import _resize

        if height >= 2*width:
            small = _resize(rgb.swapaxes(0, 1), tw, th, cubic).swapaxes(0, 1)
        else:
            small = _resize(rgb, th, tw, cubic)
    else:
        small = shrink(shrink(rgb, th).swapaxes(0, 1), tw).swapaxes(0, 1)
    return [small, *(tile for row in np.split(rgb, c.grid[0]) for tile in np.split(row, c.grid[1], axis=1))]


def expected(c, views, marks):
    """All embeddings and the three positions relative to a nonzero frame origin."""
    height, width = views[0].shape[:2]
    if math.prod(c.grid) > 1:
        rows, cols = c.grid
        h, w = views[1].shape[:2]
        height, width = h*rows, w*cols
    vectors, coords, words = [], [], []

    def mark(i, y, x):
        words.append(len(vectors))
        vectors.append(marks[i])
        coords.append((0, y, x))

    mark(0, -1, -1)
    for i, view in enumerate(views):
        if i:
            r, s = divmod(i-1, cols)
            if r and not s:
                mark(4, r*h-1, width)
            mark(2, r*h, s*w)
        for a, b in np.ndindex(view.shape[:2]):
            if i:
                y, x = r*h+a, s*w+b
            else:
                y = round(a*(height-1)/max(1, len(view)-1))
                x = round(b*(width-1)/max(1, view.shape[1]-1))
            vectors.append(view[a, b])
            coords.append((0, y, x))
        if i:
            mark(3, (r+1)*h-1, (s+1)*w-1)
        else:
            mark(1, height, width)
    positions = np.array(coords) if c.canvas else np.repeat(np.arange(len(coords))[:, None], 3, 1)
    return np.stack(vectors), positions, words


def check_stretch(c, encoder, height, width):
    """A smaller strip and its nearest-pixel enlargement must give the same rows."""
    length = max(1, min(3, c.cells // 2))
    h, w = (length, 1) if width >= height else (1, length)
    rgb = pixels(c, h, w)
    images, xy = inputs(c, rgb, h, w)
    images[0, length:] = 1
    small = encoder(images=images, positions_xy=xy)
    del images

    def centers(source, target):
        return (2*np.arange(target) + 1)*source // (2*target)

    y = centers(len(rgb), height*2*c.patch)
    x = centers(rgb.shape[1], width*2*c.patch)
    images, xy = inputs(c, rgb[y[:, None], x], height, width)
    full = encoder(images=images, positions_xy=xy)
    mask = np.arange(c.slots)[None] < c.tokens
    for result in (small, full):
        check(np.array_equal(result["mask"].view("u1"), mask), "stretched mask", c.name)
    rows = lambda result: result["features"].reshape(c.slots, c.width)[:c.tokens]
    check(np.array_equal(rows(small), rows(full)), "stretched grid", c.name)


def run(c, weights, marks, pool, encoder, several=False):
    trials = grids(c.cells)
    if c.grid:
        side = math.isqrt(c.cells//math.prod(c.grid))
        trials = [(side*c.grid[0], side*c.grid[1])]
    results = []
    for height, width in trials:
        label = f"{width} by {height} MiniCPM cells"
        rgb = pixels(c, height, width)
        images, xy = inputs(c, rgb, height, width)
        got = encoder(images=images, positions_xy=xy)
        length = c.tokens if c.grid else width*height+2
        mask, features = got["mask"], got["features"]
        shape = (1, c.groups, c.cells, c.width) if several else (1, c.slots, c.width)
        check(mask.dtype == np.bool_ and np.array_equal(mask.view("u1"), np.arange(c.slots)[None] < length), "mask", label)
        check(features.dtype == np.float32 and features.shape == shape and np.isfinite(features).all(), "features", label)
        rows = features.reshape(c.slots, c.width)[:length]
        if not results and height*width < c.cells:
            images[0, height*width:] = np.random.default_rng(42).uniform(-1, 1, images[0, height*width:].shape)
            again = encoder(images=images, positions_xy=xy)
            check(np.array_equal(again["features"].reshape(c.slots, c.width)[:length], rows)
                  and np.array_equal(again["mask"], mask), "unused cells", label)
        lowest = []
        def read(stored):
            views = []
            for view in crops(c, rgb):
                out = reference(c, weights, view, stored, pool, lowest if stored else None)
                views.append(out.reshape(1 if c.queries else view.shape[0]//(2*c.patch), -1, c.text))
            return expected(c, views, marks)

        original, places, words = read(False)
        predicted = read(True)[0]
        if c.canvas:
            u, down, right, fewer = rows[:, c.text:].T.astype("f8")
            time = np.arange(length) - np.cumsum(fewer) - (u-fewer)
            found = np.column_stack((time, time+down, time+right))
            check(np.array_equal(found, places) and length-fewer.sum() == places.max()+1, "canvas places", label)
        check(np.array_equal(rows[words, :c.text], original[words]), "special words", label)
        # Compare each crop separately so a poor overview cannot hide among nine good slices.
        changes = [compare(rows[a+1:b, :c.text], original[a+1:b], predicted[a+1:b], label, "encoder", c.bits)
                   for a, b in zip(words, words[1:]) if b > a+1]
        change, gap = map(max, zip(*changes))
        results.append(dict(cells=c.cells, height=height, width=width, tokens=length, encoder=change,
                            unexplained=gap, lowest_score=min(lowest)))
    if c.grid:
        check_stretch(c, encoder, height, width)
    return results


def verify(c, weights, marks, paths, threads):
    names, sizes = zip(*c.graphs())
    path, adapter = paths

    def reshape(pool, runner):
        sample = np.arange(c.slots*c.width, dtype="f4").reshape(1, c.groups, c.cells, c.width)
        rows = runner(args_0=sample)["output_0"]
        check(np.array_equal(rows, sample.reshape(1, c.slots, c.width)), "adapter", c.name)

    def checked(pool, *encoders):
        return [row for size, encoder in zip(sizes, encoders, strict=True)
                for row in run(size, weights, marks, pool, encoder, len(names) > 1)]

    opened([adapter], threads, reshape, names[-1:])
    return opened([path], threads, checked, names)
