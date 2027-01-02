"""Compare the packed picture graphs with a raster-order decoder of the original checkpoint."""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .check_limits import HIDE_OTHERS, NEAR
from .errors import Refused, Unusable
from .graph import erf


def normalize(x, gain, epsilon):
    return x * gain / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + epsilon)


def rounded(x, bits):
    """Predict the weight error independently of the packer, in the author's axis order."""
    a = x.astype("f4", copy=False)
    if bits == 16:
        return a.astype("f2").astype("f8")
    step = np.maximum(np.max(np.abs(a), axis=1, keepdims=True), np.float32(1e-9)) / 127
    return (np.rint(a / step) * step).astype("f8")


def times(x, matrix, pool):
    """x @ matrix. The matrix library itself keeps to one thread (fast.py), so a large product goes to the pool in parts of its rows."""
    if pool is None or len(x) < 512:
        return x @ matrix
    result = np.empty((len(x), matrix.shape[1]), np.result_type(x, matrix))

    def rows(indices):
        part = slice(indices[0], indices[-1] + 1)
        np.matmul(x[part], matrix, out=result[part])

    list(pool.map(rows, np.array_split(np.arange(len(x)), -(-len(x) // 256))))
    return result


def measured(c, weights, rgb, pool, compute):
    """Use single precision for large pictures when the calculation stays finite."""
    if rgb.size >= 256 * c.pixels and min(c.std) >= 1e-8 and c.epsilon >= 1e-12:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                result = compute(c, weights, rgb, False, pool, single=True)
            if np.isfinite(result).all():
                return result.astype("f8", copy=False)
        except FloatingPointError:
            pass
    return compute(c, weights, rgb, False, pool)


def filtered(c, kernel, rgb, stored):
    """The products of all patches with the author's filters of [hidden, 3, patch, patch]."""
    p = c.patch
    rows, cols = (size // p for size in rgb.shape[:2])
    # Each row of the convolution sees one patch, channel first.
    def patches(image):
        return image.reshape(rows, p, cols, p, 3).transpose(0, 2, 4, 1, 3).reshape(rows*cols, -1)

    kernel = kernel.astype("f8").reshape(c.hidden, -1)
    original = patches((rgb / 255. - c.mean) / c.std) @ kernel.T
    if stored:
        # The bias uses the original kernel. Only the coefficient of the runtime pixel is rounded.
        scaled = kernel * np.repeat(.5 / np.asarray(c.std), p*p)
        original += patches(rgb / 127.5 - 1) @ (rounded(scaled, c.bits) - scaled).T
    return original


def convolution(c, weights, rgb, stored):
    return normalize(filtered(c, weights["vision_tower.patch_conv.weight"], rgb, stored), weights["vision_tower.ln_pre.weight"], c.epsilon)


def positions(c, height, width):
    """One complex phase per pair. Consecutive frequencies alternate between the two axes."""
    row, col = np.indices((2*height, 2*width))
    angles = []
    for i in range(c.head // 2):
        coordinate = col if i % 2 else row
        angles.append(coordinate.ravel() / c.theta ** (2*i/c.head))
    return np.exp(1j * np.stack(angles[::2] + angles[1::2], axis=-1))


def attend(q, k, v, phases, c, pool=None, lowest=None, *, masked=True):
    def heads(x):
        return x.reshape(-1, c.heads, c.head).transpose(1, 0, 2)

    def rotate(x):
        first, second = np.split(heads(x), 2, axis=-1)
        z = (first + 1j * second) * phases
        return np.concatenate((z.real, z.imag), axis=-1)

    out = np.empty_like(q).reshape(len(q), c.heads, c.head)
    query, key, values = rotate(q), rotate(k), heads(v)
    if len(q) >= 512:
        key, values = np.ascontiguousarray(key), np.ascontiguousarray(values)

    def part(job):
        i, start = job
        where = slice(start, start + 256)
        scores = query[i, where] @ key[i].T
        low = float(scores.min()) if lowest is not None else None
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)
        out[where, i] = scores @ values[i]
        return low

    # Bound the workspace even for the largest picture.
    jobs = [(i, start) for i in range(c.heads) for start in range(0, len(q), 256)]
    lows = list((pool.map if pool else map)(part, jobs))
    if lowest is not None:
        score = min(lows)
        if masked and score < HIDE_OTHERS + NEAR:
            raise Refused(f"Picture attention {len(lowest)} has a real score of {score:.6g} near or below the mask at {HIDE_OTHERS:g}.")
        lowest.append(score)
    return out.reshape(q.shape)


def reference(c, weights, rgb, stored, pool=None, *, single=False, lowest=None):
    """Full image in, patches in image order out. There are no unused patches here."""
    height, width = (size // (2*c.patch) for size in rgb.shape[:2])
    phases = positions(c, height, width)
    x = convolution(c, weights, rgb, stored)
    if single:
        x, phases = x.astype("f4"), phases.astype("c8")
    for i in range(c.layers):
        layer = f"vision_tower.transformer.layers.{i}."

        def project(value, key):
            matrix = weights[layer + key + "_proj.weight"]
            if key == "attention.q":
                matrix = matrix * np.float32(1/math.sqrt(c.head)) if stored or single else matrix.astype("f8") / math.sqrt(c.head)
            return times(value, (rounded(matrix, c.bits) if stored else matrix).T, pool)

        a = normalize(x, weights[layer + "attention_norm.weight"], c.epsilon)
        q, k, v = (project(a, "attention." + key) for key in "qkv")
        x += project(attend(q, k, v, phases, c, pool, lowest), "attention.o")
        a = normalize(x, weights[layer + "ffn_norm.weight"], c.epsilon)
        gate, up = (project(a, "feed_forward." + key) for key in ("gate", "up"))
        x += project(up * gate / (1 + np.exp(-gate)), "feed_forward.down")
    return x.reshape(2*height, 2*width, c.hidden)


def projector(c, weights, raster, stored):
    def project(x, key):
        matrix = weights["multi_modal_projector." + key + ".weight"]
        return x @ (rounded(matrix, c.bits) if stored else matrix).T

    x = normalize(raster, weights["multi_modal_projector.norm.weight"], c.projector_eps)
    # Unfold in channel-major order, taking a 2 by 2 square at each step.
    groups = np.stack([x[i::2, j::2] for i in range(2) for j in range(2)], axis=-1)
    merged = project(groups.reshape(-1, 4*c.hidden), "patch_merger.merging_layer")
    y = project(merged, "linear_1")
    for start in range(0, len(y), 64):
        part = y[start:start+64]
        part *= .5 * (1 + erf(part / math.sqrt(2)))
    return project(y, "linear_2")


def grids(count):
    side = math.isqrt(count)
    while count % side:
        side -= 1
    shapes = [(1, min(5, max(1, count-1))), (count if count <= 32 else 7, 1),
              (side, count // side), (2, min(11, count // 2)) if count >= 6 else (1, count), (1, 1)]
    if count >= 3:
        shapes.append((min(2, count // 3), 3))
    return list(dict.fromkeys(shapes))


def pixels(c, height, width):
    random = np.random.default_rng([height, width])
    return random.integers(256, size=(2*c.patch*height, 2*c.patch*width, 3), dtype="u1")


def inputs(c, rgb, height, width):
    n, size = height*width, 2*c.patch
    images = np.zeros((1, c.slots, c.pixels), "f4")
    blocks = rgb.reshape(height, size, width, size, 3).swapaxes(1, 2)
    images[0, :n] = blocks.reshape(n, -1) * np.float32(1/255) * 2 - 1
    xy = np.full((1, c.slots, 2), -1, "i4")
    xy[0, :n] = [(x, y) for y in range(height) for x in range(width)]
    return images, xy


def error(got, expected, least=1e-12):
    return float(np.linalg.norm(got - expected) / max(np.linalg.norm(expected), least))


def check(same, what, label):
    if not same:
        raise Refused(f"The picture check failed for {label} at {what}.")


def compare(got, original, prediction, label, name, bits, least=1e-12):
    """Measure the total change and reject differences unexplained by rounding."""
    change = error(got, original, least)
    residual = error(got, prediction, least)
    check(np.isfinite(change) and residual < .001, f"{name} (relative error {change:.4g}, unexplained {residual:.4g})", label)
    if change >= .5:
        raise Refused(f"The {bits}-bit encoder weights do not carry the picture for {label} (relative error {change:.4g}).")
    return change, residual


def run(c, weights, marks, pool, encoder, several):
    results = []
    slots = 2*c.cells
    shape = (1, 2, c.cells, c.text) if several else (1, slots, c.text)
    ports = encoder.get_input_details()
    check(tuple(ports["images"]["shape"]) == (1, slots, c.pixels) and tuple(ports["positions_xy"]["shape"]) == (1, slots, 2),
          "input rows", f"{c.cells} cells")
    for height, width in grids(c.cells):
        label = f"{width} by {height} cells in {c.cells} cells"
        rgb = pixels(c, height, width)
        images, xy = inputs(c, rgb, height, width)
        got = encoder(images=images, positions_xy=xy)
        mask, features = got["mask"], got["features"]
        length = (width + 1) * height
        check(mask.dtype == np.bool_ and np.array_equal(mask.view("u1"), np.arange(slots)[None] < length), "mask", label)
        check(features.dtype == np.float32 and features.shape == shape and np.isfinite(features).all(), "features", label)
        if not results:
            images[0, height*width:] = np.random.default_rng(42).uniform(-1, 1, images[0, height*width:].shape)
            again = encoder(images=images, positions_xy=xy)
            check(np.array_equal(again["features"], features) and np.array_equal(again["mask"], mask), "unused cells", label)

        vectors = features.reshape(slots, c.text)
        check(not vectors[length:].any(), "unused vectors", label)
        lines = vectors[:length].reshape(height, width+1, c.text)
        check(np.all(lines[:-1, -1] == marks[0]) and np.array_equal(lines[-1, -1], marks[1]), "mark embeddings", label)
        cells = lines[:, :-1].reshape(-1, c.text)
        original = projector(c, weights, measured(c, weights, rgb, pool, reference), False)
        lowest = []
        predicted = projector(c, weights, reference(c, weights, rgb, True, pool, lowest=lowest), True)
        change, gap = compare(cells, original, predicted, label, "encoder projected cells", c.bits)
        marked = np.empty(lines.shape, "f8")
        marked[:, :-1] = original.reshape(height, width, c.text)
        marked[:-1, -1], marked[-1, -1] = marks
        results.append(dict(cells=c.cells, width=width, height=height, tokens=length, encoder=error(lines, marked),
                            combined=change, unexplained=gap, lowest_score=min(lowest)))
    return results


def verify(c, weights, marks, paths, threads):
    names, sizes = zip(*c.graphs())
    path, rows = paths

    def check_rows(pool, reshape):
        sample = np.arange(2*c.cells*c.text, dtype="f4").reshape(1, 2, c.cells, c.text)
        result = reshape(args_0=sample)["output_0"]
        check(np.array_equal(result, sample.reshape(1, 2*c.cells, c.text)), "output rows", f"{c.cells} cells")

    def checked(pool, *encoders):
        return [row for size, encoder in zip(sizes, encoders, strict=True)
                for row in run(size, weights, marks, pool, encoder, len(names) > 1)]

    opened([rows], threads, check_rows, names[-1:])
    return opened([path], threads, checked, names)


def opened(paths, threads, checked, names=("serving_default",)):
    """`checked` gets a pool of threads and the graphs of all files, by these names, as functions."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        raise Unusable("Install ai-edge-litert to check the picture graphs.") from None
    try:
        runners = []
        for path in paths:
            runtime = Interpreter(model_path=str(path), num_threads=threads)
            runtime.allocate_tensors()
            runners += map(runtime.get_signature_runner, names)
        with ThreadPoolExecutor(threads) as pool:
            return checked(pool, *runners)
    except (RuntimeError, ValueError, KeyError) as e:
        raise Refused(f"LiteRT could not check the picture graphs ({e}).") from None
