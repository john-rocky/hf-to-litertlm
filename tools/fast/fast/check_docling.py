"""Check fixed grids in raster order, one tile at a time, from checkpoint weights."""
import math
from dataclasses import replace

import numpy as np

from . import phi3_eye
from .errors import Refused
from .check_pictures import check, compare, opened, rounded, times
from .check_qwen_eye import norm
from .docling_eye import COARSE, CONNECT, EYE, PATCH, TABLE, require
from .ocr_eye import _resize
from .reference import ACTIVATIONS


def cubic(source, target):
    """Pillow's cubic kernel with a = -1/2, in units of output pixels."""
    centers = (np.arange(target)+.5)*source/target - .5
    t = abs(np.arange(source) - centers[:, None]) / max(1., source/target)
    weights = np.piecewise(t, [t <= 1, (1 < t) & (t < 2)],
                           [lambda x: 1 - 2.5*x**2 + 1.5*x**3,
                            lambda x: 2 - 4*x + 2.5*x**2 - .5*x**3])
    return weights / weights.sum(axis=1, keepdims=True)


def lanczos(source, target):
    """Sample each output pixel at its center, with support over three pixels on each side."""
    centers = (np.arange(target)+.5)*source/target
    distance = (np.arange(source)+.5 - centers[:, None])*target/source
    window = np.sinc(distance/3)
    weights = np.sinc(distance)*np.where(abs(distance) < 3, window, 0)
    return weights / weights.sum(axis=1, keepdims=True)


def crops(c, rgb):
    rows, cols = c.grid
    if c.prepared:
        rgb, overview = rgb[:-c.size], rgb[-c.size:, :c.size]
    for strip in np.vsplit(rgb, rows):
        yield from np.hsplit(strip, cols)
    if c.prepared:
        yield overview
    elif rows*cols == 1:
        if c.llava and c.kind != "llava":
            yield rgb
    elif getattr(c, "thumbnail", True):
        kernel = lanczos if c.idefics else cubic
        # _resize writes horizontal results first. Swap axes for Pillow's tall case.
        if rgb.shape[0] >= 2*rgb.shape[1]:
            yield _resize(rgb.swapaxes(0, 1), c.size, c.size, kernel).swapaxes(0, 1)
        else:
            yield _resize(rgb, c.size, c.size, kernel)


def shuffle(x, factor):
    side = math.isqrt(len(x))
    x = x.reshape(side, side//factor, -1).swapaxes(0, 1)
    return x.reshape(side//factor, side//factor, -1).swapaxes(0, 1).reshape((side//factor)**2, -1)


def positions(side, width):
    omega = 1 / 10000.**(np.arange(width//4)/(width//4))
    angles = [np.outer(axis, omega) for axis in np.indices((side, side))]
    rows = np.hstack([wave(x) for x in angles for wave in (np.sin, np.cos)])
    return np.roll(rows, width//2, axis=-1)


def reference(c, weights, rgb, stored=False, pool=None, lowest=None):
    """The original or independently rounded rows, before the text model."""
    def apply(x, matrix):
        return times(x, (rounded(matrix, c.bits) if stored else matrix).T, pool)

    def project(x, name):
        return apply(x, weights[name+".weight"]) + weights[name+".bias"]

    def attention(x, prefix):
        def heads(k):
            name = prefix+k+"_proj"
            if k == "q" and stored:
                gain = np.float32(c.head**-.5)
                y = apply(x, weights[name+".weight"]*gain) + weights[name+".bias"]*gain
            else:
                y = project(x, name)
                if k == "q":
                    y /= math.sqrt(c.head)
            return y.reshape(len(x), c.heads, c.head).transpose(1, 0, 2)

        if c.joined:
            matrix = weights[prefix+"qkv.weight"]
            bias = weights[prefix+"qkv.bias"]
            if stored:
                gain = np.ones(3*c.hidden, "f4")
                gain[:c.hidden] = 1/math.sqrt(c.head)
                matrix, bias = matrix*gain[:, None], bias*gain
            packed = apply(x, matrix) + bias
            q, k, v = packed.reshape(len(x), 3, c.heads, c.head).transpose(1, 2, 0, 3)
            if not stored:
                q /= math.sqrt(c.head)
        else:
            q, k, v = map(heads, "qkv")
        out = np.empty_like(q)
        for start in range(0, len(x), 128):
            part = slice(start, start+128)
            scores = q[:, part] @ k.transpose(0, 2, 1)
            if lowest is not None:
                lowest.append(float(scores.min()))
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            out[:, part] = (probs / probs.sum(-1, keepdims=True)) @ v
        return project(out.transpose(1, 0, 2).reshape(x.shape), prefix+"out_proj")

    extent = (len(rgb)//c.patch)*c.patch
    pixels = (rgb[:extent, :extent]/255. - c.mean)/c.std
    patches = pixels.reshape(c.side, c.patch, c.side, c.patch, 3).transpose(0, 2, 4, 1, 3)
    x = apply(patches.reshape(c.side**2, -1), weights[PATCH+".weight"].reshape(c.hidden, -1))
    clip = c.has_class and c.llava
    scaled = c.has_class and not c.llava
    if not clip:
        x += weights[PATCH+".bias"]
    if c.has_class:
        x = np.vstack((weights[EYE+"embeddings.class_embedding"].reshape(1, -1), x))
    x += weights[TABLE].reshape(x.shape)
    if clip:
        x = norm(x, weights, EYE+"pre_layrnorm", c.epsilon)
    taps = []
    for i in range(c.layers):
        name = EYE + f"encoder.layers.{i}."
        y = attention(norm(x, weights, name+"layer_norm1", c.epsilon), name+"self_attn.")
        x = x + (weights[name+"ls1"]*y if scaled else y)
        y = project(norm(x, weights, name+"layer_norm2", c.epsilon), name+"mlp.fc1")
        if clip:
            y = y / (1 + np.exp(-1.702*y))
        else:
            y = ACTIVATIONS["gelu" if c.has_class else "gelu_tanh"](y)
        y = project(y, name+"mlp.fc2")
        x = x + (weights[name+"ls2"]*y if scaled else y)
        if i in c.deepstack:
            taps.append(x)
    if isinstance(c, phi3_eye.Vision):
        return (shuffle(x[1:], 2),)
    if c.llava:
        x = project(x[1:] if clip else x, "multi_modal_projector.linear_1")
        return (project(ACTIVATIONS["gelu"](x), "multi_modal_projector.linear_2"),)
    if c.has_class:
        x = norm(shuffle(x[1:], 2), weights, "mlp1.0", 1e-5)
        return (project(ACTIVATIONS["gelu"](project(x, "mlp1.1")), "mlp1.3"),)
    x = norm(x, weights, EYE+"post_layernorm", c.epsilon)
    if c.idefics:
        return (apply(shuffle(x, c.factor), weights["connector.modality_projection.proj.weight"]),)
    x = norm(x, weights, CONNECT+"ln_in", 1e-5)
    x = apply(shuffle(x, c.factor), weights[COARSE+"projection.weight"])
    x += positions(c.side//c.factor, c.text)
    x = ACTIVATIONS["gelu"](norm(x, weights, CONNECT+"ln_mid", 1e-5))
    x = apply(x, weights[CONNECT+"mlp_fc2.weight"])
    main = norm(x, weights, CONNECT+"ln_out", 1e-5)
    extra = []
    for i, tap in enumerate(taps):
        name = COARSE + f"deepstack_mergers.{i}."
        y = norm(shuffle(tap, c.factor), weights, name+"layer_norm", 1e-5)
        y = ACTIVATIONS["gelu"](project(y, name+"linear_1"))
        extra.append(project(y, name+"linear_2"))
    return main, *extra


def pieces(c):
    """Keep the adjacent image tokens so spaces and line ends have their original neighbours."""
    rows, cols = c.grid
    if rows*cols == 1 and c.idefics:
        yield "<fake_token_around_image><global-img><image>"
        yield "<image><fake_token_around_image>"
        return
    before = ""
    for i in range(rows*cols):
        r, col = divmod(i, cols)
        yield f"{before}<fake_token_around_image><row_{r+1}_col_{col+1}><image>"
        before = "<image>\n" if col+1 == cols else "<image>"
    if rows*cols == 1:
        yield "<image>\n"
    else:
        yield "<image>\n\n<fake_token_around_image><global-img><image>"
        yield "<image><fake_token_around_image>"


def with_tokens(c, tokenizer):
    """Read the marks between tiles independently of the complete replacement."""
    if isinstance(c, phi3_eye.Vision):
        # The processor replaces the tag before tokenization.
        return c, ()
    if c.llava:
        require(tokenizer.ids.get("<image>") == c.image_id, "image_token_index and <image>")
        beside = tokenizer.settings.get("added_tokens_decoder") or {}
        for token in (*tokenizer.read["added_tokens"], *beside.values()):
            if token["content"] == "<image>" and (token.get("lstrip") or token.get("rstrip")):
                raise Refused("Use a LLaVA tokenizer without lstrip or rstrip on <image>, or omit --pictures.")
        return c, ()
    if c.has_class:
        page, parts = c.token_ids(tokenizer, ("<img>", "</img>"))
        start, end = parts
        count = math.prod(c.grid)
        views = count + (count > 1 and c.thumbnail)
        expected = [*start, *([None]*views), *end]
        if start != [page[0]] or end != [page[-1]]:
            raise Refused("Use an InternVL tokenizer with single tokens for <img> and </img>.")
        return replace(c, page=page, image_id=tokenizer.ids["<IMG_CONTEXT>"]), expected
    page, parts = c.token_ids(tokenizer, pieces(c))
    expected = []
    for i, part in enumerate(parts):
        if i:
            if part[:1] != [c.image_id]:
                raise Refused("The tokenizer lost the image token before a page mark.")
            part = part[1:]
        if i < len(parts)-1:
            if part[-1:] != [c.image_id]:
                raise Refused("The tokenizer lost the image token after a page mark.")
            part = part[:-1]
        if c.image_id in part:
            raise Refused("The tokenizer put an image token inside a page mark.")
        expected.extend(part)
        if i < len(parts)-1:
            expected.append(None)
    full = tuple(x for token in expected for x in ([c.image_id]*c.cells if token is None else [token]))
    if full != page:
        raise Refused("The tokenizer gave different page marks around the individual tiles and the full page.")
    return replace(c, page=page), expected


def interpolate(x, length):
    """Linear interpolation along the first axis with align_corners=False."""
    centers = (np.arange(length)+.5)*len(x)/length - .5
    i = np.floor(centers).astype(int)
    return x[i] + (x[i+1]-x[i])*(centers-i)[:, None, None]


def bicubic(x, size):
    """Interpolate along one axis with PyTorch's cubic convolution kernel."""
    center = (np.arange(size)+.5)*len(x)/size - .5
    i = np.floor(center).astype(int)[:, None] + np.arange(-1, 3)
    t = abs(i-center[:, None])
    taps = np.where(t <= 1, (1.25*t-2.25)*t*t+1, -.75*(t-1)*(t-2)**2)
    return np.einsum("ij,ijwc->iwc", taps, x[i.clip(0, len(x)-1)])


def phi3_page(c, weights, rgb, stored, pool, lowest):
    """Read the tiled sheet one line at a time, then the global view."""
    def view(tile):
        x, = reference(c, weights, tile, stored, pool, lowest)
        return x.reshape(c.side//2, c.side//2, -1)

    def lines(sheet):
        for line in sheet:
            yield np.vstack((line, weights["sub_GN"].ravel()))

    rows, cols = c.grid
    parts = []
    for strip in np.vsplit(rgb, rows):
        parts.extend(lines(np.hstack([view(tile) for tile in np.hsplit(strip, cols)])))
    parts.append(weights["glb_GN"].ravel())
    small = bicubic(bicubic(rgb, c.size).swapaxes(0, 1), c.size).swapaxes(0, 1)
    parts.extend(lines(view(small)))
    x = np.vstack(parts)
    for i in (0, 2):
        name = f"img_projection.{i}"
        matrix = weights[name+".weight"]
        x = times(x, (rounded(matrix, c.bits) if stored else matrix).T, pool) + weights[name+".bias"]
        if i == 0:
            x = ACTIVATIONS["gelu"](x)
    return x


def llava_page(c, weights, rgb, stored=False, pool=None, lowest=None):
    """Pack in checkpoint order, with the overview before the unpadded detail."""
    if isinstance(c, phi3_eye.Vision):
        return phi3_page(c, weights, rgb, stored, pool, lowest)
    views = [reference(c, weights, tile, stored, pool, lowest)[0] for tile in crops(c, rgb)]
    base = views.pop()
    if c.kind == "llava":
        return base
    newline = weights["image_newline"]
    rows, cols = c.grid
    detail = np.stack(views).reshape(rows, cols, c.side, c.side, c.text)
    h, w = rows*c.side, cols*c.side
    detail = detail.transpose(0, 2, 1, 3, 4).reshape(h, w, c.text)
    if c.kind == "llava_onevision":
        ratio = math.sqrt(h*w/(9*c.side**2))
        if ratio > 1.1:
            detail = interpolate(detail, int(h//ratio))
            detail = interpolate(detail.swapaxes(0, 1), int(w//ratio)).swapaxes(0, 1)
    check(detail.shape[:2] == c.detail, "detail grid", c.name)
    lines = np.broadcast_to(newline, (len(detail), 1, c.text))
    return np.vstack((base, np.concatenate((detail, lines), axis=1).reshape(-1, c.text)))


def compare_rows(c, rows, original, stored, name):
    # A large neighbouring vector must not hide a bad row. In a row that is almost zero, ordinary rounding
    # noise is large beside the row itself, so it is measured against a hundredth of a typical row.
    least = max(1e-12, .01*float(np.sqrt(np.mean(np.sum(np.square(original), axis=-1)))))
    changes = [compare(row, plain, rounded_row, c.name, f"{name}, row {i}", c.bits, least)
               for i, (row, plain, rounded_row) in enumerate(zip(rows, original, stored, strict=True))]
    return tuple(map(max, zip(*changes)))


def check_llava(c, weights, rgb, rows, pool):
    lowest = []
    original = llava_page(c, weights, rgb, pool=pool)
    stored = llava_page(c, weights, rgb, True, pool, lowest)
    check(rows.shape == original.shape, "packed length", c.name)
    visual = np.ones(len(rows), dtype=bool)
    changes = []
    if isinstance(c, phi3_eye.Vision):
        # Both kinds of separator pass through the same projector as the patches.
        side = c.side//2
        stride = c.grid[1]*side+1
        split = c.grid[0]*side*stride
        visual[stride-1:split:stride] = False
        visual[split+1+side::side+1] = False
        changes.append(compare_rows(c, rows[~visual], original[~visual], stored[~visual], "sub_GN"))
        changes.append(compare(rows[split], original[split], stored[split], c.name, "glb_GN", c.bits))
        visual[split] = False
    elif c.kind != "llava":
        width = c.detail[1]
        visual[c.cells+width::width+1] = False
        check(np.all(rows[~visual] == weights["image_newline"]), "image_newline", c.name)
    changes.append(compare_rows(c, rows[visual], original[visual], stored[visual], "picture cells"))
    change, gap = map(max, zip(*changes))
    return [dict(height=c.grid[0], width=c.grid[1], cells=c.cells, tokens=len(rows), encoder=change,
                 unexplained=gap, lowest_score=min(lowest, default=0.))]


def verify(c, weights, expected, embed, paths, threads):
    def checked(pool, encode):
        rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
        got = encode(images=rgb[None].astype("f4")/255)["features"]
        check(got.dtype == np.float32 and got.shape == (1, c.slots, c.width) and np.isfinite(got).all(), "page rows", c.name)
        rows = got[0]
        if c.llava:
            return check_llava(c, weights, rgb, rows, pool)
        if c.deepstack:
            check(not rows[:, -4:].any(), "token positions", c.name)
        tiles = crops(c, rgb)
        start = 0
        changes, lowest = [], []
        for word in expected:
            if word is not None:
                check(np.array_equal(rows[start, :c.text], embed.rows(word, 1)[0]) and not rows[start, c.text:].any(), f"mark {word!r}", c.name)
                start += 1
                continue
            tile = next(tiles)
            cells = rows[start:start+c.cells]
            actual = np.hsplit(cells[:, :-4], 4) if c.deepstack else [cells]
            original = reference(c, weights, tile, False, pool)
            predicted = reference(c, weights, tile, True, pool, lowest)
            for i, (found, plain, stored) in enumerate(zip(actual, original, predicted, strict=True)):
                scale = c.multiplier if i == 0 else 1
                changes.append(compare_rows(c, found, plain*scale, stored*scale, f"tile at {start}, vector {i}"))
            start += c.cells
        check(start == c.slots and next(tiles, None) is None, "page length", c.name)
        change, gap = map(max, zip(*changes))
        return [dict(height=c.grid[0], width=c.grid[1], cells=c.cells, tokens=start, encoder=change,
                     unexplained=gap, lowest_score=min(lowest))]

    return opened(paths, threads, checked)
