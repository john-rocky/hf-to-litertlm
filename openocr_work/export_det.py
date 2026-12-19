import numpy as np
from graph import F, Graph, I


def dcn(g, x, name):
    _, h, w, c = g.shape(x)
    offsets = g.conv(x, name + ".conv_offset")
    # Each tap stores dy, dx and one modulation logit.
    kernel = g.w[name + ".weight"]
    kh, kw = kernel.shape[-2:]
    taps = g.shape(offsets)[-1] // 3
    area = kh * kw
    groups = taps // area
    delta = g.reshape(g.slice(offsets, 0, 2 * taps), h * w, taps, 2)
    mask = g.unary("LOGISTIC", g.reshape(g.slice(offsets, 2 * taps, taps), h * w, taps, 1))
    yy, xx = np.indices((h, w))

    def coord(axis, grid, tap, size):
        base = g.add(g.const(grid.reshape(-1, 1, 1)), g.const(tap.reshape(1, taps, 1)))
        a = g.add(base, g.slice(delta, axis, 1))
        # Emulate both transforms in align_corners=False grid_sample.
        half, one, two, side = map(g.const, [0.5, 1.0, 2.0, size])
        norm = g.sub(g.binary("DIV", g.mul(g.add(a, half), two), side), one)
        a = g.mul(g.sub(g.mul(g.add(norm, one), side), one), half)
        a = g.binary("MAXIMUM", g.const(-1), g.binary("MINIMUM", a, side))
        lo = g.unary("FLOOR", a)
        frac = g.sub(a, lo)
        # Border extends by one zero all around. Clamp upper neighbor too.
        return [
            (g.add(lo, one), g.sub(one, frac)),
            (g.binary("MINIMUM", g.add(lo, two), g.const(size + 1)), frac),
        ]

    tap = np.arange(taps) % area
    ys = coord(0, yy, tap // kw - kh // 2, h)
    xs = coord(1, xx, tap % kw - kw // 2, w)
    data = g.reshape(g.pad(x, 1, 1, 1, 1), (h + 2) * (w + 2) * groups, c // groups)
    group = g.const((np.arange(taps) // area).reshape(1, taps, 1))
    summed = None
    for iy, wy in ys:
        for ix, wx in xs:
            address = g.add(g.mul(g.add(g.mul(iy, g.const(w + 2)), ix), g.const(groups)), group)
            index = g.op(
                "CAST",
                [g.reshape(address, h * w, taps)],
                (h * w, taps),
                "Cast",
                dtype=I,
                inDataType=F,
                outDataType=I,
            )
            term = g.mul(g.gather(data, index), g.mul(wy, wx))
            summed = term if summed is None else g.add(summed, term)
    columns = g.reshape(g.mul(summed, mask), 1, h, w, c * area)
    # Permute the static kernels instead of materializing a transposed im2col.
    weights = kernel.reshape(c, groups, c // groups, area).transpose(0, 1, 3, 2).reshape(c, area * c, 1, 1)
    return g.conv(columns, name, name[:-3] + "bn2", relu=True, weights=weights)


def build(g, profile, shape, det):
    g.start(profile)

    def unit(x, n, stride=1, relu=True):
        return g.conv(x, n + ".conv", n + ".bn", (stride, stride), relu)

    h, w = shape
    x = g.input("rgb", (1, h, w, 3))
    stem = "backbone.features.stem.stem"
    x = g.pad(unit(x, stem + "1", 2), 0, 1, 0, 1)
    y = unit(g.pad(unit(x, stem + "2a"), 0, 1, 0, 1), stem + "2b")
    p = g.op(
        "MAX_POOL_2D",
        [x],
        g.shape(y),
        "Pool2D",
        padding=1,
        strideW=1,
        strideH=1,
        filterWidth=2,
        filterHeight=2,
    )
    x = unit(unit(g.cat(p, y), stem + "3", 2), stem + "4")

    def count(prefix):
        return len({key[len(prefix) :].split(".")[0] for key in g.w if key.startswith(prefix)})

    for s in range(count("backbone.features.stages_")):
        n = f"backbone.features.stages_{s}"
        if s:
            x = unit(x, n + ".downsample", 2, False)
        for i in range(count(n + ".blocks.")):
            b = n + f".blocks.{i}"
            parts = [x]
            for j in range(count(b + ".layers.")):
                a = b + f".layers.{j}"
                x = unit(unit(x, a + ".conv1", relu=False), a + ".conv2") if s == 2 else unit(x, a)
                parts.append(x)
            x = unit(unit(g.cat(*parts), b + ".aggregation.0"), b + ".aggregation.1")
            if i:
                x = g.add(x, parts[0])
        if s:
            n = f"backbone.dcn_adapters.stages_{s}."
            y = g.conv(x, n + "reduce", n + "bn1", relu=True)
            y = dcn(g, y, n + "dcn")
            x = g.add(x, g.conv(y, n + "expand", n + "bn3"))
    for layer in ["lateral", "fpn"]:
        x = g.conv(x, "neck." + layer + "_convs.0.conv")
    h, w = [dim * det["upsample"] for dim in g.shape(x)[1:3]]
    x = g.op(
        "RESIZE_BILINEAR",
        [x, g.const([h, w], I)],
        (1, h, w, g.shape(x)[-1]),
        "ResizeBilinear",
        version=3,
        halfPixelCenters=True,
    )
    for i in range(count("bbox_head.cls_convs.")):
        x = g.conv(x, f"bbox_head.cls_convs.{i}.conv", relu=True)
    # Keep both regressors in the single output. Only sparse coefficients
    # participate in the publisher's decode.
    y = g.cat(
        *(
            g.conv(x, "bbox_head.out_conv_" + suffix)
            for suffix in ["cls_dense", "cls_sparse", "reg_sparse", "reg_dense"]
        )
    )
    g.finish(predictions=y)


def export(source, output, det, shapes):
    g = Graph(source, "fp32")
    np.save(output / "basis.npy", g.w["basis"])
    for name, shape in shapes.items():
        build(g, name, shape, det)
    g.write(output / "det.tflite")
