"""Public checkpoint and page contracts shared by preflight and the offline worker."""

import hashlib
import json
from pathlib import Path

# Git blobs reviewed at e315659c76f611c02b1062e11cc95d4d71aab605.
CODE = {
    "modeling_openocrv2_det.py": "bd809878875144a500160328efef71e6a1364cef",
    "modeling_openocrv2_rec_ctc.py": "9f9cc76d901894396299b77b01f7550a09ec8820",
}
PAGES = Path(__file__).resolve().parents[1] / "ocr_pages"


def pages():
    rows = json.loads((PAGES / "pages.json").read_text())
    for row in rows:
        path = PAGES / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"{path.name} differs from pages.json")
    return rows


LANGUAGES = {
    "english": "en", "chinese": "zh", "vietnamese": "vi", "japanese": "ja",
    "korean": "ko", "hindi": "hi", "nepali": "ne", "bengali": "bn",
    "thai": "th", "arabic": "ar", "russian": "ru",
}


def coverage(languages):
    if isinstance(languages, str):
        languages = [languages]
    languages = languages or []
    if not isinstance(languages, list) or not all(isinstance(s, str) for s in languages):
        raise ValueError("expected language codes or names in the model card")
    codes = {s.strip().lower().split("-")[0] for s in languages}
    codes = {LANGUAGES.get(code, code) for code in codes}
    used = [p for p in pages() if not codes or "multilingual" in codes or p["language"] in codes]
    if not used:
        raise ValueError(f"model card languages {languages} cover none of the check pages")
    return dict(languages=languages, pages=[p["file"] for p in used],
                chars=sum(len(" ".join(p["units"])) for p in used))


def within(results, truth):
    """Canvases whose error on the selected pages is at most one point above the original's."""
    return [k for k, r in results.items() if (r["truth"]["edits"] - truth["edits"]) * 100 <= truth["chars"]]


def canvases(det):
    side = det["image_size"]
    return {"scene": (640, 640), "document": (960, 704), "full": (side, side)}


def vet(blobs):
    for name, blob in CODE.items():
        if blobs.get(name) != blob:
            raise ValueError(f"{name} blob {blobs.get(name)!r}: the code must be reviewed first")


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=lambda x: x.tolist()) + "\n"
    )


def require(name, value, expected):
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"{name}={value!r}, expected {expected!r}")


def fields(prefix, obj, **expected):
    if not isinstance(obj, dict):
        raise ValueError(f"{prefix}={obj!r}, expected an object")
    for key, value in expected.items():
        require(f"{prefix}.{key}", obj.get(key), value)


def validate(det, rec):
    fields(
        "det",
        det,
        model_type="openocrv2_det",
        architecture="hgnetv2_b4",
        image_size=1600,
        stride=4,
        upsample=4,
        num_coefficients=14,
        deformable=True,
    )
    require("deduplicate_nested", det.get("deduplicate_nested", False), False)
    for key in ("score_threshold", "nms_threshold"):
        value = det.get(key)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{key}={value!r}")
    if type(det.get("max_candidates")) is not int or det["max_candidates"] < 1:
        raise ValueError(f"max_candidates={det.get('max_candidates')!r}")
    side = det.get("min_box_side", 4)
    if type(side) not in (int, float) or not 0 <= side <= det["image_size"]:
        raise ValueError(f"min_box_side={side!r}")
    fields(
        "rec_ctc",
        rec,
        model_type="openocrv2_rec",
        variant="ctc",
        preprocess={
            "base_shape": [[64, 64], [96, 48], [112, 40], [128, 32]],
            "base_h": 32,
            "ceil": False,
            "max_ratio": 20,
        },
    )
    chars = rec.get("characters")
    if not isinstance(chars, list) or len(chars) < 2 or not all(isinstance(s, str) for s in chars):
        raise ValueError("characters must be a CTC table with blank at index zero")
    require("vocab_size", rec.get("vocab_size"), len(chars))
    arch = rec.get("architecture")
    fields("architecture", arch, model_type="rec", algorithm="SVTRv2", in_channels=3, Transform=None)
    fields("Decoder", arch.get("Decoder"), out_channels=len(chars))
    enc = arch.get("Encoder")
    fields(
        "Encoder",
        enc,
        depths=[6, 6, 6],
        sub_k=[[1, 1], [2, 1], [-1, -1]],
        last_stage=True,
        mixer=[["Conv"] * 6, ["Conv"] * 2 + ["Global"] * 4, ["Global"] * 6],
    )
    for key, default in dict(
        mlp_ratio=4, attn_mlp_ratio=2.67, qkv_bias=True, kernel_sizes=[[7] * 6] * 3, head_dim=32
    ).items():
        require(key, enc.get(key, default), default)
    for key in ("dims", "num_heads"):
        values = enc.get(key)
        if (
            not isinstance(values, list)
            or len(values) != 3
            or not all(type(v) is int and v > 0 for v in values)
        ):
            raise ValueError(f"{key}={values!r}")
    for dim, heads in zip(enc["dims"], enc["num_heads"]):
        if dim != 32 * heads:
            raise ValueError(f"unsupported head width {dim}/{heads}, expected 32")
    if type(enc.get("out_channels")) is not int or enc["out_channels"] < 1:
        raise ValueError(f"out_channels={enc.get('out_channels')!r}")


def layer(tensors, name, shape, bias=True):
    tensors[name + ".weight"] = shape
    if bias:
        tensors[name + ".bias"] = (shape[0],)


def batch_norm(tensors, name, width):
    layer(tensors, name, (width,))
    tensors[name + ".running_mean"] = tensors[name + ".running_var"] = (width,)
    tensors[name + ".num_batches_tracked"] = ()


def detector_shapes(det):
    """HGNetV2-B4 defines the block layout and widths in the reviewed module."""
    t = {}

    def unit(name, out, inp, k):
        layer(t, name + ".conv", (out, inp, k, k), False)
        batch_norm(t, name + ".bn", out)

    for suffix, out, inp, k in [
        ("1", 32, 3, 3),
        ("2a", 16, 32, 2),
        ("2b", 32, 16, 2),
        ("3", 32, 64, 3),
        ("4", 48, 32, 1),
    ]:
        unit("model.backbone.features.stem.stem" + suffix, out, inp, k)
    inp = 48
    for s, (mid, out, blocks) in enumerate([(48, 128, 1), (96, 512, 1), (192, 1024, 3)]):
        stage = f"model.backbone.features.stages_{s}"
        if s:
            unit(stage + ".downsample", inp, 1, 3)
        for i in range(blocks):
            block = stage + f".blocks.{i}"
            for j in range(6):
                n = block + f".layers.{j}"
                if s == 2:
                    unit(n + ".conv1", mid, mid if j else inp, 1)
                    unit(n + ".conv2", mid, 1, 5)
                else:
                    unit(n, mid, mid if j else inp, 3)
            unit(block + ".aggregation.0", out // 2, inp + 6 * mid, 1)
            unit(block + ".aggregation.1", out, out // 2, 1)
            inp = out
        if s:
            n = f"model.backbone.dcn_adapters.stages_{s}."
            c = out // 4
            layer(t, n + "reduce", (c, out, 1, 1), False)
            layer(t, n + "dcn", (c, c, 3, 3), False)
            layer(t, n + "dcn.conv_offset", (54, c, 3, 3))
            layer(t, n + "expand", (out, c, 1, 1), False)
            for i, size in enumerate((c, c, out), 1):
                batch_norm(t, n + f"bn{i}", size)
    layer(t, "model.neck.lateral_convs.0.conv", (256, inp, 1, 1))
    layer(t, "model.neck.fpn_convs.0.conv", (256, 256, 3, 3))
    layer(t, "model.bbox_head.cls_convs.0.conv", (32, 256, 3, 3))
    layer(t, "model.bbox_head.cls_convs.1.conv", (32, 32, 3, 3))
    count = det["num_coefficients"]
    for branch in ("dense", "sparse"):
        layer(t, "model.bbox_head.out_conv_cls_" + branch, (1, 32, 3, 3))
        layer(t, "model.bbox_head.out_conv_reg_" + branch, (count, 32, 3, 3))
    t["basis"] = (count, 2 * count)
    return t


def recognizer_shapes(rec):
    enc = rec["architecture"]["Encoder"]
    dims = enc["dims"]
    t = {}
    inp = 3
    for i, out in enumerate([dims[0] // 2, dims[0]]):
        n = f"model.encoder.pope.{i}"
        layer(t, n + ".conv", (out, inp, 3, 3), False)
        batch_norm(t, n + ".norm", out)
        inp = out
    for s, dim in enumerate(dims):
        stage = f"model.encoder.stages.{s}"
        for j, kind in enumerate(enc["mixer"][s]):
            n = stage + f".blocks.{j}."
            if kind == "Conv":
                layer(t, n + "dwconv", (dim, 1, 7, 7))
                layer(t, n + "norm", (dim,))
                layer(t, n + "pw1", (4 * dim, dim))
                layer(t, n + "pw2", (dim, 4 * dim))
            else:
                hidden = max(64, int(dim * 2.67) // 64 * 64)
                layer(t, n + "norm1", (dim,), False)
                layer(t, n + "norm2", (dim,), False)
                layer(t, n + "qkv", (3 * dim, dim))
                layer(t, n + "proj", (dim, dim))
                layer(t, n + "mlp.w1", (hidden, dim), False)
                layer(t, n + "mlp.w3", (hidden, dim), False)
                layer(t, n + "mlp.w2", (dim, hidden), False)
        if s + 1 < len(dims):
            layer(t, stage + ".downsample.conv", (dims[s + 1], dim, 3, 3))
            layer(t, stage + ".downsample.norm", (dims[s + 1],), False)
    layer(t, "model.encoder.last_stage_layer.last_conv", (enc["out_channels"], dims[-1]), False)
    layer(t, "model.decoder.fc", (rec["vocab_size"], enc["out_channels"]))
    return t


def check_weights(folder, expected):
    from safetensors import safe_open

    with safe_open(folder / "model.safetensors", framework="numpy") as data:
        if missing := expected.keys() - set(data.keys()):
            raise ValueError(f"{folder.name}: missing tensors {sorted(missing)}")
        if unused := set(data.keys()) - expected.keys():
            raise ValueError(f"{folder.name}: unused tensors {sorted(unused)}")
        for name, shape in expected.items():
            tensor = data.get_slice(name)
            require(name, tensor.get_shape(), list(shape))
            dtype = tensor.get_dtype()
            if name.endswith(".num_batches_tracked"):
                if dtype != "I64" or data.get_tensor(name).item() < 0:
                    raise ValueError(f"{name}: invalid BatchNorm counter")
            elif dtype not in ("F32", "F16"):
                raise ValueError(f"{name}: unsupported dtype {dtype}")
