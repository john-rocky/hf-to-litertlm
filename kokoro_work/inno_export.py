"""Export the pinned INNO speaker encoder, style head and enrollment tables."""

from pathlib import Path
import json
import shutil

import numpy as np
import torch
from safetensors import safe_open

from kokoro_work.export import KokoroGraph, INT, fb


class SpeakerGraph(KokoroGraph):
    def conv_bn(self, x, conv, bn, stride):
        # Fold inference BatchNorm into the WeSpeaker convolution; preserve
        # PyTorch's symmetric padding at stride 2, including even input lengths.
        kernel = self.array(conv + ".weight")
        scale = self.array(bn + ".weight") / np.sqrt(self.array(bn + ".running_var") + 1e-5)
        bias = self.array(bn + ".bias") - scale * self.array(bn + ".running_mean")
        cout, _, k, _ = kernel.shape
        weight = self.const((kernel * scale[:, None, None, None]).transpose(0, 2, 3, 1))
        batch, height, width, cin = self.shape(x)
        if k == 3:
            pads = self.const([[0, 0], [1, 1], [1, 1], [0, 0]], np.int32)
            x = self.op("PAD", [x, pads], (batch, height + 2, width + 2, cin), "Pad")
        shape = (batch, (height - 1) // stride + 1, (width - 1) // stride + 1, cout)
        return self.op(
            "CONV_2D",
            [x, weight, self.const(bias)],
            shape,
            "Conv2D",
            strideH=stride,
            strideW=stride,
            dilationHFactor=1,
            dilationWFactor=1,
            padding=fb.Padding.VALID,
        )

    def speaker(self):
        features = self.input("fbank", (64, 80), 0)
        x = self.view(self.transpose(features, [1, 0]), 1, 80, -1, 1)
        prefix = "enc.backbone."
        x = self.unary("RELU", self.conv_bn(x, prefix + "conv1", prefix + "bn1", 1))
        for layer, blocks in enumerate((3, 4, 6, 3), 1):
            for i in range(blocks):
                base = f"{prefix}layer{layer}.{i}."
                stride = 2 if i == 0 and layer > 1 else 1
                y = self.unary("RELU", self.conv_bn(x, base + "conv1", base + "bn1", stride))
                y = self.conv_bn(y, base + "conv2", base + "bn2", 1)
                if stride == 2:
                    x = self.conv_bn(x, base + "shortcut.0", base + "shortcut.1", stride)
                x = self.unary("RELU", self.add(y, x))
        stats = self.temporal_stats(x)
        x = self.fc(stats, prefix + "seg_1")
        x = self.fc(x, "enc.proj.0")
        x = self.op("GELU", [x], self.shape(x), "Gelu", approximate=False)
        x = self.fc(x, "enc.proj.2")
        self.output("embedding", self.op("L2_NORMALIZATION", [x], self.shape(x), "L2Norm"))

    def temporal_stats(self, x):
        # TSTP uses the sample variance with Bessel's correction, across time.
        mean = self.reduce("MEAN", x, 2)
        square = self.unary("SQUARE", self.binary("SUB", x, mean))
        count = self.op("SHAPE", [x], (4,), "Shape", dtype=INT, outType=INT)
        n = self.op("GATHER", [count, self.const([2], np.int32)], (1,), "Gather", dtype=INT, axis=0)
        nf = self.op("CAST", [n], (1,), "Cast", inDataType=INT, outDataType=fb.TensorType.FLOAT32)
        var = self.binary("DIV", self.reduce("SUM", square, 2), self.binary("SUB", nf, self.const(1.0)))
        sd = self.unary("SQRT", self.add(var, self.const(1e-7)))
        width = self.shape(x)[1] * self.shape(x)[3]
        return self.concat([self.view(self.transpose(t, [0, 3, 1, 2]), 1, width) for t in (mean, sd)], 1)

    def style_head(self):
        x = self.fc(self.input("embedding", (1, 512)), "heads.style.0")
        x = self.op("GELU", [x], self.shape(x), "Gelu", approximate=False)
        self.output("style", self.fc(x, "heads.style.2"))


def export(source, out):
    source, out = Path(source), Path(out)
    with safe_open(source / "model.safetensors", framework="np") as weights:
        state = {
            name: torch.from_numpy(weights.get_tensor(name).astype(np.float32))
            for name in weights.keys()
            if name.startswith(("enc.", "heads.style."))
        }
        for name in ("speaker", "style_head"):
            graph = SpeakerGraph(state, name, "float32")
            getattr(graph, name)()
            (out / (name + ".tflite")).write_bytes(graph.writer.header())
        meta = weights.metadata()
        arrays = {
            name: weights.get_tensor(name) for name in weights.keys() if name.startswith(("head.", "blend."))
        }
        arrays["tilt_dir"] = weights.get_tensor("heads.tilt.weight")[:, 0]
        np.savez(out / "enrollment-tables.npz", **arrays)
    settings = dict(
        names=meta["blend_names"].split(","),
        gate=float(meta["blend_gate"]),
        scale=list(map(float, meta["blend_scale"].split(","))),
        grade_pen=float(meta["grade_pen"]),
        tilt_norm=[float(meta["tilt_mean"]), float(meta["tilt_sd"])],
    )
    (out / "enrollment.json").write_text(json.dumps(settings, indent=2))
    for name in ("INNO-ATTRIBUTION.md", "INNO-ENCODER-LICENSE.txt"):
        shutil.copyfile(Path(__file__).with_name(name), out / name)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "LICENSE", out / "LICENSE-adapter")
