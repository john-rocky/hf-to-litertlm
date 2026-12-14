"""Static SAM 3 vision and CLIP graphs built with the repository FlatBuffer exporter."""
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixai_work.export import ViTDet, TT, add_tensor, fb


class Backbone(ViTDet):
    def __init__(self, weights, name):
        super().__init__(weights)
        self.model.description = "SAM 3 image segmentation"
        self.sg.name = name
        self.sg.inputs = []
        self.sg.outputs = []

    def input(self, name, shape, dtype=TT.FLOAT32):
        tensor = add_tensor(self.model, self.sg, name, dtype, shape)
        self.sg.inputs.append(tensor)
        return tensor

    def output(self, name, tensor):
        self.sg.tensors[tensor].name = name
        self.sg.outputs.append(tensor)

    def array(self, name):
        return self.weights.get_tensor("detector_model." + name)

    def dense(self, x, name):
        w = self.array(name + ".weight")
        b = self.array(name + ".bias")
        return self.op("FULLY_CONNECTED", [x, self.const(w, name + ".weight"), self.const(b)],
                       (*self.shape(x)[:-1], w.shape[0]), "FullyConnectedOptions",
                       keepNumDims=True, asymmetricQuantizeInputs=True)

    def norm(self, x, name, eps):
        diff = self.binary("SUB", x, self.mean_channels(x))
        variance = self.mean_channels(self.op("SQUARE", [diff], self.shape(diff)))
        var_eps = self.binary("ADD", variance, self.const([eps]))
        y = self.binary("MUL", diff, self.op("RSQRT", [var_eps], self.shape(var_eps)))
        return self.binary("ADD", self.binary("MUL", y, self.const(self.array(name + ".weight"))),
                           self.const(self.array(name + ".bias")))

    def linear(self, x, name, width, parts=1):
        # ViTDet's attention builder expects fused qkv weights. SAM stores each projection.
        if name.endswith(".qkv"):
            return [self.dense(x, name[:-3] + part + "_proj") for part in "qkv"]
        return self.dense(x, name.removesuffix(".proj") + ".o_proj")

    def vision(self, first, stop):
        base = "vision_encoder.backbone."
        grid = (1, 1, 5184, 1024)
        if first == 0:
            pixels = self.input("pixel_values", (1, 3, 1008, 1008))
            w = self.array(base + "embeddings.patch_embeddings.projection.weight")
            patch = self.op("CONV_2D", [self.transpose(pixels, (0, 2, 3, 1)),
                            self.const(w.transpose(0, 2, 3, 1)), self.const(np.zeros(1024))],
                            (1, 72, 72, 1024), "Conv2DOptions", strideH=14, strideW=14, padding=fb.Padding.VALID)
            pos = self.array(base + "embeddings.position_embeddings").reshape(1, 24, 24, 1024)
            x = self.reshape(self.binary("ADD", patch, self.const(np.tile(pos, (1, 3, 3, 1)))), grid)
            x = self.norm(x, base + "layer_norm", 1e-6)
        else:
            x = self.input(f"vision_{first}", grid)
        for i in range(first, stop):
            name = base + f"layers.{i}"
            windowed = i % 8 != 7
            y = self.norm(x, name + ".layer_norm1", 1e-6)
            y = self.attention(self.windows(y) if windowed else y, name + ".attention", 24 if windowed else 72)
            x = self.binary("ADD", x, self.windows(y, inverse=True) if windowed else y)
            y = self.dense(self.norm(x, name + ".layer_norm2", 1e-6), name + ".mlp.fc1")
            y = self.op("GELU", [y], self.shape(y), "GeluOptions", approximate=False)
            x = self.binary("ADD", x, self.dense(y, name + ".mlp.fc2"))
        self.output(f"vision_{stop}", x)

    def text(self, first, stop, eps):
        base = "text_encoder.text_model."
        if first == 0:
            ids = self.input("input_ids", (1, 32), TT.INT32)
            table = self.const(self.array(base + "embeddings.token_embedding.weight"))
            x = self.op("GATHER", [table, ids], (1, 32, 1024), axis=0)
            x = self.binary("ADD", x, self.const(self.array(base + "embeddings.position_embedding.weight")))
            x = self.reshape(x, (1, 1, 32, 1024))
        else:
            x = self.input(f"text_{first}", (1, 1, 32, 1024))
        valid = self.input("attention_mask", (1, 32))
        padding = self.binary("MUL", self.binary("SUB", self.const([1]), valid), self.const([-1e9]))
        causal = self.const(np.triu(np.full((32, 32), -1e9, np.float32), 1))
        bias = self.binary("ADD", causal, padding)
        for i in range(first, stop):
            block = base + f"encoder.layers.{i}"
            y = self.norm(x, block + ".layer_norm1", eps)
            q, k, v = [self.heads(self.dense(y, block + ".self_attn." + a + "_proj")) for a in "qkv"]
            scores = self.matmul(self.binary("MUL", q, self.const([0.125])), self.transpose(k, (0, 1, 3, 2)))
            y = self.matmul(self.softmax(self.binary("ADD", scores, bias)), v)
            y = self.reshape(self.transpose(y, (0, 2, 1, 3)), self.shape(x))
            x = self.binary("ADD", x, self.dense(y, block + ".self_attn.out_proj"))
            y = self.dense(self.norm(x, block + ".layer_norm2", eps), block + ".mlp.fc1")
            y = self.op("GELU", [y], self.shape(y), "GeluOptions", approximate=False)
            x = self.binary("ADD", x, self.dense(y, block + ".mlp.fc2"))
        if stop == 24:
            x = self.dense(self.norm(x, base + "final_layer_norm", eps), "text_projection")
            x = self.reshape(x, (1, 32, 256))
        self.output(f"text_{stop}", x)


def export(snapshot, output):
    import json
    eps = json.loads((snapshot / "config.json").read_text())["detector_config"]["text_config"]["layer_norm_eps"]
    output.mkdir(parents=True, exist_ok=True)
    with safe_open(snapshot / "model.safetensors", framework="numpy") as weights:
        for kind, count in (("vision", 32), ("text", 24)):
            for start in range(0, count, 4):
                name = f"{kind}-{start:02d}"
                graph = Backbone(weights, name)
                if kind == "vision":
                    graph.vision(start, start + 4)
                else:
                    graph.text(start, start + 4, eps)
                graph.write(output / (name + ".tflite"))
                del graph


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
