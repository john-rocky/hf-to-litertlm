"""Write Granite Speech 4.1 NAR from the pinned safetensors, without importing checkpoint code."""
import math

import numpy as np
from safetensors import safe_open

from wemm_writer import Graph, Writer, INT, fb, lookup_scales

T = fb.TensorType
TABLE = "language_model.model.embed_tokens.weight"


def block_scales(rows):
    # Keep the half scales normal for XNNPACK.
    return (np.abs(rows.reshape(-1, 32)).max(axis=1) / 7).clip(min=2**-14).astype(np.float16)


class NarWriter(Writer):
    def __init__(self, weights, recipe):
        super().__init__(weights, recipe)
        if recipe not in ("int4", "int8", "float32"):
            raise ValueError(f"Unsupported recipe {recipe}")
        self.recipe = recipe
        self.keys = set(weights.keys())

    def bits(self, name):
        if self.recipe == "float32":
            return 32
        if self.recipe == "int4" and name.startswith("language_model.model.layers."):
            return 4
        return 8

    def quantized(self, name):
        # Writer.save should stream our already packed bytes as-is.
        return False

    def rows(self, name):
        for block in super().weight_blocks(name):
            yield block.reshape(len(block), -1)  # includes pointwise conv1d

    def weight_blocks(self, name):
        if name.endswith(".scales"):
            for rows in self.rows(name.removesuffix(".scales")):
                yield block_scales(rows)
            return
        for rows in self.rows(name):
            if self.bits(name) == 4:
                q = np.rint(rows.reshape(-1, 32) / block_scales(rows)[:, None]).clip(-7, 7).astype(np.int8)
                yield (q[:, 0::2] & 15) | (q[:, 1::2] << 4)
            elif self.bits(name) == 8:
                yield np.rint(rows / lookup_scales(rows)[:, None]).clip(-127, 127).astype(np.int8)
            else:
                yield rows


class NarGraph(Graph):
    prefix = ""

    def input(self, name, *shape, dtype=T.FLOAT32):
        x = self.tensor(shape, dtype, name)
        dims = list(shape)
        dims[0] = -1
        self.graph.tensors[x].shapeSignature = dims
        return x

    def view(self, x, *dims):
        # Store a concrete example shape but infer the time (or block) dimension on resize.
        shape = list(dims)
        size, remainder = divmod(math.prod(self.shape(x)), -math.prod(dims))
        if remainder or dims.count(-1) != 1:
            raise ValueError(f"cannot reshape {self.shape(x)} to {dims}")
        shape[shape.index(-1)] = size
        return self.op("RESHAPE", [x, self.const(dims, np.int32)], shape, "Reshape")

    def cut(self, x, start, count):
        shape = list(self.shape(x))
        shape[-1] = count
        begin = [0] * (len(shape) - 1) + [start]
        end = begin[:-1] + [start + count]
        mask = (1 << (len(shape) - 1)) - 1
        return self.op("STRIDED_SLICE", [x, self.const(begin, np.int32), self.const(end, np.int32),
                                         self.const([1] * len(shape), np.int32)], shape, "StridedSlice",
                       beginMask=mask, endMask=mask)

    def weight(self, name):
        w = self.writer
        rows, cols, *tail = w.weights.get_slice(name).get_shape()
        assert tail in ([], [1])
        bits = w.bits(name)
        dtype = {32: T.FLOAT32, 8: T.INT8, 4: T.INT4}[bits]
        idx = self.tensor([rows, cols], dtype, name, w.buffer(name))
        if bits != 32:
            p = fb.QuantizationParametersT()
            if bits == 8:
                p.scale = np.concatenate([lookup_scales(b) for b in w.rows(name)])
                p.zeroPoint = np.zeros(rows, np.int64)
            else:
                p.detailsType = fb.QuantizationDetails.BlockwiseQuantization
                p.details = fb.BlockwiseQuantizationT()
                p.details.blockSize = 32
                p.details.zeroPoints = -1
                p.details.scales = self.tensor([rows * cols // 32], T.FLOAT16, name + ".scales",
                                               w.buffer(name + ".scales"))
            self.graph.tensors[idx].quantization = p
        return idx

    def fc(self, x, name):
        weight = self.weight(name + ".weight")
        bias = self.const(self.small_weight(name + ".bias")) if name + ".bias" in self.writer.keys else -1
        bits = self.writer.bits(name + ".weight")
        assert self.shape(x)[-1] == self.shape(weight)[1]
        return self.op("FULLY_CONNECTED", [x, weight, bias], [self.shape(x)[0], self.shape(weight)[0]],
                       "FullyConnected", version={4: 12, 8: 9, 32: 1}[bits], asymmetricQuantizeInputs=bits != 32)

    def norm(self, x, name, eps=1e-5, rms=False):
        if not rms:
            x = self.binary("SUB", x, self.reduce("MEAN", x, -1))
        var = self.reduce("MEAN", self.mul(x, x), -1)
        y = self.mul(x, self.unary("RSQRT", self.add(var, self.const(eps))))
        y = self.mul(y, self.const(self.small_weight(name + ".weight")))
        return y if rms else self.add(y, self.const(self.small_weight(name + ".bias")))

    def softmax(self, x):
        return self.op("SOFTMAX", [x], self.shape(x), "Softmax", beta=1.0)


def conformer_attention(g, x, mask, name):
    x = g.norm(x, name + ".pre_norm")

    def heads(t):
        return g.transpose(g.view(t, -1, 200, 8, 128), [0, 2, 1, 3])

    q = heads(g.fc(x, name + ".to_q"))
    kv = g.fc(x, name + ".to_kv")
    k, v = [heads(g.cut(kv, i, 1024)) for i in (0, 1024)]
    # Shaw logits for all 399 distances. Flattening with stride 398 selects
    # column 199 - i + j for pair (i,j), i.e. embedding 512 + i - j.
    rel = g.small_weight(name + ".rel_pos_emb.weight")[512-199:512+200][::-1]
    pos = g.matmul(g.view(q, -1, 128), g.const(rel), adj_y=True)
    pos = g.cut(g.view(pos, -1, 200 * 399), 199, 200 * 398)
    pos = g.cut(g.view(pos, -1, 8, 200, 398), 0, 200)
    logits = g.mul(g.add(g.matmul(q, k, adj_y=True), pos), g.const(128**-0.5))
    y = g.matmul(g.softmax(g.add(logits, mask)), v)
    return g.fc(g.view(g.transpose(y, [0, 2, 1, 3]), -1, 1024), name + ".to_out")


def convolution(g, x, valid, name):
    up = g.fc(g.norm(x, name + ".norm"), name + ".up_conv")
    glu = g.mul(g.cut(up, 0, 2048), g.unary("LOGISTIC", g.cut(up, 2048, 2048)))
    # Mask before the symmetric 15-tap convolution so no padding leaks across the clip boundary.
    z = g.view(g.mul(glu, valid), 1, 1, -1, 2048)
    kernel = g.small_weight(name + ".depth_conv.conv.weight")[:, 0].T[None, None]
    z = g.op("DEPTHWISE_CONV_2D", [z, g.const(kernel), g.const(np.zeros(2048))], g.shape(z),
             "DepthwiseConv2D", padding=fb.Padding.SAME, strideW=1, strideH=1, depthMultiplier=1)
    bn = name + ".batch_norm."
    scale = g.small_weight(bn + "weight") / np.sqrt(g.small_weight(bn + "running_var") + 1e-5)
    shift = g.small_weight(bn + "bias") - scale * g.small_weight(bn + "running_mean")
    z = g.add(g.mul(g.view(z, -1, 2048), g.const(scale)), g.const(shift))
    return g.fc(g.silu(z), name + ".down_conv")


def encoder(g):
    features = g.input("features", 400, 160)
    valid = g.input("valid", 400, 1)
    mask = g.mul(g.binary("SUB", g.view(valid, -1, 1, 1, 200), g.const(1)), g.const(1e9))
    x = g.fc(features, "encoder.input_linear")
    layers = []

    def ff(t, name):
        z = g.silu(g.fc(g.norm(t, name + ".pre_norm"), name + ".up_proj"))
        return g.add(t, g.mul(g.fc(z, name + ".down_proj"), g.const(0.5)))

    for i in range(16):
        name = f"encoder.layers.{i}."
        x = ff(x, name + "ff1")
        x = g.add(x, conformer_attention(g, x, mask, name + "attn"))
        x = g.add(x, convolution(g, x, valid, name + "conv"))
        x = g.norm(ff(x, name + "ff2"), name + "post_norm")
        if i == 7:
            mid = g.softmax(g.fc(x, "encoder.out"))
            importance = g.mul(valid, g.binary("SUB", g.const(1), g.cut(mid, 0, 1)))
            x = g.add(x, g.fc(mid, "encoder.out_mid"))
        if i % 4 == 3:
            layers.append(x)

    scores = g.view(importance, -1, 4, 1)
    weights = g.binary("DIV", scores, g.add(g.reduce("SUM", scores, 1), g.const(1e-8)))
    pooled = g.view(g.reduce("SUM", g.mul(g.view(x, -1, 4, 1024), weights), 1), -1, 1024)
    logits = g.fc(pooled, "encoder.out_bpe")
    g.signature_io(dict(features=features, valid=valid), dict(layers=g.concat(layers, 1), logits=logits, pooled=pooled))


def projector(g):
    layers = g.input("layers", 300, 4096)
    valid = g.input("valid", 300, 1)
    xs = [g.norm(g.cut(layers, i * 1024, 1024), f"projector.layer_norms.{i}", 1e-6) for i in range(4)]
    z = g.fc(g.concat(xs, 1), "projector.layer_projector")
    z = g.mul(g.op("GELU", [z], g.shape(z), "Gelu"), valid)
    mean = g.reduce("MEAN", g.view(z, -1, 3, 5, 2048), 2)
    x = g.view(g.add(g.view(mean, -1, 3, 2048), g.const(g.small_weight("projector.query"))), -1, 2048)
    enc = g.add(g.view(z, -1, 15, 2048), g.const(g.small_weight("projector.window_positions")))
    enc = g.view(enc, -1, 2048)
    for i in range(2):
        name = f"projector.qformer.layers.{i}."
        att = name + "cross_attention."
        query = g.norm(x, name + "attn_norm", 1e-6)

        def heads(t, n):
            return g.transpose(g.view(t, -1, n, 32, 64), [0, 2, 1, 3])

        q = heads(g.fc(query, att + "q_proj"), 3)
        k, v = [heads(g.fc(enc, att + p + "_proj"), 15) for p in ("k", "v")]
        y = g.matmul(g.softmax(g.mul(g.matmul(q, k, adj_y=True), g.const(0.125))), v)
        x = g.add(x, g.fc(g.view(g.transpose(y, [0, 2, 1, 3]), -1, 2048), att + "o_proj"))
        y = g.fc(g.norm(x, name + "mlp_norm", 1e-6), name + "mlp.fc1")
        x = g.add(x, g.fc(g.silu(y), name + "mlp.fc2"))
    out = g.fc(g.norm(x, "projector.out_norm", 1e-6), "projector.out_linear")
    g.signature_io(dict(layers=layers, valid=valid), dict(projected=out))


def editor(g, start):
    hidden = g.input("hidden", 128, 2048)
    cos = g.input("cos", 128, 1, 64)
    sin = g.input("sin", 128, 1, 64)

    def heads(t, count, rotary=True):
        t = g.view(t, -1, count, 128)
        if rotary:
            a, b = g.cut(t, 0, 64), g.cut(t, 64, 64)
            t = g.concat([g.binary("SUB", g.mul(a, cos), g.mul(b, sin)),
                          g.add(g.mul(b, cos), g.mul(a, sin))], 2)
        return g.view(g.transpose(t, [1, 0, 2]), 4, count // 4, -1, 128)

    def residual(x, y):
        return g.add(x, g.mul(y, g.const(0.22)))

    x = hidden
    for i in range(start, start + 10):
        name = f"language_model.model.layers.{i}."
        z = g.norm(x, name + "input_layernorm", rms=True)
        att = name + "self_attn."
        q = heads(g.fc(z, att + "q_proj"), 16)
        k = heads(g.fc(z, att + "k_proj"), 4)
        v = heads(g.fc(z, att + "v_proj"), 4, rotary=False)
        # One unpadded utterance, all-to-all attention. Broadcast each KV head over four queries.
        logits = g.mul(g.matmul(q, k, adj_y=True), g.const(1 / 128))
        y = g.matmul(g.softmax(logits), v)
        y = g.transpose(g.view(y, 16, -1, 128), [1, 0, 2])
        x = residual(x, g.fc(g.view(y, -1, 2048), att + "o_proj"))
        z = g.norm(x, name + "post_attention_layernorm", rms=True)
        gate = g.silu(g.fc(z, name + "mlp.gate_proj"))
        x = residual(x, g.fc(g.mul(gate, g.fc(z, name + "mlp.up_proj")), name + "mlp.down_proj"))
    if start == 30:
        x = g.norm(x, "language_model.model.norm", rms=True)
    g.signature_io(dict(hidden=hidden, cos=cos, sin=sin), dict(output=x))


def vocabulary(w):
    g = NarGraph(w, "embed")
    ids = g.input("ids", 32, dtype=INT)
    table = g.weight(TABLE)
    x = g.op("EMBEDDING_LOOKUP", [ids, table], [32, 2048], version=4 if w.bits(TABLE) == 8 else 1)
    g.signature_io(dict(ids=ids), dict(embeddings=x))
    # The two signatures point into the same external buffer.
    g = NarGraph(w, "classify")
    hidden = g.input("hidden", 32, 2048)
    logits = g.mul(g.fc(hidden, TABLE.removesuffix(".weight")), g.const(1 / 8))
    g.signature_io(dict(hidden=hidden), dict(logits=logits))


def export(snapshot, out, recipe):
    with safe_open(snapshot / "model.safetensors", framework="pt") as weights:
        for name in ("encoder", "projector", "vocabulary", "edit0", "edit1", "edit2", "edit3"):
            w = NarWriter(weights, recipe)
            if name == "vocabulary":
                vocabulary(w)
            elif name.startswith("edit"):
                editor(NarGraph(w, "edit"), 10 * int(name[-1]))
            else:
                (encoder if name == "encoder" else projector)(NarGraph(w, name))
            path = out / (name + ".tflite")
            w.save(path)
            print(f"{path} {path.stat().st_size:,} bytes", flush=True)
