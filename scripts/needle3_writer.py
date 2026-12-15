"""Needle 3 text decoder. See docs/needle3.md for the Cactus reference and state layout."""
import math

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from safetensors.numpy import load_file

from wemm_writer import FLOAT, INT, Graph, Writer

CACHE = 256
PREFILL = 32
SITES = (3, 7, 11, 15, 19)
SLOTS = 18432


def quantize(matrix, recipe):
    """Symmetric output rows (int8) or input blocks of 32 (int4, low nibble first)."""
    rows, width = matrix.shape
    if recipe == "int8":
        scale = np.maximum(np.abs(matrix).max(axis=1, keepdims=True), 1e-9) / 127
        return np.rint(matrix / scale).astype(np.int8), scale

    if recipe != "int4":
        raise ValueError(f"unknown quantization recipe: {recipe}")
    # Alternate code assignment and least-squares scale fitting. XNNPACK
    # requires normal fp16 scales even for an all-zero block.
    blocks = matrix.reshape(-1, 32)
    scale = np.maximum(np.abs(blocks).max(axis=1, keepdims=True)/7, 2**-14)
    for _ in range(3):
        codes = np.clip(np.rint(blocks / scale), -8, 7)
        scale = (blocks * codes).sum(1, keepdims=True) / np.maximum(1, (codes*codes).sum(1, keepdims=True))
        scale = np.maximum(scale, 2**-14)
    scale = scale.astype(np.float16)
    codes = np.clip(np.rint(blocks / scale), -8, 7).astype(np.uint8) & 15
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed.reshape(rows, width//2), scale.reshape(rows, width//32)


class NeedleWriter(Writer):
    def __init__(self, weights, recipe):
        super().__init__(weights, recipe)
        self.recipe = recipe
        self.quantized = {}


class Decoder(Graph):
    def __init__(self, writer, length):
        super().__init__(writer, "decode" if length == 1 else f"prefill_{length}")
        self.t = length
        self.inputs = {}
        self.outputs = {}
        self.tokens = self.input("tokens", [1, length], INT)
        self.pos = self.input("input_pos", [length], INT)
        self.mask = self.input("mask", [1, 1, length, CACHE], FLOAT)
        self.start = self.part(self.pos, 0, 0, 1)
        self.history = {}

    def input(self, name, shape, dtype):
        self.inputs[name] = self.tensor(shape, dtype, name)
        return self.inputs[name]

    def finish(self):
        def mapping(items):
            result = []
            for key, value in items.items():
                entry = fb.TensorMapT()
                entry.name, entry.tensorIndex = key, value
                result.append(entry)
            return result

        self.graph.inputs = list(self.inputs.values())
        self.graph.outputs = list(self.outputs.values())
        self.signature.inputs = mapping(self.inputs)
        self.signature.outputs = mapping(self.outputs)

    def cast(self, x, dtype):
        return self.op("CAST", [x], self.shape(x), "Cast", dtype=dtype,
                       inDataType=self.graph.tensors[x].type, outDataType=dtype)

    def integer(self, name, a, b, dtype=INT):
        opts = name.capitalize() if name in ("ADD", "SUB", "MUL") else None
        return self.op(name, [a, b], np.broadcast_shapes(self.shape(a), self.shape(b)), opts, dtype)

    def i32(self, value):
        return self.const(value, np.int32)

    def gather(self, table, ids, axis=0):
        s = self.shape(table)
        return self.op("GATHER", [table, ids], s[:axis] + self.shape(ids) + s[axis+1:],
                       "Gather", self.graph.tensors[table].type, axis=axis)

    def update(self, name, value, axis=0):
        shape = self.shape(value).copy()
        shape[axis] = CACHE
        state = self.input("kv_cache_" + name, shape, FLOAT)
        parts = [self.i32([0])] * len(shape)
        parts[axis] = self.start
        indices = self.concat(parts, 0)
        result = self.op("DYNAMIC_UPDATE_SLICE", [state, value, indices], shape)
        self.outputs["kv_cache_" + name] = result
        return result

    def previous(self, state, distance):
        # Absolute positions make overwriting a partially padded prefill safe.
        if distance not in self.history:
            pos = self.integer("SUB", self.pos, self.i32(distance))
            valid = self.integer("GREATER_EQUAL", pos, self.i32(0), fb.TensorType.BOOL)
            index = self.integer("MAXIMUM", pos, self.i32(0))
            self.history[distance] = index, self.reshape(self.cast(valid, FLOAT), self.t, 1)
        index, mask = self.history[distance]
        return self.mul(self.gather(state, index), mask)

    def ngrams(self):
        # FNV-style hash in uint32, expressed with signed LiteRT builtins.
        tokens = self.reshape(self.tokens, self.t, 1)
        state = self.update("c_0", self.cast(tokens, FLOAT))
        ids = [tokens] + [self.cast(self.previous(state, j), INT) for j in (1, 2)]
        seed = (np.arange(1, 7, dtype=np.uint32) * 0x9E3779B9).view(np.int32)
        h = self.i32(seed)
        for i, token in enumerate(ids):
            h = self.integer("MUL", self.integer("BITWISE_XOR", h, token), self.i32(0x01000193))
            if i == 1:
                bigrams = self.part(h, 1, 0, 3)
        trigrams = self.part(h, 1, 3, 3)
        h = self.concat([bigrams, trigrams], 1)
        # Logical right shift despite sign extension, then restore the
        # missing 2**32 modulo SLOTS for negative signed representations.
        shifted = self.integer("FLOOR_MOD", self.integer("RIGHT_SHIFT", h, self.i32(15)), self.i32(1 << 17))
        h = self.integer("BITWISE_XOR", h, shifted)
        negative = self.integer("LESS", h, self.i32(0), fb.TensorType.BOOL)
        correction = self.integer("MUL", self.cast(negative, INT), self.i32((1 << 32) % SLOTS))
        h = self.integer("FLOOR_MOD", self.integer("ADD", h, correction), self.i32(SLOTS))
        indices = self.integer("ADD", h, self.i32(np.arange(6) * SLOTS))
        valid = self.integer("GREATER_EQUAL", self.reshape(self.pos, self.t, 1),
                             self.i32([1, 1, 1, 2, 2, 2]), fb.TensorType.BOOL)
        return self.reshape(indices, self.t * 6), self.reshape(self.cast(valid, FLOAT), self.t * 6, 1)

    def data(self, array, dtype, key):
        buf = self.writer.buffer(key, array.tobytes())
        return self.tensor(array.shape, dtype, buffer=buf)

    def quantized(self, matrix, key):
        if key not in self.writer.quantized:
            self.writer.quantized[key] = quantize(matrix, self.writer.recipe)
        return self.writer.quantized[key]

    def linear(self, x, matrix, key=None):
        # The small mHC and Hadamard conditioning matrices stay in float.
        if self.writer.recipe == "float32" or key is None:
            w = self.const(matrix.T)
        else:
            data, scale = self.quantized(matrix.T, key)
            params = fb.QuantizationParametersT()
            if self.writer.recipe == "int8":
                w = self.data(data, fb.TensorType.INT8, key)
                params.scale = scale.ravel()
                params.zeroPoint = np.zeros(len(scale), np.int64)
            else:
                w = self.data(data, fb.TensorType.INT4, key)
                self.graph.tensors[w].shape = list(matrix.T.shape)
                params.detailsType = fb.QuantizationDetails.BlockwiseQuantization
                params.details = fb.BlockwiseQuantizationT()
                params.details.scales = self.data(scale.ravel(), fb.TensorType.FLOAT16, ("scale", key))
                params.details.zeroPoints = -1
                params.details.blockSize = 32
            self.graph.tensors[w].quantization = params
        return self.op("FULLY_CONNECTED", [x, w, -1], [self.shape(x)[0], matrix.shape[1]],
                       "FullyConnected", version=9 if self.graph.tensors[w].type != FLOAT else 1,
                       asymmetricQuantizeInputs=self.graph.tensors[w].type != FLOAT)

    def lookup_rows(self, table, ids, key):
        if self.writer.recipe == "float32":
            return self.gather(self.const(table), ids)
        # Gather before dequantization, including for the 70M engram parameters.
        data, scale = self.quantized(table, key)
        scales = self.gather(self.const(scale), ids)
        if self.writer.recipe == "int8":
            values = self.gather(self.data(data, fb.TensorType.INT8, key), ids)
            return self.mul(self.cast(values, FLOAT), scales)
        packed = self.gather(self.data(data, fb.TensorType.UINT8, key), ids)
        codes = np.arange(256, dtype=np.uint8)
        pairs = np.stack([codes << 4, codes & 240], axis=1).view(np.int8) >> 4
        unpacked = self.gather(self.const(pairs), self.cast(packed, INT))
        n = self.shape(ids)[0]
        scaled = self.mul(self.reshape(unpacked, n, table.shape[1]//32, 32),
                          self.reshape(scales, n, table.shape[1]//32, 1))
        return self.reshape(scaled, n, table.shape[1])

    def rms(self, x, scale=None):
        ms = self.reduce("MEAN", self.mul(x, x), -1)
        y = self.mul(x, self.unary("RSQRT", self.add(ms, self.const(1e-6))))
        return y if scale is None else self.mul(y, self.const(1 + scale))

    def conv(self, slot, x, taps, dilation):
        state = self.update(f"c_{slot}", x)
        y = self.mul(x, self.const(taps[0]))
        for j in range(1, len(taps)):
            y = self.add(y, self.mul(self.previous(state, j * dilation), self.const(taps[j])))
        return y

    def engram(self, x, site, indices, valid):
        def w(name):
            return self.writer.weights[f"engrams_{site}/" + name].astype(np.float32)

        rows = self.lookup_rows(w("embedding").reshape(6*SLOTS, 128), indices, f"engrams_{site}")
        e = self.reshape(self.mul(rows, valid), self.t, 768)
        k = self.linear(e, w("key_proj/kernel"), (site, "engram_key"))
        v = self.linear(e, w("value_proj/kernel"), (site, "engram_value"))
        v = self.conv(21 + site, v, w("taps"), 3)
        dot = self.reduce("SUM", self.mul(self.rms(x), self.rms(k)), -1)
        gate = self.unary("LOGISTIC", self.mul(dot, self.const(768**-0.5)))
        return self.add(x, self.mul(v, gate))

    def softmax(self, x):
        return self.op("SOFTMAX", [x], self.shape(x), "Softmax", beta=1.0)

    def attention(self, x, layer, w, cos, sin):
        def proj(name):
            return self.linear(x, w(name + "_proj/kernel"), (layer, name))

        qkv = self.concat([proj(p) for p in "qkv"], 1)
        taps = np.concatenate([w(p + "_taps") for p in "qkv"], axis=1)
        qkv = self.conv(layer + 1, qkv, taps, 1)

        def rotary(start, heads, name):
            z = self.reshape(self.part(qkv, 1, start, heads*48), self.t, heads, 48)
            z = self.rms(z, w(name + "_norm/scale"))
            a, b = self.part(z, 2, 0, 24), self.part(z, 2, 24, 24)
            rot = self.concat([self.binary("SUB", self.mul(a, cos), self.mul(b, sin)),
                               self.add(self.mul(b, cos), self.mul(a, sin))], 2)
            return self.transpose(rot, [1, 0, 2])

        # Fold six queries per KV head into the row axis for both BMMs.
        q = self.reshape(rotary(0, 12, "q"), 2, 6*self.t, 48)
        k = self.reshape(rotary(576, 2, "k"), 1, 2, self.t, 48)
        v = self.reshape(self.part(qkv, 1, 672, 128), 1, self.t, 2, 64)
        k = self.update(f"k_{layer}", k, 2)
        v = self.update(f"v_{layer}", self.transpose(v, [0, 2, 3, 1]), 3)
        dots = self.matmul(q, self.reshape(k, 2, CACHE, 48), adj_y=True)
        logits = self.reshape(self.mul(dots, self.const(48**-0.5)), 1, 12, self.t, CACHE)
        prob = self.reshape(self.softmax(self.add(logits, self.mask)), 2, 6*self.t, CACHE)
        out = self.matmul(prob, self.reshape(v, 2, 64, CACHE), adj_y=True)
        out = self.transpose(self.reshape(out, 12, self.t, 64), [1, 0, 2])
        gated = self.mul(self.reshape(out, self.t, 768), self.unary("LOGISTIC", proj("gate")))
        return self.linear(gated, w("out_proj/kernel"), (layer, "out"))

    def hadamard(self, x, w):
        cond = self.softmax(self.linear(x, w("cond_v")))
        cond = self.add(self.linear(cond, w("cond_u")), self.const(1))
        z = self.concat([x, self.const(np.zeros((self.t, 256)))], 1)
        # Apply the Kronecker product as A.T @ z @ B in 32 by 32 tiles.
        for stage in (1, 2, 3):
            z = self.mul(z, self.const(w(f"d{stage}")))
            if stage == 2:
                z = self.silu(self.add(self.mul(z, cond), self.const(w("b2"))))
            a, b = (self.const(w(f"w{stage}{p}")) for p in "ab")
            z = self.matmul(a, self.reshape(z, self.t, 32, 32), adj_x=True)
            z = self.reshape(self.matmul(z, b), self.t, 1024)
            if stage < 3:
                seed = (11, 13)[stage-1]
                z = self.gather(z, self.i32(np.random.RandomState(seed).permutation(1024)), 1)
        return self.part(self.mul(z, self.const(w("d4"))), 1, 0, 768)

    def block(self, stream, layer, ngrams, rope):
        def param(name):
            return self.writer.weights["stack/" + name][layer].astype(np.float32)

        def w(name):
            return param("layers/block/" + name)

        nx = self.rms(self.reshape(stream, self.t, 3072))
        lane = np.eye(4, dtype=np.float32)[layer % 4]

        def mix(name, offset):
            proj = self.linear(nx, param("mhc_phi_" + name))
            a = self.const(param("mhc_a_" + name))
            b = self.const(param("mhc_b_" + name).reshape(-1) + offset)
            return self.add(self.mul(proj, a), b)

        pre = self.unary("LOGISTIC", mix("pre", 8*lane - 4))
        u = self.reshape(self.matmul(self.reshape(pre, self.t, 1, 4), stream), self.t, 768)
        x = self.engram(u, SITES.index(layer), *ngrams) if layer in SITES else u
        attn = self.attention(self.rms(x, w("ZCRMSNorm_0/scale")), layer,
                              lambda p: w("self_attn/" + p), *rope)
        gate = 1 / (1 + np.exp(-w("attn_gate")))
        x = self.add(x, self.mul(self.rms(attn, w("post_attn_norm/scale")), self.const(gate)))
        mlp = self.hadamard(self.rms(x, w("pre_hada_norm/scale")), lambda p: w("hadamard_mlp/" + p))
        delta = self.binary("SUB", self.add(x, mlp), u)
        post = self.mul(self.unary("LOGISTIC", mix("post", 4*lane - 4)), self.const(2))
        res = self.reshape(mix("res", 0), self.t, 4, 4)
        # Sinkhorn in log space. Two normalizations per iteration, first rows then columns.
        for _ in range(40):
            res = self.transpose(self.unary("LOG_SOFTMAX", res), [0, 2, 1])
        residual = self.matmul(self.unary("EXP", res), stream)
        return self.add(residual, self.mul(self.reshape(post, self.t, 4, 1),
                                           self.reshape(delta, self.t, 1, 768)))

    def build(self):
        table = self.writer.weights["embedding/embedding"].astype(np.float32)
        x = self.lookup_rows(table, self.reshape(self.tokens, self.t), "embedding")
        x = self.mul(x, self.const(math.sqrt(768)))
        stream = self.reshape(self.concat([x]*4, 1), self.t, 4, 768)
        ngrams = self.ngrams()
        inv = 1 / (100000.0 ** (np.arange(0, 48, 2, dtype=np.float32) / 48))
        angles = self.mul(self.reshape(self.cast(self.pos, FLOAT), self.t, 1, 1), self.const(inv))
        rope = self.unary("COS", angles), self.unary("SIN", angles)
        for layer in range(20):
            stream = self.block(stream, layer, ngrams, rope)
        if self.t == 1:
            x = self.reshape(self.reduce("MEAN", stream, 1), 1, 768)
            x = self.rms(x, self.writer.weights["stack/final_norm/scale"].astype(np.float32))
            self.outputs["logits"] = self.reshape(self.linear(x, table.T, "embedding"), 1, 1, 8192)
        self.finish()


def export(checkpoint, path, recipe):
    writer = NeedleWriter(load_file(checkpoint), recipe)
    for length in (PREFILL, 1):
        Decoder(writer, length).build()
    path.write_bytes(writer.header())
