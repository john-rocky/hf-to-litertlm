"""Streaming LiteRT writer shared by WeMM, Clipstral and Granite Speech NAR, plus the WeMM text graphs."""
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb
from safetensors import safe_open


FLOAT = fb.TensorType.FLOAT32
INT = fb.TensorType.INT32


class Writer:
    def __init__(self, weights, form):
        self.weights = weights
        self.int8 = form == "int8"
        self.model = fb.ModelT()
        self.model.version = 3
        self.model.buffers = [fb.BufferT()]
        self.model.subgraphs = []
        self.model.signatureDefs = []
        self.model.operatorCodes = []
        self.codes = {}
        self.buffers = {}
        self.external = {}
        self.scales = {}

    def opcode(self, name, version):
        key = (name, version)
        if key not in self.codes:
            code = fb.OperatorCodeT()
            code.builtinCode = getattr(fb.BuiltinOperator, name)
            code.deprecatedBuiltinCode = min(code.builtinCode, 127)
            code.version = version
            self.codes[key] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(code)
        return self.codes[key]

    def buffer(self, key, data=None):
        if key not in self.buffers:
            buf = fb.BufferT()
            if data is None:
                # Nonzero placeholders keep the serialized header size stable.
                buf.offset = buf.size = 1
                self.external[len(self.model.buffers)] = key
            else:
                buf.data = np.frombuffer(data, np.uint8)
            self.buffers[key] = len(self.model.buffers)
            self.model.buffers.append(buf)
        return self.buffers[key]

    def header(self):
        builder = flatbuffers.Builder(1024)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        return builder.Output()

    def row_scales(self, name):
        if name not in self.scales:
            self.scales[name] = np.concatenate([lookup_scales(block) for block in self.weight_blocks(name)])
        return self.scales[name]

    def quantized(self, name):
        return self.int8 and name.endswith("embed_tokens.weight")

    def weight_blocks(self, name):
        tensor = self.weights.get_slice(name)
        for start in range(0, tensor.get_shape()[0], 1024):
            yield tensor[start:start+1024].float().numpy()

    def save(self, path):
        # Inline weights exceed FlatBuffers' 2 GiB limit for the fused graph.
        # Stream each source tensor in row blocks after the aligned model header.
        header = self.header()
        with path.open("wb") as stream:
            stream.seek(len(header))
            for index, name in self.external.items():
                buf = self.model.buffers[index]
                stream.seek((-stream.tell()) % 64, 1)
                buf.offset = stream.tell()
                row = 0
                for values in self.weight_blocks(name):
                    if self.quantized(name):
                        scale = self.row_scales(name)[row:row+len(values)]
                        row += len(values)
                        values = np.rint(values / scale[:, None]).clip(-127, 127).astype(np.int8)
                    stream.write(values.tobytes())
                buf.size = stream.tell() - buf.offset
            stream.seek(0)
            final_header = self.header()
            assert len(final_header) == len(header)
            stream.write(final_header)


def lookup_scales(rows):
    return np.maximum(np.max(np.abs(rows), axis=1), np.float32(1e-9)) / np.float32(127)


class Graph:
    prefix = "model.language_model."

    def __init__(self, writer, name):
        self.writer = writer
        self.graph = fb.SubGraphT()
        self.graph.name = name
        self.graph.operators = []
        self.graph.tensors = []
        self.signature = fb.SignatureDefT()
        self.signature.signatureKey = name
        self.signature.subgraphIndex = len(writer.model.subgraphs)
        writer.model.subgraphs.append(self.graph)
        writer.model.signatureDefs.append(self.signature)
        self.constants = {}

    def tensor(self, shape, dtype=FLOAT, name=None, buffer=0):
        index = len(self.graph.tensors)
        t = fb.TensorT()
        t.name = name or f"t{index}"
        t.shape, t.type, t.buffer = list(shape), dtype, buffer
        self.graph.tensors.append(t)
        return index

    def shape(self, x):
        return self.graph.tensors[x].shape

    def const(self, value, dtype=np.float32):
        value = np.asarray(value, dtype=dtype)
        key = (value.dtype.str, value.shape, value.tobytes())
        if key not in self.constants:
            self.constants[key] = self.tensor(value.shape, INT if dtype == np.int32 else FLOAT,
                                              buffer=self.writer.buffer(key, key[2]))
        return self.constants[key]

    def signature_io(self, inputs, output):
        outputs = output if isinstance(output, dict) else {"embedding": output}

        def names(mapping):
            result = []
            for name, index in mapping.items():
                t = fb.TensorMapT()
                t.name, t.tensorIndex = name, index
                result.append(t)
            return result

        self.graph.inputs = list(inputs.values())
        self.graph.outputs = list(outputs.values())
        self.signature.inputs = names(inputs)
        self.signature.outputs = names(outputs)

    def op(self, name, inputs, shape, options=None, dtype=FLOAT, version=1, **attributes):
        op = fb.OperatorT()
        op.opcodeIndex = self.writer.opcode(name, version)
        out = self.tensor(shape, dtype)
        op.inputs, op.outputs = list(inputs), [out]
        if options:
            op.builtinOptionsType = getattr(fb.BuiltinOptions, options + "Options")
            op.builtinOptions = getattr(fb, options + "OptionsT")()
            for key, value in attributes.items():
                setattr(op.builtinOptions, key, value)
        self.graph.operators.append(op)
        return out

    def unary(self, name, x):
        return self.op(name, [x], self.shape(x))

    def binary(self, name, x, y):
        return self.op(name, [x, y], np.broadcast_shapes(self.shape(x), self.shape(y)),
                       name.capitalize() if name in ("ADD", "SUB", "MUL", "DIV") else None)

    def mul(self, x, y):
        return self.binary("MUL", x, y)

    def add(self, x, y):
        return self.binary("ADD", x, y)

    def reshape(self, x, *shape):
        return self.op("RESHAPE", [x, self.const(shape, np.int32)], shape, "Reshape",
                       dtype=self.graph.tensors[x].type)

    def transpose(self, x, perm):
        return self.op("TRANSPOSE", [x, self.const(perm, np.int32)],
                       [self.shape(x)[i] for i in perm], "Transpose")

    def part(self, x, axis, start, length):
        shape = list(self.shape(x))
        begin = [0] * len(shape)
        begin[axis] = start
        shape[axis] = length
        return self.op("SLICE", [x, self.const(begin, np.int32), self.const(shape, np.int32)], shape, "Slice",
                       dtype=self.graph.tensors[x].type)

    def concat(self, xs, axis):
        shape = list(self.shape(xs[0]))
        shape[axis] = sum(self.shape(x)[axis] for x in xs)
        return self.op("CONCATENATION", xs, shape, "Concatenation", axis=axis,
                       dtype=self.graph.tensors[xs[0]].type)

    def matmul(self, x, y, adj_x=False, adj_y=False):
        a, b = self.shape(x), self.shape(y)
        shape = (*np.broadcast_shapes(a[:-2], b[:-2]), a[-1 if adj_x else -2], b[-2 if adj_y else -1])
        return self.op("BATCH_MATMUL", [x, y], shape, "BatchMatMul", adjX=adj_x, adjY=adj_y)

    def weight(self, name):
        name = self.prefix + name
        shape = self.writer.weights.get_slice(name).get_shape()
        return self.matrix(name, shape, name)

    def matrix(self, name, shape, key):
        quant = self.writer.quantized(key)
        x = self.tensor(shape, fb.TensorType.INT8 if quant else FLOAT, name, self.writer.buffer(key))
        if quant:
            params = fb.QuantizationParametersT()
            params.scale = self.writer.row_scales(key)
            params.zeroPoint = np.zeros(shape[0], np.int64)
            self.graph.tensors[x].quantization = params
        return x

    def small_weight(self, name):
        return self.writer.weights.get_tensor(self.prefix + name).float().numpy()

    def fc(self, x, name):
        weight = self.weight(name + ".weight")
        return self.op("FULLY_CONNECTED", [x, weight, -1], [self.shape(x)[0], self.shape(weight)[0]],
                       "FullyConnected")

    def silu(self, x):
        return self.mul(x, self.unary("LOGISTIC", x))

    def reduce(self, op, x, axis):
        shape = list(self.shape(x))
        shape[axis] = 1
        return self.op(op, [x, self.const([axis], np.int32)], shape, "Reducer", keepDims=True)

    def norm(self, x, name=None, gated=False):
        variance = self.reduce("MEAN" if name else "SUM", self.mul(x, x), -1)
        out = self.mul(x, self.unary("RSQRT", self.add(variance, self.const(1e-6))))
        if name:
            weights = self.small_weight(name + ".weight")
            out = self.mul(out, self.const(weights if gated else 1.0 + weights))
        return out

    def lookup(self, ids):
        table = self.weight("embed_tokens.weight")
        return self.op("EMBEDDING_LOOKUP", [ids, table], [self.shape(ids)[0], 1024],
                       version=4 if self.writer.int8 else 1)


def full_attention(g, x, prefix):
    length = g.shape(x)[0]
    def heads(name, count):
        return g.reshape(g.fc(x, prefix + name + "_proj"), length, count, 256)

    angle = np.arange(length, dtype=np.float32)[:, None, None] * (
        1 / 10000000 ** (np.arange(0, 64, 2, dtype=np.float32) / 64))
    cos, sin = g.const(np.cos(angle)), g.const(np.sin(angle))

    def rotary(t):
        a, b = g.part(t, -1, 0, 32), g.part(t, -1, 32, 32)
        return g.concat([g.binary("SUB", g.mul(a, cos), g.mul(b, sin)),
                         g.add(g.mul(b, cos), g.mul(a, sin)), g.part(t, -1, 64, 192)], 2)

    qg = g.reshape(g.fc(x, prefix + "q_proj"), length, 8, 512)
    gate = g.reshape(g.part(qg, -1, 256, 256), length, 2048)
    q = rotary(g.norm(g.part(qg, -1, 0, 256), prefix + "q_norm"))
    k = rotary(g.norm(heads("k", 2), prefix + "k_norm"))
    v = heads("v", 2)
    q = g.reshape(g.transpose(q, [1, 0, 2]), 2, 4, length, 256)
    k, v = [g.reshape(g.transpose(t, [1, 0, 2]), 2, 1, length, 256) for t in (k, v)]
    logits = g.mul(g.matmul(q, k, adj_y=True), g.const(1/16))
    bias = g.const(np.triu(np.full((length, length), -1e30, np.float32), 1))
    scores = g.op("SOFTMAX", [g.add(logits, bias)], g.shape(logits), "Softmax", beta=1.0)
    out = g.transpose(g.reshape(g.matmul(scores, v), 8, length, 256), [1, 0, 2])
    return g.fc(g.mul(g.reshape(out, length, 2048), g.unary("LOGISTIC", gate)), prefix + "o_proj")


def delta_attention(g, x, prefix):
    length = g.shape(x)[0]
    heads, width, block = 16, 128, 64
    chunks = length // block
    qkv = g.fc(x, prefix + "in_proj_qkv")
    # Left-padded, depthwise causal convolution, in token-major order.
    filt = g.small_weight(prefix + "conv1d.weight")[:, 0]
    pad = g.const(np.zeros((3, 6144), np.float32))
    padded = g.concat([pad, qkv], 0)
    taps = [g.mul(g.part(padded, 0, i, length), g.const(filt[:, i])) for i in range(4)]
    qkv = g.silu(g.add(g.add(taps[0], taps[1]), g.add(taps[2], taps[3])))

    def blocks(t, dim):
        return g.reshape(g.transpose(g.reshape(t, length, heads, dim), [1, 0, 2]),
                         heads, chunks, block, dim)

    q, k, v = [blocks(g.part(qkv, 1, i*2048, 2048), width) for i in range(3)]
    q = g.mul(g.norm(q), g.const(width ** -0.5))
    k = g.norm(k)
    beta = blocks(g.unary("LOGISTIC", g.fc(x, prefix + "in_proj_b")), 1)
    dt = g.add(g.fc(x, prefix + "in_proj_a"), g.const(g.small_weight(prefix + "dt_bias")))
    # Stable softplus without overflowing EXP for a large positive dt.
    small = g.unary("EXP", g.unary("NEG", g.unary("ABS", dt)))
    softplus = g.add(g.binary("MAXIMUM", dt, g.const(0)), g.unary("LOG", g.add(small, g.const(1))))
    rate = g.mul(softplus, g.const(-np.exp(g.small_weight(prefix + "A_log"))))
    rate = blocks(rate, 1)
    log_decay = g.op("CUMSUM", [rate, g.const(2, np.int32)], g.shape(rate), "Cumsum")
    decay = g.unary("EXP", g.binary("MINIMUM", g.binary("SUB", log_decay,
                        g.transpose(log_decay, [0, 1, 3, 2])), g.const(0)))
    decay = g.mul(decay, g.const(np.tri(block)))
    kbeta = g.mul(k, beta)
    lower = g.mul(g.mul(g.matmul(kbeta, k, adj_y=True), decay), g.const(-np.tri(block, k=-1)))
    # Block forward substitution. If the two diagonal inverses are A and D,
    # the lower-left inverse block is D @ L21 @ A. This avoids subtracting
    # large powers of L for repeated or nearly parallel keys.
    inverse = g.const(np.eye(block))
    indices = np.arange(block)
    for level in range(1, block.bit_length()):
        size = 1 << level
        groups = indices // size
        right = indices % size >= size // 2
        cross = (groups[:, None] == groups) & right[:, None] & ~right
        bridge = g.mul(lower, g.const(cross))
        if level == 1:
            inverse = g.add(inverse, bridge)
        else:
            inverse = g.add(inverse, g.matmul(g.matmul(inverse, bridge), inverse))
    values = g.matmul(inverse, g.mul(v, beta))
    exp_g = g.unary("EXP", log_decay)
    correction = g.matmul(inverse, g.mul(kbeta, exp_g))
    intra = g.mul(g.matmul(q, k, adj_y=True), decay)
    end_g = g.part(log_decay, 2, block-1, 1)
    tail_k = g.mul(k, g.unary("EXP", g.binary("SUB", end_g, log_decay)))
    def chunk(t, i):
        return g.part(t, 1, i, 1)

    state, outputs = None, []
    for i in range(chunks):
        value = chunk(values, i)
        if state is not None:
            value = g.binary("SUB", value, g.matmul(chunk(correction, i), state))
        out = g.matmul(chunk(intra, i), value)
        if state is not None:
            out = g.add(out, g.matmul(g.mul(chunk(q, i), chunk(exp_g, i)), state))
        outputs.append(out)
        if i+1 < chunks:
            update = g.matmul(chunk(tail_k, i), value, adj_x=True)
            state = update if state is None else g.add(g.mul(state, g.unary("EXP", chunk(end_g, i))), update)

    out = g.transpose(g.reshape(g.concat(outputs, 1), heads, length, width), [1, 0, 2])
    out = g.reshape(g.norm(out, prefix + "norm", gated=True), length, 2048)
    return g.fc(g.mul(out, g.silu(g.fc(x, prefix + "in_proj_z"))), prefix + "out_proj")


def bf16(g, x):
    # Emulate float -> bf16 -> float, including ties to even, with CPU builtins.
    bits = g.op("BITCAST", [x], g.shape(x), "Bitcast", dtype=INT)
    high = g.op("RIGHT_SHIFT", [bits, g.const(16, np.int32)], g.shape(x), dtype=INT)
    odd = g.op("FLOOR_MOD", [high, g.const(2, np.int32)], g.shape(x), dtype=INT)
    def iop(name, a, b):
        return g.op(name, [a, b], g.shape(x), name.capitalize(), dtype=INT)
    rounded = iop("ADD", bits, iop("ADD", odd, g.const(32767, np.int32)))
    high = g.op("RIGHT_SHIFT", [rounded, g.const(16, np.int32)], g.shape(x), dtype=INT)
    return g.op("BITCAST", [iop("MUL", high, g.const(65536, np.int32))], g.shape(x), "Bitcast")


def signature(writer, kind, length):
    if kind == "embedder":
        g = Graph(writer, "embedder")
        token = g.tensor([1], INT, "token")
        g.signature_io({"token": token}, g.reshape(g.lookup(token), 1, 1, 1024))
        return
    plain = kind == "plain"
    g = Graph(writer, ("embed_" if plain else "encoder_") + str(length))
    if plain:
        ids = g.tensor([1, length], INT, "input_ids")
        mask = g.tensor([1, length], INT, "attention_mask")
        x = g.lookup(g.reshape(ids, length))
        inputs = {"input_ids": ids, "attention_mask": mask}
    else:
        x = g.tensor([1, length, 1024], FLOAT, "embeddings")
        mask = g.tensor([1, length], FLOAT, "input_mask")
        inputs = {"embeddings": x, "input_mask": mask}
        valid = g.op("GREATER", [mask, g.const(0)], [1, length], dtype=fb.TensorType.BOOL)
        x = g.op("SELECT_V2", [g.reshape(valid, length, 1), g.reshape(x, length, 1024),
                               g.const(0)], [length, 1024])
    for i in range(24):
        prefix = f"layers.{i}."
        h = g.norm(x, prefix + "input_layernorm")
        if i % 4 == 3:
            h = full_attention(g, h, prefix + "self_attn.")
        else:
            h = delta_attention(g, h, prefix + "linear_attn.")
        x = g.add(x, h)
        h = g.norm(x, prefix + "post_attention_layernorm")
        mlp = prefix + "mlp."
        x = g.add(x, g.fc(g.mul(g.silu(g.fc(h, mlp + "gate_proj")), g.fc(h, mlp + "up_proj")), mlp + "down_proj"))
    if not plain:
        mask = g.op("CAST", [mask], [1, length], "Cast", dtype=INT, inDataType=FLOAT, outDataType=INT)
    count = g.op("SUM", [mask, g.const(1, np.int32)], [1], "Reducer", dtype=INT)
    last = g.op("SUB", [count, g.const(1, np.int32)], [1], "Sub", dtype=INT)
    hidden = g.op("GATHER", [x, last], [1, 1024], "Gather", axis=0)
    hidden = bf16(g, g.norm(hidden, "norm"))
    norm = bf16(g, g.unary("SQRT", g.reduce("SUM", g.mul(hidden, hidden), -1)))
    g.signature_io(inputs, bf16(g, g.binary("DIV", hidden, norm)))


def write_graphs(root, out, lengths, form):
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
        for kind in ("embedder", "encoder", "plain"):
            if form == "int8" and kind == "encoder":
                continue  # The weight-only recipe quantizes just the lookup.
            writer = Writer(weights, form)
            for length in ([1] if kind == "embedder" else lengths):
                signature(writer, kind, length)
            path = out / f"{kind}-{form}.tflite"
            writer.save(path)
            print(path.name, path.stat().st_size, flush=True)
