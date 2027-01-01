"""Writes a .litertlm with a small random decoder, in the plain form in which converters write a graph: q, k and v from three
matrices, the rotation from ordinary operators, the whole cache copied at every step. Nothing of the package under test is used."""
import json
import tempfile
from pathlib import Path

import flatbuffers
import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import litertlm_builder
from litert_lm_builder import tflite_schema_py_generated as tfl

OP, TYPE, OPTIONS = tfl.BuiltinOperator, tfl.TensorType, tfl.BuiltinOptions
VOCABULARY = 258  # one token a byte, <s> and </s>
SIZES = dict(layers=2, hidden=48, heads=4, kv_heads=2, head_dim=16, ffn=96, cache=512, prompts=(32, 8), theta=10000.0, eps=1e-6, vectors=False, far=0, far_tokens=None, far_for_all=False, between="", values_like_keys=False, equal=(),
             head_gates=False, windows={}, partly={}, activation="silu", centered=False, side_by_side=False)


def behind_the_header(path):
    """All parts of a file. Only its header says from which file it was made."""
    return path.read_bytes()[16384:]  # where the first part begins


def write_tiny_file(path, bits=8, seed=0, **sizes):
    """`bits`: 8 = one scale a row, 4 = one scale for every 16 columns. `vectors`: the decoder does not look its tokens up itself, a
    second graph does it, for one token and for the longest prompt graph. `far`: a score, such as -8000, that one head of the first
    layer gives every token, or only the `far_tokens`, for itself (8 bits only), and with
    `far_for_all` also for everything in front of it, as a bias of the keys does. `between`: the name of a norm that stands behind every
    layer but the last, "norm" for the last norm itself; all layers then have the same weights, as in a model that runs its layers more
    than once. `values_like_keys`: the values lie in the cache in the order of the keys, [1, heads, slots, width], and a section of the
    file names the axis along which each cache grows. `equal`: the names of the norms whose gain is 1 everywhere. `head_gates`: what each head finds is
    multiplied by a sigmoid, or, with "every number", each number of it by one of its own. `windows`: {layer: how many of the last tokens it sees}.
    `partly`: {layer: (how many numbers of a head turn, the base)}. `activation`: silu, gelu or gelu_tanh. `centered`: the norms take the mean away
    first, and are ordinary operators. `side_by_side`: the feed-forward part reads the norm of the attention, or, with "two norms", the same hidden state
    behind a norm of its own."""
    sizes = SIZES | sizes
    weights = _random_weights(sizes, bits, np.random.default_rng(seed))
    if sizes["far"]:
        _far_scores(weights, sizes)
    model = _Model(weights)
    for tokens in sizes["prompts"]:
        _Decoder(model, sizes, tokens).build(f"prefill_{tokens}")
    _Decoder(model, sizes, None).build("decode")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "graph.tflite").write_bytes(model.serialize())
        (folder / "embedder.tflite").write_bytes(_embedder(weights, sizes).serialize())
        (folder / "tokenizer.json").write_text(json.dumps(_tokenizer()))
        (folder / "settings.pbtext").write_text(
            'start_token { token_str: "<s>" }\nstop_tokens { token_ids { ids: 257 } }\n'
            f'max_num_tokens: {sizes.get("asked", sizes["cache"])}\nllm_model_type {{ generic_model {{}} }}\n'
            "jinja_prompt_template: \"{%- for m in messages -%}{{ m['role'] + ': ' }}{%- for c in m['content'] -%}{{ c['text'] }}{%- endfor -%}{{ ' ' }}{%- endfor -%}\"\n"
        )
        builder = litertlm_builder.LitertLmFileBuilder()
        for name, words in {"Authors": "a test", **sizes.get("notes", {})}.items():
            builder.add_system_metadata(litertlm_builder.Metadata(name, words, litertlm_builder.DType.STRING))
        builder.add_llm_metadata(str(folder / "settings.pbtext"))
        builder.add_hf_tokenizer(str(folder / "tokenizer.json"))
        if sizes["values_like_keys"]:
            names = [(f"kv_cache_{which}_{layer}", kind) for layer in range(sizes["layers"]) for which, kind in (("k", "KEY"), ("v", "VALUE"))]
            text = "".join(
                "state_buffers { " + " ".join(f"{port}: \"{name}\"" for port in ("prefill_input_name", "prefill_output_name", "decode_input_name", "decode_output_name"))
                + f" type: TYPE_GLOBAL_{kind}_CACHE sequence_axis: 2 maximum_sequence_length: {sizes['cache']} }}\n" for name, kind in names
            )
            (folder / "caches.pbtext").write_text("llm_executor_metadata {\n" + text + "}\n")
            builder.add_executor_metadata(str(folder / "caches.pbtext"))
        builder.add_tflite_model(str(folder / "graph.tflite"), "prefill_decode")
        if sizes["vectors"]:
            builder.add_tflite_model(str(folder / "embedder.tflite"), "embedder")
        with open(path, "wb") as f:
            builder.build(f)


def _far_scores(weights, s):
    """The first number of a vector is made the same for all these tokens, and 0 for the others. The first head of q and of k read it
    into the number that the rotation turns slowest, with opposite signs, so that their product hardly depends on the rest."""
    codes, _ = weights["embed"]
    codes[:] = np.where(codes < 0, -42, 42)
    some = list(s["far_tokens"] or range(VOCABULARY))
    codes[:, 0] = 0
    codes[some, 0] = 127
    if s["far_for_all"]:
        codes[:, 1] = 127  # every key reads this one
    size = np.sqrt(np.mean(np.square(codes[some[0]], dtype="f8")))
    row = s["head_dim"] // 2 - 1
    for name, sign, column in (("0.q", 1, 0), ("0.k", -1, int(s["far_for_all"]))):
        codes, scales = weights[name]
        codes[row] = 0
        codes[row, column] = sign * 127
        scales[row] = np.sqrt(-s["far"] * s["head_dim"] ** 0.5) / (127 * 127 / size * weights["0.in_norm"][column])


def _embedder(weights, sizes):
    model = _Model(weights)
    for tokens, signature in ((1, "decode_embedder"), (max(sizes["prompts"]), f"prefill_embedder_{max(sizes['prompts'])}")):
        g = _Graph(model, signature)
        ids = g.input([1, tokens], TYPE.INT32, "token_ids")
        g.sign(signature, {"token_ids": ids}, {"embeddings": g.look_up(ids, tokens, sizes["hidden"])})
    return model


def _tokenizer():
    """Every byte is a token. The letters that stand for bytes are those of the ByteLevel rule."""
    kept = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in kept]
    letters = {b: chr(b) for b in kept} | {b: chr(256 + n) for n, b in enumerate(others)}
    special = [dict(id=i, content=text, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True) for i, text in ((256, "<s>"), (257, "</s>"))]
    level = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=False)
    model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix=None, end_of_word_suffix=None, fuse_unk=False, byte_fallback=False,
                 vocab={letters[b]: b for b in range(256)} | {"<s>": 256, "</s>": 257}, merges=[])
    return dict(version="1.0", truncation=None, padding=None, added_tokens=special, normalizer=None, pre_tokenizer=level, post_processor=None, decoder=level, model=model)


def _random_weights(s, bits, random):
    """{name: (codes, scales) of a matrix, or the gain of a norm}."""
    heads, kv, ffn, n = s["heads"] * s["head_dim"], s["kv_heads"] * s["head_dim"], s["ffn"], s["hidden"]
    shapes = {"embed": (VOCABULARY, n), "head": (VOCABULARY, n)}
    for layer in range(s["layers"]):
        shapes |= {f"{layer}.{k}": v for k, v in dict(q=(heads, n), k=(kv, n), v=(kv, n), o=(n, heads), gate=(ffn, n), up=(ffn, n), down=(n, ffn)).items()}
        if s["head_gates"]:
            shapes[f"{layer}.head_gate"] = heads if s["head_gates"] == "every number" else s["heads"], n
    weights = {}
    for name, (rows, columns) in shapes.items():
        four = bits == 4 and name != "embed"
        limit = 7 if four else 127
        codes = np.clip(np.round(random.normal(0, limit / 3, (rows, columns))), -limit, limit).astype("i1")
        # Rows with a scale of their own each: a shift by one row has to show.
        weights[name] = codes, (random.uniform(0.5, 1.5, (rows, columns // 16 if four else 1)) * 3 / limit / columns**0.5).astype("<f2" if four else "<f4")
    for name in ["norm"] + [f"{layer}.{k}" for layer in range(s["layers"]) for k in ("in_norm", "post_norm")[: 1 if s["side_by_side"] is True else 2]]:
        weights[name] = random.uniform(0.7, 1.3, n).astype("<f4")
    weights |= {name: np.full(n, 1, "<f4") for name in s["equal"]}
    if s["between"]:
        weights |= {f"{layer}.{name[2:]}": w for layer in range(1, s["layers"]) for name, w in weights.items() if name.startswith("0.")}
        weights.setdefault(s["between"], weights["norm"][::-1].copy())
    return weights


class _Model:
    def __init__(self, weights):
        self.weights, self.shared, self.schema = weights, {}, tfl.ModelT()
        self.schema.version, self.schema.operatorCodes, self.schema.subgraphs = 3, [], []
        self.schema.buffers, self.schema.signatureDefs, self.norms = [tfl.BufferT()], [], {}

    def code(self, operator):
        for i, c in enumerate(self.schema.operatorCodes):
            if c.builtinCode == operator:
                return i
        c = tfl.OperatorCodeT()
        c.builtinCode, c.deprecatedBuiltinCode, c.version = operator, min(operator, 127), 12 if operator == OP.FULLY_CONNECTED else 4 if operator == OP.EMBEDDING_LOOKUP else 1
        self.schema.operatorCodes.append(c)
        return len(self.schema.operatorCodes) - 1

    def buffer(self, data):
        if data not in self.shared:
            b = tfl.BufferT()
            b.data = np.frombuffer(data, "u1")
            self.schema.buffers.append(b)
            self.shared[data] = len(self.schema.buffers) - 1
        return self.shared[data]

    def serialize(self):
        class Builder(flatbuffers.Builder):
            def StartVector(self, size, count, alignment):
                return super().StartVector(size, count, 16 if size == 1 else alignment)

        builder = Builder(1 << 20)
        builder.Finish(self.schema.Pack(builder), file_identifier=b"TFL3")
        return bytes(builder.Output())


class _Graph:
    """One subgraph. Every method adds an operator and returns the number of its result."""

    def __init__(self, model, name):
        self.model, self.sub = model, tfl.SubGraphT()
        self.sub.name, self.sub.tensors, self.sub.operators, self.sub.inputs, self.sub.outputs = name.encode(), [], [], [], []
        model.schema.subgraphs.append(self.sub)
        self.number, self.shapes = len(model.schema.subgraphs) - 1, []

    def tensor(self, shape, kind=TYPE.FLOAT32, name=None, data=None):
        t = tfl.TensorT()
        t.name, t.type, t.shape, t.hasRank = (name or f"t{len(self.shapes)}").encode(), kind, np.array(shape, "i4"), True
        t.buffer = 0 if data is None else self.model.buffer(data)
        self.sub.tensors.append(t)
        self.shapes.append(list(shape))
        return len(self.shapes) - 1

    def input(self, shape, kind=TYPE.FLOAT32, name=None):
        self.sub.inputs.append(self.tensor(shape, kind, name))
        return self.sub.inputs[-1]

    def floats(self, values, shape):
        return self.tensor(shape, data=np.asarray(values, "<f4").tobytes())

    def ints(self, *values):
        return self.tensor([len(values)], TYPE.INT32, data=np.array(values, "<i4").tobytes())

    def add(self, operator, inputs, shape, kind=TYPE.FLOAT32, options=None, **values):
        op, out = tfl.OperatorT(), self.tensor(shape, kind)
        op.opcodeIndex, op.inputs, op.outputs = self.model.code(operator), inputs, [out]
        if options:
            op.builtinOptionsType, op.builtinOptions = getattr(OPTIONS, options), getattr(tfl, options + "T")()
            for name, value in values.items():
                setattr(op.builtinOptions, name, value)
        self.sub.operators.append(op)
        return out

    def sign(self, signature, inputs, outputs):
        """Gives the graph a name and names for its {name: tensor} by which a runtime calls it."""

        def named(name, i):
            port = tfl.TensorMapT()
            port.name, port.tensorIndex = name.encode(), i
            return port

        self.sub.outputs = list(outputs.values())
        d = tfl.SignatureDefT()
        d.signatureKey, d.subgraphIndex = signature.encode(), self.number
        d.inputs, d.outputs = ([named(*p) for p in ports.items()] for ports in (inputs, outputs))
        self.model.schema.signatureDefs.append(d)

    def look_up(self, tokens, count, width):
        return self.reshape(self.add(OP.EMBEDDING_LOOKUP, [self.reshape(tokens, count), self.matrix("embed")], [count, width]), 1, count, width)

    def matrix(self, name):
        codes, scales = self.model.weights[name]
        q = tfl.QuantizationParametersT()
        if scales.shape[1] == 1:
            i = self.tensor(codes.shape, TYPE.INT8, name, codes.tobytes())
            q.scale, q.zeroPoint = scales[:, 0], np.zeros(len(codes), "<i8")
        else:
            pairs = codes.view("u1") & 15
            i = self.tensor(codes.shape, TYPE.INT4, name, (pairs[:, 0::2] | pairs[:, 1::2] << 4).tobytes())
            q.detailsType, q.details = tfl.QuantizationDetails.BlockwiseQuantization, tfl.BlockwiseQuantizationT()
            q.details.scales = self.tensor(scales.shape, TYPE.FLOAT16, name + "_scales", scales.tobytes())
            q.details.zeroPoints, q.details.blockSize = -1, codes.shape[1] // scales.shape[1]
        self.sub.tensors[i].quantization = q
        return i

    def product(self, x, name):
        w = self.matrix(name)
        shape = self.shapes[x][:-1] + [self.shapes[w][0]]
        return self.add(OP.FULLY_CONNECTED, [x, w, -1], shape, options="FullyConnectedOptions", keepNumDims=True, asymmetricQuantizeInputs=True)

    def reshape(self, x, *shape):
        return self.add(OP.RESHAPE, [x, self.ints(*shape) if shape else self.tensor([0], TYPE.INT32, data=b"")], shape, self.sub.tensors[x].type)

    def transpose(self, x, *order):
        return self.add(OP.TRANSPOSE, [x, self.ints(*order)], [self.shapes[x][i] for i in order])

    def slice(self, x, begin, size):
        return self.add(OP.SLICE, [x, self.ints(*begin), self.ints(*size)], size, self.sub.tensors[x].type)

    def concat(self, parts, axis):
        shape = list(self.shapes[parts[0]])
        shape[axis] = sum(self.shapes[p][axis] for p in parts)
        return self.add(OP.CONCATENATION, parts, shape, options="ConcatenationOptions", axis=axis)

    def mul(self, a, b):
        return self.add(OP.MUL, [a, b], np.broadcast_shapes(self.shapes[a], self.shapes[b]), options="MulOptions")

    def plus(self, a, b):
        return self.add(OP.ADD, [a, b], np.broadcast_shapes(self.shapes[a], self.shapes[b]), options="AddOptions")

    def centered_norm(self, x, name, eps):
        """The same as `norm` for x - mean(x), as ordinary operators."""
        shape = tuple(self.shapes[x])
        mean = lambda y: self.add(OP.MEAN, [y, self.ints(len(shape) - 1)], [*shape[:-1], 1], options="ReducerOptions", keepDims=True)
        x = self.add(OP.SUB, [x, mean(x)], shape, options="SubOptions")
        root = self.add(OP.RSQRT, [self.plus(mean(self.mul(x, x)), self.floats(eps, []))], [*shape[:-1], 1])
        return self.mul(self.mul(x, root), self.floats(self.model.weights[name], [1] * (len(shape) - 1) + [shape[-1]]))

    def norm(self, x, name, eps):
        """x * gain / sqrt(mean(x^2) + eps), as a composite operator with a body."""
        shape = tuple(self.shapes[x])
        if shape not in self.model.norms:
            body = _Graph(self.model, "odml.rms_norm.impl")
            y, gain = body.input(shape), body.input(shape[-1:])
            mean = body.add(OP.MEAN, [body.mul(y, y), body.ints(len(shape) - 1)], [*shape[:-1], 1], options="ReducerOptions", keepDims=True)
            inverse = body.add(OP.RSQRT, [body.plus(mean, body.floats(eps, [1] * len(shape)))], [*shape[:-1], 1])
            body.sub.outputs = [body.mul(body.mul(y, inverse), gain)]
            self.model.norms[shape] = body.number
        gain = self.tensor(shape[-1:], name=name, data=self.model.weights[name].tobytes())
        out = self.add(OP.STABLEHLO_COMPOSITE, [x, gain], shape)
        op = self.sub.operators[-1]
        op.builtinOptions2Type, o = tfl.BuiltinOptions2.StableHLOCompositeOptions, tfl.StableHLOCompositeOptionsT()
        o.name, o.decompositionSubgraphIndex, o.version = b"odml.rms_norm", self.model.norms[shape], 1
        o.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps({"epsilon": float(np.float32(eps))})), "u1")
        op.builtinOptions2 = o
        return out


class _Decoder:
    """One signature: `tokens` tokens of a prompt, or, for None, one token and the scores of the next one."""

    def __init__(self, model, sizes, tokens):
        self.model, self.s, self.tokens, self.t = model, sizes, tokens, tokens or 1

    def build(self, signature):
        s, t = self.s, self.t
        # The order of the subgraphs is that of the signatures only if no body comes in between, so the graph is made first.
        g = self.g = _Graph(self.model, signature)
        self.inputs, self.outputs = {}, {}
        x = self.port("embeddings", [1, t, s["hidden"]]) if s["vectors"] else g.look_up(self.port("tokens", [1, t], TYPE.INT32), t, s["hidden"])
        self.positions = self.port("input_pos", [t], TYPE.INT32)
        self.mask = self.port("mask", [1, 1, t, s["cache"]])
        self.angles()
        for layer in range(s["layers"]):
            first, y = x, self.norm(x, f"{layer}.in_norm")
            x = g.plus(x, g.product(self.attention(y, layer), f"{layer}.o"))
            if s["side_by_side"] is not True:
                y = self.norm(first if s["side_by_side"] else x, f"{layer}.post_norm")
            gate = g.product(y, f"{layer}.gate")
            if s["activation"] == "silu":
                gate = g.mul(gate, g.add(OP.LOGISTIC, [gate], g.shapes[gate]))
            else:
                gate = g.add(OP.GELU, [gate], g.shapes[gate], options="GeluOptions", approximate=s["activation"] == "gelu_tanh")
            x = g.plus(x, g.product(g.mul(gate, g.product(y, f"{layer}.up")), f"{layer}.down"))
            if s["between"] and layer < s["layers"] - 1:
                x = self.norm(x, s["between"])
        if self.tokens is None:
            self.outputs["logits"] = g.product(self.norm(x, "norm"), "head")
        g.sign(signature, self.inputs, self.outputs)

    def norm(self, x, name):
        """A norm of the hidden state."""
        return (self.g.centered_norm if self.s["centered"] else self.g.norm)(x, name, self.s["eps"])

    def port(self, name, shape, kind=TYPE.FLOAT32):
        self.inputs[name] = self.g.input(shape, kind, name)
        return self.inputs[name]

    def angles(self):
        self.cos, self.sin = self.waves(self.s["head_dim"], self.s["theta"])

    def waves(self, width, base):
        g, half = self.g, width // 2
        turns = base ** (-np.arange(half) / half)
        at = g.reshape(self.positions, 1, self.t, 1)
        at = g.add(OP.CAST, [at], [1, self.t, 1], options="CastOptions", inDataType=TYPE.INT32, outDataType=TYPE.FLOAT32)
        angle = g.mul(at, g.floats(turns, [half]))
        angle = g.concat([angle, angle], 2)
        return tuple(g.add(op, [angle], g.shapes[angle]) for op in (OP.COS, OP.SIN))

    def turned(self, x):
        g, half = self.g, self.s["head_dim"] // 2
        part = g.shapes[x][:-1] + [half]
        left, right = g.slice(x, [0, 0, 0, 0], part), g.slice(x, [0, 0, 0, half], part)
        other = g.concat([g.mul(right, g.floats(-1, [])), left], 3)
        return g.plus(g.mul(x, self.cos), g.mul(other, self.sin))

    def partly_turned(self, x, width, base):
        """The first `width` numbers of each head turned by themselves, and put back in front of the others."""
        g, (*front, d), (cos, sin) = self.g, self.g.shapes[x], self.waves(width, base)
        left, right = (g.slice(x, [0, 0, 0, at], [*front, width // 2]) for at in (0, width // 2))
        first = g.plus(g.mul(g.concat([left, right], 3), cos), g.mul(g.concat([g.mul(right, g.floats(-1, [])), left], 3), sin))
        return g.concat([first, g.slice(x, [0, 0, 0, width], [*front, d - width])], 3)

    def near(self, count):
        """The mask of a layer that sees `count` tokens, as some exporters write it: the graph compares positions and adds -10,000 outside."""
        g, t, slots = self.g, self.t, self.s["cache"]
        whole = lambda *numbers: g.tensor([1, 1, len(numbers)] if len(numbers) > 1 else [], TYPE.INT32, data=np.array(numbers, "<i4").tobytes())
        at, every = g.reshape(self.positions, 1, t, 1), whole(*range(slots))
        ends = [g.add(op, [at, whole(count)], [1, t, 1], TYPE.INT32, options=o) for op, o in ((OP.SUB, "SubOptions"), (OP.ADD, "AddOptions"))]
        inside = [g.add(op, [every, end], [1, t, slots], TYPE.BOOL) for op, end in zip((OP.GREATER, OP.LESS), ends)]
        inside = g.add(OP.LOGICAL_AND, inside, [1, t, slots], TYPE.BOOL)
        return g.plus(g.add(OP.SELECT_V2, [inside, g.floats(0, []), g.floats(-1e4, [])], [1, t, slots], options="SelectV2Options"), self.mask)

    def attention(self, x, layer):
        g, s, t = self.g, self.s, self.t
        h, j, d, group = s["heads"], s["kv_heads"], s["head_dim"], s["heads"] // s["kv_heads"]

        def heads_first(y, n):
            return g.reshape(y, 1, n, 1, d) if t == 1 else g.transpose(g.reshape(y, 1, t, n, d), 0, 2, 1, 3)

        turned = (lambda x: self.partly_turned(x, *s["partly"][layer])) if layer in s["partly"] else self.turned
        q = turned(heads_first(g.product(x, f"{layer}.q"), h))
        k = turned(heads_first(g.product(x, f"{layer}.k"), j))
        v = g.product(x, f"{layer}.v")
        like_keys = s["values_like_keys"]
        if like_keys:
            v = heads_first(v, j)
        else:
            v = g.reshape(v, 1, j, d, 1) if t == 1 else g.transpose(g.reshape(v, 1, t, j, d), 0, 2, 3, 1)
        k = self.cache(f"kv_cache_k_{layer}", k, [1, j, s["cache"], d], 2)
        v = self.cache(f"kv_cache_v_{layer}", v, [1, j, s["cache"], d] if like_keys else [1, j, d, s["cache"]], 2 if like_keys else 3)
        q = g.reshape(g.mul(q, g.floats(d**-0.5, [])), 1, j, group * t, d)
        scores = g.add(OP.BATCH_MATMUL, [q, k], [1, j, group * t, s["cache"]], options="BatchMatMulOptions", adjY=True)
        scores = g.plus(scores, g.concat([self.near(s["windows"][layer]) if layer in s["windows"] else self.mask] * group, 2))
        shares = g.add(OP.SOFTMAX, [scores], g.shapes[scores], options="SoftmaxOptions", beta=1.0)
        y = g.add(OP.BATCH_MATMUL, [shares, v], [1, j, group * t, d], options="BatchMatMulOptions", adjY=not like_keys)
        if s["head_gates"]:
            gate = g.product(x, f"{layer}.head_gate")
            gate = g.reshape(g.add(OP.LOGISTIC, [gate], g.shapes[gate]), 1, t, h, g.shapes[gate][-1] // h)
            return g.reshape(g.mul(g.transpose(g.reshape(y, 1, h, t, d), 0, 2, 1, 3), gate), 1, t, h * d)
        if t == 1:
            return g.reshape(y, 1, 1, h * d)
        return g.reshape(g.transpose(g.reshape(y, 1, h, t, d), 0, 2, 1, 3), 1, t, h * d)

    def cache(self, name, new, shape, axis):
        g = self.g
        first = g.reshape(self.positions if self.t == 1 else g.slice(self.positions, [0], [1]))
        zero = g.tensor([], TYPE.INT32, data=np.int32(0).tobytes())
        start = g.add(OP.PACK, [first if i == axis else zero for i in range(4)], [4], TYPE.INT32, options="PackOptions", valuesCount=4)
        self.outputs[name] = g.add(OP.DYNAMIC_UPDATE_SLICE, [self.port(name, shape), new, start], shape)
        return self.outputs[name]
