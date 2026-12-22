#!/usr/bin/env python3
"""Checks of decode_form.py on a small random decoder that this script writes itself: no download, no torch.

    pip install numpy flatbuffers ai-edge-litert==2.4.1 litert-lm-builder==0.20.1
    python tools/gpu_graph/test_decode_form.py
    pip install litert-lm==0.21.0
    python tools/gpu_graph/test_decode_form.py --gpu

The first run is on the CPU. With --gpu, the same decoder also runs on your GPU, in LiteRT-LM.

The decoder has two layers, 8 query heads on 2 key/value heads of 32 values, a context of 64 tokens and random float32
weights. It has the form that decode_form.py takes: q, k and v come from one matrix, are cut apart and reshaped, q and k
are rotated by odml.rope, and q is scaled. There are two kinds: `row` has a norm over the whole row, as Granite has, and
`groups` a norm in four groups, as K2 Horizon has.

What is checked:
  - the new graph gives the numbers of the old one, over the whole context, in form A and in form B;
  - the check can fail: with a wrong scale of q (--form ctrl) the numbers are far off;
  - outside the graph and its sha256 no byte of the file changes, and a second run changes nothing;
  - --keep and --back give the old file again, byte for byte, and so does the next run after one that was cut off;
  - a graph of another form is refused, and its file stays as it was.

On a CPU, LiteRT runs the plain operators that a composite operator carries with it, and decode_form.py writes those for
its new operator. So the CPU part checks the tool. Only --gpu runs the operator of the GPU itself.
"""
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from ai_edge_litert import schema_py_generated as S
from ai_edge_litert.interpreter import Interpreter
from flatbuffers import flexbuffers

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
import decode_form as tool  # noqa: E402

F32, I32, BOOL = S.TensorType.FLOAT32, S.TensorType.INT32, S.TensorType.BOOL
PROMPT, EPSILON, BASE = 8, 1e-6, 10000.0  # tokens of the prompt graph; of the norm; of the rotation
SMALL = dict(layers=2, heads=8, kv=2, dim=32, row=256, mlp=512, vocab=512, context=64, groups=1, scale=1 / 32)
KINDS = {"row": SMALL, "groups": dict(SMALL, groups=4, scale=32**-0.5)}
SAME, FAR = 1e-4, 1e-2  # largest difference / largest value: what counts as equal, and what a wrong graph must exceed

OPTIONS = dict(ADD=("Add", dict(potScaleInt16=True)), SUB=("Sub", dict(potScaleInt16=True)), MUL=("Mul", {}), MEAN=("Reducer", dict(keepDims=True)),
               CONCATENATION=("Concatenation", {}), FULLY_CONNECTED=("FullyConnected", dict(keepNumDims=True)), NOT_EQUAL=("NotEqual", {}),
               BATCH_MATMUL=("BatchMatMul", dict(adjY=True)), SELECT_V2=("SelectV2", {}), SOFTMAX=("Softmax", dict(beta=1.0)))


# ------------------------------------------------------------------------------------------------------- a small TFLite writer
class Part:
    """One subgraph of `model`, written operator by operator."""

    def __init__(self, model, name):
        g = self.g = S.SubGraphT()
        g.name, g.tensors, g.operators, g.inputs, g.outputs = name.encode(), [], [], [], []
        model.subgraphs.append(g)
        self.model, self.index, self.known = model, len(model.subgraphs) - 1, {}

    def shape(self, t):
        return [int(x) for x in self.g.tensors[t].shape]

    def kind(self, t):
        return self.g.tensors[t].type

    def tensor(self, shape, kind=F32, name=None):
        t = S.TensorT()
        name = name or f"{self.g.name.decode()}/{'module/' * 45}{len(self.g.tensors)}"  # as long as litert-torch's (330 to 400 on average)
        t.name, t.shape, t.type, t.buffer = name.encode(), np.array(shape, "<i4"), kind, 0
        t.quantization = S.QuantizationParametersT()
        self.g.tensors.append(t)
        return len(self.g.tensors) - 1

    def input(self, shape, kind=F32, name=None):
        self.g.inputs.append(self.tensor(shape, kind, name))
        return self.g.inputs[-1]

    def const(self, data, kind=F32):
        a = np.asarray(data, "<f4" if kind == F32 else "<i4")
        key = kind, a.shape, a.tobytes()
        if key not in self.known:
            t = self.known[key] = self.tensor(a.shape, kind)
            self.g.tensors[t].buffer = self.model.shared.setdefault(key[2], len(self.model.buffers))
            if self.g.tensors[t].buffer == len(self.model.buffers):
                b = S.BufferT()
                b.data = np.frombuffer(key[2], np.uint8)
                self.model.buffers.append(b)
        return self.known[key]

    def code(self, name):
        want, codes = getattr(S.BuiltinOperator, name), self.model.operatorCodes
        if want not in [c.builtinCode for c in codes]:
            c = S.OperatorCodeT()
            c.builtinCode, c.deprecatedBuiltinCode, c.version = want, min(want, 127), 1
            codes.append(c)
        return [c.builtinCode for c in codes].index(want)

    def op(self, name, inputs, shape, kind=F32, **more):
        x = S.OperatorT()
        x.opcodeIndex, x.inputs, x.outputs = self.code(name), list(inputs), [self.tensor(shape, kind)]
        if name in OPTIONS:
            table, values = OPTIONS[name]
            x.builtinOptionsType, x.builtinOptions = getattr(S.BuiltinOptions, table + "Options"), getattr(S, table + "OptionsT")()
            for k, v in {**values, **more}.items():
                setattr(x.builtinOptions, k, v)
        self.g.operators.append(x)
        return x.outputs[0]

    def call(self, name, attributes, inputs, write):
        """A composite operator. write(body, inputs...) writes the plain operators it carries and returns their results."""
        b = Part(self.model, name + ".impl")
        b.g.outputs = list(write(b, *[b.input(self.shape(t), self.kind(t)) for t in inputs]))
        x, o = S.OperatorT(), S.StableHLOCompositeOptionsT()
        x.opcodeIndex, x.inputs = self.code("STABLEHLO_COMPOSITE"), list(inputs)
        x.outputs = [self.tensor(b.shape(t), b.kind(t)) for t in b.g.outputs]
        x.builtinOptions2Type, x.builtinOptions2 = S.BuiltinOptions2.StableHLOCompositeOptions, o
        o.name, o.decompositionSubgraphIndex = name.encode(), b.index
        o.compositeAttributes = np.frombuffer(bytes(flexbuffers.Dumps(attributes)), np.uint8)
        self.g.operators.append(x)
        return x.outputs

    def two(self, name, a, b):
        return self.op(name, [a, b], np.broadcast_shapes(self.shape(a), self.shape(b)), self.kind(a))

    def mul(self, a, b):
        return self.two("MUL", a, b)

    def add(self, a, b):
        return self.two("ADD", a, b)

    def reshape(self, t, *shape):
        return self.op("RESHAPE", [t, self.const(shape, I32)], shape, self.kind(t))

    def slice(self, t, begin, size):
        return self.op("SLICE", [t, self.const(begin, I32), self.const(size, I32)], size, self.kind(t))

    def turn(self, t, *order):
        return self.op("TRANSPOSE", [t, self.const(order, I32)], [self.shape(t)[i] for i in order], self.kind(t))

    def join(self, parts, axis):
        shape = self.shape(parts[0])
        shape[axis] = sum(self.shape(t)[axis] for t in parts)
        return self.op("CONCATENATION", parts, shape, self.kind(parts[0]), axis=axis)

    def matrix(self, t, weight):
        return self.op("FULLY_CONNECTED", [t, self.const(weight), -1], [*self.shape(t)[:-1], len(weight)])


# ------------------------------------------------------------------------------------------------------- what the composite operators do
def rms_norm(b, x, weight):
    one = [*b.shape(x)[:-1], 1]
    mean = b.op("MEAN", [b.mul(x, x), b.const([len(one) - 1], I32)], one)
    return [b.mul(b.mul(x, b.op("RSQRT", [b.add(mean, b.const(EPSILON))], one)), weight)]


def rope(b, x, position):
    _, heads, tokens, dim = b.shape(x)
    at = b.op("CAST", [b.reshape(position, 1, tokens, 1)], [1, tokens, 1])
    angle = b.mul(at, b.const(BASE ** (-np.arange(dim // 2) * 2 / dim)[None, None]))
    cos, sin = (b.op(name, [angle], b.shape(angle)) for name in ("COS", "SIN"))
    half = [1, heads, tokens, dim // 2]
    left, right = b.slice(x, [0, 0, 0, 0], half), b.slice(x, [0, 0, 0, dim // 2], half)
    return [b.join([b.two("SUB", b.mul(left, cos), b.mul(right, sin)), b.add(b.mul(right, cos), b.mul(left, sin))], 3)]


def cache_update(b, k, v, _, old_k, old_v, at_k, at_v):
    write = lambda old, new, at: b.op("DYNAMIC_UPDATE_SLICE", [old, new, at], b.shape(old))
    return [write(old_k, k, at_k), write(old_v, b.turn(v, 0, 1, 3, 2), at_v)]


def attention(b, q, k, v, mask, _):
    (_, heads, tokens, dim), (_, kv, context, _) = b.shape(q), b.shape(k)
    rows = heads // kv * tokens
    q = b.reshape(q, 1, kv, rows, dim)
    m = b.join([b.op("CAST", [mask], b.shape(mask))] * (heads // kv), 1)
    m = b.reshape(b.op("NOT_EQUAL", [m, b.const(0.0)], b.shape(m), BOOL), 1, 1, rows, context)
    s = b.op("BATCH_MATMUL", [q, k], [1, kv, rows, context])
    s = b.op("SOFTMAX", [b.op("SELECT_V2", [m, s, b.const(-10000.0)], b.shape(s))], b.shape(s))
    return [b.reshape(b.op("BATCH_MATMUL", [s, v], [1, kv, rows, dim]), 1, heads, tokens, dim)]


def swiglu(b, x):
    half = [*b.shape(x)[:-1], b.shape(x)[-1] // 2]
    gate, up = b.slice(x, [0, 0, 0], half), b.slice(x, [0, 0, half[-1]], half)
    return [b.mul(b.mul(gate, b.op("LOGISTIC", [gate], half)), up)]


# ------------------------------------------------------------------------------------------------------- the decoder
def network(p, tokens, w, c, turned=True):
    """The whole decoder for `tokens` tokens a call. Returns the names of its results and their tensors."""
    layers, heads, kv, dim, row, groups = (c[k] for k in ("layers", "heads", "kv", "dim", "row", "groups"))
    pos = p.input([tokens], I32, "input_pos")
    caches = [[p.input(s, name=f"kv_cache_{x}_{i}") for x, s in (("k", [1, kv, c["context"], dim]), ("v", [1, kv, dim, c["context"]]))] for i in range(layers)]
    mask, param = p.input([1, 1, tokens, c["context"]], BOOL, "mask"), p.input([1, 1, 1, 7], I32, "param_tensor")
    ids = p.input([1, tokens], I32, "tokens")
    count = p.two("SUB", p.slice(param, [0, 0, 0, 1], [1, 1, 1, 1]), p.slice(param, [0, 0, 0, 0], [1, 1, 1, 1]))
    param = p.join([p.slice(param, [0, 0, 0, 0], [1, 1, 1, 3]), count, p.slice(param, [0, 0, 0, 4], [1, 1, 1, 3])], 3)
    position, first, zero = p.reshape(pos, 1, tokens), pos if tokens == 1 else p.slice(pos, [0], [1]), p.const([0], I32)
    at_k, at_v = p.join([zero, zero, first, zero], 0), p.join([zero, zero, zero, first], 0)
    looked_up = p.op("EMBEDDING_LOOKUP", [p.reshape(ids, tokens), p.const(w["table"])], [tokens, row])
    x, out = p.reshape(looked_up, 1, tokens, row), {}

    def norm(t, weight):
        if groups == 1:
            return p.call("odml.rms_norm", dict(epsilon=EPSILON), [t, p.const(weight)], rms_norm)[0]
        t = p.reshape(t, 1, tokens, groups, row // groups)
        t = p.call("odml.rms_norm", dict(epsilon=EPSILON), [t, p.const(np.ones(row // groups))], rms_norm)[0]
        return p.mul(p.reshape(t, 1, tokens, row), p.const(weight[None, None]))

    for i in range(layers):
        h = p.matrix(norm(looked_up if groups > 1 and i == 0 else x, w["norm", i, 0]), w["qkv", i])
        q, k, v = (p.slice(h, [0, 0, at * dim], [1, tokens, n * dim]) for at, n in ((0, heads), (heads, kv), (heads + kv, kv)))
        by_head = lambda t, n: p.reshape(t, 1, n, 1, dim) if tokens == 1 else p.turn(p.reshape(t, 1, tokens, n, dim), 0, 2, 1, 3)
        q, k, v = by_head(q, heads), by_head(k, kv), by_head(v, kv)
        if turned:
            q, k = (p.call("odml.rope", dict(min_timescale=1.0, max_timescale=BASE, proportion=1.0), [t, position], rope)[0] for t in (q, k))
        new = p.call("odml.cache_update", dict(cache_size=c["context"], head_size=dim, is_ring_buffer=False, kv_cache_batch_size=kv),
                     [k, v, param, *caches[i], at_k, at_v], cache_update)
        out[f"kv_cache_k_{i}"], out[f"kv_cache_v_{i}"] = new
        if tokens > 1 and i == layers - 1:
            return out  # the prompt graph fills the caches; nobody reads the rest of its last layer
        y = p.call("odml.sdpa_transposed", dict(from_cache_update=True, is_causal=True, k_ts_idx=2, v_ts_idx=3),
                   [p.mul(q, p.const(c["scale"])), *new, mask, param], attention)[0]
        x = p.add(x, p.matrix(p.reshape(y if tokens == 1 else p.turn(y, 0, 2, 1, 3), 1, tokens, heads * dim), w["o", i]))
        y = p.call("odml.swiglu", dict(gate_size=c["mlp"]), [p.matrix(norm(x, w["norm", i, 1]), w["gate_up", i])], swiglu)[0]
        x = p.add(x, p.matrix(y, w["down", i]))
    out["logits"] = p.matrix(norm(x, w["norm", layers, 0]), w["head"])
    return out


def graph(c, turned=True):
    """The two signatures, prefill_8 and decode, on the same random weights."""
    rng = np.random.default_rng(0)
    m = S.ModelT()
    m.version, m.description, m.buffers, m.operatorCodes, m.subgraphs, m.signatureDefs = 3, b"small random decoder", [S.BufferT()], [], [], []
    m.shared = {}
    matrix = lambda out, width: rng.standard_normal((out, width), "f4") / width**0.5
    w = {"table": rng.standard_normal((c["vocab"], c["row"]), "f4"), "head": matrix(c["vocab"], c["row"])}
    for i in range(c["layers"]):
        w |= {("qkv", i): matrix((c["heads"] + 2 * c["kv"]) * c["dim"], c["row"]), ("o", i): matrix(c["row"], c["heads"] * c["dim"]),
              ("gate_up", i): matrix(2 * c["mlp"], c["row"]), ("down", i): matrix(c["row"], c["mlp"])}
    w |= {("norm", i, k): 1 + rng.standard_normal(c["row"], "f4") / 10 for i in range(c["layers"] + 1) for k in (0, 1)}
    both = [(Part(m, name), name, tokens) for name, tokens in ((f"prefill_{PROMPT}", PROMPT), ("decode", 1))]
    for p, name, tokens in both:
        out = network(p, tokens, w, c, turned)
        p.g.outputs = list(out.values())
        s = S.SignatureDefT()
        s.signatureKey, s.subgraphIndex, s.inputs, s.outputs = name.encode(), p.index, [], []
        for side, names in ((s.inputs, {p.g.tensors[t].name.decode(): t for t in p.g.inputs}), (s.outputs, out)):
            for k, t in names.items():
                x = S.TensorMapT()
                x.name, x.tensorIndex = k.encode(), t
                side.append(x)
        m.signatureDefs.append(s)
    del m.shared
    return tool.pack(m)


def litertlm(path, c, turned=True):
    """A complete file: metadata, a tokenizer of the words t0, t1, ..., and the graph with its weights."""
    from bundle_types import build_bundle, model_type
    from litert_lm_builder import litertlm_builder
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
    meta = LlmMetadata(max_num_tokens=c["context"])
    meta.llm_model_type.generic_model.SetInParent()
    meta.stop_tokens.add().token_ids.ids.append(0)
    words = dict(version="1.0", truncation=None, padding=None, added_tokens=[], normalizer=None, pre_tokenizer=dict(type="WhitespaceSplit"),
                 post_processor=None, decoder=None, model=dict(type="WordLevel", unk_token="t0", vocab={f"t{i}": i for i in range(c["vocab"])}))
    with tempfile.TemporaryDirectory() as d:
        parts = [pathlib.Path(d) / n for n in ("metadata.pb", "tokenizer.json", "graph.tflite")]
        for p, data in zip(parts, (meta.SerializeToString(), json.dumps(words).encode(), graph(c, turned))):
            p.write_bytes(data)
        b = litertlm_builder.LitertLmFileBuilder()
        b.add_llm_metadata(str(parts[0]))
        b.add_hf_tokenizer(str(parts[1]))
        b.add_tflite_model(str(parts[2]), model_type("prefill_decode"))
        with open(path, "w+b") as f:
            build_bundle(b, f)


# ------------------------------------------------------------------------------------------------------- running it
def numbers(path, c):
    """The prompt graph on 8 tokens, then `decode` one token at a time to the end of the context: every row of logits, and the caches."""
    ids = np.random.default_rng(1).integers(1, c["vocab"], c["context"]).astype("<i4")
    place = tool.text_graph(path)
    it = Interpreter(model_content=tool.read(path, place["begin"], place["front"]), num_threads=1)
    prefill, decode = it.get_signature_runner(f"prefill_{PROMPT}"), it.get_signature_runner("decode")
    see = lambda at: (np.arange(c["context"]) <= np.asarray(at)[:, None])[None, None]
    call = lambda run, at, caches: run(tokens=ids[at][None], input_pos=np.asarray(at, "<i4"), mask=see(at), param_tensor=np.zeros([1, 1, 1, 7], "<i4"), **caches)
    empty = {f"kv_cache_{x}_{i}": np.zeros(s, "<f4") for i in range(c["layers"])
             for x, s in (("k", [1, c["kv"], c["context"], c["dim"]]), ("v", [1, c["kv"], c["dim"], c["context"]]))}
    caches, logits = call(prefill, np.arange(PROMPT), empty), []
    for at in range(PROMPT, c["context"]):
        caches = call(decode, np.array([at]), caches)
        logits.append(caches.pop("logits"))
    return {"logits": np.array(logits), **caches}


def gap(a, b):
    return max(float(np.abs(a[k] - b[k]).max() / np.abs(a[k]).max()) for k in a)


def change(path, *options):
    r = subprocess.run([sys.executable, str(HERE / "decode_form.py"), str(path), *map(str, options)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def score(path):
    """Asks LiteRT-LM on the GPU, with 32-bit floats, for the log likelihood of given tokens, one `decode` call each."""
    import litert_lm as lm
    place = " ".join(f"t{i}" for i in np.random.default_rng(1).integers(1, 500, 48)).split(" ")
    with lm.Engine(str(path), backend=lm.Backend.GPU(), max_num_tokens=64, cache_dir=":nocache", activation_data_type=lm.ActivationDataType.FLOAT32) as engine:
        with engine.create_session(apply_prompt_template=False, sampler_config=lm.SamplerConfig(top_k=1, temperature=1.0, seed=1)) as s:
            s.run_prefill([" ".join(place[:20])])
            return [float(x) for x in s.run_text_scoring([" ".join(place[20:])], store_token_lengths=True).token_scores[0]]


class DecodeForm(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = pathlib.Path(d.name)

    def file(self, kind, name="old.litertlm", **options):
        path = self.dir / name
        litertlm(path, KINDS[kind], **options)
        return path

    def test_same_numbers(self):
        for kind, c in KINDS.items():
            path = self.file(kind)
            data, old = path.read_bytes(), numbers(path, c)
            for form in ("A", "B", "ctrl"):
                path.write_bytes(data)
                code, said = change(path, "--form", form)
                self.assertEqual(code, 0, said)
                row, off = json.loads(said[said.index("{"):said.rindex("}") + 1]), gap(old, numbers(path, c))
                print(f"{kind:6s} {form:4s} decode {row['operators'][0]} -> {row['operators'][1]} operators, largest difference {off:.1e}", flush=True)
                self.assertTrue(off > FAR if form == "ctrl" else off < SAME, (kind, form, off))

    def test_only_the_graph_changes(self):
        path = self.file("groups")
        old, place = path.read_bytes(), tool.text_graph(path)
        self.assertEqual(change(path, "--check")[0], 0)
        self.assertEqual(path.read_bytes(), old)
        self.assertEqual(change(path)[0], 0)
        new, end = path.read_bytes(), place["begin"] + place["length"]
        sha = hashlib.sha256(new[place["begin"]:end]).hexdigest().encode()
        at = place["sha_at"]
        self.assertNotEqual(new, old)
        self.assertEqual(new[:at] + new[at + 64:place["begin"]] + new[end:], old[:at] + old[at + 64:place["begin"]] + old[end:])
        self.assertEqual(new[at:at + 64], sha)
        code, said = change(path)
        self.assertEqual((code, "ALREADY" in said, path.read_bytes() == new), (0, True, True), said)

    def test_undo(self):
        path, kept = self.file("groups"), self.dir / "old_graph"
        old = path.read_bytes()
        self.assertEqual(change(path, "--keep", kept)[0], 0)
        new = path.read_bytes()
        self.assertEqual(change(path, "--back", kept)[0], 0)
        self.assertEqual(path.read_bytes(), old)

        # a run that is cut off in the middle of its writing
        half = f"""if 1:
            import os, sys
            sys.path.insert(0, {str(HERE)!r})
            import decode_form as tool
            def write(path, place, raw, sha):
                with open(path, "r+b") as f:
                    f.seek(place["begin"])
                    f.write(raw[:len(raw) // 2])
                os._exit(9)
            tool.write = write
            sys.argv = ["decode_form.py", {str(path)!r}]
            tool.main()"""
        self.assertEqual(subprocess.run([sys.executable, "-c", half], capture_output=True).returncode, 9)
        self.assertNotIn(path.read_bytes(), (old, new))
        code, said = change(path)
        self.assertEqual((code, path.read_bytes() == new, os.path.exists(f"{path}.before")), (0, True, False), said)

    def test_another_form_is_refused(self):
        path = self.file("row", turned=False)  # a decoder that does not rotate q and k
        old = path.read_bytes()
        code, said = change(path)
        self.assertEqual((code, "DOES NOT FIT" in said, path.read_bytes() == old), (3, True, True), said)

    @unittest.skipUnless("--gpu" in sys.argv, "add --gpu to run the decoder on your GPU too")
    def test_same_scores_on_the_gpu(self):
        for kind in KINDS:
            path, scores = self.file(kind), {}
            data = path.read_bytes()
            for form in ("old", "A", "B", "ctrl"):
                path.write_bytes(data)
                if form != "old":
                    self.assertEqual(change(path, "--form", form)[0], 0)
                r = subprocess.run([sys.executable, __file__, "--score", str(path)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                scores[form] = np.array(json.loads(r.stdout.strip().splitlines()[-1]))
                taken = sorted(set(re.findall(r"Replacing (\d+) out of (\d+) node\(s\) with delegate \((\w*(?:GPU|Gpu|Metal|WebGpu)\w*)\)", r.stderr)))
                off = float(np.abs(scores[form] - scores["old"]).max())
                print(f"{kind:6s} {form:4s} GPU: {len(scores[form])} scores, largest difference {off:.1e}; operators taken by the GPU: {taken or 'not in the log'}", flush=True)
                self.assertTrue(all(a == b for a, b, _ in taken), taken)
                self.assertTrue(off > FAR if form == "ctrl" else off < 1e-2, (kind, form, off))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--score"]:
        print(json.dumps(score(sys.argv[2])))
    else:
        unittest.main(argv=[a for a in sys.argv if a != "--gpu"])
