"""Read live section ranges, preserve published chat data and bind the new executor."""
from collections import Counter
from difflib import unified_diff
import hashlib
import json
import math
import mmap
from pathlib import Path
import zlib

import gpu_form_3dcoder as gpu_form
from ai_edge_litert import schema_py_generated as s
from google.protobuf import text_format
from litert_lm_builder import litertlm_builder as lb, litertlm_core as core
from litert_lm_builder import litertlm_header_schema_py_generated as h
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata

# 0.20.1's KeyValuePairT calls VDataCreator but its generated module
# defines VdataCreator. Limit the compatibility alias to that spelling.
if not hasattr(h, "VDataCreator") and hasattr(h, "VdataCreator"):
    h.VDataCreator = h.VdataCreator

GRAPH, BLOB = "TFLiteModel", "TFLiteWeights"
LLM, TOK, EXEC = "LlmMetadataProto", "HF_Tokenizer_Zlib", "ExecutorMetadataProto"
OP, TT = s.BuiltinOperator, s.TensorType
FC, EMB = OP.FULLY_CONNECTED, OP.EMBEDDING_LOOKUP
VOCAB = (248320, 2560)
BLOCK, CONV = "odml.gated_delta_block", "odml.short_conv_step"
FLOOR_VERSION = "0.20.0"
EXPECTED = Counter({"odml.rms_norm": 65, CONV: 24, BLOCK: 24, "odml.swiglu": 32,
                    "odml.qkv_norm_rope": 8, "odml.cache_update": 8, "odml.sdpa_transposed": 8})
UPDATE = ("gated_delta_update", 7)
# Single-token signatures use the six-input form.
UPDATE_ONE = ("gated_delta_update", 6)
CONV_STATE = (1, 3, 8192)
CONV_KERNEL = (1, 4, 8192)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def shape(t):
    return tuple(t.Shape(i) for i in range(t.ShapeLength()))


def code(model, op):
    oc = model.OperatorCodes(op.OpcodeIndex())
    return max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())


def composite(op):
    tab = op.BuiltinOptions2()
    opts = s.StableHLOCompositeOptions()
    opts.Init(tab.Bytes, tab.Pos)
    return opts


def metadata(items):
    return [lb.Metadata.from_key_value_pair(x) for x in (items or []) if x.key != b"sha256"]


class Bundle:
    def __init__(self, path, graph_path=None, copy_on_write=False):
        self.path = path
        with open(path, "rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        assert data[:8] == core.HEADER_MAGIC_BYTES
        head = h.LiteRTLMMetaData.GetRootAs(data, core.HEADER_BEGIN_BYTE_OFFSET)
        self.header = h.LiteRTLMMetaDataT.InitFromObj(head)
        self.parts, self.sections, self.items = {}, {}, {}
        end = int.from_bytes(data[24:32], "little")
        for obj in self.header.sectionMetadata.objects:
            name = core.any_section_data_type_to_string(obj.dataType)
            assert name not in self.sections and end <= obj.beginOffset < obj.endOffset <= len(data)
            end = obj.endOffset
            self.sections[name] = obj
            self.parts[name] = memoryview(data)[obj.beginOffset:end]
            items = self.items[name] = {}
            for item in obj.items or []:
                if item.valueType == h.VData.StringValue:
                    assert item.key not in items
                    items[item.key] = item.value.value
        assert {GRAPH, LLM, EXEC} <= self.parts.keys(), self.parts.keys()
        if graph_path is not None:
            # Substitute the new TFLite directly, retaining the export's executor.
            assert BLOB not in self.parts
            self.path = graph_path
            with open(graph_path, "rb") as f:
                access = mmap.ACCESS_COPY if copy_on_write else mmap.ACCESS_READ
                self.parts[GRAPH] = memoryview(mmap.mmap(f.fileno(), 0, access=access))
        self.m = m = s.Model.GetRootAsModel(self.parts[GRAPH], 0)
        self.sigs = {d.SignatureKey().decode(): d for d in
                     (m.SignatureDefs(i) for i in range(m.SignatureDefsLength()))}
        assert len(self.sigs) == m.SignatureDefsLength()
        self.ext = {}
        for i in range(m.ExternalBuffersLength()):
            e = m.ExternalBuffers(i)
            assert e.Id() and e.Id() not in self.ext
            assert m.ExternalBufferGroups(e.Group()).Name() == b"tflite_weights"
            assert e.Packing() in (None, b"", b"unpacked"), e.Packing()
            assert 0 < e.Length() <= len(self.parts[BLOB]) - e.Offset()
            self.ext[e.Id()] = (e.Offset(), e.Length())
        print(self.path, {k: len(v) for k, v in self.parts.items()}, "external IDs", len(self.ext))

    def span(self, t):
        if t.ExternalBuffer():
            assert not t.Buffer()
            pos, size = self.ext[t.ExternalBuffer()]
            return BLOB, pos, size
        buf = self.m.Buffers(t.Buffer())
        if buf.DataLength():
            pos, size = buf._tab.Vector(buf._tab.Offset(4)), buf.DataLength()
        else:
            pos, size = buf.Offset(), buf.Size()
        assert 0 <= pos <= pos + size <= len(self.parts[GRAPH])
        return GRAPH, pos, size

    def view(self, t):
        k, pos, size = self.span(t)
        assert size, (self.path, t.Name(), shape(t), "missing constant")
        return self.parts[k][pos:pos+size]

    def write(self, output, published):
        # The builder streams the mapped payloads and creates fresh section checksums.
        writer = lb.LitertLmFileBuilder()
        writer._system_metadata = [x for x in metadata(self.header.systemMetadata.entries)
                                   if x.key not in ("uuid", "creation_timestamp")]
        for name in self.sections:
            if "tokenizer" in name.lower():
                name = TOK
            src = published if name in (LLM, TOK) else self
            obj = src.sections[name]
            items = metadata(obj.items)
            if name == GRAPH:
                items = [x for x in items if x.key != "prefer_activation_type"]
                items.append(lb.Metadata("prefer_activation_type", "fp32", lb.DType.STRING))
            payload = src.parts[name]
            if name == LLM:
                msg = LlmMetadata.FromString(bytes(payload))
                msg.min_runtime_version = FLOOR_VERSION
                payload = msg.SerializeToString()
            writer._sections.append(lb._SectionObject(
                metadata=items, data_type=obj.dataType,
                data_writer=lambda stream, data=payload: stream.write(data)))
        with open(output, "w+b") as f:
            writer.build(f, weights_in_model_graph=True)


def check_metadata(src, dst, kv):
    assert dst.items[GRAPH].get(b"sha256"), "missing graph checksum"
    for name, data in dst.parts.items():
        stored = dst.items[name].get(b"sha256")
        if stored:
            assert stored == sha(data).encode(), (name, "stale section checksum")
    before, after = [LlmMetadata.FromString(bytes(x.parts[LLM])) for x in (src, dst)]
    lines = [text_format.MessageToString(x).splitlines() for x in (before, after)]
    print("LlmMetadata diff", "\n".join(unified_diff(*lines, fromfile="published", tofile="new",
                                                     lineterm="")) or "(none)")
    assert after.min_runtime_version == FLOOR_VERSION
    before.min_runtime_version = FLOOR_VERSION
    assert before == after and before.max_num_tokens == kv
    print("tokenizer SHA-256 published/new", sha(src.parts[TOK]), sha(dst.parts[TOK]))
    assert src.parts[TOK] == dst.parts[TOK]
    raw = dst.parts[TOK]
    tok = zlib.decompress(raw[8:])
    assert len(tok) == int.from_bytes(raw[:8], "little") and tok == Path("checkpoint/tokenizer.json").read_bytes()
    assert dst.items[GRAPH].get(b"prefer_activation_type") == b"fp32"
    print("prefer_activation_type fp32, max_num_tokens", kv)
    assert dst.ext and BLOB in dst.parts


def check_gpu_form(path, variant):
    result = json.loads(Path("reports/gpu_form.json").read_text())
    assert result["file"] == str(path) and result["applies"]
    for key in ("kv_composite", "attn_composite", "state_composite", "weights"):
        assert result["items"][key]["status"] == "ok", (key, result["items"][key])
    expected = {"kv_len"} if variant.kv > gpu_form.KV_LEN_MAX else set()
    if 1024 not in variant.prefill:
        expected.add("prefill_1024")
    assert set(result["missing"]) == expected, result["missing"]
    facts = result["facts"]
    keys, values, states, _ = gpu_form._kv_split(facts)
    assert (len(keys), len(values), len(states)) == (8, 8, 48)
    length, _ = gpu_form.kv_length(facts, keys)
    check_length(length, variant.kv)
    assert facts["llm"]["max_num_tokens"] == variant.kv
    print("gpu_form required checks passed, expected findings", sorted(expected))


def check_length(n, kv):
    # Check the default and load-time sizes for a resizable cache.
    if gpu_form.is_magic_number(n):
        assert gpu_form.magic_default_target(n) == kv, (n, kv)
        n, _ = gpu_form.magic_kv_target(n, kv)
    assert n == kv, (n, kv)


def census(dst, signatures):
    """Print the complete census before rejecting any layout or op count."""
    m = dst.m
    roots = {sig.SubgraphIndex(): key for key, sig in dst.sigs.items()}
    totals, customs = Counter(), Counter()
    impl_custom, blocks = {}, []
    problems = []
    for gi in range(m.SubgraphsLength()):
        g = m.Subgraphs(gi)
        counts, custom, conv_shapes = Counter(), Counter(), Counter()
        for oi in range(g.OperatorsLength()):
            op = g.Operators(oi)
            kind = code(m, op)
            if kind == OP.CUSTOM:
                custom[m.OperatorCodes(op.OpcodeIndex()).CustomCode().decode(), op.InputsLength()] += 1
            if kind != OP.STABLEHLO_COMPOSITE:
                continue
            opts = composite(op)
            name = opts.Name().decode()
            counts[name] += 1
            body = opts.DecompositionSubgraphIndex()
            if not 0 <= body < m.SubgraphsLength():
                problems.append((gi, oi, name, "invalid decomposition", body))
                continue
            if name == BLOCK:
                blocks.append((roots.get(gi), body))
            if name == CONV:
                impl = m.Subgraphs(body)
                if min(op.InputsLength(), impl.InputsLength()) < 3 or min(op.OutputsLength(), impl.OutputsLength()) < 2:
                    problems.append((gi, oi, name, "missing convolution operands"))
                    continue
                for graph, call in ((g, op), (impl, impl)):
                    layout = tuple(shape(graph.Tensors(t)) for t in
                                   (call.Inputs(1), call.Inputs(2), call.Outputs(1)))
                    conv_shapes[layout] += 1
        totals.update(counts)
        customs.update(custom)
        if custom:
            impl_custom[gi] = custom
        if gi in roots:
            print(roots[gi], "STABLEHLO_COMPOSITE", dict(sorted(counts.items())), "CUSTOM", dict(custom),
                  "conv state/kernel/output (calls and bodies)", dict(conv_shapes))
            if counts != EXPECTED or custom or conv_shapes != {(CONV_STATE, CONV_KERNEL, CONV_STATE): 48}:
                problems.append((roots[gi], "unexpected v0200 census or channels-last layout"))
    print("whole graph STABLEHLO_COMPOSITE", dict(sorted(totals.items())), "CUSTOM (name, inputs)", dict(customs))
    n = len(signatures)
    if dst.sigs.keys() != signatures.keys() or len(roots) != n:
        problems.append(("unexpected signatures", sorted(dst.sigs), sorted(signatures)))
    if totals != {k: v*n for k, v in EXPECTED.items()}:
        problems.append("whole graph composite count")

    def wanted(key):
        return UPDATE_ONE if signatures.get(key) == 1 else UPDATE

    want_totals = Counter()
    for key in signatures:
        want_totals[wanted(key)] += EXPECTED[BLOCK]
    bad = [(key, body, dict(impl_custom.get(body, {}))) for key, body in blocks
           if key is None or impl_custom.get(body) != {wanted(key): 1}]
    if customs != want_totals or {b for _, b in blocks} != impl_custom.keys() or bad:
        problems.append(("expected one gated_delta_update per native block decomposition: seven inputs in "
                         "multi-token prefill, six in decode and prefill_1", bad[:4]))
    assert not problems, problems


def check_graph(dst, variant):
    expected = variant.signatures
    census(dst, expected)
    m = dst.m
    kv = variant.kv
    executor = ExecutorMetadata.FromString(bytes(dst.parts[EXEC])).llm_executor_metadata
    states = {}
    for b in executor.state_buffers:
        name = b.decode_input_name
        assert name == b.decode_output_name == b.prefill_input_name == b.prefill_output_name
        assert name not in states
        states[name] = b
    assert len(states) == 64
    for prefix, count in (("kv_cache_k_", 8), ("kv_cache_v_", 8), ("kv_cache_c_", 24)):
        assert sum(k.startswith(prefix) for k in states) == count
    for key, sig in dst.sigs.items():
        g = m.Subgraphs(sig.SubgraphIndex())
        heads = []
        for oi in range(g.OperatorsLength()):
            op = g.Operators(oi)
            if code(m, op) == FC and shape(g.Tensors(op.Inputs(1))) == VOCAB:
                heads.append(shape(g.Tensors(op.Outputs(0))))
        assert len(heads) == 1 and math.prod(heads[0]) == VOCAB[0], (key, "head outputs", heads)
        for inputs in (True, False):
            getter, n, exposed = ((sig.Inputs, sig.InputsLength(), g.InputsAsNumpy()) if inputs else
                                  (sig.Outputs, sig.OutputsLength(), g.OutputsAsNumpy()))
            side = {x.Name().decode(): x.TensorIndex() for x in (getter(i) for i in range(n))}
            assert len(side) == n and set(side.values()) == set(exposed)
            assert {k for k in side if k.startswith("kv_cache_")} == states.keys()
            for k, b in states.items():
                dims = shape(g.Tensors(side[k]))
                if k.startswith(("kv_cache_k_", "kv_cache_v_")):
                    check_length(b.maximum_sequence_length, kv)
                    check_length(dims[b.sequence_axis], kv)
                if k.startswith("kv_cache_c_"):
                    assert dims == CONV_STATE, (key, k, dims)
            if inputs:
                assert shape(g.Tensors(side["tokens"])) == (1, expected[key])
            else:
                logits = g.Tensors(side["logits"])
                assert logits.Type() == TT.FLOAT32 and shape(logits)[-1] == math.prod(shape(logits)) == VOCAB[0]
                print(key, "KV", kv, "head", heads[0], "logits", shape(logits))
