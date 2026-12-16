"""Extract published.tflite, or merge both public models and write result.litertlm."""
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from flatbuffers.flexbuffers import Loads
import litertlm_section_swap as swap
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from graph import Graph, OLD, KV, PREFILLS, calls, closure, encode, mapped, same, verify

SOURCE = "published.litertlm"
MODEL_TYPE = "tf_lite_prefill_decode"
EXPECTED = {
    "LlmMetadataProto": "28ece1ef1e071d0b7105b978f99756340d033c777987b7d0e331f2eab214e0dc",
    "ExecutorMetadataProto": "8203acde9cc2501c396fd3669a31eac7fb5fcaca6c50b33919362ef785d9bf79",
    "HF_Tokenizer_Zlib": "61a39298f9decdb79edb2ed38eead3cee1b30e6803d932f7e4db24b714339f9b",
    "TFLiteModel": "1d40ac50663ff0151588b888478e9a222c78845266b00ea0fa7ea397d2eed7d0",
    "TFLiteWeights": "8c7b943e24801f7ba3767967f3896662211acf0d63d4269db66cd903f0322ae0",
}


def check(path):
    rows, system = swap.table(path)
    assert [row["type"] for row in rows] == list(EXPECTED)
    passed = True
    for row in rows:
        name, actual = row["type"], row["sha256"]
        print(f"{name} expected {EXPECTED[name]}  actual {actual}")
        passed &= actual == EXPECTED[name] == row["items"].get("sha256")
        if name.startswith("TFLite"):
            assert row["model_type"] == MODEL_TYPE
    assert passed, "Section or stored checksum differs"
    assert system["uuid"] and system["creation_timestamp"]


def build(header, sections):
    # The published bundle supplies all metadata. Only the runtime floor changes.
    with open(SOURCE, "rb") as f:
        f.seek(sections[0].beginOffset)
        raw = f.read(sections[0].endOffset - f.tell())
    meta = LlmMetadata.FromString(raw)
    assert meta.SerializeToString() == raw and not meta.min_runtime_version
    assert meta.max_num_tokens == 4096 and meta.llm_model_type.HasField("minicpm5")
    meta.min_runtime_version = "0.19.0"
    Path("metadata.pb").write_bytes(meta.SerializeToString())

    lb = swap.lbm
    convert = lb.Metadata.from_key_value_pair
    builder = lb.LitertLmFileBuilder()
    # Ask the builder for a fresh UUID and a UTC timestamp in whole seconds.
    os.environ["SOURCE_DATE_EPOCH"] = str(int(time.time()))
    builder._system_metadata = [m for m in map(convert, header.systemMetadata.entries)
                                if m.key not in ("uuid", "creation_timestamp")]
    weights = swap.schema.AnySectionDataType.TFLiteWeights
    for section, filename in zip([*sections, sections[3]],
                                 ["metadata.pb", None, None, "merged.tflite", "external/tflite_weights"],
                                 strict=True):
        writer = (swap.file_writer(filename) if filename else
                  swap.range_writer(SOURCE, section.beginOffset, section.endOffset))
        items = [item for item in map(convert, section.items) if item.key != "sha256"]
        kind = weights if filename == "external/tflite_weights" else section.dataType
        builder._sections.append(lb._SectionObject(metadata=items, data_type=kind, data_writer=writer))
    with open("result.litertlm", "x+b") as stream:
        builder.build(stream, weights_in_model_graph=True)
    check("result.litertlm")


def merge(base, src):
    m = base.m
    assert not any(b.size for b in m.buffers + src.m.buffers)
    decode = closure(m, 1)
    assert decode == {1, *range(209, 420)}
    cache = next(a.compositeAttributes for a in calls(m.subgraphs[1]) if a.name == b"odml.cache_update")
    codes = [encode(c) for c in m.operatorCodes]
    opmap = []
    for code in src.m.operatorCodes:
        if encode(code) not in codes:
            codes.append(encode(code))
            m.operatorCodes.append(code)
        opmap.append(codes.index(encode(code)))

    # Preserve the reference's constant indices, including one unused slot.
    assert len(m.buffers) == 421
    shapes = [[1024], [1,1024,2048], [], [1,1024,1], [1,1024,16,128],
              [1,1024,2,128], [1,16,1024,64], [1,2,1024,64], [1,2,8192,128],
              [1,1,8192,KV], [1,16,1024,128]]
    for shape in shapes:
        buf = fb.BufferT()
        if shape:
            buf.data = np.array(shape, dtype="<i4").view("u1")
        m.buffers.append(buf)
    constants = {bytes(b.data): i for i, b in enumerate(m.buffers) if b.data is not None and len(b.data)}

    def intern(raw):
        if not raw:
            return 0
        if raw not in constants:
            buf = fb.BufferT()
            buf.data = np.frombuffer(raw, "u1")
            constants[raw] = len(m.buffers)
            m.buffers.append(buf)
        return constants[raw]

    # Each prefill has its own IDs for the same byte ranges. Allocate the
    # second set in the published prefill order, then append the extra IDs.
    matrices = m.externalBuffers[:290]
    assert len(base.ext) == 586

    def append(e):
        item = copy.copy(e)
        item.id = (1 << 31) + len(m.externalBuffers)
        m.externalBuffers.append(item)
        return item

    groups = [matrices, [append(e) for e in matrices]]
    weights = list(base.weights("decode"))
    m.subgraphs = [m.subgraphs[i] if i in decode else None for i in range(552)]
    signatures = [base.sigs["decode"]]
    for key, root, group in zip(PREFILLS, [0, 2], groups, strict=True):
        sig = copy.copy(src.sigs[key])
        start = sig.subgraphIndex
        targets = {i: root if i == start else i if i < 209 else i + 211
                   for i in closure(src.m, start)}
        assert len(targets) == 170
        available = {e.offset: e.id for e in group}
        bindings = {}
        for x, y in zip(weights, src.weights(key), strict=True):
            assert x.type == y.type and np.array_equal(x.shape, y.shape)
            assert (encode(x.quantization) if x.quantization else None) == (
                encode(y.quantization) if y.quantization else None)
            same(base.payload(x), src.payload(y))
            if x.externalBuffer:
                e = base.ext[x.externalBuffer]
                bindings[id(y)] = available.pop(e.offset) if e.offset in available else append(e).id
            else:
                assert not y.externalBuffer and intern(bytes(src.payload(y))) == x.buffer
        assert not available and len(bindings) == 296
        for i, j in targets.items():
            assert m.subgraphs[j] is None
            old = src.m.subgraphs[i]
            g = m.subgraphs[j] = copy.deepcopy(old)
            for op in g.operators:
                op.opcodeIndex = opmap[op.opcodeIndex]
            for a in calls(g):
                a.decompositionSubgraphIndex = targets[a.decompositionSubgraphIndex]
                if a.name == b"odml.cache_update":
                    attrs = Loads(bytes(a.compositeAttributes))
                    assert attrs["cache_size"] == OLD and Loads(bytes(cache)) == dict(attrs, cache_size=KV)
                    a.compositeAttributes = cache
            for t, y in zip(g.tensors, old.tensors, strict=True):
                for field in ("shape", "shapeSignature"):
                    v = getattr(t, field)
                    if v is not None and OLD in v:
                        setattr(t, field, np.where(v == OLD, KV, v))
                if t.externalBuffer:
                    t.externalBuffer = bindings[id(y)]
                    continue
                raw = bytes(src.payload(y))
                if t.type == fb.TensorType.INT32 and raw:
                    v = np.frombuffer(raw, "<i4")
                    if OLD in v:
                        assert tuple(v) == (1, 1, 8 * int(key.split("_")[1]), OLD)
                        raw = np.where(v == OLD, KV, v).tobytes()
                t.buffer = intern(raw)
        sig.subgraphIndex = root
        signatures.insert(0, sig)
    m.signatureDefs = signatures
    used = {t.buffer for g in m.subgraphs for t in g.tensors} | {x.buffer for x in m.metadata}
    for i in set(range(len(m.buffers))) - used:
        m.buffers[i] = fb.BufferT()
    Path("merged.tflite").write_bytes(encode(m, b"TFL3"))


def assemble():
    path = "exported/model.litertlm"
    data = mapped(path)
    parts = swap.read_header(path).sectionMetadata.objects
    assert len(parts) == 5
    exported = Graph(*(data[s.beginOffset:s.endOffset] for s in parts[3:]))
    blob = mapped("external/tflite_weights")
    merge(Graph(mapped("external/model.tflite"), blob), exported)
    verify(Graph(mapped("merged.tflite"), blob), Graph(mapped("published.tflite")), exported)


if __name__ == "__main__":
    header = swap.read_header(SOURCE)
    sections = header.sectionMetadata.objects
    assert len(sections) == 4 and swap.is_model(sections[3])
    assert swap.items_of(sections[3]) == {"model_type": MODEL_TYPE}
    if sys.argv[1:] == ["extract"]:
        with open("published.tflite", "xb") as out:
            swap.range_writer(SOURCE, sections[3].beginOffset, sections[3].endOffset)(out)
    elif sys.argv[1:] == ["pack"]:
        assemble()
        build(header, sections)
    else:
        sys.exit("Expected extract or pack")
