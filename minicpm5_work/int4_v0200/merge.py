"""Put the published weights on the two-prefill export and verify the finished bundle."""
import uuid
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path

from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
import litertlm_section_swap as swap

from graph import Graph, PREFILLS, closure, encode, mapped, same
from weights import T, bindings, match, shared

SOURCE = "published.litertlm"
EXPORT = "exported/model.litertlm"
RESULT = "result.litertlm"
EXPECTED = {
    "LlmMetadataProto": "91d7f267b4a044a06512851e70b830fe9faa27d594dc9f30d19308ada1d698d4",
    "ExecutorMetadataProto": "d09429dc07b6dede2496718234b22935299834e28b5220f84eaf83986e64274a",
    "HF_Tokenizer_Zlib": "61a39298f9decdb79edb2ed38eead3cee1b30e6803d932f7e4db24b714339f9b",
    "TFLiteModel": "90c74689256bfd5ed47f52397bd49882be35da4c91bbd4a9d64c8c8f89067c2c",
    "TFLiteWeights": "522115f3a802b98b3a7c92237029b24d85b55eedca0e210e4623ea42d78f8c6d",
}


def sections(path):
    data = mapped(path)
    return [data[s.beginOffset:s.endOffset] for s in swap.read_header(path).sectionMetadata.objects]


def operands(graph):
    seen, records = set(), []
    for key, sig in graph.sigs.items():
        root = sig.subgraphIndex
        counts = Counter()
        for i in sorted(closure(graph.m, root)):
            assert i not in seen
            seen.add(i)
            sub = graph.m.subgraphs[i]
            ready = {j: "input" for j in sub.inputs}
            for j, t in enumerate(sub.tensors):
                if graph.payload(t):
                    ready[j] = "external" if t.externalBuffer else "inline"
            for j, op in enumerate(sub.operators):
                code = graph.m.operatorCodes[op.opcodeIndex]
                name = max(code.builtinCode, code.deprecatedBuiltinCode)
                assert all(k == -1 or k in ready for k in op.inputs), (key, i, j)
                if name == fb.BuiltinOperator.STABLEHLO_COMPOSITE:
                    attr = op.builtinOptions2
                    name = attr.name
                    body = graph.m.subgraphs[attr.decompositionSubgraphIndex]
                    assert len(op.inputs) == len(body.inputs) and len(op.outputs) == len(body.outputs)
                if isinstance(name, bytes) or name == fb.BuiltinOperator.CAST:
                    assert min(op.inputs) >= 0
                    counts[i == root] += len(op.inputs)
                    args = [(k, ready[k], sub.tensors[k].type) for k in op.inputs]
                    records.append((key, i, j, name, args))
                ready.update(dict.fromkeys(op.outputs, name))
            assert all(k in ready for k in sub.outputs)
        assert counts == {True: 675, False: 42}
    assert seen == set(range(510))
    return records


def transplant(graph, donor):
    current = shared(graph, "decode")
    match(donor, current)
    with open("weights.bin", "xb") as out:
        for y, x in sorted(zip(current, donor, strict=True), key=lambda pair: pair[0].offset):
            if y.offset < 0:
                continue  # The inline norm gains already match byte for byte.
            assert out.tell() == y.offset
            if x.t.type == T.INT4:
                graph.m.buffers[y.scale_tensor.buffer].data = x.scales.view('u1')
            out.write(x.raw)

    # The final matrix doubles in size. Its per-row scales replace the last
    # block-scale tensor in each signature, leaving all other indices intact.
    table = donor[0]
    for key in graph.sigs:
        y = bindings(graph, key)[0]
        assert y.scale_tensor.buffer == 730 and y.root.tensors[-1] is y.scale_tensor
        y.root.tensors.pop()
        y.t.type, y.t.quantization = table.t.type, table.t.quantization
        graph.ext[y.t.externalBuffer].length = len(table.raw)
    graph.m.buffers[730] = fb.BufferT()
    Path("merged.tflite").write_bytes(encode(graph.m, b"TFL3"))


def pack(raw):
    meta = LlmMetadata.FromString(bytes(raw))
    assert meta.SerializeToString() == raw and not meta.min_runtime_version
    assert meta.max_num_tokens == 4096 and meta.llm_model_type.HasField("minicpm5")
    meta.min_runtime_version = "0.19.0"
    Path("metadata.pb").write_bytes(meta.SerializeToString())
    header = swap.read_header(EXPORT)
    tok = swap.read_header(SOURCE).sectionMetadata.objects[1]
    exe = header.sectionMetadata.objects[1]
    writers = [swap.file_writer("metadata.pb"), swap.range_writer(EXPORT, exe.beginOffset, exe.endOffset),
               swap.range_writer(SOURCE, tok.beginOffset, tok.endOffset),
               swap.file_writer("merged.tflite"), swap.file_writer("weights.bin")]
    lb = swap.lbm
    convert = lb.Metadata.from_key_value_pair
    builder = lb.LitertLmFileBuilder()
    builder._system_metadata = [m for m in map(convert, header.systemMetadata.entries)
                                if m.key not in ("uuid", "creation_timestamp")]
    for part, writer in zip(header.sectionMetadata.objects, writers, strict=True):
        items = [m for m in map(convert, part.items) if m.key != "sha256"]
        builder._sections.append(lb._SectionObject(metadata=items, data_type=part.dataType, data_writer=writer))
    with open(RESULT, "x+b") as out:
        builder.build(out, weights_in_model_graph=True)


def check_sections(published, exported):
    rows, system = swap.table(RESULT)
    assert [r["type"] for r in rows] == list(EXPECTED)
    for r in rows:
        print(r["type"], "expected", EXPECTED[r["type"]], " actual", r["sha256"])
    for r, part in zip(rows, swap.read_header(RESULT).sectionMetadata.objects, strict=True):
        assert r["sha256"] == r["items"]["sha256"] == EXPECTED[r["type"]]
        assert len(r["items"]) == len(part.items)
        if r["type"].startswith("TFLite"):
            assert r["model_type"] == "tf_lite_prefill_decode"
    assert uuid.UUID(system["uuid"]).version == 4
    for path in (SOURCE, EXPORT):
        old = {e.key.decode(): swap.sval(e) for e in swap.read_header(path).systemMetadata.entries}
        assert system["uuid"] != old["uuid"]
        assert datetime.fromisoformat(system["creation_timestamp"]) > datetime.fromisoformat(old["creation_timestamp"])
    raw, executor, tokenizer, model, blob = sections(RESULT)
    meta = LlmMetadata.FromString(bytes(raw))
    assert meta.min_runtime_version == "0.19.0"
    meta.ClearField("min_runtime_version")
    assert meta.SerializeToString() == published[0]
    same(executor, exported[1])
    same(tokenizer, published[1])
    assert zlib.decompress(tokenizer[8:]) == Path("model/tokenizer.json").read_bytes()
    return Graph(model, blob)


def verify(result, original, donor):
    assert list(result.sigs) == list(original.sigs) == [*PREFILLS, "decode"]
    assert operands(result) == operands(original)
    used, scales, offsets = set(), set(), {}
    for key in result.sigs:
        actual, before = bindings(result, key), bindings(original, key)
        for i, (x, y, ref) in enumerate(zip(actual, before, donor, strict=True)):
            x.equals(ref)
            assert x.offset == y.offset and x.t.externalBuffer == y.t.externalBuffer
            if x.t.type == T.FLOAT32:
                assert x.offset == -1
                continue
            used.add(x.t.externalBuffer)
            assert offsets.setdefault(x.offset, (i, len(x.raw))) == (i, len(x.raw))
            if x.t.type == T.INT4:
                assert x.scale_tensor.buffer == y.scale_tensor.buffer
                scales.add(x.scale_tensor.buffer)
        # Undo only the checked embedding edits on the readback graph.
        x, y = actual[0], before[0]
        assert y.root.tensors[-1] is y.scale_tensor and y.scale_tensor.buffer == 730
        x.t.type, x.t.quantization = y.t.type, y.t.quantization
        x.root.tensors.append(y.scale_tensor)
        result.ext[x.t.externalBuffer].length = len(y.raw)
    assert used == set(result.ext) and len(used) == 888 and len(scales) == 295
    end = 0
    for start, (_, size) in sorted(offsets.items()):
        assert start == end
        end += size
    assert len(offsets) == 296 and end == len(result.blob)
    assert encode(result.m.buffers[730]) == encode(fb.BufferT())
    for i in scales | {730}:
        result.m.buffers[i] = original.m.buffers[i]
    assert not any(b.size for b in original.m.buffers)
    assert encode(result.m) == encode(original.m)
    print("Verified 1,143 bindings, all composite and CAST operands and all 510 subgraphs")


if __name__ == "__main__":
    published, exported = sections(SOURCE), sections(EXPORT)
    donor = shared(Graph(published[3]), "decode_embedder") + shared(Graph(published[2]), "decode")
    transplant(Graph(*exported[3:]), donor)
    pack(published[0])
    verify(check_sections(published, exported), Graph(*exported[3:]), donor)
