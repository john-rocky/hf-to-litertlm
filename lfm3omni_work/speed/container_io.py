"""Inspect and replace payloads in the published external-weight Omni model."""
import hashlib
import json
import mmap
from pathlib import Path
import shutil
import struct
import sys
import zlib

from litert_lm_builder import litertlm_header_schema_py_generated as h
from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

PUB = Path("published.litertlm")
SHA = "2bb3ecc360523afc420895f1d5fd1b490dbe93608add532bae9e004b880f6c56"
NAME = "LFM3-Omni-2B_int8"
KINDS = {v: k for k, v in vars(h.AnySectionDataType).items() if isinstance(v, int)}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sections(data):
    assert data[:8] == b"LITERTLM"
    sec = h.LiteRTLMMetaData.GetRootAs(data, 32).SectionMetadata()
    assert [sec.Objects(i).DataType() for i in range(sec.ObjectsLength())] == [5, 9, 6, 3, 3, 3, 3, 3, 7, 7]
    return [sec.Objects(i) for i in range(10)]


def inspect(path, label):
    rows = []
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for i, s in enumerate(sections(data)):
            model = ""
            for j in range(s.ItemsLength()):
                item = s.Items(j)
                if item.Key() == b"model_type":
                    value = h.StringValue()
                    value.Init(item.Value().Bytes, item.Value().Pos)
                    model = value.Value().decode()
            b, e = s.BeginOffset(), s.EndOffset()
            assert b % 16384 == 0 and b < e <= len(data)
            row = dict(index=i, kind=KINDS[s.DataType()], model=model, offset=b, size=e-b,
                       sha256=hashlib.sha256(memoryview(data)[b:e]).hexdigest())
            rows.append(row)
            print(label, row)
            if i in (0, 1):
                payload = data[b:e]
                msg = (ExecutorMetadata if i else LlmMetadata).FromString(payload)
                print(msg)
                Path(f"records/{label}-{i}.pb").write_bytes(payload)
                if i == 0:
                    assert msg.max_num_tokens == 4096 and msg.jinja_prompt_template
                    Path(f"records/{label}.jinja").write_text(msg.jinja_prompt_template)
            elif i == 2:
                tokenizer = zlib.decompress(data[b+8:e])
                assert len(tokenizer) == int.from_bytes(data[b:b+8], "little")
                assert tokenizer == Path("src/tokenizer.json").read_bytes()
    report = dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=sha(path), sections=rows)
    print(label, report["path"], report["bytes"], report["sha256"])
    return report


def replace(output, files):
    with PUB.open("rb") as src, output.open("wb") as dst:
        header = bytearray(src.read(16384))
        assert struct.unpack_from("<Q", header, 24)[0] <= len(header)
        dst.seek(len(header))
        for i, obj in enumerate(sections(header)):
            start = (dst.tell()+16383) // 16384 * 16384
            dst.seek(start)
            if i in files:
                with files[i].open("rb") as payload:
                    shutil.copyfileobj(payload, dst, 1 << 22)
            else:
                src.seek(obj.BeginOffset())
                dst.write(src.read(obj.EndOffset()-obj.BeginOffset()))
            for field, n in ((6, start), (8, dst.tell())):
                off = obj._tab.Offset(field)
                assert off
                struct.pack_into("<Q", header, obj._tab.Pos+off, n)
        dst.seek(0)
        dst.write(header)


def pack(form):
    sys.path.insert(0, str(Path("reference/external").resolve()))
    from litert.tools.externalize_tflite_flatbuffer import externalize
    assert sha(Path("reference/external/litert/tools/externalize_tflite_flatbuffer.py")) == (
        "5fa96fa600131b3964221dad0ff823358f2794e51084a70baf660b441dd4762c")
    folder = Path(form)
    dest = folder / "external"
    externalize(folder / "model.tflite", dest, "tflite_weights", 256)
    executor = Path(form) / "float/executor_metadata.pb"
    files = {1: executor, 3: dest / "model.tflite", 8: dest / "tflite_weights"}
    target = Path("out") / f"{NAME}_{form}.litertlm"
    tmp = target.with_suffix(".part")
    replace(tmp, files)
    record = inspect(tmp, form)
    ref = json.loads(Path("records/PUB.json").read_text())
    for row, src in zip(record["sections"], ref["sections"], strict=True):
        i = row["index"]
        assert row["model"] == src["model"] and row["kind"] == src["kind"]
        row["same"] = row["sha256"] == src["sha256"]
        assert row["sha256"] == sha(files[i]) if i in files else row["same"]
    tmp.replace(target)
    record["path"] = str(target.resolve())
    print(record)
    return record


if __name__ == "__main__":
    label = sys.argv[1]
    if label == "PUB":
        record = inspect(PUB, label)
        assert record["sha256"] == SHA
    else:
        assert sha(PUB) == SHA
        record = pack(label)
    Path(f"records/{label}.json").write_text(json.dumps(record, indent=2))
