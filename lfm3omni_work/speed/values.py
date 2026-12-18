"""Compare packed FC bytes by logical role, plus FP32 normalization and convolution vectors."""
from collections import Counter
import hashlib
import json
import mmap
from pathlib import Path

from audit import fb, LENGTHS
from container_io import sections


def digest(data):
    return hashlib.sha256(data).hexdigest()


def values(label):
    record = json.loads(Path(f"records/{label}.json").read_text())
    graph = json.loads(Path(f"records/{label}-graph.json").read_text())
    with open(record["path"], "rb") as src:
        data = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ)
    sec = sections(data)
    model = fb.Model.GetRootAsModel(data, sec[3].BeginOffset())
    ext = {model.ExternalBuffers(i).Id(): model.ExternalBuffers(i) for i in range(model.ExternalBuffersLength())}
    signatures = {model.SignatureDefs(i).SignatureKey().decode(): model.Subgraphs(model.SignatureDefs(i).SubgraphIndex())
                  for i in range(model.SignatureDefsLength())}
    cached = {}

    def read(row):
        t = signatures[row["signature"]].Tensors(row["tensor"])
        if t.ExternalBuffer():
            buf = ext[t.ExternalBuffer()]
            start = sec[8].BeginOffset() + buf.Offset()
            end = start + buf.Length()
            assert sec[8].BeginOffset() <= start < end <= sec[8].EndOffset()
            return t, memoryview(data)[start:end], start
        buf = model.Buffers(t.Buffer())
        assert buf.DataLength()
        return t, buf.DataAsNumpy(), None

    table = {k: {} for k in signatures}
    for row in graph["weights"]:
        t, blob, start = read(row)
        scales = t.Quantization().ScaleAsNumpy()
        rows, width = row["shape"]
        assert len(blob) == rows * width and len(scales) == rows
        sizes = {1: [rows], 2: [7680, 7680], 3: [2048, 512, 512]}[len(row["roles"])]
        offset = 0
        for role, size in zip(row["roles"], sizes, strict=True):
            span = (start, offset, size, width)
            if start is None or span not in cached:
                cached[span] = digest(blob[offset*width:(offset+size)*width])
            table[row["signature"]][role] = [size, width, cached[span], digest(scales[offset:offset+size])]
            offset += size
        assert offset == rows
    vectors = {k: Counter() for k in signatures}
    for row in graph["vectors"]:
        _, blob, _ = read(row)
        if row["role"] == "conv.taps" and row["shape"] == [1, 2048, 7]:
            import numpy as np
            blob = np.frombuffer(blob, dtype="<f4").reshape(2048, 7).T.copy().tobytes()
        stride = 4 * (128 if row["role"] == "qk_norm" else 2048)
        assert len(blob) % stride == 0
        for offset in range(0, len(blob), stride):
            vectors[row["signature"]][row["role"] + "/" + digest(blob[offset:offset+stride])] += 1
    Path(f"records/{label}-values.json").write_text(json.dumps(dict(fc=table, vectors=vectors), indent=2))
    return table, vectors


if __name__ == "__main__":
    pub, pv = values("PUB")
    new, nv = values("C")
    for key in LENGTHS:
        want = {**pub[key], "lm_head": pub["decode"]["lm_head"]}
        got = new[key]
        assert want.keys() == got.keys()
        for idx, col in [(2, "INT8 bytes"), (3, "scale bytes")]:
            diff = [r for r in want if want[r][idx] != got[r][idx]]
            print(key, col, "matches", len(want)-len(diff), "of", len(want), "different", diff)
        print(key, "FP32 vector multiset matches", (pv[key] & nv[key]).total(), "of", pv[key].total())
