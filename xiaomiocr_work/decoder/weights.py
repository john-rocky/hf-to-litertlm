"""Compare FC arrays from inline or external TFLite weights for each named signature."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from census import BUILTINS, TYPES, schema, table


def read_decoder(path):
    if path.suffix == ".tflite":
        blob = path.with_name("tflite_weights")
        return path.read_bytes(), blob.read_bytes() if blob.exists() else b""
    parts = {}
    with path.open("rb") as f:
        for r in table(f):
            if r.get("model_type") == "tf_lite_prefill_decode":
                f.seek(r["begin"])
                parts[r["type"]] = f.read(r["bytes"])
    return parts["TFLiteModel"], parts.get("TFLiteWeights", b"")


def arrays(path):
    raw, blob = read_decoder(path)
    model = schema.Model.GetRootAs(raw, 0)
    ext = {}
    for i in range(model.ExternalBuffersLength()):
        b = model.ExternalBuffers(i)
        assert model.ExternalBufferGroups(b.Group()).Name() == b"tflite_weights"
        assert b.Offset() % 64 == 0 and b.Offset() + b.Length() <= len(blob)
        ext[b.Id()] = b.Offset(), b.Length()
    result, cached, detail = {}, {}, {}
    moved = set()
    for j in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(j)
        key = sig.SignatureKey().decode()
        graph = model.Subgraphs(sig.SubgraphIndex())
        counts, rows = Counter(), []
        for i in range(graph.OperatorsLength()):
            op = graph.Operators(i)
            if BUILTINS[model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()] != "FULLY_CONNECTED":
                continue
            w = graph.Tensors(op.Inputs(1))
            t = TYPES[w.Type()]
            dims = tuple(w.ShapeAsNumpy().tolist())
            idx, external = w.Buffer(), w.ExternalBuffer()
            assert bool(idx) != bool(external)
            assert t in ("FLOAT32", "INT8") and bool(external) == (bool(blob) and t == "INT8")
            if external:
                moved.add((sig.SubgraphIndex(), int(op.Inputs(1))))
            slot = (idx, ext.get(external))
            if slot not in cached:
                if external:
                    start, length = ext[external]
                    data = blob[start:start + length]
                else:
                    b = model.Buffers(idx)
                    data = raw[b.Offset():b.Offset()+b.Size()] if b.Offset() else b.DataAsNumpy().tobytes()
                assert len(data) == math.prod(dims) * (1 if t == "INT8" else 4)
                cached[slot] = data, hashlib.sha256(data).hexdigest()
            data, sha = cached[slot]
            scales = b""
            if t == "INT8":
                q = w.Quantization()
                assert q.QuantizedDimension() == 0 and q.ScaleLength() == dims[0]
                assert not q.ZeroPointAsNumpy().any()
                scales = q.ScaleAsNumpy().tobytes()
                assert TYPES[graph.Tensors(op.Inputs(0)).Type()] == "FLOAT32"
            counts[t, dims, data, scales] += 1
            rows.append(dict(op=i, name=w.Name().decode(), dtype=t, dims=dims, sha256=sha,
                             scale_sha256=hashlib.sha256(scales).hexdigest() if scales else None,
                             external_id=external, location=ext.get(external), buffer=idx))
        result[key], detail[key] = counts, rows
        print(path, key, Counter(r["dtype"] for r in rows), "external", sum(bool(r["external_id"]) for r in rows))
    references = {(g, i) for g in range(model.SubgraphsLength())
                  for i in range(model.Subgraphs(g).TensorsLength())
                  if model.Subgraphs(g).Tensors(i).ExternalBuffer()}
    print("All moved tensors", len(references), "external ranges", len(set(ext.values())),
          "blob bytes", len(blob), "non-FC moved", len(references - moved))
    Path("records", path.parent.name + "." + path.stem + ".fc.json").write_text(json.dumps(detail, indent=1))
    assert references == moved
    if blob:
        assert len(references) == 1021 and len(set(ext.values())) == 151
        assert sum(n for _, n in set(ext.values())) == len(blob)
    return result


def main():
    reference = arrays(Path(sys.argv[1]))
    for path in map(Path, sys.argv[2:]):
        current = arrays(path)
        assert reference.keys() == current.keys()
        for sig, expected in reference.items():
            actual = current[sig]
            matched = (expected & actual).total()
            print(path, sig, "byte-identical weight and scale pairs", matched, "/", expected.total(),
                  "unmatched", Counter((t, s) for t, s, _, _ in (expected - actual).elements()), flush=True)
            if expected != actual:
                raise SystemExit("FC arrays differ")


if __name__ == "__main__":
    main()
