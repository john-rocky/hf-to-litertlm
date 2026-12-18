"""Match the published external buffer ordering after the weights are moved out."""
import argparse
import hashlib
from pathlib import Path
import struct

from census import schema
from weights import read_decoder


def buffers(raw, blob):
    model = schema.Model.GetRootAs(raw, 0)
    locations = {}
    for i in range(model.ExternalBuffersLength()):
        b = model.ExternalBuffers(i)
        place = (b.Offset(), b.Length())
        assert b.Offset() + b.Length() <= len(blob)
        locations.setdefault(place, []).append(b)
    assert len(locations) == 151
    indexed = {}
    for (pos, size), entries in locations.items():
        data = memoryview(blob)[pos:pos + size]
        key = hashlib.sha256(data).digest()
        assert key not in indexed
        indexed[key] = pos, data, entries
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    graph, binary = read_decoder(args.published)
    assert hashlib.sha256(binary).hexdigest() == "c161fa309434200c80f391c12f7836d7dffe0c54ea8d1ebd379b462e3a3aa86f"
    old = buffers(graph, binary)
    graph, blob = read_decoder(args.external)
    result = bytearray(graph)
    new = buffers(result, blob)
    assert old.keys() == new.keys()
    edits = 0
    for key, (pos, data, entries) in new.items():
        target, original, refs = old[key]
        assert data == original and len(refs) == len(entries)
        if pos == target:
            continue
        print("Move", key.hex(), len(data), "bytes from", pos, "to", target, "references", len(entries))
        for b in entries:
            # ExternalBuffer.offset is the third field (uint64). Only edit
            # physically present fields, keeping every other graph byte.
            field = b._tab.Offset(8)
            assert field and b.Offset() == pos
            location = b._tab.Pos + field
            assert struct.unpack_from("<Q", result, location)[0] == pos
            struct.pack_into("<Q", result, location, target)
            assert b.Offset() == target
            edits += 1
    check = buffers(result, binary)
    assert old.keys() == check.keys()
    assert all(old[k][:2] == check[k][:2] for k in old)
    print(edits, "offsets updated,", len(check), "distinct weights at original locations")
    args.destination.mkdir(exist_ok=True)
    (args.destination / "model.tflite").write_bytes(result)
    (args.destination / "tflite_weights").write_bytes(binary)


if __name__ == "__main__":
    main()
