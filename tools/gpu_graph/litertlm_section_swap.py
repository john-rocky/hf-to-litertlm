#!/usr/bin/env python3
"""litertlm_section_swap.py OLD.litertlm NEW.litertlm --section MODEL_TYPE=FILE [--section ...] [--clone]
                            [--ids-from FILE] [--json OUT.json]

Writes a .litertlm that is OLD with only the named TFLiteModel sections replaced by the given files, without unpacking
anything else. A section is named by its model_type item, for example
`--section tf_lite_prefill_decode=prefill_decode.tflite`, and each name must match exactly one TFLiteModel section of
OLD. A TFLiteWeights section with the same model_type (the external weights of a graph) is kept as it is: in
PaddleOCR-VL-1.6's bundle, tf_lite_vision_encoder and tf_lite_vision_adapter each name a TFLiteModel section and a
TFLiteWeights section. This is the general form of litertlm_vision_swap.py, which replaces the two vision sections;
everything else works as there.
Every other section is copied byte for byte from its range in OLD, with OLD's section items (model_type,
prefer_activation_type, ...) and in OLD's order; the replaced sections keep OLD's items and take the new files' bytes.
The header is written by litert_lm_builder 0.19.0's own LitertLmFileBuilder (its block alignment and layout); the
system metadata = OLD's entries with a new uuid and creation_timestamp (the builder always writes those two; a copied
uuid would make two different files look the same to anything keyed on it), so the whole-file sha256 of a rebuild
differs while every section is the same.
--ids-from FILE writes FILE's uuid and creation_timestamp instead. FILE is a .litertlm, or the first bytes of one
through the end of its header (`curl -r 0-65535` fetches the first 64 KiB; the tool stops if the header ends later).
Given the file a rebuild reproduces, the rebuild has that file's whole-file sha256 when its sections and layout are the
same; given OLD, the output depends on the inputs only, but two different files then carry one uuid. The check after
writing also compares the two values with FILE's.
After writing, every section of NEW is hashed and compared: the other sections must equal OLD's, the replaced ones must
equal the new files; exit 1 otherwise (SWAP_OK / SWAP_FAIL). --json records both files' section tables (index, type,
model_type, items, begin, end, size, sha256).
--clone (NEW on the same APFS volume as OLD, the replaced sections last in OLD): NEW starts as an APFS clone of OLD
(`cp -c`, no data copied) and only the header and the sections from the first replaced section on are written; the
sections before it keep OLD's blocks, so NEW takes about the new sections' bytes of extra disk instead of a whole file.
If a new header moves any kept section, the tool falls back to copying the sections from OLD.
Padding left by the clone is zeroed and the file is cut to its new length.
Refusals (exit 1 with a message, NEW not written): NEW exists; a --section without a name or a file, a name given
twice, a file that does not exist; OLD is not a .litertlm file; OLD has none of the named sections; a name that does
not match exactly one TFLiteModel section; --clone when a kept section comes after a replaced one; an --ids-from FILE
without both values, or one that ends before its header does.
Needs litert-lm-builder 0.19.0 or newer: in 0.16.1, _SectionObject has no source_path and the tool stops with a TypeError.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from bundle_types import build_bundle

import litert_lm_builder.litertlm_builder as lbm
from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as schema

# litert_lm_builder 0.19.0's generated header schema defines VdataCreator but its object API (KeyValuePairT._UnPack)
# calls VDataCreator (NameError); alias it in this process so the object API can read a header
if not hasattr(schema, "VDataCreator"):
    schema.VDataCreator = schema.VdataCreator

CHUNK = 64 << 20


def read_header(path):
    with open(path, "rb") as f:
        head = f.read(1 << 16)
        if head[:8] != litertlm_core.HEADER_MAGIC_BYTES:
            raise SystemExit(f"not a litertlm file: {path}")
        loc = litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET
        hdr_end = int.from_bytes(head[loc:loc + 8], "little")
        if hdr_end > len(head):
            f.seek(0)
            head = f.read(hdr_end + 64)
    if len(head) < hdr_end:
        raise SystemExit(f"{path} ends at byte {len(head)}, before the end of its header ({hdr_end})")
    meta = schema.LiteRTLMMetaData.GetRootAs(bytearray(head[litertlm_core.HEADER_BEGIN_BYTE_OFFSET:hdr_end]), 0)
    return schema.LiteRTLMMetaDataT.InitFromObj(meta)


def sval(kvp):
    v = kvp.value.value if kvp.value is not None else None
    return v.decode() if isinstance(v, bytes) else v


def is_model(obj):
    """True for a TFLiteModel section. A graph with external weights also has a TFLiteWeights section with the same
    model_type item; only the graph section is replaced here."""
    return litertlm_core.any_section_data_type_to_string(obj.dataType) == "TFLiteModel"


def items_of(obj):
    return {(k.key.decode() if isinstance(k.key, bytes) else k.key): sval(k) for k in (obj.items or [])}


def sha_range(path, begin, end):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(begin)
        left = end - begin
        while left > 0:
            b = f.read(min(CHUNK, left))
            if not b:
                raise IOError(f"short read in {path} at {end - left}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def sha_file(path):
    return sha_range(path, 0, os.path.getsize(path))


def table(path):
    meta = read_header(path)
    rows = []
    for i, o in enumerate(meta.sectionMetadata.objects):
        it = items_of(o)
        rows.append({"index": i, "type": litertlm_core.any_section_data_type_to_string(o.dataType),
                     "model_type": it.get("model_type"), "items": it, "begin": o.beginOffset, "end": o.endOffset,
                     "size": o.endOffset - o.beginOffset, "sha256": sha_range(path, o.beginOffset, o.endOffset)})
    sysmeta = {(k.key.decode() if isinstance(k.key, bytes) else k.key): sval(k)
               for k in (meta.systemMetadata.entries or [])}
    return rows, sysmeta


def range_writer(path, begin, end):
    def w(stream):
        with open(path, "rb") as f:
            f.seek(begin)
            left = end - begin
            while left > 0:
                b = f.read(min(CHUNK, left))
                if not b:
                    raise IOError(f"short read in {path} at {end - left}")
                stream.write(b)
                left -= len(b)
    return w


def file_writer(path):
    return range_writer(path, 0, os.path.getsize(path))


class CloneLayoutChanged(Exception):
    """A kept section moved, e.g. because checksums grew the header by one block."""


def skip_writer(begin, size):
    """--clone: the section's bytes are already in place (cloned from OLD); only check the offset and move on"""
    def w(stream):
        if stream.tell() != begin:
            raise CloneLayoutChanged
        stream.seek(begin + size)
    return w


def zero_range(f, a, b):
    if b <= a:
        return
    f.seek(a)
    left = b - a
    z = bytes(min(CHUNK, left))
    while left > 0:
        n = min(len(z), left)
        f.write(z[:n])
        left -= n


def write_bundle(builder, tmp, old, kept, clone):
    """Try to keep the cloned prefix in place. Return whether the clone was used."""
    if clone:
        import subprocess
        if os.path.exists(tmp):
            os.remove(tmp)
        subprocess.run(["cp", "-c", old, tmp], check=True)
        prefix = builder._sections[:len(kept)]
        writers = [section.data_writer for section in prefix]
        for section, obj in zip(prefix, kept):
            section.data_writer = skip_writer(obj.beginOffset, obj.endOffset - obj.beginOffset)
        try:
            with open(tmp, "r+b") as f:
                build_bundle(builder, f)
                f.flush()
                sections = list(read_header(tmp).sectionMetadata.objects)
                f.seek(litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET)
                header_end = int.from_bytes(f.read(8), "little")
                zero_range(f, header_end, sections[0].beginOffset)
                for x, y in zip(sections, sections[1:]):
                    zero_range(f, x.endOffset, y.beginOffset)
                f.truncate(sections[-1].endOffset)
            return True
        except CloneLayoutChanged:
            print("Kept section moved, copying from the original bundle", flush=True)
        finally:
            for section, writer in zip(prefix, writers):
                section.data_writer = writer
    # Truncate any partial clone. Every range writer reads from the untouched OLD.
    with open(tmp, "wb") as f:
        build_bundle(builder, f)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("out")
    ap.add_argument("--section", action="append", required=True, metavar="MODEL_TYPE=FILE",
                    help="a section to replace, by its model_type item (e.g. tf_lite_prefill_decode), and the file with its new bytes")
    ap.add_argument("--clone", action="store_true")
    ap.add_argument("--ids-from", metavar="FILE")
    ap.add_argument("--json")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    new = {}
    for spec in a.section:
        mt, _, path = spec.partition("=")
        if not mt or not path or mt in new:
            raise SystemExit(f"bad or repeated --section {spec}")
        if not os.path.isfile(path):
            raise SystemExit(f"--section {mt}: no file {path}")
        new[mt] = path
    t0 = time.time()
    meta = read_header(a.old)
    b = lbm.LitertLmFileBuilder()
    for kvp in (meta.systemMetadata.entries or []):
        m = lbm.Metadata.from_key_value_pair(kvp)
        if m.key not in ("uuid", "creation_timestamp"):
            b._system_metadata.append(m)
    ids = None
    if a.ids_from:
        ids = {m.key: m for m in map(lbm.Metadata.from_key_value_pair, read_header(a.ids_from).systemMetadata.entries or [])
               if m.key in ("uuid", "creation_timestamp")}
        if len(ids) != 2:
            raise SystemExit(f"--ids-from {a.ids_from}: no uuid and creation_timestamp in its system metadata")
        # the builder writes these two at build time (populate_system_metadata, after the other entries, uuid first);
        # write FILE's in the same place
        copied = [ids["uuid"], ids["creation_timestamp"]]
        lbm.populate_system_metadata = lambda md: [m for m in md if m.key not in ids] + copied
    plan = []
    objs = list(meta.sectionMetadata.objects)
    hits = [i for i, o in enumerate(objs) if items_of(o).get("model_type") in new and is_model(o)]
    if not hits:
        raise SystemExit(f"OLD has none of the sections {sorted(new)}")
    first_vision = min(hits)
    if a.clone and any(not (items_of(o).get("model_type") in new and is_model(o)) for o in objs[first_vision:]):
        raise SystemExit("--clone needs the replaced sections last in OLD")
    for i, o in enumerate(objs):
        it = items_of(o)
        mt = it.get("model_type")
        md = [lbm.Metadata.from_key_value_pair(k) for k in (o.items or [])]
        if mt in new and is_model(o):
            src = new[mt]
            writer = file_writer(src)
            plan.append((i, mt, "new", src))
        else:
            writer = range_writer(a.old, o.beginOffset, o.endOffset)
            plan.append((i, mt, "old", f"{o.beginOffset}-{o.endOffset}"))
        b._sections.append(lbm._SectionObject(metadata=md, data_type=o.dataType, data_writer=writer, source_path=None))
    swapped = [p for p in plan if p[2] == "new"]
    if sorted(p[1] for p in swapped) != sorted(new):
        raise SystemExit(f"expected each named section exactly once, got {swapped}")
    for p in plan:
        print("section", *p, flush=True)
    tmp = a.out + ".partial"
    a.clone = write_bundle(b, tmp, a.old, objs[:first_vision], a.clone)
    os.replace(tmp, a.out)
    t_write = time.time() - t0
    print(f"WROTE {a.out} {os.path.getsize(a.out)} B in {t_write:.1f} s", flush=True)

    old_rows, old_sys = table(a.old)
    out_rows, out_sys = table(a.out)
    ok = len(old_rows) == len(out_rows)
    checks = []
    for s, o in zip(old_rows, out_rows):
        # Builder 0.20 writes a fresh digest for every section, including replacements.
        expected = dict(s["items"])
        if "sha256" in o["items"]:
            expected["sha256"] = o["sha256"]
        if s["type"] != o["type"] or expected != o["items"]:
            ok = False
            checks.append([s["index"], "items/type differ", s["items"], o["items"]])
            continue
        if s["model_type"] in new and s["type"] == "TFLiteModel":
            want = sha_file(new[s["model_type"]])
            good = o["sha256"] == want
            checks.append([s["index"], s["model_type"], "new file", good, o["size"], s["size"]])
        else:
            good = o["sha256"] == s["sha256"] and o["size"] == s["size"]
            checks.append([s["index"], s["model_type"] or s["type"], "= old", good, o["size"], s["size"]])
        ok = ok and good
    for c in checks:
        print("check", *c, flush=True)
    sys_same = {k: v for k, v in old_sys.items() if k not in ("uuid", "creation_timestamp")} == \
               {k: v for k, v in out_sys.items() if k not in ("uuid", "creation_timestamp")}
    ok = ok and sys_same
    print(f"system metadata (without uuid / timestamp) same: {sys_same}", flush=True)
    if ids is not None:
        want = {k: (m.value.decode() if isinstance(m.value, bytes) else m.value) for k, m in ids.items()}
        ids_same = all(out_sys.get(k) == v for k, v in want.items())
        ok = ok and ids_same
        print(f"uuid / creation_timestamp = {a.ids_from}'s: {ids_same}", flush=True)
    rec = {"old": a.old, "old_bytes": os.path.getsize(a.old), "out": a.out, "out_bytes": os.path.getsize(a.out),
           "sections": new, "clone": a.clone, "ids_from": a.ids_from,
           "write_s": round(t_write, 1), "total_s": round(time.time() - t0, 1),
           "old_sections": old_rows, "out_sections": out_rows, "old_system": old_sys, "out_system": out_sys,
           "checks": checks, "ok": ok}
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print("SWAP_OK" if ok else "SWAP_FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
