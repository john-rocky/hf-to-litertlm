"""Create a sparse F32 checkpoint. Expert weights come from the BF16 shards during export.

Usage: hollow_fp32.py SRC_DIR DST_DIR MANIFEST.json
The manifest records source and read-back checks for the copied tensors.
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

CHUNK = 64 << 20
ITEM = {"BF16": 2, "F32": 4}
HOLE = ".experts."


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return n, hdr


def hollow_shard(src, dst, rec):
    n, hdr = read_header(src)
    meta = hdr.pop("__metadata__", None)
    order = sorted(hdr, key=lambda k: hdr[k]["data_offsets"][0])
    sizes = {}
    for k in order:
        t = hdr[k]
        if t["dtype"] not in ITEM:
            raise SystemExit(f"{src}: tensor {k} has dtype {t['dtype']} (only BF16 / F32 handled)")
        nel = 1
        for d in t["shape"]:
            nel *= d
        b0, b1 = t["data_offsets"]
        if b1 - b0 != nel * ITEM[t["dtype"]]:
            raise SystemExit(f"{src}: tensor {k} byte range {b1 - b0} != {nel} x {ITEM[t['dtype']]}")
        sizes[k] = nel * 4
    new, off = {}, 0
    for k in order:
        new[k] = {"dtype": "F32", "shape": hdr[k]["shape"], "data_offsets": [off, off + sizes[k]]}
        off += sizes[k]
    out_hdr = {}
    if meta is not None:
        out_hdr["__metadata__"] = meta
    for k in hdr:  # keep the source's key order
        out_hdr[k] = new[k]
    hj = json.dumps(out_hdr, separators=(",", ":")).encode()
    hj += b" " * ((-len(hj)) % 8)
    head = struct.pack("<Q", len(hj)) + hj
    base_in, base_out = 8 + n, len(head)
    tensors, holes, written = [], 0, 0
    sfd = os.open(src, os.O_RDONLY)
    dfd = os.open(dst, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(dfd, head)
        for k in order:
            t = hdr[k]
            o0 = base_out + new[k]["data_offsets"][0]
            if HOLE in k:
                holes += sizes[k]
                tensors.append({"name": k, "dtype_in": t["dtype"], "shape": t["shape"], "hole": True})
                continue
            b0, b1 = t["data_offsets"]
            hs, hu, hw = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
            pos, end, wpos = base_in + b0, base_in + b1, o0
            while pos < end:
                buf = os.pread(sfd, min(CHUNK, end - pos), pos)
                if not buf:
                    raise SystemExit(f"{src}: short read in {k}")
                pos += len(buf)
                hs.update(buf)
                if t["dtype"] == "BF16":
                    u16 = np.frombuffer(buf, dtype="<u2")
                    out = (u16.astype("<u4") << 16).tobytes()
                    hu.update((np.frombuffer(out, dtype="<u4") >> 16).astype("<u2").tobytes())
                else:
                    out = buf
                    hu.update(out)
                hw.update(out)
                mv = memoryview(out)
                while mv:
                    w = os.pwrite(dfd, mv, wpos)
                    wpos += w
                    mv = mv[w:]
            if wpos != o0 + sizes[k]:
                raise SystemExit(f"{dst}: tensor {k} wrote {wpos - o0} B, expected {sizes[k]}")
            hb = hashlib.sha256()
            rpos, rend = o0, o0 + sizes[k]
            while rpos < rend:
                b = os.pread(dfd, min(CHUNK, rend - rpos), rpos)
                if not b:
                    raise SystemExit(f"{dst}: short read-back in {k}")
                rpos += len(b)
                hb.update(b)
            ok16, okrb = hs.hexdigest() == hu.hexdigest(), hb.hexdigest() == hw.hexdigest()
            written += sizes[k]
            tensors.append({"name": k, "dtype_in": t["dtype"], "shape": t["shape"], "hole": False,
                            "src_sha256": hs.hexdigest(), "upper16_ok": ok16, "readback_ok": okrb})
            if not (ok16 and okrb):
                raise SystemExit(f"{dst}: tensor {k}: upper16_ok={ok16} readback_ok={okrb}")
        os.ftruncate(dfd, base_out + off)
    finally:
        os.close(sfd)
        os.close(dfd)
    st = os.stat(dst)
    rec["files"].append({"source": src, "output": dst, "kind": "safetensors", "tensors": len(tensors),
                         "hole_tensors": sum(1 for t in tensors if t["hole"]), "bytes": st.st_size,
                         "allocated": st.st_blocks * 512, "hole_bytes": holes, "written_bytes": written,
                         "tensor_bytes": off})
    rec["tensors"].extend(tensors)
    return off


def copy_file(src, dst, rec):
    shutil.copyfile(src, dst)
    s, d = sha_file(src), sha_file(dst)
    rec["files"].append({"source": src, "output": dst, "kind": "copy", "bytes": os.path.getsize(dst), "src_sha256": s,
                         "out_sha256": d, "copy_ok": s == d})
    if s != d:
        raise SystemExit(f"{dst}: copy differs")


def main():
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    src, dst, man = sys.argv[1:4]
    os.makedirs(dst, exist_ok=False)
    rec = {"src_dir": os.path.abspath(src), "dst_dir": os.path.abspath(dst), "started": time.strftime("%F %T"),
           "hole_rule": f"name contains {HOLE!r}", "files": [], "tensors": []}
    total, t0 = 0, time.time()
    for fn in sorted(os.listdir(src)):
        p = os.path.join(src, fn)
        if os.path.isdir(p) or fn == "model.safetensors.index.json":
            continue
        if fn.endswith(".safetensors"):
            ts = time.time()
            total += hollow_shard(p, os.path.join(dst, fn), rec)
            f = rec["files"][-1]
            print(f"{time.strftime('%T')} {fn}: {f['tensors']} tensors ({f['hole_tensors']} holes) -> {f['bytes']} B, "
                  f"{f['allocated']} B allocated, in {time.time() - ts:.0f} s", flush=True)
        else:
            copy_file(p, os.path.join(dst, fn), rec)
    ip = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(ip):
        idx = json.load(open(ip))
        idx.setdefault("metadata", {})["total_size"] = total
        json.dump(idx, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)
        rec["index"] = {"weight_map_entries": len(idx["weight_map"]), "total_size": total}
    written = [t for t in rec["tensors"] if not t["hole"]]
    rec["tensor_bytes_out"] = total
    rec["hole_tensors"] = len(rec["tensors"]) - len(written)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["verdict"] = "PASS" if written and all(t["upper16_ok"] and t["readback_ok"] for t in written) and all(
        f.get("copy_ok", True) for f in rec["files"]) else "FAIL"
    rec["finished"] = time.strftime("%F %T")
    json.dump(rec, open(man, "w"), indent=1)
    print(f"{rec['verdict']}: {len(rec['tensors'])} tensors, {rec['hole_tensors']} holes, {total} tensor bytes, "
          f"{rec['seconds']} s -> {dst}")
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
