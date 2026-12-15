#!/usr/bin/env python3
"""int4_fc_write.py SRC.litertlm DST.litertlm QDIR --groups attn[,lm_head,shared,dense0] [--attn-layers A-B]
[--report R.json]: writes the int4 FCs of MiniCPM5-15B-A2.5B into a file. QDIR comes from int4_fc_quant.py
(run against the author's file): QDIR/map.json names each author FC by the sha256 of its
int8 bytes, QDIR/<sha256>.npz holds its int4 codes and fp16 scales (block 32 along the input).

Each FC of SRC (a file made from the author's, e.g. build.sh's step-6 file) whose int8 weight bytes hash to a QDIR row of the chosen
groups is rewritten in a copy of SRC (`cp -c`, an APFS clone, on macOS; `cp --reflink=auto` elsewhere), as
../qwen3_30b_a3b_work/int4_attention.py does for Qwen3-30B-A3B:
  * the weight buffer keeps its offset, its size becomes R*C/2 (the packed codes are written there);
  * one new external buffer for the fp16 scales inside the freed rest of the old int8 region (offset = weight offset +
    R*C/2 rounded up to 64 B, R*C/16 bytes);
  * every tensor on that buffer, in every subgraph: type INT4, quantization = BlockwiseQuantization{scales = a new
    FLOAT16 tensor [R*C/32] named <name>_scales, zero_points -1, block_size 32}, quantized_dimension 0 (tensors are
    only appended, so no existing index changes);
  * the new structure with zero padding over [section begin, section begin + data_start).
Unlike int4_attention.py it does not need the TFLite section to be the last one (MiniCPM5's embedder section follows it).
Asserts read back from disk before DST is renamed into place: the same size, bytes before the section, section table and
bytes after the section; every other buffer at the same offset and size (or the same inline bytes); the section's
weight region equal outside the converted regions; each converted tensor reads back as INT4 blockwise with QDIR's codes
and scales byte for byte; every other tensor's quantization details kind and blockwise scales index unchanged.
Needs numpy, flatbuffers, ai_edge_litert, litert_lm_builder and ../tools/gpu_graph/gpu_graph_retrofit.py (loaded by path,
unchanged).
"""
import argparse, hashlib, importlib.util, json, mmap, os, re, subprocess, sys, time

import numpy as np

RETRO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "gpu_graph", "gpu_graph_retrofit.py")
BLOCK = 32


def load(path):
    spec = importlib.util.spec_from_file_location("gpu_graph_retrofit_public", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = load(RETRO)
fb, TT = G.fb, G.TT


def clone(src, dst):
    """An APFS clone on macOS (cp -c), a reflink where the file system has one elsewhere."""
    subprocess.run(["cp", "-c", src, dst] if sys.platform == "darwin" else ["cp", "--reflink=auto", src, dst], check=True)



def nm(x):
    return x.decode() if isinstance(x, (bytes, bytearray)) else (x or "")


def file_sha256(path, start=0, end=None):
    h = hashlib.sha256()
    end = os.path.getsize(path) if end is None else end
    with open(path, "rb") as f:
        f.seek(start)
        left = end - start
        while left > 0:
            b = f.read(min(1 << 24, left))
            if not b:
                raise IOError(f"short read {path}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def sections(path):
    from litert_lm_builder import litertlm_core
    from litert_lm_builder import litertlm_header_schema_py_generated as hs
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    o = litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET
    he = int.from_bytes(head[o:o + 8], "little")
    meta = hs.LiteRTLMMetaData.GetRootAs(bytearray(head[litertlm_core.HEADER_BEGIN_BYTE_OFFSET:he]), 0)
    out = []
    for i in range(meta.SectionMetadata().ObjectsLength()):
        so = meta.SectionMetadata().Objects(i)
        out.append((litertlm_core.any_section_data_type_to_string(so.DataType()), so.BeginOffset(), so.EndOffset()))
    return out


def complement_sha(path, begin, start, end, holes):
    """sha256 of [start, end) of the section (offsets relative to begin) minus the holes [(a, b), ...] (relative)."""
    h = hashlib.sha256()
    pos = start
    with open(path, "rb") as f:
        for a, b in sorted(holes) + [(end, end)]:
            if a > pos:
                f.seek(begin + pos)
                left = a - pos
                while left > 0:
                    chunk = f.read(min(1 << 24, left))
                    if not chunk:
                        raise IOError(f"short read {path}")
                    h.update(chunk)
                    left -= len(chunk)
            pos = max(pos, b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("qdir")
    ap.add_argument("--groups", required=True)
    ap.add_argument("--report")
    ap.add_argument("--attn-layers", default=None, metavar="A-B[,C-D]",
                    help="only the attention FCs of these layer ranges (inclusive); the other groups as named")
    a = ap.parse_args()
    t0 = time.time()
    if os.path.exists(a.dst):
        raise SystemExit(f"{a.dst} exists")
    groups = set(a.groups.split(","))
    qmap = json.load(open(os.path.join(a.qdir, "map.json")))
    want = {r["sha256"]: r for r in qmap["fcs"] if r["group"] in groups}
    if a.attn_layers:  # only the attention FCs of layers A..B
        spans = [tuple(int(x) for x in part.split("-")) for part in a.attn_layers.split(",")]
        def _keep(r):
            if r["group"] != "attn":
                return True
            mt = re.match(r"model\.layers\.(\d+)\.", r["name"])
            return bool(mt) and any(lo <= int(mt.group(1)) <= hi for lo, hi in spans)
        want = {k: r for k, r in want.items() if _keep(r)}
    missing_q = [r["name"] for r in want.values() if not os.path.exists(os.path.join(a.qdir, r["sha256"] + ".npz"))]
    if missing_q:
        raise SystemExit(f"{len(missing_q)} chosen FCs have no npz in {a.qdir}: {missing_q[:4]}")
    rep = {"src": a.src, "dst": a.dst, "qdir": a.qdir, "groups": sorted(groups), "attn_layers": a.attn_layers, "src_sha256": file_sha256(a.src)}
    secs = sections(a.src)
    pd = [s for s in secs if s[0] == "TFLiteModel"]
    begin, end = pd[0][1], pd[0][2]  # the prefill / decode model is the first TFLite section
    size = os.path.getsize(a.src)
    with open(a.src, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        m = fb.Model.GetRootAsModel(mm, begin)
        data_start, _ = G.external_region(m)
        region = bytes(mm[begin: begin + data_start])
        model = fb.ModelT.InitFromPackedBuf(bytearray(region), 0)
        for b in model.buffers:
            if b.data is not None:
                b.data = np.array(b.data, dtype=np.uint8)
        # the int8 per-channel buffers of SRC, by the sha256 of their bytes
        cand = {}
        for si, sg in enumerate(model.subgraphs):
            for ti, t in enumerate(sg.tensors):
                q = t.quantization
                if (t.type == TT.INT8 and t.shape is not None and len(t.shape) == 2 and q is not None
                        and q.scale is not None and len(q.scale) == int(t.shape[0]) and not (q.detailsType or 0)):
                    cand.setdefault(int(t.buffer), []).append((si, ti))
        by_sha = {}
        for bi in cand:
            b = model.buffers[bi]
            if b.offset is None or b.offset <= 1:
                continue
            by_sha.setdefault(hashlib.sha256(mm[begin + b.offset: begin + b.offset + b.size]).hexdigest(), []).append(bi)
        mm.close()
    plan = {}
    for sha, r in want.items():
        bis = by_sha.get(sha, [])
        if len(bis) != 1:
            raise SystemExit(f"{r['name']}: {len(bis)} buffers of SRC hash to its int8 bytes")
        bi = bis[0]
        z = np.load(os.path.join(a.qdir, sha + ".npz"))
        R, C = [int(x) for x in z["shape"]]
        assert [R, C] == r["shape"], r["name"]
        codes, scales = z["codes"], z["scales"]
        assert codes.dtype == np.uint8 and codes.size == R * C // 2, r["name"]
        assert scales.dtype == np.float16 and scales.shape == (R, C // BLOCK), r["name"]
        s32 = scales.astype(np.float32)
        assert np.all(np.isfinite(s32)) and np.all(s32 > 0), f"{r['name']}: zero / non-finite scale"
        b = model.buffers[bi]
        if b.size != R * C:
            raise SystemExit(f"{r['name']}: buffer {bi} holds {b.size} B, not {R * C}")
        for si, ti in cand[bi]:
            if [int(x) for x in model.subgraphs[si].tensors[ti].shape] != [R, C]:
                raise SystemExit(f"{r['name']}: a tensor on buffer {bi} has another shape")
        off_s = b.offset + (-(-(R * C // 2) // 64)) * 64
        if off_s + R * C // BLOCK * 2 > b.offset + b.size:
            raise SystemExit(f"{r['name']}: codes + scales do not fit in the old region")
        plan[bi] = {"name": r["name"], "group": r["group"], "where": cand[bi], "codes": codes, "scales": scales,
                    "R": R, "C": C, "off": int(b.offset), "old_size": int(b.size), "off_s": int(off_s)}
    before_q = {}
    for si, sg in enumerate(model.subgraphs):
        for ti, t in enumerate(sg.tensors):
            q = t.quantization
            d = q.details if q is not None and (q.detailsType or 0) == fb.QuantizationDetails.BlockwiseQuantization else None
            before_q[(si, ti)] = ((q.detailsType or 0) if q is not None else 0, d.scales if d is not None else None)
    for bi, e in plan.items():
        b = model.buffers[bi]
        b.size = e["R"] * e["C"] // 2
        sb = fb.BufferT()
        sb.offset, sb.size = e["off_s"], e["R"] * e["C"] // BLOCK * 2
        model.buffers.append(sb)
        e["scales_buffer"] = len(model.buffers) - 1
        for si, ti in e["where"]:
            sg = model.subgraphs[si]
            t = sg.tensors[ti]
            st = fb.TensorT()
            st.name = nm(t.name) + "_scales"
            st.type = TT.FLOAT16
            st.shape = [e["R"] * e["C"] // BLOCK]
            st.buffer = e["scales_buffer"]
            sg.tensors.append(st)
            t.type = TT.INT4
            qp = fb.QuantizationParametersT()
            qp.quantizedDimension = 0
            d = fb.BlockwiseQuantizationT()
            d.scales = len(sg.tensors) - 1
            d.zeroPoints = -1
            d.blockSize = BLOCK
            qp.detailsType = fb.QuantizationDetails.BlockwiseQuantization
            qp.details = d
            t.quantization = qp
    packed = G.pack_model(model)
    rep["structure_bytes"], rep["structure_sha256"] = len(packed), hashlib.sha256(packed).hexdigest()
    rep["data_start"] = data_start
    if len(packed) > data_start:
        raise SystemExit(f"the new structure ({len(packed)} B) does not fit before the weights ({data_start} B)")
    tmp = a.dst + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    clone(a.src, tmp)
    try:
        with open(tmp, "r+b") as f:
            f.seek(begin)
            f.write(packed)
            f.write(b"\0" * (data_start - len(packed)))
            for e in plan.values():
                f.seek(begin + e["off"])
                f.write(e["codes"].tobytes())
                f.seek(begin + e["off_s"])
                f.write(e["scales"].tobytes())
            f.flush()
            os.fsync(f.fileno())
        chk = {"size_same": os.path.getsize(tmp) == size,
               "head_same": file_sha256(a.src, 0, begin) == file_sha256(tmp, 0, begin),
               "tail_same": file_sha256(a.src, end) == file_sha256(tmp, end),
               "sections_same": sections(tmp) == secs}
        holes = [(e["off"], e["off"] + e["old_size"]) for e in plan.values()]
        chk["complement_same"] = (complement_sha(a.src, begin, data_start, end - begin, holes) ==
                                  complement_sha(tmp, begin, data_start, end - begin, holes))
        with open(tmp, "rb") as f, open(a.src, "rb") as fs:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            mms = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
            M = fb.Model.GetRootAsModel(mm, begin)
            S = fb.Model.GetRootAsModel(mms, begin)
            chk["data_start_same"] = G.external_region(M)[0] == data_start
            ok_b, bad_b = 0, []
            for i in range(S.BuffersLength()):
                if i in plan:
                    continue
                x, y = S.Buffers(i), M.Buffers(i)
                if x.Offset() > 1:
                    good = y.Offset() == x.Offset() and y.Size() == x.Size()
                else:
                    good = x.DataLength() == y.DataLength() and (x.DataLength() == 0 or
                                                                 bytes(x.DataAsNumpy()) == bytes(y.DataAsNumpy()))
                ok_b += good
                if not good:
                    bad_b.append(i)
            chk["buffers_same"], chk["buffers_differ"] = ok_b, bad_b[:20]
            conv = {(si, ti): bi for bi, e in plan.items() for si, ti in e["where"]}
            rb_ok, rb_bad, other_ok, other_bad = 0, [], 0, []
            for si in range(M.SubgraphsLength()):
                sg = M.Subgraphs(si)
                for ti in range(S.Subgraphs(si).TensorsLength()):
                    t = sg.Tensors(ti)
                    q = t.Quantization()
                    kind = q.DetailsType() if q is not None else 0
                    d = None
                    if kind == fb.QuantizationDetails.BlockwiseQuantization:
                        d = fb.BlockwiseQuantization()
                        d.Init(q.Details().Bytes, q.Details().Pos)
                    if (si, ti) not in conv:
                        good = (kind, d.Scales() if d is not None else None) == before_q[(si, ti)]
                        other_ok += good
                        if not good:
                            other_bad.append((si, ti))
                        continue
                    e = plan[conv[(si, ti)]]
                    fine = d is not None
                    if fine:
                        st = sg.Tensors(d.Scales())
                        wb, sbuf = M.Buffers(t.Buffer()), M.Buffers(st.Buffer())
                        fine = (t.Type() == TT.INT4 and list(t.ShapeAsNumpy()) == [e["R"], e["C"]]
                                and st.Type() == TT.FLOAT16 and nm(st.Name()) == nm(t.Name()) + "_scales"
                                and list(st.ShapeAsNumpy()) == [e["R"] * e["C"] // BLOCK] and d.BlockSize() == BLOCK
                                and d.ZeroPoints() == -1 and q.QuantizedDimension() == 0 and q.ScaleLength() == 0
                                and wb.Offset() == e["off"] and wb.Size() == e["R"] * e["C"] // 2
                                and sbuf.Offset() == e["off_s"] and sbuf.Size() == e["R"] * e["C"] // BLOCK * 2)
                        if fine:
                            fine = (mm[begin + wb.Offset(): begin + wb.Offset() + wb.Size()] == e["codes"].tobytes()
                                    and mm[begin + sbuf.Offset(): begin + sbuf.Offset() + sbuf.Size()]
                                    == e["scales"].tobytes())
                    rb_ok += fine
                    if not fine:
                        rb_bad.append((si, ti, e["name"]))
            mm.close()
            mms.close()
        want_rb = len(conv)
        chk.update({"readback_ok": rb_ok, "readback_expected": want_rb, "readback_bad": rb_bad[:20],
                    "other_tensors_same": other_ok, "other_tensors_differ": other_bad[:20]})
        rep["asserts"] = chk
        bad = [k for k in ("size_same", "head_same", "tail_same", "sections_same", "complement_same",
                           "data_start_same") if not chk[k]]
        if bad_b:
            bad.append("buffers")
        if rb_ok != want_rb or rb_bad:
            bad.append("readback")
        if other_bad:
            bad.append("other_tensors")
        if bad:
            raise RuntimeError(f"asserts failed: {bad}")
        rep["dst_sha256"] = file_sha256(tmp)
        os.replace(tmp, a.dst)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    rep["converted"] = sorted([e["name"] for e in plan.values()])
    rep["by_group"] = {g: sum(1 for e in plan.values() if e["group"] == g) for g in sorted(groups)}
    rep["seconds"] = round(time.time() - t0, 1)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1, default=str)
    print(f"wrote {a.dst} sha256 {rep['dst_sha256']}; structure {len(packed)} B of {data_start}; {len(plan)} FCs "
          f"{rep['by_group']} in {want_rb} tensor slots; {rep['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
