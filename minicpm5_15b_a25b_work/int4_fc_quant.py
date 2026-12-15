#!/usr/bin/env python3
"""int4_fc_quant.py AUTHOR.litertlm SRC_DIR QDIR [--groups attn,lm_head,shared,dense0]: the CPU half of the int4 FC
files of MiniCPM5-15B-A2.5B (build.sh's int4 step; CPU only).

1. Reads every FULLY_CONNECTED weight of the author's decode signature that is INT8 per channel (the author's file names
   them arith.constantN, so names say nothing): its bytes (sha256), shape and per-channel scales.
2. Matches each to the bf16 tensor of the checkpoint (SRC_DIR = openbmb/MiniCPM5-15B-A2.5B, safetensors) of the same
   shape whose values the int8 weight reproduces best: relative error ||q*s - w|| / ||w||, first on 16 rows of every
   candidate, then on the whole tensor for the best one. A match is taken only when the whole-tensor error is below
   0.05 and the second-best candidate's 16-row error is at least 5 times larger (otherwise the step stops: a row order
   or a fused layout would need its own reading).
3. Quantizes the matched tensors of the chosen groups from bf16 to symmetric int4 in blocks of 32 along the input, one
   fp16 scale a block, by the rule of ../qwen3_30b_a3b_work/int4_attention.py ("s32r": per block the clip ratio 1.0 ... 0.5 with the least squared error, 3 least-squares refits, fp16 scale floored
   at 2^-14, codes from that fp16 scale). QDIR/<int8 sha256>.npz = codes (uint8, low nibble first), scales (fp16
   [R, C/32]), shape; QDIR/map.json = one row per author FC: group, checkpoint name, int8 sha256, shape, the int8
   form's error and the int4 form's error against bf16.
int4_fc_write.py finds each FC of a file made from the author's (build.sh's step-6 file) by the sha256 of its int8 bytes.
Needs numpy, ai_edge_litert (the TFLite schema) and litert_lm_builder (the container header).
"""
import argparse, hashlib, json, mmap, os, struct, sys, time

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder import litertlm_core, litertlm_header_schema_py_generated as hs

BLOCK = 32
FLOOR = np.float32(2.0 ** -14)
OPS = {v: k for k, v in vars(fb.BuiltinOperator).items() if not k.startswith("_")}
TT = fb.TensorType


def tflite_sections(data):
    root = hs.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
    d = root.SectionMetadata()
    out = []
    for i in range(d.ObjectsLength()):
        o = d.Objects(i)
        if litertlm_core.any_section_data_type_to_string(o.DataType()) == "TFLiteModel":
            out.append((o.BeginOffset(), o.EndOffset()))
    return out


def author_fcs(path):
    """-> section begin, [{buffer, shape, scales, zero_points, sha256, offset}] of the decode signature's int8 FCs."""
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    assert mm[:8] == litertlm_core.HEADER_MAGIC_BYTES, "not a .litertlm"
    begin = tflite_sections(mm)[0][0]  # the prefill / decode model is the first TFLite section
    m = fb.Model.GetRootAs(mm, begin)
    g = None
    for i in range(m.SignatureDefsLength()):
        sd = m.SignatureDefs(i)
        if sd.SignatureKey().decode() == "decode":
            g = m.Subgraphs(sd.SubgraphIndex())
    assert g is not None, "no decode signature"
    seen, out = set(), []
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        oc = m.OperatorCodes(op.OpcodeIndex())
        if OPS.get(max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())) != "FULLY_CONNECTED":
            continue
        t = g.Tensors(op.Inputs(1))
        if t.Type() != TT.INT8 or t.Buffer() in seen:
            continue
        q = t.Quantization()
        if q is None or q.DetailsType() or q.ScaleLength() != t.Shape(0):
            continue
        seen.add(t.Buffer())
        b = m.Buffers(t.Buffer())
        R, C = t.Shape(0), t.Shape(1)
        assert b.Offset() > 1 and b.Size() == R * C, (t.Buffer(), b.Offset(), b.Size())
        raw = mm[begin + b.Offset(): begin + b.Offset() + b.Size()]
        out.append({"buffer": t.Buffer(), "shape": [R, C], "scales": q.ScaleAsNumpy().astype(np.float32),
                    "zero_points": q.ZeroPointAsNumpy() if q.ZeroPointLength() else None,
                    "sha256": hashlib.sha256(raw).hexdigest(), "offset": begin + b.Offset()})
    return mm, out


class Checkpoint:
    def __init__(self, src):
        self.src = src
        self.map = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
        self.heads = {}

    def entry(self, name):
        shard = self.map[name]
        if shard not in self.heads:
            with open(os.path.join(self.src, shard), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.heads[shard] = (8 + n, json.loads(f.read(n)))
        base, head = self.heads[shard]
        return shard, base, head[name]

    def shape(self, name):
        return self.entry(name)[2]["shape"]

    def rows(self, name, r0=0, r1=None):
        """float32 rows [r0, r1) of a bf16 tensor."""
        shard, base, e = self.entry(name)
        assert e["dtype"] == "BF16", (name, e["dtype"])
        R, C = e["shape"]
        r1 = R if r1 is None else r1
        a = e["data_offsets"][0]
        mmw = np.memmap(os.path.join(self.src, shard), dtype="<u2", mode="r", offset=base + a, shape=(R, C))
        u = np.asarray(mmw[r0:r1]).astype(np.uint32) << 16
        return u.view(np.float32)


def group_of(name):
    if name == "lm_head.weight":
        return "lm_head"
    if ".self_attn." in name:
        return "attn"
    if ".mlp.shared_experts." in name:
        return "shared"
    if name.startswith("model.layers.0.mlp.") and name.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
        return "dense0"
    if name.endswith(".mlp.gate.weight"):
        return "router"
    return None


def quant_rows(W):
    """float32 [R, C] -> (codes int8 [R, C], scales fp16 [R, C / 32]); ../qwen3_30b_a3b_work/int4_attention.py's rule (s32r)."""
    R, C = W.shape
    wb = W.reshape(R, C // BLOCK, BLOCK).astype(np.float32)
    bound = np.maximum(np.abs(wb).max(axis=2, keepdims=True), np.float32(1e-9))
    best_err = np.full(bound.shape, np.inf, dtype=np.float32)
    best_scale = np.zeros_like(bound)
    for c in [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]:
        scale = np.maximum(bound * np.float32(c) / np.float32(7.0), FLOOR)
        q = np.clip(np.rint(wb / scale), -8, 7)
        err = ((wb - q * scale) ** 2).sum(axis=2, keepdims=True)
        take = err < best_err
        best_err = np.where(take, err, best_err)
        best_scale = np.where(take, scale, best_scale)
    scale = best_scale
    q = np.clip(np.rint(wb / scale), -8, 7)
    for _ in range(3):
        num = (wb * q).sum(axis=2, keepdims=True)
        den = (q * q).sum(axis=2, keepdims=True)
        scale = np.where(den > 0, num / np.where(den > 0, den, 1), scale)
        scale = np.maximum(scale, FLOOR).astype(np.float32)
        q = np.clip(np.rint(wb / scale), -8, 7)
    s16 = np.maximum(scale[..., 0], FLOOR).astype(np.float16)
    assert np.all(np.isfinite(s16)) and np.all(s16 > 0)
    q = np.clip(np.rint(wb / s16.astype(np.float32)[..., None]), -8, 7).astype(np.int8)
    return q.reshape(R, C), s16


def pack4(q):
    u = q.reshape(-1).view(np.uint8) & np.uint8(0x0F)
    return (u[0::2] | (u[1::2] << np.uint8(4))).astype(np.uint8)


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("author")
    ap.add_argument("src")
    ap.add_argument("qdir")
    ap.add_argument("--groups", default="attn,lm_head,shared,dense0")
    a = ap.parse_args()
    groups = set(a.groups.split(","))
    os.makedirs(a.qdir, exist_ok=True)
    t0 = time.time()
    mm, fcs = author_fcs(a.author)
    print(f"{len(fcs)} int8 per-channel FC weights in the decode signature", flush=True)
    ck = Checkpoint(a.src)
    cands = {}
    for n in ck.map:
        if group_of(n) and len(ck.shape(n)) == 2:
            cands.setdefault(tuple(ck.shape(n)), []).append(n)
    probe = {}  # name -> its first 16 rows
    rows = []
    used = set()
    for fc in fcs:
        R, C = fc["shape"]
        q8 = np.frombuffer(mm[fc["offset"]: fc["offset"] + R * C], dtype=np.int8).reshape(R, C)
        zp = fc["zero_points"]
        assert zp is None or not np.any(zp), "non-zero int8 zero points"
        deq16 = q8[:16].astype(np.float32) * fc["scales"][:16, None]
        errs = []
        for n in cands.get((R, C), []):
            if n not in probe:
                probe[n] = ck.rows(n, 0, 16)
            errs.append((rel(deq16, probe[n]), n))
        errs.sort()
        if not errs:
            raise SystemExit(f"buffer {fc['buffer']} {R}x{C}: no checkpoint tensor of that shape")
        best = errs[0][1]
        second = errs[1][0] if len(errs) > 1 else float("inf")
        w = ck.rows(best)
        e8 = rel(q8.astype(np.float32) * fc["scales"][:, None], w)
        row = {"buffer": fc["buffer"], "shape": [R, C], "sha256": fc["sha256"], "name": best, "group": group_of(best),
               "int8_rel_err": round(e8, 6), "probe_err": round(errs[0][0], 6), "second_probe_err": round(second, 6)}
        if e8 >= 0.05 or second < 5 * errs[0][0] or best in used:
            print(json.dumps(row), flush=True)
            raise SystemExit(f"buffer {fc['buffer']}: no clear match (a row order or a fused layout?)")
        used.add(best)
        if row["group"] in groups:
            out = os.path.join(a.qdir, fc["sha256"] + ".npz")
            q, s16 = quant_rows(w)
            e4 = rel(q.astype(np.float32).reshape(R, C // BLOCK, BLOCK) * s16.astype(np.float32)[..., None],
                     w.reshape(R, C // BLOCK, BLOCK))
            packed = pack4(q)
            np.savez(out + ".tmp.npz", codes=packed, scales=s16, shape=np.array([R, C], np.int64))
            os.replace(out + ".tmp.npz", out)
            row.update({"int4_rel_err": round(e4, 6), "codes_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
                        "scales_sha256": hashlib.sha256(s16.tobytes()).hexdigest()})
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k not in ("sha256", "codes_sha256", "scales_sha256")}), flush=True)
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    summary = {g: {"n": len(v), "int8_rel_err_max": max(x["int8_rel_err"] for x in v),
                   "int4_rel_err_max": max((x.get("int4_rel_err", 0) for x in v), default=None),
                   "quantized": sum(1 for x in v if "int4_rel_err" in x)} for g, v in by.items()}
    json.dump({"author": os.path.abspath(a.author), "src": os.path.abspath(a.src), "groups": sorted(groups),
               "rule": "int4 symmetric, block 32 along the input, fp16 scales, s32r", "summary": summary, "fcs": rows,
               "seconds": round(time.time() - t0, 1)}, open(os.path.join(a.qdir, "map.json"), "w"), indent=1)
    print("SUMMARY " + json.dumps(summary), flush=True)
    print(f"INT4_QUANT_DONE {len(rows)} FCs matched, {sum(1 for r in rows if 'int4_rel_err' in r)} quantized, "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
