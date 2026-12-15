#!/usr/bin/env python3
"""rope_composite.py SRC.litertlm DST.litertlm --theta 5000000 [--report R.json] [--dry]: MiniCPM5-15B-A2.5B's rotary
chains as the `odml.rope` composite of LiteRT's GPU backend. graph_forms.py runs this pass (`--kinds rope`).

In every prefill / decode signature of SRC (the author's graph after the KV-cache steps of build.sh), each layer rotates q and k
with the same seven ops, HF's rotate-half form:
    a = MUL(x, cos); s1 = SLICE(x, first half); s2 = SLICE(x, second half); n = MUL(s2, -1); c = CONCAT(n, s1, last axis)
    b = MUL(c, sin); y = ADD(a, b)
with cos / sin computed once per signature from the position input (RESHAPE, CAST, [RESHAPE], MUL by the inverse
frequencies, CONCAT, COS, SIN). Each such chain becomes one STABLEHLO_COMPOSITE `odml.rope` with inputs (x, position),
output y and attributes {min_timescale 1.0, max_timescale THETA, proportion 1.0} - the form litert_torch's
export_hf/experimental/composites/rope.py writes ("MLDrift's existing 2-input/1-output SplitRoPEConcat format"). Its
decomposition subgraph is the old ops copied: the cos / sin ops from the position input, then the seven ops; so a
backend that runs the decomposition computes exactly what SRC computes. The cos / sin ops left without a reader are
removed. Checks before writing: the inverse frequencies in the graph equal 1 / THETA^(2i/d) in float32 (so the
composite's own table means the same), the halves, the -1 and the concat axis; topological order after the rewrite.
DST = `cp -c SRC` + the new structure over [section begin, begin + data_start); the weights are not touched. Asserts
read back before DST is renamed into place: size, bytes before the section and after data_start equal (one pass), the
section table, every old buffer at the same offset / size / inline bytes, the composite count per signature.
Needs numpy, flatbuffers, ai_edge_litert, litert_lm_builder and ../tools/gpu_graph/gpu_graph_retrofit.py (loaded by path,
unchanged).
"""
import argparse, collections, copy, hashlib, importlib.util, json, mmap, os, subprocess, sys, time

import numpy as np

RETRO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "gpu_graph", "gpu_graph_retrofit.py")
spec = importlib.util.spec_from_file_location("gpu_graph_retrofit_public", RETRO)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
fb, TT, OP = G.fb, G.TT, G.OP
NP = {TT.FLOAT32: np.float32, TT.INT32: np.int32, TT.INT64: np.int64, TT.FLOAT16: np.float16}


class NoMatch(Exception):
    pass


def need(c, why):
    if not c:
        raise NoMatch(why)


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


class V:
    """Producer / consumer maps and constant reads over one SubGraphT."""

    def __init__(self, model, sg, path, begin):
        self.model, self.sg, self.path, self.begin = model, sg, path, begin
        self.code = {i: max(c.builtinCode, c.deprecatedBuiltinCode) for i, c in enumerate(model.operatorCodes)}
        self.refresh()

    def refresh(self):
        self.prod, self.cons = {}, collections.defaultdict(list)
        for oi, op in enumerate(self.sg.operators):
            for t in op.outputs:
                self.prod[t] = oi
            for t in op.inputs:
                if t >= 0:
                    self.cons[t].append(oi)

    def opc(self, oi):
        return self.code[self.sg.operators[oi].opcodeIndex]

    def shape(self, t):
        return [int(x) for x in self.sg.tensors[t].shape]

    def is_const(self, t):
        return G.is_const(self.model, self.sg, t)

    def const(self, t):
        x = self.sg.tensors[t]
        b = self.model.buffers[x.buffer]
        if b.data is not None and len(b.data):
            raw = bytes(b.data)
        else:
            with open(self.path, "rb") as f:
                f.seek(self.begin + b.offset)
                raw = f.read(b.size)
        return np.frombuffer(raw, dtype=NP[x.type]).reshape(self.shape(t) or [1])

    def only(self, t, code, why):
        cs = self.cons[t]
        need(len(cs) == 1 and self.opc(cs[0]) == code, f"{why}: readers {[(c, self.opc(c)) for c in cs]}")
        return cs[0]


def match_chain(v, add_oi, hd_expect):
    """y = ADD(MUL(x, cos), MUL(CONCAT(MUL(SLICE2(x), -1), SLICE1(x)), sin)) -> dict, or NoMatch."""
    sg = v.sg
    A = sg.operators[add_oi]
    need(len(A.inputs) == 2, "add inputs")
    ins = [v.prod.get(t) for t in A.inputs]
    need(all(p is not None and v.opc(p) == OP.MUL for p in ins), "add of two MULs")
    m_cos = m_sin = None
    for p in ins:
        mi = sg.operators[p].inputs
        pr = [v.prod.get(t) for t in mi]
        if any(q is not None and v.opc(q) == OP.CONCATENATION for q in pr):
            m_sin = p
        else:
            m_cos = p
    need(m_cos is not None and m_sin is not None, "cos and sin MULs")
    # sin MUL: (concat, sin)
    si = sg.operators[m_sin].inputs
    cat_t = next(t for t in si if v.prod.get(t) is not None and v.opc(v.prod[t]) == OP.CONCATENATION)
    sin_t = next(t for t in si if t != cat_t)
    need(v.prod.get(sin_t) is not None and v.opc(v.prod[sin_t]) == OP.SIN, "sin")
    cat = v.prod[cat_t]
    C = sg.operators[cat]
    need(len(C.inputs) == 2, "concat of two")
    x_rank = len(v.shape(cat_t))
    ax = C.builtinOptions.axis
    need(ax in (-1, x_rank - 1), f"concat axis {ax}")
    n_t, s1_t = C.inputs
    neg = v.prod.get(n_t)
    need(neg is not None and v.opc(neg) == OP.MUL, "negation MUL")
    NI = sg.operators[neg].inputs
    c_t = next((t for t in NI if v.is_const(t)), None)
    need(c_t is not None and v.const(c_t).size == 1 and float(v.const(c_t).reshape(-1)[0]) == -1.0, "times -1")
    s2_t = next(t for t in NI if t != c_t)
    s1, s2 = v.prod.get(s1_t), v.prod.get(s2_t)
    need(s1 is not None and s2 is not None and v.opc(s1) == OP.SLICE and v.opc(s2) == OP.SLICE, "two SLICEs")
    x = sg.operators[s1].inputs[0]
    need(sg.operators[s2].inputs[0] == x, "slices of one x")
    shp = v.shape(x)
    hd = shp[-1]
    need(hd == hd_expect, f"head dim {hd}")
    b1, z1 = v.const(sg.operators[s1].inputs[1]).reshape(-1), v.const(sg.operators[s1].inputs[2]).reshape(-1)
    b2, z2 = v.const(sg.operators[s2].inputs[1]).reshape(-1), v.const(sg.operators[s2].inputs[2]).reshape(-1)
    need(list(b1[:-1]) == [0] * (len(b1) - 1) and b1[-1] == 0 and z1[-1] == hd // 2, f"first half {b1} {z1}")
    need(list(b2[:-1]) == [0] * (len(b2) - 1) and b2[-1] == hd // 2 and z2[-1] == hd // 2, f"second half {b2} {z2}")
    need(all(int(z) in (-1, d) for z, d in zip(z1[:-1], shp[:-1])) and all(int(z) in (-1, d) for z, d in zip(z2[:-1], shp[:-1])),
         "slices keep the leading dims")
    ci = sg.operators[m_cos].inputs
    need(x in ci, "cos MUL reads x")
    cos_t = next(t for t in ci if t != x)
    need(v.prod.get(cos_t) is not None and v.opc(v.prod[cos_t]) == OP.COS, "cos")
    for t, why in ((s1_t, "s1"), (s2_t, "s2"), (n_t, "neg"), (cat_t, "cat"), (sg.operators[m_cos].outputs[0], "a"),
                   (sg.operators[m_sin].outputs[0], "b")):
        need(len(v.cons[t]) == 1, f"{why} read elsewhere")
    return {"x": x, "y": A.outputs[0], "cos": cos_t, "sin": sin_t,
            "ops": [m_cos, s1, s2, neg, cat, m_sin, add_oi], "shape": shp}


def ancestors(v, tensors, stop):
    """Ops that produce `tensors` back to the `stop` tensor (exclusive) and constants, in graph order."""
    seen, todo = set(), list(tensors)
    while todo:
        t = todo.pop()
        p = v.prod.get(t)
        if p is None or p in seen:
            continue
        seen.add(p)
        for u in v.sg.operators[p].inputs:
            if u >= 0 and u != stop and not v.is_const(u):
                todo.append(u)
    return sorted(seen)


def decomposition(v, m, pos, cs_ops, name):
    sg = v.sg
    d = fb.SubGraphT()
    d.tensors, d.operators, d.name = [], [], name
    tmap = {}

    def copy_t(t, const=False):
        src = sg.tensors[t]
        nt = fb.TensorT()
        nt.name = f"{name}/t{len(d.tensors)}"
        nt.type = src.type
        shp = [int(x) for x in src.shape]
        nt.shape = shp
        nt.shapeSignature = [int(x) for x in src.shapeSignature] if src.shapeSignature is not None else list(shp)
        nt.buffer = src.buffer if const else 0
        nt.hasRank = True
        nt.quantization = copy.deepcopy(src.quantization) if src.quantization is not None else fb.QuantizationParametersT()
        d.tensors.append(nt)
        return len(d.tensors) - 1

    tmap[m["x"]] = copy_t(m["x"])
    tmap[pos] = copy_t(pos)
    d.inputs = [tmap[m["x"]], tmap[pos]]
    for oi in list(cs_ops) + m["ops"]:
        op = sg.operators[oi]
        nop = copy.deepcopy(op)
        ni = []
        for t in op.inputs:
            if t < 0:
                ni.append(t)
                continue
            if t not in tmap:
                need(v.is_const(t), f"{name}: tensor {t} is neither in the chain nor a constant")
                tmap[t] = copy_t(t, const=True)
            ni.append(tmap[t])
        no = []
        for t in op.outputs:
            tmap[t] = copy_t(t)
            no.append(tmap[t])
        nop.inputs, nop.outputs = ni, no
        d.operators.append(nop)
    d.outputs = [tmap[m["y"]]]
    return d


def remove_dead(v, outputs, candidates):
    """Remove the ops of `candidates` (OperatorT objects: the cos / sin ops) whose outputs nothing reads any more."""
    removed = collections.Counter()
    cand = {id(op) for op in candidates}
    while True:
        dead = [oi for oi, op in enumerate(v.sg.operators) if id(op) in cand and
                all(len(v.cons[t]) == 0 and t not in outputs for t in op.outputs)]
        if not dead:
            return removed
        for oi in dead:
            removed[v.opc(oi)] += 1
        keep = set(range(len(v.sg.operators))) - set(dead)
        v.sg.operators = [op for oi, op in enumerate(v.sg.operators) if oi in keep]
        v.refresh()


def rewrite(model, path, begin, theta, hd):
    comp_code = G.opcode_index(model, OP.STABLEHLO_COMPOSITE)
    template = next((op for sg in model.subgraphs for op in sg.operators if op.opcodeIndex == comp_code), None)
    if template is None:
        raise SystemExit("no STABLEHLO_COMPOSITE op to copy")
    inv_expect = (1.0 / (np.float64(theta) ** (np.arange(0, hd, 2, dtype=np.float64) / hd))).astype(np.float32)
    rep = {"signatures": {}, "theta": theta, "head_dim": hd}
    attrs = {"min_timescale": 1.0, "max_timescale": float(theta), "proportion": 1.0}
    for sd in model.signatureDefs:
        key = G.name_of(sd.signatureKey)
        if not (key.startswith("prefill") or key == "decode"):
            continue
        sg = model.subgraphs[sd.subgraphIndex]
        v = V(model, sg, path, begin)
        pos = next((tm.tensorIndex for tm in sd.inputs if G.name_of(tm.name) == "input_pos"), None)
        if pos is None:
            raise SystemExit(f"{key}: no input_pos")
        chains, skipped = [], []
        for oi, op in enumerate(sg.operators):
            if v.opc(oi) != OP.ADD:
                continue
            try:
                chains.append(match_chain(v, oi, hd))
            except NoMatch as e:
                if "add of two MULs" not in str(e) and "cos and sin" not in str(e):
                    skipped.append(f"ADD {oi}: {e}")
            except StopIteration:
                pass
        if not chains:
            raise SystemExit(f"{key}: no rotary chain found ({skipped[:3]})")
        cs = {(m["cos"], m["sin"]) for m in chains}
        if len(cs) != 1:
            raise SystemExit(f"{key}: {len(cs)} cos / sin pairs")
        cos_t, sin_t = cs.pop()
        cs_ops = ancestors(v, [cos_t, sin_t], pos)
        cs_objs = [sg.operators[oi] for oi in cs_ops]
        mul_inv = [oi for oi in cs_ops if v.opc(oi) == OP.MUL]
        if len(mul_inv) != 1:
            raise SystemExit(f"{key}: {len(mul_inv)} MULs in the cos / sin ops")
        inv_t = next(t for t in sg.operators[mul_inv[0]].inputs if v.is_const(t))
        inv = v.const(inv_t).reshape(-1).astype(np.float32)
        if inv.shape != inv_expect.shape:
            raise SystemExit(f"{key}: inverse frequency table {inv.shape}, expected {inv_expect.shape}")
        inv_rel = float(np.max(np.abs(inv - inv_expect) / inv_expect))
        if inv_rel > 1e-6:  # the exporter's float32 table is within one ulp of 1/theta^(2i/d) (max rel 1.19e-7 on this model)
            raise SystemExit(f"{key}: inverse frequencies differ from 1/theta^(2i/d): max rel {inv_rel}")
        reached = {t for oi in cs_ops for t in sg.operators[oi].inputs}
        if pos not in reached:
            raise SystemExit(f"{key}: the cos / sin ops do not start at input_pos")
        # ML Drift's rope parser takes the position as rank 2, 3 or 4 (rank 2 [1, T]: the sequence on C, like HF's
        # position_ids) and refuses input_pos' rank 1 [T] ("Unsupported pos tensor rank"), which would leave the
        # composite off the GPU and the engine not fully delegated (12-08 14:5x, rope_parser.cc). So one RESHAPE
        # [T] -> [1, T] per signature feeds every rope composite; the decomposition takes [1, T] and its first op
        # (the exporter's RESHAPE to [1, 1, T] by a constant shape) reads it unchanged.
        T = [int(x) for x in sg.tensors[pos].shape]
        need(len(T) == 1, f"{key}: input_pos shape {T}, expected rank 1")
        T = T[0]
        first = [oi for oi in cs_ops if pos in sg.operators[oi].inputs]
        need(len(first) == 1 and v.opc(first[0]) == OP.RESHAPE, f"{key}: input_pos is read by {first}, not one RESHAPE")
        pos_shape = G.add_tensor(model, sg, f"{key}_rope_position_ids_shape", TT.INT32, [2], np.array([1, T], np.int32))
        pos2 = G.add_tensor(model, sg, f"{key}_rope_position_ids", TT.INT32, [1, T])
        pos_op = G.make_op(model, OP.RESHAPE, [pos, pos_shape], [pos2])
        decomp = {}
        replace, remove = {}, set()
        for m in chains:
            sk = tuple(m["shape"])
            if sk not in decomp:
                d = decomposition(v, m, pos, cs_ops, f"minicpm5.odml.rope.impl_{key}_{'x'.join(map(str, sk))}")
                d.tensors[d.inputs[1]].shape = [1, T]
                d.tensors[d.inputs[1]].shapeSignature = [1, T]
                model.subgraphs.append(d)
                decomp[sk] = len(model.subgraphs) - 1
            replace[m["ops"][-1]] = G.composite_op(model, template, "odml.rope", decomp[sk], attrs, [m["x"], pos2], [m["y"]])
            remove.update(m["ops"][:-1])
        n0 = len(sg.operators)
        sg.operators = [pos_op] + [replace.get(oi, op) for oi, op in enumerate(sg.operators) if oi not in remove]
        v.refresh()
        outs = set(int(t) for t in sg.outputs)
        dead = remove_dead(v, outs, cs_objs)
        ok, bad = G.check_topo(model, sg)
        if not ok:
            raise SystemExit(f"{key}: not topologically ordered at {bad}")
        n_comp = sum(1 for oi in range(len(sg.operators)) if v.opc(oi) == OP.STABLEHLO_COMPOSITE and
                     G.name_of(sg.operators[oi].builtinOptions2.name) == "odml.rope")
        rep["signatures"][key] = {"chains": len(chains), "rope_composites": n_comp, "ops_before": n0, "inv_freq_max_rel": inv_rel,
                                  "ops_after": len(sg.operators), "dead_removed": {str(k): c for k, c in dead.items()},
                                  "decompositions": {"x".join(map(str, k)): i for k, i in decomp.items()},
                                  "skipped": skipped[:10]}
        print(f"{key}: {len(chains)} rotary chains -> odml.rope; ops {n0} -> {len(sg.operators)}; dead removed "
              f"{dict(dead)}", flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--report")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if not a.dry and os.path.exists(a.dst):
        raise SystemExit(f"{a.dst} exists")
    secs = sections(a.src)
    begin, end = [s for s in secs if s[0] == "TFLiteModel"][0][1:]
    size = os.path.getsize(a.src)
    with open(a.src, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        M = fb.Model.GetRootAsModel(mm, begin)
        data_start, _ = G.external_region(M)
        model = fb.ModelT.InitFromPackedBuf(bytearray(mm[begin: begin + data_start]), 0)
        mm.close()
    for b in model.buffers:
        if b.data is not None:
            b.data = np.array(b.data, dtype=np.uint8)
    for sg in model.subgraphs:
        sg.inputs = [int(x) for x in sg.inputs] if sg.inputs is not None else []
        sg.outputs = [int(x) for x in sg.outputs] if sg.outputs is not None else []
        for op in sg.operators or []:
            op.inputs = [int(x) for x in op.inputs] if op.inputs is not None else []
            op.outputs = [int(x) for x in op.outputs] if op.outputs is not None else []
    n_buf0 = len(model.buffers)
    old_bufs = [(b.offset, b.size, bytes(b.data) if b.data is not None else b"") for b in model.buffers]
    rep = {"src": a.src, "dst": a.dst, "data_start": data_start}
    rep.update(rewrite(model, a.src, begin, a.theta, a.head_dim))
    if len(model.buffers) != n_buf0 + len(rep["signatures"]):  # one inline [1, T] shape per signature
        raise SystemExit(f"the rewrite added {len(model.buffers) - n_buf0} buffers, expected {len(rep['signatures'])}")
    packed = G.pack_model(model)
    rep["structure_bytes"] = len(packed)
    if len(packed) > data_start:
        raise SystemExit(f"the new structure ({len(packed)} B) does not fit before the weights ({data_start} B)")
    if a.dry:
        print(f"dry: structure {len(packed)} B of {data_start}")
        if a.report:
            json.dump(rep, open(a.report, "w"), indent=1, default=str)
        return 0
    rep["src_sha256"] = file_sha256(a.src)
    tmp = a.dst + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    subprocess.run(["cp", "-c", a.src, tmp] if sys.platform == "darwin" else ["cp", "--reflink=auto", a.src, tmp], check=True)
    try:
        with open(tmp, "r+b") as f:
            f.seek(begin)
            f.write(packed)
            f.write(b"\0" * (data_start - len(packed)))
            f.flush()
            os.fsync(f.fileno())
        chk = {"size_same": os.path.getsize(tmp) == size,
               "head_same": file_sha256(a.src, 0, begin) == file_sha256(tmp, 0, begin),
               "weights_and_tail_same": file_sha256(a.src, begin + data_start) == file_sha256(tmp, begin + data_start),
               "sections_same": sections(tmp) == secs}
        with open(tmp, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            M = fb.Model.GetRootAsModel(mm, begin)
            chk["data_start_same"] = G.external_region(M)[0] == data_start
            bad = []
            for i, (off, sz, data) in enumerate(old_bufs):
                y = M.Buffers(i)
                if (off or 0) > 1:
                    good = y.Offset() == off and y.Size() == sz
                else:
                    good = (bytes(y.DataAsNumpy()) if y.DataLength() else b"") == data
                if not good:
                    bad.append(i)
            chk["buffers_differ"] = bad[:20]
            names = {}
            for j in range(M.SignatureDefsLength()):
                sd = M.SignatureDefs(j)
                g = M.Subgraphs(sd.SubgraphIndex())
                n = 0
                for k in range(g.OperatorsLength()):
                    op = g.Operators(k)
                    if op.BuiltinOptions2Type() == fb.BuiltinOptions2.StableHLOCompositeOptions:
                        o = fb.StableHLOCompositeOptions()
                        o.Init(op.BuiltinOptions2().Bytes, op.BuiltinOptions2().Pos)
                        n += o.Name() == b"odml.rope"
                names[sd.SignatureKey().decode()] = n
            mm.close()
        chk["rope_composites_read_back"] = names
        want = {k: s["rope_composites"] for k, s in rep["signatures"].items()}
        rep["asserts"] = chk
        fails = [k for k in ("size_same", "head_same", "weights_and_tail_same", "sections_same", "data_start_same") if not chk[k]]
        if bad:
            fails.append("buffers")
        if any(names.get(k) != n for k, n in want.items()):
            fails.append("composites")
        if fails:
            raise RuntimeError(f"asserts failed: {fails}")
        rep["dst_sha256"] = file_sha256(tmp)
        os.replace(tmp, a.dst)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    rep["seconds"] = round(time.time() - t0, 1)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1, default=str)
    print(f"wrote {a.dst} sha256 {rep['dst_sha256']}; structure {len(packed)} B of {data_start}; {rep['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
