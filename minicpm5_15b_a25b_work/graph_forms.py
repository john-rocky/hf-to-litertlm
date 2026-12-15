#!/usr/bin/env python3
"""graph_forms.py SRC.litertlm DST.litertlm --kinds rope,sdpa --theta 5000000 [--report R.json] [--dry]: graph passes
on MiniCPM5-15B-A2.5B's graph after the KV-cache steps of build.sh. Structure only: the weights are SRC's bytes.

  rope  each layer's rotate-half chains of q and k -> the GPU backend's `odml.rope` (rope_composite.py's pass).
  sdpa  each layer's attention core as the KV-composite retrofit wrote it (q scaled by a MUL first, then RESHAPE q,
        odml.runtime_bmm(q, K), RESHAPE [KV, G, T, C], ADD mask, RESHAPE, SOFTMAX, odml.runtime_bmm(p, V) (is_src),
        RESHAPE) -> `odml.sdpa_transposed`(q scaled, K, V, mask, param_tensor) {k_ts_idx 2, v_ts_idx 3, is_causal true,
        from_cache_update true} - the attributes ../qwen3_30b_a3b_work/decode_rewrite.py writes for Qwen3-30B-A3B.
        The kernel takes q pre-scaled; here the MUL before the core does that and stays. The composite
        gives [1, H, T, hd]; where the old last RESHAPE gave [1, T, H*hd] (decode, T = 1: the same element order), that
        RESHAPE stays and reads the composite. Decomposition: the old chain with the two runtime_bmm composites replaced
        by their decompositions' BATCH_MATMUL (as decode_rewrite.py does), ending in [1, H, T, hd].
Asserts as rope_composite.py (size, bytes outside the structure region, section table, old buffers unchanged, the
composite count per kind and signature read back), DST renamed into place only when all hold.
"""
import argparse, collections, copy, importlib.machinery, json, mmap, os, subprocess, sys, time

import numpy as np

RC = importlib.machinery.SourceFileLoader(
    "minicpm5_rope_composite", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rope_composite.py")).load_module()
G, fb, TT, OP = RC.G, RC.fb, RC.TT, RC.OP
NoMatch, need = RC.NoMatch, RC.need


def comp_name(v, oi):
    op = v.sg.operators[oi]
    if v.opc(oi) != OP.STABLEHLO_COMPOSITE or op.builtinOptions2 is None:
        return None
    return G.name_of(op.builtinOptions2.name)


def comp_attrs(op):
    from flatbuffers import flexbuffers
    raw = op.builtinOptions2.compositeAttributes
    return flexbuffers.Loads(bytes(raw)) if raw is not None and len(raw) else {}


def decomp_bmm(v, oi):
    si = v.sg.operators[oi].builtinOptions2.decompositionSubgraphIndex
    d = v.model.subgraphs[si]
    bmms = [op for op in d.operators if v.code[op.opcodeIndex] == OP.BATCH_MATMUL]
    need(len(bmms) == 1, f"runtime_bmm decomposition {si}: {len(bmms)} BATCH_MATMUL ops")
    return bmms[0]


def match_sdpa(v, a_oi, mask_t, param_t):
    sg = v.sg
    A = sg.operators[a_oi]
    need(comp_name(v, a_oi) == "odml.runtime_bmm" and not comp_attrs(A).get("is_src", False), "q.K runtime_bmm")
    need(len(A.inputs) == 3 and A.inputs[2] == param_t, "q.K inputs")
    qp, kc = A.inputs[0], A.inputs[1]
    r0 = v.prod.get(qp)
    need(r0 is not None and v.opc(r0) == OP.RESHAPE and v.cons[qp] == [a_oi], "q RESHAPE")
    q = sg.operators[r0].inputs[0]
    need(v.cons[q] == [r0], "scaled q read elsewhere")
    qm = v.prod.get(q)
    need(qm is not None and v.opc(qm) == OP.MUL, "q is scaled by a MUL")
    sc = next((t for t in sg.operators[qm].inputs if v.is_const(t)), None)
    need(sc is not None and v.const(sc).size == 1, "scale constant")
    scale = float(v.const(sc).reshape(-1)[0])
    B1, H, T, hd = v.shape(q)
    _, KV, GT, hd2 = v.shape(qp)
    need(B1 == 1 and hd2 == hd and H % KV == 0 and GT == (H // KV) * T, f"q {v.shape(q)} {v.shape(qp)}")
    ks = v.shape(kc)
    need(ks[:2] == [1, KV] and ks[3] == hd, f"K {ks}")
    C = ks[2]
    kp = v.prod.get(kc)
    need(kp is not None and comp_name(v, kp) == "odml.cache_update" and sg.operators[kp].outputs[0] == kc, "K from cache_update")
    r1 = v.only(A.outputs[0], OP.RESHAPE, "q.K out")
    need(v.shape(sg.operators[r1].outputs[0]) == [KV, H // KV, T, C], f"scores {v.shape(sg.operators[r1].outputs[0])}")
    ad = v.only(sg.operators[r1].outputs[0], OP.ADD, "scores")
    need(RC_other(sg.operators[ad], sg.operators[r1].outputs[0]) == mask_t, "ADD with the mask input")
    need(v.shape(mask_t) == [1, 1, T, C], f"mask {v.shape(mask_t)}")
    r2 = v.only(sg.operators[ad].outputs[0], OP.RESHAPE, "masked")
    need(v.shape(sg.operators[r2].outputs[0]) == [1, KV, GT, C], "masked RESHAPE")
    sm = v.only(sg.operators[r2].outputs[0], OP.SOFTMAX, "masked scores")
    need(sg.operators[sm].builtinOptions.beta == 1.0, "softmax beta")
    b_oi = v.only(sg.operators[sm].outputs[0], OP.STABLEHLO_COMPOSITE, "probs")
    Bo = sg.operators[b_oi]
    need(comp_name(v, b_oi) == "odml.runtime_bmm" and comp_attrs(Bo).get("is_src", False), "p.V runtime_bmm")
    need(len(Bo.inputs) == 3 and Bo.inputs[2] == param_t, "p.V inputs")
    vc = Bo.inputs[1]
    need(v.prod.get(vc) == kp and sg.operators[kp].outputs[1] == vc, "V from the same cache_update")
    need(v.shape(vc) == [1, KV, hd, C], f"V {v.shape(vc)}")
    r3 = v.only(Bo.outputs[0], OP.RESHAPE, "p.V out")
    out = sg.operators[r3].outputs[0]
    so = v.shape(out)
    need(so == [1, H, T, hd] or (T == 1 and so == [1, 1, H * hd]), f"out {so}")
    return {"q": q, "qp": qp, "kc": kc, "vc": vc, "out": out, "keep_r3": so != [1, H, T, hd], "H": H, "KV": KV,
            "T": T, "hd": hd, "C": C, "scale": scale, "r0": r0, "A": a_oi, "r1": r1, "ad": ad, "r2": r2, "sm": sm,
            "B": b_oi, "r3": r3}


def RC_other(op, t):
    ins = [x for x in op.inputs if x != t]
    return ins[0] if len(ins) == 1 else None


def sdpa_decomposition(v, m, mask_t, param_t, name, out4_shape_buf):
    sg = v.sg
    d = fb.SubGraphT()
    d.tensors, d.operators, d.name = [], [], name
    tmap = {}

    def new_t(src_t, const=False, shape=None):
        src = sg.tensors[src_t]
        nt = fb.TensorT()
        nt.name = f"{name}/t{len(d.tensors)}"
        nt.type = src.type
        shp = [int(x) for x in (shape if shape is not None else src.shape)]
        nt.shape, nt.shapeSignature = shp, list(shp)
        nt.buffer = src.buffer if const else 0
        nt.hasRank = True
        nt.quantization = copy.deepcopy(src.quantization) if src.quantization is not None else fb.QuantizationParametersT()
        d.tensors.append(nt)
        return len(d.tensors) - 1

    for t in (m["q"], m["kc"], m["vc"], mask_t, param_t):
        tmap[t] = new_t(t)
    d.inputs = [tmap[t] for t in (m["q"], m["kc"], m["vc"], mask_t, param_t)]

    def emit(op, ins, outs):
        nop = copy.deepcopy(op)
        ni = []
        for t in ins:
            if t < 0:
                ni.append(t)
                continue
            if t not in tmap:
                need(v.is_const(t), f"{name}: tensor {t} is neither in the chain nor a constant")
                tmap[t] = new_t(t, const=True)
            ni.append(tmap[t])
        no = []
        for t in outs:
            tmap[t] = new_t(t)
            no.append(tmap[t])
        nop.inputs, nop.outputs = ni, no
        d.operators.append(nop)

    ops = {k: sg.operators[m[k]] for k in ("r0", "r1", "ad", "r2", "sm", "r3")}
    emit(ops["r0"], list(ops["r0"].inputs), list(ops["r0"].outputs))
    emit(decomp_bmm(v, m["A"]), [m["qp"], m["kc"]], list(sg.operators[m["A"]].outputs))
    emit(ops["r1"], list(ops["r1"].inputs), list(ops["r1"].outputs))
    emit(ops["ad"], list(ops["ad"].inputs), list(ops["ad"].outputs))
    emit(ops["r2"], list(ops["r2"].inputs), list(ops["r2"].outputs))
    emit(ops["sm"], list(ops["sm"].inputs), list(ops["sm"].outputs))
    emit(decomp_bmm(v, m["B"]), [ops["sm"].outputs[0], m["vc"]], list(sg.operators[m["B"]].outputs))
    if not m["keep_r3"]:
        emit(ops["r3"], list(ops["r3"].inputs), list(ops["r3"].outputs))
        d.outputs = [tmap[m["out"]]]
    else:  # the p.V output [1, KV, G*T, hd] -> [1, H, T, hd] (the composite's output form)
        src_out = sg.operators[m["B"]].outputs[0]
        shp_t = len(d.tensors)
        st = fb.TensorT()
        st.name, st.type, st.shape, st.shapeSignature = f"{name}/out_shape", TT.INT32, [4], [4]
        st.buffer, st.hasRank, st.quantization = out4_shape_buf, True, fb.QuantizationParametersT()
        d.tensors.append(st)
        o4 = new_t(src_out, shape=[1, m["H"], m["T"], m["hd"]])
        rop = copy.deepcopy(ops["r3"])
        rop.inputs, rop.outputs = [tmap[src_out], shp_t], [o4]
        rop.builtinOptions = None
        rop.builtinOptionsType = 0
        d.operators.append(rop)
        d.outputs = [o4]
    return d


def sdpa_pass(model, v, sd, key, template, rep):
    sg = v.sg
    mask_t = next((tm.tensorIndex for tm in sd.inputs if G.name_of(tm.name) == "mask"), None)
    param_t = next((tm.tensorIndex for tm in sd.inputs if G.name_of(tm.name) == "param_tensor"), None)
    need(mask_t is not None and param_t is not None, f"{key}: mask / param_tensor inputs")
    atts, skipped = [], []
    for oi in range(len(sg.operators)):
        if comp_name(v, oi) == "odml.runtime_bmm" and not comp_attrs(sg.operators[oi]).get("is_src", False):
            try:
                atts.append(match_sdpa(v, oi, mask_t, param_t))
            except NoMatch as e:
                skipped.append(f"runtime_bmm op {oi}: {e}")
    if not atts:
        raise SystemExit(f"{key}: no attention core matched ({skipped[:3]})")
    first, di, shape_buf = None, None, None
    replace, remove = {}, set()
    attrs = {"k_ts_idx": 2, "v_ts_idx": 3, "is_causal": True, "from_cache_update": True}
    for m in atts:
        consts = [bytes(v.const(sg.operators[m[k]].inputs[1]).tobytes()) for k in ("r0", "r1", "r2", "r3")]
        sk = (m["H"], m["KV"], m["T"], m["hd"], m["C"], m["keep_r3"])
        if di is None:
            if m["keep_r3"]:
                shape_buf = G.new_buffer(model, np.array([1, m["H"], m["T"], m["hd"]], np.int32))
            model.subgraphs.append(sdpa_decomposition(v, m, mask_t, param_t, f"minicpm5.odml.sdpa_transposed.impl_{key}",
                                                      shape_buf))
            di = len(model.subgraphs) - 1
            first = (sk, consts, decomp_bmm(v, m["A"]).builtinOptions.adjY, decomp_bmm(v, m["B"]).builtinOptions.adjY)
        else:
            need((sk, consts, decomp_bmm(v, m["A"]).builtinOptions.adjY, decomp_bmm(v, m["B"]).builtinOptions.adjY)
                 == first, f"{key}: attention at op {m['A']} differs from the first one")
        if m["keep_r3"]:
            o4 = G.add_tensor(model, sg, G.name_of(sg.tensors[m["out"]].name) + "_sdpa4", sg.tensors[m["out"]].type,
                              [1, m["H"], m["T"], m["hd"]])
            replace[m["B"]] = G.composite_op(model, template, "odml.sdpa_transposed", di, attrs,
                                             [m["q"], m["kc"], m["vc"], mask_t, param_t], [o4])
            sg.operators[m["r3"]].inputs = [o4, sg.operators[m["r3"]].inputs[1]]
            remove.update({m["r0"], m["A"], m["r1"], m["ad"], m["r2"], m["sm"]})
        else:
            replace[m["r3"]] = G.composite_op(model, template, "odml.sdpa_transposed", di, attrs,
                                              [m["q"], m["kc"], m["vc"], mask_t, param_t], [m["out"]])
            remove.update({m["r0"], m["A"], m["r1"], m["ad"], m["r2"], m["sm"], m["B"]})
    n0 = len(sg.operators)
    sg.operators = [replace.get(oi, op) for oi, op in enumerate(sg.operators) if oi not in remove]
    v.refresh()
    rep.setdefault("sdpa", {})[key] = {"matched": len(atts), "ops_before": n0, "ops_after": len(sg.operators),
                                       "scale": atts[0]["scale"], "hd": atts[0]["hd"], "keep_r3": atts[0]["keep_r3"],
                                       "decomposition": di, "skipped": skipped[:10]}
    print(f"{key}: {len(atts)} attention cores -> odml.sdpa_transposed; ops {n0} -> {len(sg.operators)}; q scale "
          f"{atts[0]['scale']:.8f} (1/sqrt(hd) = {1 / np.sqrt(atts[0]['hd']):.8f})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--theta", type=float, default=5000000.0)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--report")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    kinds = set(a.kinds.split(","))
    bad = kinds - {"rope", "sdpa"}
    if bad:
        raise SystemExit(f"unknown kinds {bad}")
    t0 = time.time()
    if not a.dry and os.path.exists(a.dst):
        raise SystemExit(f"{a.dst} exists")
    secs = RC.sections(a.src)
    begin = [s for s in secs if s[0] == "TFLiteModel"][0][1]
    size = os.path.getsize(a.src)
    with open(a.src, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        data_start, _ = G.external_region(fb.Model.GetRootAsModel(mm, begin))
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
    old_bufs = [(b.offset, b.size, bytes(b.data) if b.data is not None else b"") for b in model.buffers]
    rep = {"src": a.src, "dst": a.dst, "kinds": sorted(kinds), "data_start": data_start}
    if "rope" in kinds:
        rep["rope"] = RC.rewrite(model, a.src, begin, a.theta, a.head_dim)
    if "sdpa" in kinds:
        comp_code = G.opcode_index(model, OP.STABLEHLO_COMPOSITE)
        template = next((op for sg in model.subgraphs for op in sg.operators if op.opcodeIndex == comp_code), None)
        for sd in model.signatureDefs:
            key = G.name_of(sd.signatureKey)
            if not (key.startswith("prefill") or key == "decode"):
                continue
            sg = model.subgraphs[sd.subgraphIndex]
            v = RC.V(model, sg, a.src, begin)
            sdpa_pass(model, v, sd, key, template, rep)
            ok, badt = G.check_topo(model, sg)
            if not ok:
                raise SystemExit(f"{key}: not topologically ordered at {badt}")
    for i, (off, sz, data) in enumerate(old_bufs):
        b = model.buffers[i]
        if (off or 0) > 1:
            assert b.offset == off and b.size == sz, i
    packed = G.pack_model(model)
    rep["structure_bytes"] = len(packed)
    if len(packed) > data_start:
        raise SystemExit(f"the new structure ({len(packed)} B) does not fit before the weights ({data_start} B)")
    if a.dry:
        print(f"dry: structure {len(packed)} B of {data_start}")
        if a.report:
            json.dump(rep, open(a.report, "w"), indent=1, default=str)
        return 0
    rep["src_sha256"] = RC.file_sha256(a.src)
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
               "head_same": RC.file_sha256(a.src, 0, begin) == RC.file_sha256(tmp, 0, begin),
               "weights_and_tail_same": RC.file_sha256(a.src, begin + data_start) == RC.file_sha256(tmp, begin + data_start),
               "sections_same": RC.sections(tmp) == secs}
        with open(tmp, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            M = fb.Model.GetRootAsModel(mm, begin)
            chk["data_start_same"] = G.external_region(M)[0] == data_start
            badb = []
            for i, (off, sz, data) in enumerate(old_bufs):
                y = M.Buffers(i)
                good = (y.Offset() == off and y.Size() == sz) if (off or 0) > 1 else \
                    ((bytes(y.DataAsNumpy()) if y.DataLength() else b"") == data)
                if not good:
                    badb.append(i)
            chk["buffers_differ"] = badb[:20]
            counts = {}
            pos_ranks = collections.Counter()
            for j in range(M.SignatureDefsLength()):
                sd = M.SignatureDefs(j)
                g = M.Subgraphs(sd.SubgraphIndex())
                c = collections.Counter()
                for k in range(g.OperatorsLength()):
                    op = g.Operators(k)
                    if op.BuiltinOptions2Type() == fb.BuiltinOptions2.StableHLOCompositeOptions:
                        o = fb.StableHLOCompositeOptions()
                        o.Init(op.BuiltinOptions2().Bytes, op.BuiltinOptions2().Pos)
                        c[o.Name().decode()] += 1
                        if o.Name() == b"odml.rope":  # the GPU backend's rope parser: position of rank 2, 3 or 4 only
                            pt = g.Tensors(op.Inputs(1))
                            pos_ranks[pt.ShapeLength()] += 1
                counts[sd.SignatureKey().decode()] = dict(c)
            mm.close()
        chk["composites_read_back"] = counts
        chk["rope_position_ranks"] = dict(pos_ranks)
        rep["asserts"] = chk
        fails = [k for k in ("size_same", "head_same", "weights_and_tail_same", "sections_same", "data_start_same") if not chk[k]]
        if badb:
            fails.append("buffers")
        for key, s in rep.get("sdpa", {}).items():
            if counts.get(key, {}).get("odml.sdpa_transposed", 0) != s["matched"]:
                fails.append(f"sdpa count {key}")
        if any(r not in (2, 3, 4) for r in pos_ranks):
            fails.append(f"rope position ranks {dict(pos_ranks)}")
        for key, s in rep.get("rope", {}).get("signatures", {}).items():
            if counts.get(key, {}).get("odml.rope", 0) < s["rope_composites"]:
                fails.append(f"rope count {key}")
        if fails:
            raise RuntimeError(f"asserts failed: {fails}")
        rep["dst_sha256"] = RC.file_sha256(tmp)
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
