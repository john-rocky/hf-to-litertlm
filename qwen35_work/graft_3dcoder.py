"""Match weights by value, copy the published bytes, and verify them after packing."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import mmap
from pathlib import Path
import sys

import numpy as np
from bundle_3dcoder import (Bundle, BLOB, CONV, EMB, FC, OP, TT, VOCAB, check_graph,
                            check_gpu_form, check_metadata, code, composite, s, sha, shape)
from variant_3dcoder import select_variant

PERM = np.r_[0:32, 64:160, 32:64, 160:256]
TYPES = {v: k for k, v in vars(TT).items() if isinstance(v, int)}
FLOOR = 2**-14


def samples(n):
    return np.linspace(0, n-1, min(n, 32), dtype=int)


def unit(x):
    x = np.asarray(x, dtype="f").reshape(-1)
    return x / max(float(np.linalg.norm(x)), 1e-30)


def checkpoint_values():
    # Only read sampled matrix rows and small constants. BF16 is the high
    # half of binary32, so this conversion needs neither torch nor a device.
    for path in sorted(Path("checkpoint").glob("*.safetensors")):
        with path.open("rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        base = 8 + int.from_bytes(data[:8], "little")
        for name, spec in json.loads(data[8:base]).items():
            if ".layers." not in name and not name.endswith((".norm.weight", ".embed_tokens.weight", "lm_head.weight")):
                continue
            if any(k in name for k in ("visual.", "vision_tower.", "mtp.", "vision_model.")):
                continue
            dims, dt = tuple(spec["shape"]), spec["dtype"]
            start, end = spec["data_offsets"]
            dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[dt]
            x = np.frombuffer(data, dtype, (end-start)//np.dtype(dtype).itemsize, base+start).reshape(dims)
            if len(dims) == 2 and dims != (32, 2560):
                x = x[samples(len(x)), :256]
            if dt == "BF16":
                x = (x.astype("<u4") << 16).view("<f4")
            yield name, dims, x.astype("<f4")


class Index:
    def __init__(self):
        self.matrices, self.floats = {}, {}
        self.vectors = defaultdict(list)
        self.decay = {}
        self.ab = {}
        for name, dims, value in checkpoint_values():
            if len(dims) == 2:
                if name.endswith("lm_head.weight"):
                    # Both consumers are checked against the tied embedding below.
                    self.head = value
                    continue
                if name.endswith(("in_proj_a.weight", "in_proj_b.weight")):
                    self.ab[sha(value)] = name
                    value = value[samples(len(value)), :256]
                if name.endswith("embed_tokens.weight"):
                    self.table = value
                self.matrices[name] = dims, unit(value)
            else:
                self.floats[name] = value
                self.register(name, "raw", value)
                if name.endswith("conv1d.weight"):
                    self.register(name, "taps-first", value.squeeze().T)
                elif name.endswith("A_log"):
                    self.decay[name] = np.exp(value)
                elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
                    self.register(name, "gain", 1 + value)
                    if name.endswith(("q_norm.weight", "k_norm.weight")):
                        self.register(name, "raw-permuted", value[PERM])
                        self.register(name, "gain-permuted", (1 + value)[PERM])
        assert len(self.ab) == 48 and np.array_equal(getattr(self, "head", self.table), self.table)
        self.by_shape = {}
        for dims in set(d for d, _ in self.matrices.values()):
            names = [n for n, (d, _) in self.matrices.items() if d == dims]
            self.by_shape[dims] = names, np.stack([self.matrices[n][1] for n in names])
        print("checkpoint", len(self.matrices), "matrices,", len(self.floats), "other parameters")

    def register(self, name, transform, value):
        self.vectors[sha(np.ascontiguousarray(value))].append((name, transform))

    def vector(self, raw):
        matches = self.vectors.get(sha(raw), [])
        if not matches and len(raw) == 32 * 4:
            a = np.frombuffer(raw, "<f4")
            for name, v in self.decay.items():
                for sign, label in [(1, "exp"), (-1, "-exp")]:
                    if np.allclose(a, sign*v, rtol=1e-6, atol=0):
                        matches.append((name, label))
        if len(matches) > 1:
            assert len({n for n, _ in matches}) == 1, matches
        return matches[0] if matches else None

    def identify(self, w, rows):
        choices = self.by_shape.get((len(rows), w.dims[1]))
        if not choices:
            return None
        names, candidates = choices
        probe = w.values(rows[samples(len(rows))], 256)
        scores = candidates @ unit(probe)
        hits = np.flatnonzero(scores > .9)
        if len(hits) != 1:
            return None
        i = hits[0]
        return names[i], float(scores[i])


def layouts(dims):
    """Each row vector maps logical row -> physical row, for codes AND scales."""
    n, width = dims
    r = np.arange(n)
    yield "whole", [r]
    if dims == (10240, 2560):
        yield "QKV", np.split(r, (8192, 9216))
        q, k, v, gate = np.split(r, (4096, 5120, 6144))
        undo = np.argsort(PERM)
        q = q.reshape(16, 256)[:, undo]
        k = k.reshape(4, 256)[:, undo]
        yield "QKVG", [np.c_[q, gate.reshape(16, 256)].ravel(), k.ravel(), v]
    if width == 2560 and n % 2 == 0:
        yield "gate/up", np.split(r, 2)


class Matrix:
    def __init__(self, bundle, g, t, role, final):
        self.dims = shape(t)
        n, width = self.dims
        self.kind = t.Type()
        self.role = role
        self.parts = {}
        raw = bundle.view(t)
        q = t.Quantization()
        if self.kind == TT.INT4:
            assert q.DetailsType() == s.QuantizationDetails.BlockwiseQuantization
            assert not q.ScaleLength() and not q.ZeroPointLength() and q.QuantizedDimension() == 0
            b = s.BlockwiseQuantization()
            tab = q.Details()
            b.Init(tab.Bytes, tab.Pos)
            assert b.BlockSize() == 32 and b.ZeroPoints() == -1 and not b.BlockShapeLength()
            assert 0 <= b.Scales() < g.TensorsLength()
            self.scale_index = b.Scales()
            scale = g.Tensors(b.Scales())
            assert scale.Type() == TT.FLOAT16 and width % 32 == 0
            assert np.prod(shape(scale)) == n * width // 32
            self.parts["codes"] = np.frombuffer(raw, "i1").reshape(n, width//2)
            sc = np.frombuffer(bundle.view(scale), "<f2").reshape(n, width//32)
            assert np.isfinite(sc).all() and sc.min() >= FLOOR
            self.parts["scales"] = sc
        elif self.kind == TT.INT8:
            assert self.dims == VOCAB and q.QuantizedDimension() == 0 and q.DetailsType() == 0
            assert q.ScaleLength() == q.ZeroPointLength() == n
            sc, zp = q.ScaleAsNumpy(), q.ZeroPointAsNumpy()
            assert np.all(zp == 0) and np.isfinite(sc).all() and sc.min() >= 0
            self.parts.update(codes=np.frombuffer(raw, "i1").reshape(n, width),
                              scales=sc[:, None], zero_points=zp[:, None])
        else:
            assert self.kind == TT.FLOAT32 and self.dims == (32, 2560)
            assert not q or not (q.ScaleLength() or q.ZeroPointLength() or q.DetailsType())
            self.parts["float"] = np.frombuffer(raw, "<f4").reshape(n, width)
        if self.dims == VOCAB or role == EMB:
            assert self.kind == TT.INT8
        if final:
            assert bool(t.ExternalBuffer()) == (self.kind != TT.FLOAT32)

    def values(self, rows, width):
        if self.kind == TT.FLOAT32:
            return self.parts["float"][rows, :width]
        sc = self.parts["scales"][rows].astype("f")
        if self.kind == TT.INT8:
            return self.parts["codes"][rows, :width] * sc
        packed = self.parts["codes"][rows, :width//2]
        vals = np.empty((len(rows), width), "i1")
        vals[:, ::2], vals[:, 1::2] = (packed << 4) >> 4, packed >> 4
        return (vals.reshape(len(rows), -1, 32) * sc[:, :width//32, None]).reshape(len(rows), width)


@dataclass
class Match:
    info: dict
    data: object
    rows: object = None


def describe(sig, gi, ti, t):
    return dict(signature=sig, graph=gi, tensor=ti, shape=shape(t), dtype=TYPES[t.Type()],
                name=(t.Name() or b"").decode(errors="replace"))


def inventory(bundle, index, report, *, target=False, final=False):
    m = bundle.m
    roots = {sig.SubgraphIndex(): key for key, sig in bundle.sigs.items()}
    matches = defaultdict(list)
    errors = []
    extra = []
    for gi in range(m.SubgraphsLength()):
        g = m.Subgraphs(gi)
        key = roots.get(gi, "fallback")
        used, conv = set(), set()
        counts = Counter()
        for oi in range(g.OperatorsLength()):
            op = g.Operators(oi)
            kind = code(m, op)
            if kind == OP.STABLEHLO_COMPOSITE and composite(op).Name() == CONV.encode():
                conv.add(op.Inputs(2))
            if kind in (OP.DEPTHWISE_CONV_2D, OP.CONV_2D):
                conv.add(op.Inputs(1))
            if kind not in (FC, EMB):
                continue
            ti = op.Inputs(1)
            assert 0 <= ti < g.TensorsLength()
            used.add(ti)
            t = g.Tensors(ti)
            info = dict(describe(key, gi, ti, t), op=oi, role="embedding" if kind == EMB else "FC")
            try:
                w = Matrix(bundle, g, t, kind, final)
                if w.kind == TT.INT4:
                    used.add(w.scale_index)
                    info["scale_tensor"] = w.scale_index
                candidates = []
                for label, pieces in layouts(w.dims):
                    ids = [index.identify(w, rows) for rows in pieces]
                    if all(ids):
                        candidates.append((label, pieces, ids))
                assert len(candidates) == 1, "no unique layout by value"
                label, pieces, ids = candidates[0]
                for rows, (param, score) in zip(pieces, ids, strict=True):
                    if w.kind == TT.FLOAT32:
                        assert index.ab[sha(w.parts["float"])] == param
                    else:
                        assert param not in index.ab.values()
                    record = dict(info, layout=label, sample_cosine=score, logical_rows=len(rows))
                    matches[param].append(Match(record, w, rows))
                counts[(info["role"], info["dtype"])] += 1
            except (AssertionError, KeyError, ValueError, AttributeError) as e:
                errors.append(dict(info, error=repr(e)))
        if gi in roots:
            print(bundle.path, key, "matrix uses", dict(counts))
            if target or key == "decode":
                if (counts["FC", "FLOAT32"] != 48 or counts["FC", "INT8"] != 1 or
                        counts["embedding", "INT8"] != 1):
                    errors.append(dict(signature=key, error="unexpected float or vocabulary count"))
        for ti in range(g.TensorsLength()):
            if ti in used:
                continue
            t = g.Tensors(ti)
            if t.Type() not in (TT.FLOAT32, TT.FLOAT16, TT.INT4, TT.INT8) or not bundle.span(t)[2]:
                continue
            info = describe(key, gi, ti, t)
            if t.Type() == TT.FLOAT16:
                extra.append(info)
                continue
            if t.Type() != TT.FLOAT32:
                errors.append(dict(info, error="unclaimed integer constant"))
                continue
            raw = bundle.view(t)
            hit = index.vector(raw) if len(raw) in (128, 512, 1024, 10240, 131072) else None
            if hit:
                name, form = hit
                matches[name].append(Match(dict(info, layout=form), raw))
            elif ti in conv:
                errors.append(dict(info, error="unmatched convolution filter"))
            else:
                extra.append(info)
    missing = (index.matrices.keys() | index.floats.keys()) - matches.keys()
    for name in sorted(missing):
        dims = index.matrices[name][0] if name in index.matrices else index.floats[name].shape
        errors.append(dict(name=name, shape=dims, dtype="checkpoint", error="no graph match"))
    if target:
        for name in index.matrices:
            counts = Counter(x.info["signature"] for x in matches[name])
            expect = 2 if name.endswith("embed_tokens.weight") else 1
            if counts != Counter({k: expect for k in bundle.sigs}):
                errors.append(dict(name=name, shape=index.matrices[name][0], dtype="matrix",
                                   error="signature coverage", counts=counts))
        for name, array in index.floats.items():
            if name.endswith(("conv1d.weight", "q_norm.weight", "k_norm.weight")):
                seen = {x.info["signature"] for x in matches[name]}
                if not bundle.sigs.keys() <= seen:
                    errors.append(dict(name=name, shape=array.shape, dtype="FLOAT32",
                                       missing_signatures=sorted(bundle.sigs.keys()-seen)))
    report.update(path=str(bundle.path), unpaired=errors, other_float_constants=extra,
                  matches={n: [x.info for x in v] for n, v in matches.items()})
    print(bundle.path, "unpaired weights", len(errors), "other float constants listed in report", len(extra))
    for e in errors:
        print("UNPAIRED", e)
    return matches


def matrix_pair(x, y, copy):
    """Bound temporaries even for the tied vocabulary. Compare every byte, including signed zeros."""
    a, b = x.data, y.data
    assert a.kind == b.kind and a.dims[1] == b.dims[1] and len(x.rows) == len(y.rows)
    assert a.parts.keys() == b.parts.keys()
    changed = False
    for start in range(0, len(x.rows), 1024):
        p = x.rows[start:start+1024]
        q = y.rows[start:start+1024]
        if copy and any(not np.array_equal(a.parts[k][p].view("u1"), b.parts[k][q].view("u1"))
                        for k in a.parts):
            # Enforce full dequantized agreement on every differing chunk.
            u, v = a.values(p, a.dims[1]), b.values(q, b.dims[1])
            assert unit(u) @ unit(v) > .9 and np.linalg.norm(u-v) < .5*np.linalg.norm(u)
            changed = True
        for k, left in a.parts.items():
            right = b.parts[k]
            assert left.dtype == right.dtype and left.shape[1:] == right.shape[1:]
            if copy:
                right[q] = left[p]
            assert np.array_equal(left[p].view("u1"), right[q].view("u1")), (k, start)
    return "copied differing values" if changed else "byte equal"


def float_pair(x, y, copy):
    a = np.frombuffer(x.data, "<f4")
    old, new = x.info["layout"], y.info["layout"]
    if old != new:
        if {old, new} == {"raw", "taps-first"}:
            a = a.reshape((8192, 4) if old == "raw" else (4, 8192)).T.copy().ravel()
        elif {old, new} == {"exp", "-exp"}:
            a = -a
        elif old in ("exp", "-exp") and new == "raw":
            # The plain graph may store the folded decay. The native block
            # takes checkpoint A_log and computes exp inside its decomposition.
            # Do not put an exponentiated value in that operand.
            raw = np.frombuffer(y.data, "<f4")
            folded = -a if old == "-exp" else a
            if any(np.exp(raw.astype(t)).astype("<f4").tobytes() == folded.tobytes()
                   for t in ("<f4", "<f8")):
                return f"{old} -> exact forward fold of A_log"
            assert np.allclose(np.exp(raw), folded, rtol=1e-6, atol=0)
            # Recover the checkpoint's BF16 log parameter from the donor.
            bits = np.log(folded.astype("f8")).astype("<f4").view("<u4")
            restored = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
            assert restored.tobytes() == y.data, "folded decay does not recover A_log"
            return f"{old} -> exact BF16 A_log"
        else:
            if old.endswith("-permuted"):
                a = a[np.argsort(PERM)]
            if old.removesuffix("-permuted") != new.removesuffix("-permuted"):
                # A folded gain may have lost low bits. Only accept a reversal
                # when applying the original fold recovers every published bit.
                if old.startswith("raw") and new.startswith("gain"):
                    a = a + 1
                elif old.startswith("gain") and new.startswith("raw"):
                    b = np.frombuffer(y.data, "<f4")
                    if new.endswith("-permuted"):
                        b = b[np.argsort(PERM)]
                    assert (b+1).tobytes() == a.tobytes()
                    return "exact folded gain"
                else:
                    raise ValueError((old, new))
            if new.endswith("-permuted"):
                a = a[PERM]
    if copy:
        y.data[:] = a.tobytes()
    assert a.tobytes() == y.data, (old, new)
    return f"{old} -> {new}"


def bindings(matches):
    # Only storage placement can change during externalization.
    return Counter((param, x["signature"], x["graph"], x["tensor"], x.get("op"), x.get("scale_tensor"),
                    x.get("role"), x["dtype"], x["layout"])
                   for param, entries in matches.items() for x in entries)


def transfer(src, dst, copy, report):
    index = Index()
    doc = {"source": {}, "target": {}, "pairs": []}
    try:
        left = inventory(src, index, doc["source"])
        right = inventory(dst, index, doc["target"], target=True, final=not copy)
        assert not doc["source"]["unpaired"] and not doc["target"]["unpaired"], "see inventory"
        assert left.keys() == right.keys()
        if not copy:
            original = json.loads(Path("reports/graft.json").read_text())
            for side in ("source", "target"):
                expected = bindings(original[side]["matches"])
                actual = bindings(doc[side]["matches"])
                assert expected == actual, (side, "changed parameter bindings", expected-actual, actual-expected)
        counts = Counter()
        for name in sorted(left):
            donors = left[name]
            anchor = next((w for w in donors if w.info["signature"] == "decode"), donors[0])
            fn = matrix_pair if anchor.rows is not None else float_pair
            # Verify all published duplicates, including separate head scales.
            for item in donors:
                if item is not anchor:
                    fn(anchor, item, False)
            for target in right[name]:
                donor = next((x for x in donors if x.info["layout"] == target.info["layout"]
                              and x.info["signature"] == target.info["signature"]
                              and x.info.get("role") == target.info.get("role")), anchor)
                try:
                    action = fn(donor, target, copy)
                except Exception:
                    print("PAIR FAILED", name, donor.info, target.info)
                    raise
                counts[target.info["signature"], target.info["dtype"]] += 1
                doc["pairs"].append(dict(parameter=name, source=donor.info, target=target.info, result=action))
        print("logical pairs", len(doc["pairs"]), "unique parameters", len(left), dict(counts))
    finally:
        Path(report).write_text(json.dumps(doc, indent=1) + "\n")


def main(mode, output, kv):
    variant = select_variant(kv)
    if mode == "census":
        check_graph(Bundle("raw/model.litertlm", graph_path=output), variant)
        return
    src = Bundle("donor.litertlm")
    assert src.sigs.keys() == variant.signatures.keys(), src.sigs.keys()
    if mode == "graft":
        dst = Bundle("raw/model.litertlm", graph_path="mixed.tflite", copy_on_write=True)
        assert BLOB not in dst.parts and dst.sigs.keys() == src.sigs.keys()
        transfer(src, dst, True, "reports/graft.json")
        dst.write(output, src)
    elif mode == "audit":
        dst = Bundle(output)
        check_graph(dst, variant)
        check_gpu_form(output, variant)
        check_metadata(src, dst, variant.kv)
        assert dst.parts["ExecutorMetadataProto"] == Bundle("raw/model.litertlm").parts["ExecutorMetadataProto"]
        transfer(src, dst, False, "reports/readback.json")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(*sys.argv[1:])
