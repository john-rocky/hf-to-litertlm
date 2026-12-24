# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     'numpy==2.5.5',
#     'flatbuffers==26.12.11',
#     'litert-lm-builder==0.21.0',
#     'ai-edge-litert==2.5.0',
# ]
# ///
"""Rewrite the graph of a finished Nemotron 3 or 3.5 file (Mamba-2, experts, attention) so that it updates its states in place. Same weights.

    python nemotron_h_fast.py OLD.litertlm --look          what the file is, and its operators before and after; writes nothing
    python nemotron_h_fast.py OLD.litertlm NEW.litertlm    the new file
"""
import argparse
from collections import Counter
import hashlib
import mmap
import os
from pathlib import Path
import re
import struct
import sys
from types import SimpleNamespace

import numpy as np
from flatbuffers import flexbuffers
from litert_lm_builder import litertlm_core as core

import graph
from graph import S, OP, F32, txt

BLOCK = core.BLOCK_SIZE
BITS = {S.TensorType.INT4: 4, S.TensorType.INT8: 8, S.TensorType.FLOAT16: 16,
        F32: 32, S.TensorType.INT32: 32}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sections(data, size):
    check(data[:8] == b"LITERTLM", "expected a LiteRT-LM file")
    end = struct.unpack_from("<Q", data, core.HEADER_END_LOCATION_BYTE_OFFSET)[0]
    start = core.HEADER_BEGIN_BYTE_OFFSET
    check(start < end <= BLOCK and b"sha256" not in data[:end], "unsupported .litertlm header")
    sm = core.schema.LiteRTLMMetaData.GetRootAs(data[start:end], 0).SectionMetadata()
    rows = []
    for i in range(sm.ObjectsLength()):
        o = sm.Objects(i)
        fields = [start + o._tab.Pos + o._tab.Offset(s) for s in (6, 8)]
        a, b = o.BeginOffset(), o.EndOffset()
        check([struct.unpack_from("<Q", data, p)[0] for p in fields] == [a, b], "unknown offset fields")
        rows.append((core.any_section_data_type_to_string(o.DataType()), a, b, *fields))
    prev = BLOCK
    for _, a, b, *_ in sorted(rows, key=lambda row: row[1]):
        check(prev <= a < b <= size and a % BLOCK == 0, "invalid or truncated section")
        prev = b
    return rows


def signature(g, entries):
    return {txt(e.name): tuple(map(int, g.tensors[e.tensorIndex].shape)) for e in entries}


class Source:
    """Read the signature model only. The table and vision models stay in the body."""

    def __init__(self, data, fd):
        self.mm, self.fd = data, fd
        self.rows = sections(data, len(data))
        # A front of a file (its first megabytes, the rest a hole) has the graph but not the weights. A whole file can have small holes too: zeros between its parts.
        self.sparse = os.fstat(fd).st_blocks * 512 < len(data) // 2
        self.missing = set()
        candidates = []
        for row in self.rows:
            kind, a, b, *_ = row
            if kind != "TFLiteModel" or data[a+4:a+8] != b"TFL3":
                continue
            model = S.Model.GetRootAs(data, a)
            if any(model.SignatureDefs(i).SignatureKey() == b"decode" for i in range(model.SignatureDefsLength())):
                candidates.append(row)
        check(len(candidates) == 1, "expected exactly one model with a decode signature")
        self.lit, = candidates
        _, self.base, end, *_ = self.lit
        m = S.Model.GetRootAs(data, self.base)
        check(m.Version() == 3 and m.SubgraphsLength() == m.SignatureDefsLength(), "unsupported decoder layout")
        buffers = [m.Buffers(i) for i in range(m.BuffersLength())]
        ext = [b for b in buffers if b.Size() > 1]
        check(ext and all(0 < b.Offset() < b.Offset()+b.Size() <= end-self.base for b in ext),
              "invalid external buffer ranges")
        self.first = min(b.Offset() for b in ext)
        self.m = S.ModelT.InitFromPackedBuf(data[self.base:self.base+self.first], 0)
        self.sig = {txt(d.signatureKey): d for d in self.m.signatureDefs}
        check(len(self.sig) >= 2 and sorted(d.subgraphIndex for d in self.sig.values()) == list(range(len(self.m.subgraphs))),
              "unexpected signatures")
        self.named, self.lengths = {}, {}
        for key, d in self.sig.items():
            g = self.subgraph(key)
            seq, = signature(g, d.inputs)["input_pos"]
            check((key == "decode" and seq == 1) or (key == f"prefill_{seq}" and seq > 1), "unknown prompt signature")
            self.lengths[key] = seq
            for i, t in enumerate(g.tensors):
                b = self.m.buffers[t.buffer]
                if b.size > 1:
                    count = int(np.prod(t.shape)) if t.shape is not None else 1
                    check(t.type in BITS and count*BITS[t.type] == b.size*8, "invalid external tensor size or type")
                    if t.name:
                        self.named.setdefault(txt(t.name), {})[key] = (d.subgraphIndex, i)
        self.read_layers()
        self.inline_taps = self.tokens

    def subgraph(self, key):
        return self.m.subgraphs[self.sig[key].subgraphIndex]

    def read_layers(self):
        g, d = self.subgraph("decode"), self.sig["decode"]
        inputs = signature(g, d.inputs)
        self.tokens = "tokens" in inputs
        self.cache = inputs["mask"][-1]
        self.vocab = signature(g, d.outputs)["logits"][-1]
        weights = {txt(t.name): tuple(map(int, t.shape)) for t in g.tensors if t.name and t.shape is not None}
        self.dim, = weights["backbone.norm_f.weight"]
        ids = sorted(int(m[1]) for name in weights if (m := re.fullmatch(r"backbone\.layers\.(\d+)\.norm\.weight", name)))
        self.layers, self.moe = {}, {}
        recurrent, attention = set(), set()
        for i in ids:
            p = f"backbone.layers.{i}.mixer."
            if f"kv_cache_mr_{i}" in inputs:
                _, H, P, S0 = inputs[f"kv_cache_mr_{i}"]
                _, channels, K = inputs[f"kv_cache_mc_{i}"]
                G, rem = divmod(channels - H*P, 2*S0)
                check(G > 0 and not rem and H % G == 0 and H*P % S0 == 0, f"invalid state in layer {i}")
                recurrent.add((H, P, S0, G, K, channels))
                self.layers[i] = "M"
            elif f"kv_cache_k_{i}" in inputs:
                _, kv, cache, hd = inputs[f"kv_cache_k_{i}"]
                heads, rem = divmod(weights[p+"q_proj.weight"][0], hd)
                check(cache == self.cache and not rem and heads % (8*kv) == 0, f"invalid attention in layer {i}")
                attention.add((heads, kv, hd))
                self.layers[i] = "A"
            elif p+"experts.up" in weights:
                self.layers[i] = "E"
            else:
                raise ValueError(f"unknown layer {i}")
        check(len(recurrent) == len(attention) == 1 and "E" in self.layers.values(),
              "expected uniform Mamba-2 and attention states plus expert layers")
        self.state, = recurrent
        self.attention, = attention
        self.channels = self.state[-1]
        self.chunk = {}
        for key in self.sig:
            if key != "decode":
                pg = self.subgraph(key)
                scan = next(o for o in pg.operators if self.m.operatorCodes[o.opcodeIndex].builtinCode == OP.CUMSUM)
                self.chunk[key] = int(pg.tensors[scan.inputs[0]].shape[-1])
        uses = Counter(i for op in g.operators for i in op.inputs)
        producer = {i: op for op in g.operators for i in op.outputs}
        for op in g.operators:
            if txt(self.m.operatorCodes[op.opcodeIndex].customCode) != "moe":
                continue
            up, down = (g.tensors[op.inputs[j]] for j in (3, 7))
            i = int(txt(up.name).split(".")[2])
            p = f"backbone.layers.{i}.mixer."
            raw = bytes(op.customOptions)
            opts = flexbuffers.Loads(raw)
            e, width, k, latent = (opts[n] for n in ("num_experts", "hidden_dim", "num_active_experts", "model_dim"))
            projected = p+"fc1_latent_proj.weight" in weights
            check(0 < k <= e and opts["activation"] == "gelu_tanh" and opts["weight_type"] == "int4"
                  and opts["renormalized_top_weights"] and list(up.shape) == [width, e, 1, latent]
                  and list(down.shape) == [latent, e, 1, width] and weights[p+"gate.weight"] == (e, self.dim)
                  and (weights.get(p+"fc1_latent_proj.weight") == (latent, self.dim) and
                       weights.get(p+"fc2_latent_proj.weight") == (self.dim, latent) if projected else latent == self.dim),
                  f"unsupported experts in layer {i}")
            # Follow the reshape of normalized top-k scores to the routing multiplier.
            scale = producer[producer[op.inputs[1]].inputs[0]].inputs[1]
            buf = self.m.buffers[g.tensors[scale].buffer]
            check(buf.size == 4, "unknown routing multiplier")
            val, = np.frombuffer(self.raw(buf), "<f4")
            check(buf.offset in self.missing or (np.isfinite(val) and val > 0), "invalid routing multiplier")
            self.moe[i] = SimpleNamespace(e=e, width=width, k=k, latent=latent, projected=projected,
                                          raw=raw, guard=uses[op.outputs[0]] > 1, scale=float(val))
        check(self.moe.keys() == {i for i in ids if self.layers[i] == "E"}, "expert operators do not match layers")

    def locate(self, key, name):
        where = self.named[name]
        return where.get(key, next(iter(where.values())))

    def taps(self, key):
        g = self.subgraph(key)
        rows = [self.m.buffers[t.buffer] for t in g.tensors if t.type == F32 and t.shape is not None
                and list(t.shape) == [1, self.channels, 1] and self.m.buffers[t.buffer].size > 1]
        layers = [i for i in self.layers if self.layers[i] == "M"]
        n = self.state[4] + 1
        check(len(rows) == len(layers)*n and all(b.size == self.channels*4 for b in rows), "unexpected convolution taps")
        return {l: rows[i*n:(i+1)*n] for i, l in enumerate(layers)}

    def raw(self, buf):
        if buf.data is not None:
            return bytes(buf.data)
        a = self.base + buf.offset
        if self.sparse and os.lseek(self.fd, a, os.SEEK_HOLE) < a + buf.size:
            self.missing.add(buf.offset)
        return self.mm[a:a+buf.size]

    def values(self, name, key):
        si, ti = self.locate(key, name)
        buf = self.m.buffers[self.m.subgraphs[si].tensors[ti].buffer]
        check(buf.size == self.dim * 4, "unexpected expert norm")
        return np.frombuffer(self.raw(buf), "<f4")


def recognize(src):
    old = graph.generate(src, False)
    return sum(graph.compare(src, old, key) for key in src.sig)


def verify(src, packed, begin):
    """Reopen the serialized decoder and check views and state wiring per signature."""
    m = S.ModelT.InitFromPackedBuf(packed, 0)
    pairs = {"odml.short_conv_step": [(1, 1)], "gated_delta_update": [(5, 1)],
             "odml.cache_update": [(3, 0), (4, 1)]}
    for d in m.signatureDefs:
        key = txt(d.signatureKey)
        g = m.subgraphs[d.subgraphIndex]
        old = src.subgraph(key)
        named = {txt(t.name).split("@")[0]: t for t in old.tensors if t.name and src.m.buffers[t.buffer].size > 1}
        taps = src.taps(key)
        external = []
        used = set()
        for t in g.tensors:
            b = m.buffers[t.buffer]
            if b.size <= 1:
                continue
            if not t.name:
                external.append((begin+b.offset, b.size))
                continue
            name, _, view = txt(t.name).partition("#")
            name = name.split("@")[0]
            orig = named[name]
            buf = src.m.buffers[orig.buffer]
            a, n = src.base+buf.offset, buf.size
            if view:
                start, count = map(int, view.split(":"))
                matrix = name.removesuffix("_scales")
                rows = int(named[matrix].shape[0])
                check(matrix.endswith(".mixer.in_proj.weight") and 0 <= start < start+count <= rows
                      and n % rows == 0, "invalid projection slice")
                a, n = a+start*(n//rows), count*(n//rows)
            if a != begin+b.offset and name.endswith((".mixer.A", ".mixer.D")):
                # The token writer shares A and D between prompt and decode layouts.
                check(src.mm[a:a+n] == src.mm[begin+b.offset:begin+b.offset+n], "different recurrent coefficients")
                a = begin+b.offset
            check((begin+b.offset, b.size, t.type) == (a, n, orig.type), f"misplaced {name}")
            q = t.quantization
            if q and q.detailsType:
                scale = txt(g.tensors[q.details.scales].name)
                check(scale == name+"_scales"+("#"+view if view else ""), f"wrong scales for {name}")
            used.add(name)
        norms = [f"backbone.layers.{i}.norm.weight" for i in src.moe if f"backbone.layers.{i}.norm.weight" in named]
        check(named.keys()-used == set(norms), f"missing weights in {key}")
        expected = [] if src.inline_taps else [(src.base+b.offset, b.size) for rows in taps.values() for b in rows]
        check(external == expected, "wrong convolution views")

        states = {txt(e.name): e.tensorIndex for e in d.inputs if txt(e.name).startswith("kv_cache_")}
        outputs = {txt(e.name): e.tensorIndex for e in d.outputs}
        check(set(states) == {txt(e.name) for e in src.sig[key].inputs if txt(e.name).startswith("kv_cache_")}
              and outputs.keys() == states.keys() | ({"logits"} if key == "decode" else set()), "state signatures")
        folded = []
        for op in g.operators:
            opt = op.builtinOptions2
            if not opt:
                continue
            kind = txt(opt.name)
            sub = m.subgraphs[opt.decompositionSubgraphIndex]
            for args, slots in ((op.inputs, sub.inputs), (op.outputs, sub.outputs)):
                for a, b in zip(args, slots, strict=True):
                    x, y = g.tensors[a], sub.tensors[b]
                    check(x.type == y.type and np.array_equal(x.shape, y.shape), f"{kind} fallback shape")
            if kind == "odml.rms_norm":
                b = m.buffers[g.tensors[op.inputs[1]].buffer]
                if b.data is not None and len(b.data) == 4*src.dim:
                    folded.append(bytes(b.data))
            for i, j in pairs.get(kind, []):
                a, b = op.inputs[i], op.outputs[j]
                name = txt(g.tensors[a].name)
                check(states.pop(name) == a and outputs[name] == b
                      and np.array_equal(g.tensors[a].shape, g.tensors[b].shape), f"bad update for {name}")
        check(not states and folded == [(src.values(name, key)*np.float32(graph.Builder.gelu_s)).tobytes() for name in norms],
              f"state or expert norm mismatch in {key}")


def make_head(src, model):
    """Keep absolute external addresses, moving only the tokenizer if necessary."""
    first, size = src.base + src.first, len(src.mm)
    front = bytearray(src.mm[:src.base])
    packed, tail = graph.pack(model), b""
    expected = [r[:3] for r in src.rows]
    if len(packed) > src.first:
        tok = max((r for r in src.rows if r[1] < src.base), key=lambda r: r[1])
        check("Tokenizer" in tok[0] or tok[0].startswith("SP_"), "no room before the weights")
        for b in model.buffers:
            if b.size > 1:
                b.offset += src.base - tok[1]
        packed = graph.pack(model)
        at = (size + BLOCK - 1) // BLOCK * BLOCK
        tail = bytes(at-size) + front[tok[1]:tok[2]]
        del front[tok[1]:]
        for offset, value in ((src.lit[3], tok[1]), (tok[3], at), (tok[4], size+len(tail))):
            struct.pack_into("<Q", front, offset, value)
        expected[src.rows.index(tok)] = (tok[0], at, size+len(tail))
        expected[src.rows.index(src.lit)] = (src.lit[0], tok[1], src.lit[2])
    check(len(front)+len(packed) <= first, "new graph does not fit before the weights")
    head = bytes(front) + packed + bytes(first-len(front)-len(packed))
    check([r[:3] for r in sections(head, size+len(tail))] == expected, "section offsets changed")
    verify(src, packed, len(front))
    return head, tail


def names(out):
    """The name of the new file and the one it has until it is checked. Neither may be there."""
    part = out.with_name(out.name + ".part")
    check(not os.path.lexists(out), "output already exists")
    check(not os.path.lexists(part), f"{part.name} is there from a run that was stopped, delete it")
    return part


def write(src, out, head, tail, head_only):
    """Publish only after a separate read has matched the head, body and tail."""
    part = names(out)
    size = len(head) if head_only else len(src.mm)
    if head_only:
        tail = b""
    source, copied, whole = (hashlib.sha256() for _ in range(3))
    step = 16 << 20
    with part.open("xb") as f:
        f.write(head)
        for i in range(len(head), size, step):
            chunk = src.mm[i:min(i+step, size)]
            source.update(chunk)
            f.write(chunk)
            if (i-len(head)+step) % (256 << 20) == 0:
                f.flush()
                os.fsync(f.fileno())
        f.write(tail)
        f.flush()
        os.fsync(f.fileno())
    with part.open("rb") as f:
        check(f.read(len(head)) == head, "head readback failed")
        whole.update(head)
        while f.tell() < size:
            chunk = f.read(min(step, size-f.tell()))
            check(chunk, "body truncated")
            copied.update(chunk)
            whole.update(chunk)
        check(f.read(len(tail)+1) == tail, "tail readback failed")
        whole.update(tail)
    check(source.digest() == copied.digest(), "body SHA-256 mismatch")
    try:
        os.link(part, out)  # never over another file
        part.unlink()
    except FileExistsError:
        raise
    except OSError:  # a disk without hard links, such as exFAT
        check(not os.path.lexists(out), "output already exists")
        part.rename(out)
    if not head_only:
        print(f"Identical body ({size-len(head)} bytes) SHA-256 {copied.hexdigest()}")
    print(f"Read back {size+len(tail)} bytes, SHA-256 {whole.hexdigest()}")
    return whole.hexdigest()


def describe(src, model, products):
    mode = "products" if products else "sdpa"
    kind = "tokens" if src.tokens else "embeddings"
    experts = sorted({m.e for m in src.moe.values()})
    active = sorted({m.k for m in src.moe.values()})
    latent = sorted({m.latent for m in src.moe.values() if m.projected})
    status = " (sparse, structural check only)" if src.missing else ""
    print(f"Nemotron-H{status}, {len(src.layers)} layers, {kind}, width {src.dim}, cache {src.cache}, attention in replies: {mode}")
    h, p, s, groups, taps, _ = src.state
    q, kv, hd = src.attention
    print(f"Mamba-2 {h} heads of width {p}, state {s}, {groups} groups, {taps} taps")
    print(f"Attention {q} query and {kv} KV heads of width {hd}, experts {experts}, "
          f"active {active}, latent {latent or 'none'}")
    for d in model.signatureDefs:
        key = d.signatureKey
        print(f"{key} operators {len(src.subgraph(key).operators)} -> {len(model.subgraphs[d.subgraphIndex].operators)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--look", action="store_true")
    mode.add_argument("--head-only", type=Path, metavar="OUT")
    parser.add_argument("--decode-attention", choices=("sdpa", "products"), default="sdpa")
    args = parser.parse_args()
    if bool(args.new) == bool(args.look or args.head_only):
        parser.error("choose NEW, --look or --head-only OUT")
    products = args.decode_attention == "products"
    if args.new or args.head_only:
        names(args.new or args.head_only)
    with args.old.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        src = Source(data, f.fileno())
        check(not (src.sparse and args.new), "a complete source file is required for conversion")
        matched = recognize(src)
        model = graph.generate(src, True, products)
        if not args.look:
            check(not src.missing, "missing graph constants in sparse file")
        describe(src, model, products)
        if args.look:
            return
        head, tail = make_head(src, model)
        print(f"Matched {matched} original tensors and checked sections, weight views, folded norms and state updates")
        if tail:
            print("Tokenizer moves to the end" + (", this head alone cannot update the file" if args.head_only else ""))
        write(src, args.new or args.head_only, head, tail, bool(args.head_only))


if __name__ == "__main__":
    try:
        check(__debug__, "run Python without -O for graph checks")
        main()
    except Exception as exc:
        reason = " ".join(str(exc).split()) if isinstance(exc, (ValueError, OSError)) else ""
        if isinstance(exc, KeyError):
            reason = f"missing or unsupported decoder field {str(exc)[:100]}"
        sys.exit(f"Refused this file ({reason or 'unsupported decoder graph'}).")
