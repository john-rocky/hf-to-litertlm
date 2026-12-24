"""build.py k2|nm mixed_int4|int4|int8|float_fc --out FILE.litertlm [--ckpt DIR | --local DIR] [--threads 8] [--layers 0,3] [--cache 4096] [--act fp16|fp32]

One pass: fetch a shard, check its sha256, quantize its tensors and write them straight to their place in the finished file, delete the
shard. No packed copy exists beside the file. At the same time eight texts go through the author's own layer code twice, with the source
weights and with the weights read back from the file and dequantized; the logits of both are kept for check_logits.py.

The .litertlm: LlmMetadata, the tokenizer, then one TFLiteModel section = flatbuffer (in a reserve of --reserve MiB) + the weight region
(Buffer.offset / size). The container's header, uuid and section sha256 come from litert_lm_builder 0.21.0.
A stopped run starts again at the first layer that is not done.

--int4-from FILE makes the int4 form from a finished mixed_int4 FILE: the layers are the same in both, so they are copied, and only the token
table (and K2's head) is quantized anew. The result has the same model section as a pass of its own.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch, mkl_warm  # noqa: E401,F401  mkl_warm before any other torch call (a CPU without AVX2 can die in MKL otherwise)
import torch.nn.functional as F

import common as C
import metadata
from authors import Source
from graph import Decoder
from plan import CONST, FORMS, Cfg, Plan
from texts import token_ids

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("form")
ap.add_argument("--out", required=True)
ap.add_argument("--layers")
ap.add_argument("--xscale", default="f16")
ap.add_argument("--rule", default="q4_ls", help="int4 rule of the attention, dense and shared weights, the token table and the head")
ap.add_argument("--xrule", default="q4_ls", help="int4 rule of the experts")
ap.add_argument("--cache", type=int, default=4096)
ap.add_argument("--act", default="fp16")
ap.add_argument("--reserve", type=int, default=80)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--length", type=int, default=176)
ap.add_argument("--ckpt", help="the folder the shards pass through (default: ckpt_MODEL here)")
ap.add_argument("--local", help="a folder that holds a whole checkpoint, for example one of tiny.py; nothing is fetched or deleted")
ap.add_argument("--int4-from", metavar="FILE", help="form int4 only: a finished mixed_int4 file with its FILE.work folder; its layers are copied")
a = ap.parse_args()
torch.set_num_threads(a.threads)
pool = ThreadPoolExecutor(a.threads, initializer=torch.set_num_threads, initargs=(1,))  # one thread each: else every worker starts a.threads more

out = os.path.abspath(a.out)
work = out + ".work"
os.makedirs(work, exist_ok=True)
repo = C.Repo(a.model, a.local or a.ckpt or "ckpt_" + a.model, bool(a.local))
c = Cfg(a.model, repo.config)
plan = Plan(c, a.form, [int(x) for x in a.layers.split(",")] if a.layers else None, a.xscale)
plan.dump(os.path.join(work, "plan.json"))
src = Source(a.model, repo.dir)
ids = torch.tensor(token_ids(repo.dir, a.length, src.cfg.bos_token_id)) % c.vocab  # (% only matters for the tiny test models)
RESERVE = a.reserve << 20
info = {"model": a.model, "repo": repo.repo, "rev": repo.rev, "form": a.form, "rule": a.rule, "xrule": a.xrule, "xscale": a.xscale,
        "cache": a.cache, "act": a.act, "layers": plan.layers, "region": plan.size}

# ---- the container's front part has a fixed size, so the weights' place is known now
front = metadata.sections(a.model, repo, a.cache, work)
SEC = metadata.model_section_offset(front, a.act)
W0 = SEC + RESERVE
total = W0 + plan.size
C.log("plan", a.form, "region", plan.size, "file", total, "model section at", SEC)
part = out + ".part"
fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
os.posix_fallocate(fd, 0, total)


unsynced = [0]


def wr(name, field, t):
    e = plan.e[name]
    raw = memoryview(np.ascontiguousarray(t.numpy())).cast("B")
    size, off = (e["bytes"], e["off"]) if field == "w" else (e["sbytes"], e["soff"])
    assert raw.nbytes == size, (name, field, raw.nbytes, size)
    done = 0
    while done < size:  # synced every 64 MiB, so that 20 GB of unwritten data never piles up in memory
        done += os.pwrite(fd, raw[done:done + (64 << 20)], W0 + off + done)
        unsynced[0] += min(size, 64 << 20)
        if unsynced[0] >= 64 << 20:
            os.fdatasync(fd)
            unsynced[0] = 0


def rd(off, size, dtype):
    b = bytearray(size)
    v, done = memoryview(b), 0
    while done < size:
        n = os.preadv(fd, [v[done:done + (1 << 30)]], W0 + off + done)
        assert n > 0
        done += n
    return torch.frombuffer(b, dtype=dtype)


# ---- writing
def put(name, w, side):
    """A 2-D weight [R, C] (any float type)."""
    e = plan.e[name]
    assert list(w.shape) == e["shape"], (name, w.shape, e["shape"])
    if e["kind"] == "fp32":
        wr(name, "w", w.float())
    elif e["kind"] == "pc8":
        q, s = C.quant_rows("q8", w, pool)
        wr(name, "w", q)
        side[name + ".scales"] = s.numpy()
    else:
        q, s = C.quant_rows(a.rule, w, pool)
        wr(name, "w", C.pack4(q))
        wr(name, "s", s)


def put_experts(name, get, pad=0):
    """get(e) -> [O, I]; stored as [O, E, 1, I + pad], the padded codes 0 with scale 1."""
    e = plan.e[name]
    O, E, _, I = e["shape"]
    four = e["kind"] == "x4"
    codes = torch.empty((O, E, I // 2), dtype=torch.uint8) if four else torch.empty((O, E, I), dtype=torch.int8)
    st = torch.float16 if e["stype"] == "f16" else torch.float32
    scales = torch.ones((O, E, e["sshape"][-1]), dtype=st)

    def one(i):
        w = get(i).float()
        assert list(w.shape) == [O, I - pad], (name, w.shape)
        q, s = C.QUANT[a.xrule if four else "q8"][0](w)
        if pad:
            q = torch.cat([q, torch.zeros((O, pad), dtype=torch.int8)], 1)
        codes[:, i] = C.pack4(q) if four else q
        s = s if four else s[:, None]
        scales[:, i, :s.shape[1]] = s.to(st)
    torch.set_num_threads(1)
    list(pool.map(one, range(E)))
    torch.set_num_threads(a.threads)
    wr(name, "w", codes)
    wr(name, "s", scales)


def put_shared_constants():
    """K2: "vu" reads the constant channel (1.0 for every output), "vd" is the identity on the first O outputs."""
    D = c.D + CONST
    for name, (O, I) in (("vu", (c.O, D)), ("vd", (D, c.O))):
        q = torch.zeros((O, I), dtype=torch.int8)
        if name == "vu":
            q[:, c.D] = 1
        else:
            q[torch.arange(c.O), torch.arange(c.O)] = 1
        e = plan.e[name]
        x = C.pack4(q) if e["kind"] == "x4" else q
        wr(name, "w", x[:, None].expand(-1, c.VE, -1).contiguous())
        wr(name, "s", torch.ones(e["sshape"], dtype=torch.float16 if e["stype"] == "f16" else torch.float32))


# ---- reading back
def back(name, side, cpu=False):
    e = plan.e[name]
    sh = e["shape"]
    if e["kind"] == "fp32":
        return rd(e["off"], e["bytes"], torch.float32).reshape(sh)
    if e["kind"] == "pc8":
        return C.deq8(rd(e["off"], e["bytes"], torch.int8).reshape(sh), torch.from_numpy(side[name + ".scales"]))
    q = C.unpack4(rd(e["off"], e["bytes"], torch.uint8).reshape(sh[0], -1))
    s = rd(e["soff"], e["sbytes"], torch.float16).reshape(sh[0], -1)
    return C.deq4(q, s.to(torch.bfloat16).float() if cpu else s)


def back_experts(name, pad=0):
    e = plan.e[name]
    O, E, _, I = e["shape"]
    s = rd(e["soff"], e["sbytes"], torch.float16 if e["stype"] == "f16" else torch.float32).reshape(O, E, -1)
    raw = rd(e["off"], e["bytes"], torch.uint8 if e["kind"] == "x4" else torch.int8).reshape(O, E, -1)

    def one(i):
        w = C.deq4(C.unpack4(raw[:, i]), s[:, i]) if e["kind"] == "x4" else C.deq8(raw[:, i], s[:, i, 0])
        assert not pad or not w[:, I - pad:].any()
        return w[:, :I - pad].contiguous()
    return list(pool.map(one, range(E)))


def half_split(w):
    """Cohere rotates neighbouring pairs of a head, odml.rope the two halves: reorder a head's rows (even, then odd). q and k change alike,
    so q . k does not change."""
    R = w.reshape(-1, c.hd, w.shape[-1])
    return torch.cat([R[:, 0::2], R[:, 1::2]], 1).reshape(w.shape)


def half_join(w):
    R = w.reshape(-1, c.hd, w.shape[-1])
    r = torch.empty_like(R)
    r[:, 0::2], r[:, 1::2] = R[:, :c.hd // 2], R[:, c.hd // 2:]
    return r.reshape(w.shape)


def put_layer(l, t):
    """t: the layer's source tensors by their short names."""
    p, side = f"L{l}.", {}
    parts, _ = c.attn_parts(l)
    rot = half_split if c.key == "nm" else (lambda w: w)
    pick = {"q": lambda: rot(t["self_attn.q_proj.weight"]), "k": lambda: rot(t["self_attn.k_proj.weight"]),
            "v": lambda: t["self_attn.v_proj.weight"], "gate": lambda: t["self_attn.gate_proj.weight"]}
    put(p + "attn", torch.cat([pick[n]() for n in parts]), side)
    put(p + "o", t["self_attn.o_proj.weight"], side)
    side[p + "in_norm"] = t["input_layernorm.weight"].float().numpy()
    if c.key == "k2":
        side[p + "post_norm"] = t["post_attention_layernorm.weight"].float().numpy()
    if l in c.dense:
        put(p + "gu", torch.cat([t["mlp.gate_proj.weight"], t["mlp.up_proj.weight"]]), side)
        put(p + "d", t["mlp.down_proj.weight"], side)
        return side
    if c.VE:
        put(p + "vrouter", t["self_attn.v_router.weight"], side)
        side[p + "vbias"] = t["self_attn.v_router.bias"].float().numpy()
        put_experts(p + "vx", lambda e: t[f"self_attn.v_experts.{e}.weight"], CONST)
        side[p + "bias"] = t["mlp.gate.bias"].float().numpy()
    put(p + "router", t["mlp.gate.weight"], side)
    for n, m in (("xg", "gate"), ("xu", "up"), ("xd", "down")):
        put_experts(p + n, lambda e, m=m: t[f"mlp.experts.{e}.{m}_proj.weight"])
    if c.shared:
        put(p + "sgu", torch.cat([t["mlp.shared_experts.gate_proj.weight"], t["mlp.shared_experts.up_proj.weight"]]), side)
        put(p + "sd", t["mlp.shared_experts.down_proj.weight"], side)
    return side


def plain_back(l, side, cpu=False):
    """The plain projections as they stand in the file, under the source's names. cpu: with the block scales as XNNPACK keeps them."""
    p, r = f"L{l}.", {}
    unrot = half_join if c.key == "nm" else (lambda w: w)
    f = back(p + "attn", side, cpu)
    for n, (b, k) in c.attn_parts(l)[0].items():
        w = f[b:b + k]
        r[f"self_attn.{n}_proj.weight"] = unrot(w) if n in "qk" else w
    r["self_attn.o_proj.weight"] = back(p + "o", side, cpu)
    m, gu, dn = ("mlp.", "gu", "d") if l in c.dense else ("mlp.shared_experts.", "sgu", "sd")
    if l in c.dense or c.shared:
        r[m + "gate_proj.weight"], r[m + "up_proj.weight"] = back(p + gu, side, cpu).chunk(2)
        r[m + "down_proj.weight"] = back(p + dn, side, cpu)
    return r


def layer_back(l, t, side):
    """The layer's weights as they stand in the file, under the source's names."""
    p, r = f"L{l}.", plain_back(l, side)
    for k in t:
        if k.endswith(("layernorm.weight", ".bias")):
            r[k] = t[k].float()
    if l in c.dense:
        return r
    if c.VE:
        r["self_attn.v_router.weight"] = back(p + "vrouter", side)
        for e, w in enumerate(back_experts(p + "vx", CONST)):
            r[f"self_attn.v_experts.{e}.weight"] = w
    r["mlp.gate.weight"] = back(p + "router", side)
    for n, m in (("xg", "gate"), ("xu", "up"), ("xd", "down")):
        for e, w in enumerate(back_experts(p + n)):
            r[f"mlp.experts.{e}.{m}_proj.weight"] = w
    return r


def cpu_round(x):
    """What XNNPACK does to the input of an int4 or int8 projection: int8 per token, 255 steps between min and max."""
    lo, hi = x.amin(-1, keepdim=True).clamp(max=0), x.amax(-1, keepdim=True).clamp(min=0)
    s = torch.where(hi > lo, (hi - lo) / 255, torch.ones_like(lo))
    z = torch.round(-128 - lo / s)
    return (torch.clamp(torch.round(x / s) + z, -128, 127) - z) * s


def as_on_cpu(layer, l, side):
    """Turns the author's layer with the file's weights into what the CPU computes from them."""
    if FORMS[a.form][1] == "fp32":
        return layer
    for n, w in plain_back(l, side, True).items():
        m = layer.get_submodule(n[:-len(".weight")])
        m.weight = torch.nn.Parameter(w, requires_grad=False)
        m.register_forward_pre_hook(lambda mod, args: (cpu_round(args[0]),) + args[1:])
    return layer


# ---- the pass
t0 = time.time()
prog = os.path.join(work, "state.pt")
st = torch.load(prog, weights_only=False) if os.path.exists(prog) else None
if st and (st["plan"] != plan.size or st["length"] != a.length or st["rules"] != (a.rule, a.xrule)):
    raise SystemExit("the work folder belongs to another build")
side = st["side"] if st else {}
todo = [l for l in plan.layers if not (st and l in st["done"])]
base = None
if a.int4_from:
    if not os.path.exists(a.int4_from + ".work/state.pt") or not os.path.exists(a.int4_from):
        raise SystemExit(f"--int4-from: {a.int4_from} and its .work folder must both be there")
    old = json.load(open(a.int4_from + ".work/plan.json"))
    base = torch.load(a.int4_from + ".work/state.pt", weights_only=False)
    same = old["tail"] == plan.tail and all(old["entries"].get(n) == plan.e[n] for n in plan.order if n not in ("embed", "head"))
    if not (same and (a.form, old["form"], old["layers"]) == ("int4", "mixed_int4", plan.layers) and set(base["done"]) == set(plan.layers)
            and (base["length"], base["rules"]) == (a.length, (a.rule, a.xrule))):
        raise SystemExit("--int4-from: form int4 only, and FILE must be a finished mixed_int4 file of the same model, made with the same options")
if base and not st:
    sec = [r for r in metadata.read_sections(a.int4_from) if r["type"] == "TFLiteModel"][0]
    with open(a.int4_from, "rb") as f:
        f.seek(sec["begin"] + sec["bytes"] - old["size"])  # the weights are the end of the section
        n = 0
        while n < plan.tail:
            b = f.read(min(plan.tail - n, 64 << 20))
            assert b, "FILE ends early"
            n += os.pwrite(fd, b, W0 + n)
            f.seek(sec["begin"] + sec["bytes"] - old["size"] + n)
            os.fdatasync(fd)
    side.update({k: v for k, v in base["side"].items() if not k.startswith(("embed.", "head."))})
    C.log("layers copied from", a.int4_from)
elif c.VE and not st:
    put_shared_constants()


def layers():
    """(layer, its source tensors), the token table first. With --int4-from only the norms and biases are read again, from the side table."""
    if not base:
        yield from C.stream_layers(repo, layers=todo)
        return
    yield from C.stream_layers(repo, layers=[])
    names = {"in_norm": "input_layernorm.weight", "post_norm": "post_attention_layernorm.weight", "bias": "mlp.gate.bias", "vbias": "self_attn.v_router.bias"}
    for l in todo:
        yield l, {f"model.layers.{l}.{full}": torch.from_numpy(side[f"L{l}.{n}"]) for n, full in names.items() if f"L{l}.{n}" in side}


top = None
for l, t in layers():
    if l == "top":
        top = t
        if not st:
            put("embed", top["model.embed_tokens.weight"], side)
            if not c.tied:
                put("head", top["lm_head.weight"], side)
            side["norm"] = top["model.norm.weight"].float().numpy()
            E = back("embed", side)
            st = {"plan": plan.size, "length": a.length, "rules": (a.rule, a.xrule), "side": side, "done": [],
                  "x": top["model.embed_tokens.weight"][ids].float(), "y": E[ids].float(), "z": E[ids].float()}
            del E
            torch.save(st, prog)
        C.log("top done")
        continue
    p = f"model.layers.{l}."
    t = {k[len(p):]: v for k, v in t.items()}
    if not base:
        side.update(put_layer(l, t))
    with torch.no_grad():
        st["x"] = base["x"] if base else src.run(src.layer(l, {k: v.float() for k, v in t.items()}), st["x"])
        ly = src.layer(l, layer_back(l, t, side))
        st["y"] = src.run(ly, st["y"])
        st["z"] = src.run(as_on_cpu(ly, l, side), st["z"])
        del ly
    st["done"].append(l)
    torch.save(st, prog + ".tmp")
    os.replace(prog + ".tmp", prog)
    if base and l != plan.layers[-1]:
        C.log("layer", l, f"{time.time() - t0:.0f}s read back")  # the source's values are there for the end of the last layer only
        continue
    # "gap" is one number over all positions, so a few positions with a very large norm rule it; the median over positions is what most tokens see
    nx, nd = st["x"].norm(dim=-1).flatten(), (st["x"] - st["y"]).norm(dim=-1).flatten()
    top_ = int(nx.argmax())
    C.log("layer", l, f"{time.time() - t0:.0f}s", f"gap {float(nd.norm() / nx.norm()):.4f} median {float((nd / nx).median()):.4f}",
          f"largest norm {float(nx[top_]):.0f} at text {top_ // ids.shape[1]} position {top_ % ids.shape[1]}, its gap {float(nd[top_] / nx[top_]):.4f}, median norm {float(nx.median()):.1f}")

# ---- the logits of the source and of the file's own weights, through the author's code, one text at a time
with torch.no_grad():
    nw, hk = top["model.norm.weight"], "embed" if c.tied else "head"
    hs = top.get("lm_head.weight", top["model.embed_tokens.weight"]).float()
    hf = back(hk, side)
    sel = {"ids": ids, "source": [], "file": [], "cpu": []}
    top1, gap, kl, nll = 0, 0.0, [], {"source": [], "file": []}
    for i in range(len(ids)):
        ls, lf = (F.linear(src.final_norm(nw, st[k][i:i + 1])[0], h) for k, h in (("x", hs), ("y", hf)))
        ps, pf = F.log_softmax(ls, -1), F.log_softmax(lf, -1)
        top1 += int((ls.argmax(-1) == lf.argmax(-1)).sum())
        gap = max(gap, float((ls - lf).abs().max()))
        kl.append((ps.exp() * (ps - pf)).sum(-1))
        for k, p in (("source", ps), ("file", pf)):
            nll[k].append(-p[:-1].gather(-1, ids[i, 1:, None]))
        if i < 5:  # kept for check_logits.py: text 0 at positions 0-127, texts 1-4 at 128-159
            u = slice(0, 128) if i == 0 else slice(128, 160)
            sel["source"].append(ls[u].clone())
            sel["file"].append(lf[u].clone())
    del hs, hf
    hf = back(hk, side, True)
    for i in range(5):
        x = src.final_norm(nw, st["z"][i:i + 1])[0][slice(0, 128) if i == 0 else slice(128, 160)]
        sel["cpu"].append(F.linear(x if plan.e[hk]["kind"] == "fp32" else cpu_round(x), hf))
    del hf
    stats = {"positions": int(ids.numel()), "top1": top1, "max_logit_gap": gap, "kl": float(torch.cat(kl).mean()),
             "ppl_source": float(torch.cat(nll["source"]).mean().exp()), "ppl_file": float(torch.cat(nll["file"]).mean().exp())}
torch.save(sel, os.path.join(work, "logits.pt"))
del sel
info["weights_alone"] = stats
C.log("weights alone, through the author's code:", json.dumps(stats))
# ---- the graph and the container
raw = Decoder(c, plan, side, a.cache, RESERVE).build()
C.log("flatbuffer", len(raw), "B of", RESERVE)
os.fsync(fd)
os.close(fd)
info["flatbuffer"] = len(raw)
metadata.write_container(front, part, SEC, raw + bytes(RESERVE - len(raw)), W0 - SEC + plan.size, a.act)
os.replace(part, out)
info["bytes"] = os.path.getsize(out)
info["sha256"] = C.sha256(out)
info["sections"] = metadata.read_sections(out)
info["seconds"] = round(time.time() - t0)
json.dump(info, open(out + ".json", "w"), indent=1)
C.log(json.dumps({k: info[k] for k in ("bytes", "sha256", "seconds")}))
print("BUILD_DONE", out)
