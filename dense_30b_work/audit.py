"""audit.py MODEL SRC SHARDS OUT_DIR FILE.litertlm...: is every weight of each file the source's, at the bits we claim?

One pass over the checkpoint for all files. Per file: the sections with sizes and sha256; the tokenizer unpacked against
the author's tokenizer.json; per signature the op and composite counts, and that all signatures read the same bytes; per
weight of the decode signature the bits, the block and |stored - source| against its scale (int8: at most half a step
everywhere; int4: at most half a step where the weight is inside the block's range, and the number clipped); the norm
weights; the embedder's table = the decode signature's."""
import collections
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import mkl_warm  # noqa: F401  before any other torch call
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from common import LAYER, MODELS, ROLES
from positions import trace
from lmfile import LmFile, layers_of
from source import Source, by_shard, order

name, folder, shards, out = sys.argv[1], *map(Path, sys.argv[2:5])
m = MODELS[name]
n = json.loads((folder / "config.json").read_text())["num_hidden_layers"]


class Audit:
    def __init__(self, path):
        self.path, self.lm = path, LmFile(path)
        lm, rep = self.lm, dict(file=str(path), bytes=path.stat().st_size, sections=[], signatures={}, layers=n)
        self.rep = rep
        for s in lm.sections:
            sha = lm.sha(s)
            assert s["sha256_header"] == sha, ("the header has another digest, or none, for this section", s)
            rep["sections"].append({k: s[k] for k in ("type", "model_type", "begin", "bytes")} | {"sha256": sha})
        print(path.name, "header digests equal the bytes in", len(lm.sections), "of", len(lm.sections), "sections", flush=True)
        blob = lm.raw(lm.section("HF_Tokenizer_Zlib"))
        own = (folder / "tokenizer.json").read_bytes()
        assert int.from_bytes(blob[:8], "little") == len(own) and zlib.decompress(blob[8:]) == own
        rep["tokenizer"] = "unpacks to the author's tokenizer.json, byte for byte"
        meta = LlmMetadata.FromString(lm.raw(lm.section("LlmMetadataProto")))
        rep["metadata"] = dict(max_num_tokens=meta.max_num_tokens, stops=[list(s.token_ids.ids) for s in meta.stop_tokens],
                               channels=[(c.channel_name, c.start, c.end) for c in meta.channels],
                               start_token=meta.HasField("start_token"), min_runtime_version=meta.min_runtime_version,
                               template_bytes=len(meta.jinja_prompt_template.encode()))
        self.g = g = lm.graph()
        sigs = {k: g.signature(k) for k in g.sigs}
        layers, head, emb = layers_of(sigs["decode"]["weights"], n, m)
        self.emb = emb
        places = {tuple(w["place"]) for w in sigs["decode"]["weights"]}
        assert len(places) == 4 * n + 2, "decode's weights are not all different"
        for k, s in sigs.items():
            fc = [w for w in s["weights"] if w["op"] == "FULLY_CONNECTED"]
            assert {tuple(w["place"]) for w in s["weights"]} <= places, k
            if k != "decode":  # the same weights in the same order, layer by layer
                have = [tuple(w["place"]) for w in fc]
                assert 4 * (n - 1) < len(fc) <= 4 * n and have == [tuple(w["place"]) for r in layers for w in r.values()][:len(fc)], (k, len(fc))
            rep["signatures"][k] = dict(fully_connected=len(fc), embedding_lookup=s["ops"].get("EMBEDDING_LOOKUP", 0),
                                        composites=s["composites"],
                                        bits=dict(collections.Counter(f"{w['dtype']}/{w['block'] or 'channel'}" for w in s["weights"])))
            what, faults = trace(g, k)
            assert not faults, (k, "a position becomes a float", faults[:4])
            rep["signatures"][k]["from_input_pos"] = what
            print(path.name, k, rep["signatures"][k], flush=True)
        self.weights = {(0, "embedding"): emb, (n + 1, "head"): head} | {(i + 1, r): w for i, vector in enumerate(layers) for r, w in vector.items()}
        self.stat = collections.defaultdict(lambda: dict(weights=0, clipped=0, worst_steps=0.0, form=set()))
        self.small = collections.Counter(bytes(g.bytes_of(t)) for sg in range(g.m.SubgraphsLength())
                                         for t in (g.m.Subgraphs(sg).Tensors(i) for i in range(g.m.Subgraphs(sg).TensorsLength()))
                                         if (p := g.place(t)) and p[1] == 4 * m["hidden"])

    def compare(self, key, ref):
        w, g = self.weights[key], self.g
        four, vectors = w["dtype"] == "INT4", w["shape"][0]
        assert list(ref.shape) == w["shape"] and np.isfinite(w["scales"]).all() and (w["scales"] >= (2**-14 if w["block"] else 1e-12)).all()
        lo, hi, worst, clipped = (-8.5, 7.5, 0.0, 0) if four else (-127.5, 127.5, 0.0, 0)
        for at in range(0, vectors, 4096):
            to = min(at + 4096, vectors)
            c = torch.from_numpy(g.codes(w, at, to).copy()).float()
            s = torch.from_numpy(w["scales"][at:to].copy()).unsqueeze(-1)
            x = ref[at:to].float().view(c.shape[0], s.shape[1], -1) / s
            inside = (x >= lo) & (x <= hi)
            worst = max(worst, float(torch.where(inside, (c.view(x.shape) - x).abs(), 0.0).max()))
            clipped += int((~inside).sum())
        s = self.stat[key[1]]
        s["weights"] += ref.numel()
        s["clipped"] += clipped
        s["worst_steps"] = max(s["worst_steps"], worst)
        s["form"].add(f"{w['dtype']}/{w['block'] or 'channel'}")
        assert worst <= 0.5 + 2e-3 and (four or clipped == 0), (self.path, key, worst, clipped)

    def norm(self, key, raw):
        x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).tobytes()
        assert self.small[x], (self.path, key, "not in the graph")

    def finish(self):
        rep, lm, g, emb = self.rep, self.lm, self.g, self.emb
        rep["weights"] = {k: {**v, "form": sorted(v["form"])} for k, v in self.stat.items()}
        rep["norms"] = f"{2 * n + 1} norm weights found, bit for bit"
        for k, v in rep["weights"].items():
            print(self.path.name, k, v, flush=True)
        if any(s["type"] == "TFLiteModel" and s["model_type"].endswith("embedder") for s in lm.sections):
            e = lm.graph("embedder")
            tables = {tuple(w["place"]) for k in e.sigs for w in e.signature(k)["weights"]}
            one = e.signature(next(iter(e.sigs)))["weights"][0]
            assert len(tables) == 1 and np.array_equal(e.codes(one), g.codes(emb)) and np.array_equal(one["scales"], emb["scales"])
            rep["embedder"] = "same table as decode, " + ("one shared copy" if tables == {tuple(emb["place"])} else "two copies")
            print(self.path.name, rep["embedder"])
        (out / f"{self.path.name}.audit.json").write_text(json.dumps(rep, indent=1))
        print("AUDIT PASS", self.path, rep["bytes"], flush=True)


files = [Audit(Path(p)) for p in sys.argv[5:]]
groups = order(n)
turn = [0, n + 1, *[i + 1 for i in by_shard(folder, n)]]  # token table, norm and head, then the layers
src = Source(name, folder, shards, [groups[at] for at in turn], ahead=1 if name == "granite" else 3)


def ref(keys):
    return torch.cat([torch.frombuffer(src.read(k), dtype=torch.bfloat16).view(src.info(k)["shape"]) for k in keys])


for step, at in enumerate(turn):
    todo = {"embedding": groups[0]} if at == 0 else {"head": ["lm_head.weight"]} if at > n else {
        r: [f"model.layers.{at - 1}.{k}.weight" for k in ks] for r, ks in ROLES.items()}
    for role, keys in todo.items():
        x = ref(keys)
        for f in files:
            f.compare((at, role), x)
    for k in [f"model.layers.{at - 1}.{k}.weight" for k in LAYER[7:]] if 0 < at <= n else ["model.norm.weight"] if at > n else []:
        for f in files:
            f.norm(k, src.read(k))
    src.done(step)
    print("compared group", at, flush=True)
for f in files:
    f.finish()
