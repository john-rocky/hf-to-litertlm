"""quant_layers.py MODEL SRC OUT --shards DIR [--layers N] [--algo octav] FORM...

Reads the bf16 checkpoint one shard at a time and writes the finished weights of every layer straight away: per FORM
(w8, w4b32, w4b128) OUT/FORM.codes and OUT/FORM.scales in common.layout's order, and OUT/norms.f32. The codes and the
scales come from the quantizer library's own functions under the same recipe as quant.py; no float copy of the model and
no whole graph exists. OUT/done.jsonl lets a stopped run go on at the next layer."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ml_dtypes
import numpy as np
from litert_quantizer import qtyping, recipe_manager
from litert_quantizer.algorithms.uniform_quantize import naive_min_max_quantize, octav
from litert_quantizer.transformations.transformation_utils import pack_data

from common import LAYER, MODELS, ROLES, layout, put, role_shape
from policy import BLOCK, FLOORED, policy
from quantizer_compat import AlgorithmName, legacy_quantization
from source import Source, by_shard, order

FC = qtyping.TFLOperationName.FULLY_CONNECTED
FN = {AlgorithmName.MIN_MAX_UNIFORM_QUANT: naive_min_max_quantize, AlgorithmName.OCTAV: octav}


def quantize(weight, rules, scope):
    """(packed codes, stored scales) of one weight, as ModelModifier would write them."""
    rm = recipe_manager.RecipeManager()
    rm.load_quantization_recipe(rules)
    key, cfg = rm.get_quantization_configs(FC, scope)
    p = FN[key].get_tensor_quant_params(qtyping.OpInfo(None, FC, 0, cfg), cfg.weight_tensor_config, weight, None)
    # Axis 0 gives one scale per output channel. Blocks run along axis 1.
    assert p.quantized_dimension == (1 if p.block_size else 0), p.quantized_dimension
    assert not np.any(p.zero_point) and p.quantized_data.shape == weight.shape, p.quantized_data.shape
    codes = pack_data(p.num_bits, np.ravel(p.quantized_data).view(np.uint8))
    if p.block_size:
        return codes, p.scale.astype(ml_dtypes.bfloat16).astype(np.float16)
    return codes, np.ravel(p.scale).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("forms", nargs="+")
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--algo", default="octav")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    a = ap.parse_args()
    n, h = a.layers or MODELS[a.model]["layers"], MODELS[a.model]["hidden"]
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "done.jsonl"
    if not all((a.out / f"{f}.{kind}").exists() for f in a.forms for kind in ("codes", "scales")):
        log.unlink(missing_ok=True)  # pack.py uses the codes up; without them every layer is to be done
    finished = {json.loads(x)["layer"] for x in log.read_text().splitlines()} if log.exists() else set()
    groups = order(n)[1:-1]
    todo = [i for i in by_shard(a.src, n) if i not in finished]
    src = Source(a.model, a.src, a.shards, [groups[i] for i in todo], ahead=1 if a.model == "granite" else 2)
    fds, plans, rules = {}, {}, {}
    for f in a.forms:
        plans[f], codes, scales = layout(a.model, n, BLOCK[f])
        rules[f] = policy(f, a.algo)
        for kind, size in (("codes", codes), ("scales", scales)):
            fds[f, kind] = os.open(a.out / f"{f}.{kind}", os.O_RDWR | os.O_CREAT)
            os.truncate(fds[f, kind], size)
    fds["norms"] = os.open(a.out / "norms.f32", os.O_RDWR | os.O_CREAT)

    def one(f, i, role, weight):
        codes, scales = quantize(weight, rules[f], f"model/DecoderLayer_{i}/Linear_{role}_proj")
        w, nw, s, ns = plans[f][i, role]
        assert codes.nbytes == nw and scales.nbytes == ns, (f, role, codes.nbytes, nw, scales.nbytes, ns)
        put(fds[f, "codes"], np.ascontiguousarray(codes), w)
        put(fds[f, "scales"], np.ascontiguousarray(scales), s)
        return f"{f}/{role}", hashlib.sha256(codes).hexdigest()

    def wide(key):
        u = np.frombuffer(src.read(key), "<u2")
        assert not np.any((u & 0x7F80) == 0x7F80), f"non-finite value in {key}"
        return (u.astype("<u4") << 16).view("<f4").reshape(src.info(key)["shape"])

    t0 = time.time()
    with legacy_quantization(), ThreadPoolExecutor(a.threads) as pool:
        for at, i in enumerate(todo):
            jobs = []
            for role, keys in ROLES.items():
                weight = np.concatenate([wide(f"model.layers.{i}.{k}.weight") for k in keys])
                assert list(weight.shape) == role_shape(a.model, role)
                jobs += [pool.submit(one, f, i, role, weight) for f in a.forms]
                del weight
            shas = dict(j.result() for j in jobs)
            del jobs
            for j, k in enumerate(LAYER[7:]):
                put(fds["norms"], wide(f"model.layers.{i}.{k}.weight"), (2 * i + j) * h * 4)
            for fd in fds.values():
                os.fdatasync(fd)
            with log.open("a") as f:
                f.write(json.dumps(dict(layer=i, algo=a.algo, codes=shas)) + "\n")
            src.done(at)
            print(f"layer {i} {time.time() - t0:.0f} s", flush=True)
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    assert sorted(r["layer"] for r in recs) == list(range(n)) and {r["algo"] for r in recs} == {a.algo}
    assert all({k.split("/")[0] for k in r["codes"]} >= set(a.forms) for r in recs), "an earlier run had fewer forms"
    print("LAYERS DONE", a.model, n, a.forms, "floored block scales in this run", FLOORED[0])


main()
