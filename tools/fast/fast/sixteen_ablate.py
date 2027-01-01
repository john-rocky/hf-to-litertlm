"""One intervention at a time, keeping each column's own history and inputs."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import precision, progress
from .container import Container
from .errors import Refused, Unusable
from .sixteen import MODES, Walk, decode_call, decoder, judge
from .sixteen_ops import PRODUCT, SDPA
from .sixteen_read import sample_positions

GROUPS = ("products", "state", "norms", "attention", "softmax", "rotation")
BMM = ("odml.runtime_bmm", "BATCH_MATMUL")
FUSED = (SDPA, "odml.sdpa_transposed")


def groups(call):
    """Residual adds feed the stream norms. Mask and rotary adds do not."""
    result = {name: set() for name in GROUPS}
    ops = call.graph.operators
    stream = {op.inputs[0] for op in ops if op.kind == "odml.rms_norm"}
    for op in ops:
        if op.kind == PRODUCT:
            result["products"].add(op)
        if op.kind == "ADD" and op.outputs[0] in stream:
            result["state"].add(op)
        if op.kind == "odml.rms_norm":
            result["norms"].add(op)
        if op.kind in BMM + FUSED:
            result["attention"].add(op)
        if op.kind == "SOFTMAX" or op.kind in FUSED:
            result["softmax"].add(op)
        if op.kind in precision.ROTATIONS:
            result["rotation"].add(op)
    return result


def together(walks):
    """Reuse the weight bytes across trials. Each column has its own inputs and cache."""
    from .sixteen_product import project

    first = walks[0]
    if first.feedback or first.n > min(32, first.batch, 524288 // first.slots):
        return [w.run(w.batch) for w in walks]
    progress.step("checking operator groups together")
    for w in walks:
        w.used = min(w.slots, (int(w.pos.max()) // 128 + 1) * 128)
    steps = [w.steps() for w in walks]
    results = [None] * len(walks)
    while True:
        jobs, done = [], []
        for i, step in enumerate(steps):
            try:
                xs, shape = step.send(results[i])
            except StopIteration as end:
                done.append(end.value)
                continue
            if walks[i].wide:
                results[i] = walks[i].product(xs, shape)
            else:
                jobs.append((i, xs))
        if done:
            if len(done) != len(walks):
                raise Refused("the operator trials reached different products")
            return done
        # The same operator has the same weights and output shape in every walk.
        x = [np.concatenate([xs[0][j] for _, xs in jobs]) for j in range(3)]
        y = project(x, jobs[0][1][1][0], first.pool, first.coarse)
        for (i, xs), part in zip(jobs, np.split(y, len(jobs), axis=1), strict=True):
            result = part.reshape(3, first.n, *shape)
            if len(xs) > 2 and xs[2][0] is not None:
                for z, bias in zip(result, xs[2]):
                    z += bias
            results[i] = result


def trials(call, container, threads, pieces, selected=GROUPS, coarse=True, memory=None):
    """The difference is relative to the baseline on the same tokens, in nats."""
    from . import sixteen_memory

    partitions = groups(call)
    memory = memory or sixteen_memory.plan(call, pieces, threads, 1 + sum(bool(partitions.get(g)) for g in selected))
    with ThreadPoolExecutor(memory["threads"]) as pool, np.errstate(all="ignore"):
        walks = {}
        for name in ("baseline", *selected):
            walk = Walk(call, pieces, pool, container, coarse)
            walk.widen = partitions.get(name, set())
            walk.ablation = name
            walk.batch = memory["text_tokens"]
            if name == "baseline" or walk.widen:
                walks[name] = walk
        measured = dict(zip(walks, together(list(walks.values())), strict=True))
        for name in ("baseline", *selected):
            if name not in walks:
                result = dict(operators=0)
                if name == "norms":
                    result["reason"] = "This command cannot switch this model's norms."
                yield name, result
                continue
            walk = walks[name]
            line = judge(walk, *measured[name])
            scores = {mode: column["details"] for mode, column in line.details["columns"].items()}
            if name == "baseline":
                base = scores
            result = dict(operators=len(walk.widen))
            for mode in MODES[1:]:
                score = scores[mode]
                if "invalid" in score:
                    raise Refused("invalid logits in " + name)
                result[mode] = {k: score[k] for k in ("mean_kl", "worst_kl", "changed", "tokens")}
                result[mode]["removed"] = base[mode]["mean_kl"] - score["mean_kl"]
                if "failure" in score:
                    result[mode]["failure"] = score["failure"]
            yield name, result


def run(args):
    if args.pieces or args.reading or args.graph_only or args.file.startswith("https://"):
        raise Unusable("--ablate needs a local file and uses the standard token sample")
    container = Container(args.file)
    call = decode_call(decoder(container))
    precision.check_cache(call)
    pieces = sample_positions(container, call.inputs["mask"].shape[-1])
    from . import sixteen_memory

    memory = sixteen_memory.plan(call, pieces, args.threads, 1 + sum(bool(v) for v in groups(call).values()))
    report = {}
    if not args.json:
        print("Mean KL and reduction from baseline, in nats, for fp16 and fp16_fp32_accum")
    for group, row in trials(call, container, args.threads, pieces, memory=memory):
        report[group] = row
        if not args.json:
            fields = [f"{row[m]['mean_kl']:.6g} ({row[m]['removed']:+.6g})" for m in MODES[1:] if m in row]
            print(f"{group:12}", "  ".join(fields) or row.get("reason", "no matching operators"), flush=True)
    advice = "Check changes on the target GPU. These effects overlap and cannot be added."
    if args.json:
        print(json.dumps(dict(trials=report, next=advice, **sixteen_memory.measured(memory, pieces)), allow_nan=False))
    else:
        print("next     ", advice)
    return 0
