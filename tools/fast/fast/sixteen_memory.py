"""Plan the three decode calculations together, from the stored graph."""
from math import prod

from . import parallel, tiles
from .check_stopped import NotFinished
from .cpu_budget import PROCESS
from .sixteen_ops import CACHE, PRODUCT, STATE


def plan(call, pieces, threads, trials=1):
    slots = call.inputs["mask"].shape[-1]
    count = sum(len(ids) - 1 for ids in pieces.values())
    longest = max(len(ids) - 1 for ids in pieces.values())
    history = state = width = output_bits = 0
    largest = max(slots, 4096)
    # History holds only the occupied rows of each key and value. A recurrent
    # state, in contrast, is carried in full across a cut in the token sample.
    for name, tensor in call.inputs.items():
        if name.startswith(("kv_cache_k_", "kv_cache_v_")):
            history += prod(tensor.shape) // slots * min(slots, longest)
        elif name.startswith("kv_cache_"):
            state += prod(tensor.shape)
    vocab = call.outputs["logits"].shape[-1]
    for op in call.graph.operators:
        if op.kind == PRODUCT and len(op.inputs) >= 2 and op.inputs[1] is not None:
            weight = op.inputs[1]
            if len(weight.shape) == 2:
                rows, columns = weight.shape
                width = max(width, columns)
                if rows == vocab:
                    from .old_graph import BITS
                    output_bits = BITS.get(weight.type)
        if op.kind not in CACHE | STATE:
            for t in op.outputs:
                if t is not call.outputs["logits"]:
                    largest = max(largest, prod(t.shape))
    # Three precisions, the previous state during an update and the summaries
    # for all positions. Portable products expand up to 512 rows at a time.
    fixed = PROCESS + trials * (24 * (history + state) + 256 * count)
    worker = 512 * width * 16
    per_token = trials * (96 * largest + 48 * width)
    free = parallel.available()
    tile = tiles.current.get()
    limit = min(128, tile.tokens, max(1, 524288 // slots), max(1, count))
    for workers in range(min(threads, tile.workers or threads), 0, -1):
        base = fixed + workers * worker
        size = limit if free is None else min(limit, (free - base) // per_token)
        if size >= 1:
            return dict(peak_bytes=base + size * per_token, available_bytes=free, threads=workers,
                        text_tokens=size, output_bits=output_bits or None)
    raise NotFinished(f"One CPU worker needs about {(base + per_token) / 1e9:.3f} GB for sixteen. "
                      f"Only {free / 1e9:.3f} GB is available", again=False)


def measured(memory, pieces):
    return dict(cpu_memory=memory, output_bits=memory["output_bits"],
                coverage=dict(backend="cpu", graph="decode", positions={k: len(v) - 1 for k, v in pieces.items()},
                              runtime_replies=False))
