"""Plan a tensor reading, then round and save each layer before loading the next."""
import time
from dataclasses import replace

import numpy as np
from .optional_torch import no_grad, require, torch

from . import by_inputs, expert_inputs, row_limits, spread, tensor_moe
from .errors import Unusable
from .expert_weights import Bank
from .quantize import LEAST_BLOCK_SCALE, LEAST_COMMON_SCALE, check_width, weights_per_scale
from .tensor_reading import Reading
from .tensor_rounding import Inputs, packed
from .text_inputs import projection_groups

GB = 10**9


class TooLittle(Unusable):
    """Not even one piece of text fits beside the largest layer."""


def memory_failure(error):
    return (isinstance(error, (TooLittle, MemoryError)) or type(error).__name__ == "OutOfMemoryError"
            or isinstance(error, RuntimeError) and "out of memory" in str(error).lower())


def check(a):
    require()
    if a.device == "cuda":
        if not torch.cuda.is_available():
            raise Unusable("No CUDA device is available to PyTorch. Try --device cpu.")
        torch.backends.cuda.matmul.allow_tf32 = False
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise Unusable("No MPS device is available to PyTorch. Try --device cpu.")
    if a.torch_cpu:
        torch.set_num_threads(a.threads)


def available(device):
    try:
        if device == "cuda":
            return torch.cuda.mem_get_info()[0]
        if device == "mps":
            return torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    except (AttributeError, OSError, RuntimeError, TypeError):
        raise TooLittle("PyTorch could not measure free GPU memory.") from None
    return 3 * GB


def plan(a, original, pieces):
    """Bound live arrays, including one factor workspace and one run through the candidate search."""
    c, weights = original.config, original.weights
    groups, watch = projection_groups(original)
    n = max(map(len, pieces))
    widths = [w.shape[1] for w in weights.values()]
    widest = max(widths)
    layer = sums = largest = 0
    for i in range(c.layers):
        here = {name.split(".")[-1]: w for name, w in weights.items() if name.startswith(f"{i}.")}
        layer = max(layer, sum(4 * np.prod(w.shape).item() for w in here.values()))
        seen = {groups[k]: w.shape[1] for k, w in here.items() if k in watch or k == "up" and "gate" not in here}
        if i in c.expert_layers:
            seen.update(experts=c.hidden, front=c.hidden, behind=c.mixture.width)
        sums = max(sums, sum(4 * width**2 for width in seen.values()))
        largest = max(largest, *(4 * np.prod(w.each if isinstance(w, Bank) else w.shape).item() for w in here.values()))
    sums = max(sums, 4 * c.hidden**2)
    root = 12 * widest**2
    tokens = sum(map(len, pieces))
    per = 4 * n * (8 * widest + 6 * c.hidden + 4 * c.heads * (n + c.head_dim))
    if c.conv_layers:
        per += 4 * (6 * n * getattr(c, "channels", c.hidden))
        if c.mamba_heads:
            per += 16 * c.mamba_heads * c.state_size * c.mamba_width
        if c.linear_heads:
            per += 16 * c.linear_heads * getattr(c, "linear_width", 128) * c.linear_value
    host = largest + 4 * tokens * c.hidden * (8 if c.parts else 2)
    host += sum(4 * v.shape[1] for v in original.vectors.values())
    host += 4 * c.hidden * c.vocab * (1 + int(a.output_bits == 8 and weights["head"] is not weights["embed"]))
    host += 4 * sum(w.shape[0] * w.shape[1] for k, w in weights.items() if "." in k and k.rpartition(".")[2] not in groups and not isinstance(w, Bank))
    if c.mixture:
        host += 8 * tokens * (c.hidden + 2 * c.mixture.chosen) + layer // 4
    if a.device == "mps":
        host += 20 * widest**2
    if a.spread:
        host += 4 * largest + 20 * c.hidden**2
    free = available(a.device) - (host if a.device == "mps" else 0)
    limit = int(min(free, (a.room or float("inf")) * GB) * .85)
    fixed = layer + sums
    row = 4 * (16 * widest + 32 * 128)
    routed, near = tensor_moe.room(c, tokens), 4 * c.hidden * tokens if c.mixture else 0
    near = near if near < (limit - fixed) // 2 else 0
    together = min(len(pieces), (limit - fixed - near - routed) // per)
    rows = min(8192, max(w.shape[0] for w in weights.values()), (limit - fixed - near - root) // row)
    print(f"room      {a.device} in GB, layer {layer/GB:.4g}, sums {sums/GB:.4g}, factor with work {root/GB:.4g}, "
          f"one piece {per/GB:.4g}, main memory {host/GB:.4g}", flush=True)
    if min(together, rows) < 1:
        need = (fixed + max(root + row, per + routed)) / .85 / GB
        raise TooLittle(f"Too little device memory. Allow at least {need:.4g} GB for one piece and the rounding.")
    fixed, experts = fixed + near, 0
    peak = fixed + max(per * together + routed, root + rows * row)
    if c.mixture:
        n, f = c.hidden, c.mixture.width
        each = 4 * (2 * (n * n + f * f) + 24 * n * f)  # both sums and factors, and the search over the two matrices that read the same inputs
        experts = max(1, min(64, c.mixture.experts, (limit - fixed - root) // each))
        peak = max(peak, fixed + root + experts * each)
    print(f"room      {peak/GB:.4g} GB for {together} pieces at once, up to {rows:,} rows per search" + (f" and {experts} experts" if experts else "")
          + ", plus 15% reserved for libraries", flush=True)
    return together, rows, (experts, near and tokens)


def products(weight, name, inputs, reading, rows, turned, taken, pieces):
    """Use the numbers still on the device. Only the output table needs streaming."""
    runs = []
    writes = None
    if turned and isinstance(weight, spread.Writes):
        raw = reading.weights.numbers(name).cpu().numpy()
        writes = spread.spread(raw.T, weight.groups).T
    for start in range(0, weight.shape[0], rows):
        count = min(rows, weight.shape[0] - start)
        if name == "head":
            w = torch.from_numpy(weight.rows(start, count)).to(reading.device)
        else:
            w = reading.weights.numbers(name)[start:start+count]
            if turned:
                if writes is not None:
                    w = torch.from_numpy(writes[start:start+count].copy()).to(reading.device)
                else:
                    w = torch.from_numpy(spread.spread(w.cpu().numpy(), weight.groups)).to(reading.device)
        codes, scales = packed(w, inputs, name, run=True)
        runs.append(row_limits.run(w.cpu().numpy(), codes, scales, inputs))
    q, s, floors, count = row_limits.finish(runs, inputs, pieces, name.endswith(".down"))
    if count:
        taken[name] = count
    return q, s, floors


def converted(h, group, reader):
    if reader and group not in spread.BEHIND:
        return torch.from_numpy(spread.spread_sums(h.cpu().numpy(), reader.config.norm_groups)).to(h.device)
    return h


@no_grad
def convert(rounding, original, pool, reader, head_only, tell):
    from .saved_layers import Saved

    a, pieces = rounding.a, rounding.pieces
    together, rows, few = plan(a, original, pieces)
    saved = Saved(a, original, pieces, head_only)
    try:
        return finish(rounding, original, pool, reader, head_only, tell, saved, together, rows, few)
    except BaseException as why:
        if getattr(a, "device_chosen", False) and memory_failure(why):
            saved.remove()
        elif hasattr(saved, "lock"):
            saved.lock.close()
        raise


def finish(rounding, original, pool, reader, head_only, tell, saved, together, rows, few):
    from .tensor_experts import rounded

    a, pieces = rounding.a, rounding.pieces
    c, scales = original.config, a.scales
    roles, _ = projection_groups(original)
    weights = {k: w for k, w in original.weights.items() if not isinstance(w, Bank) and k != "back" and (not head_only or k == "head")}
    alone = {k: w for k, w in weights.items() if k != "embed" and (k.rpartition(".")[2] not in roles or k in rounding.eight or k == "head" and a.output_bits == 8)}
    names = [k for k in weights if k != "embed" and k not in alone]
    visits = {}
    for name in names:
        visits.setdefault(id(weights[name]), []).append(name)
    m = None if head_only else c.mixture
    dense = {f"{i}.{part}" for i in c.expert_layers for part in expert_inputs.PARTS} if m and m.inside else set()
    expert_block = weights_per_scale(scales, "expert_gate") if m else None
    if m:
        for width in (c.hidden, m.width):
            check_width(width, expert_block)
    tokens = sum(map(len, pieces))
    source = staged(reader or original, weights, alone, visits, saved, reader)
    last = {id(weights[k]): k for k in names}
    by_name = {name: group for group in visits.values() for name in group}
    reading = Reading(source, pieces, pool, tell, a.output_bits == 4, together, saved.path, a.threads, head_only,
                      device=a.device, start=saved.start, state=saved.state, completed=saved.commit, near=few[1])
    if trial := getattr(rounding, "trial", None):
        def capture(x):
            trial.capture(x[:trial.length].cpu().numpy())
            saved.write("head.sample", trial.hidden)

        if saved.start > c.layers:
            trial.capture(saved.read("head.sample"))
        reading.capture = capture
    reading.counts = saved.counts
    balance = rounding.balance
    if balance:
        balance.restore(saved)
        reading.observe = balance.observe
        reading.completed = lambda layer, done: (layer in balance.peaks and saved.write(f"{layer}.peaks", balance.peaks[layer]), saved.commit(layer, done))
    pending, shared = {}, {}
    began = time.monotonic()
    rounding_seconds = factor_seconds = expert_seconds = 0.

    def group_matrices(group, group_names, h):
        nonlocal rounding_seconds, factor_seconds
        first = group_names[0]
        times = by_name[first]
        number = times.index(first)
        if number:
            h.add_(torch.from_numpy(saved.read(times[number-1] + ".sum")).to(a.device))
        if first != times[-1]:
            saved.write(first + ".sum", h.cpu().numpy())
            return
        h = converted(h, group, reader)
        for block in dict.fromkeys(weights_per_scale(scales, name) for name in group_names):
            parts = [name for name in group_names if weights_per_scale(scales, name) == block]
            floor = LEAST_BLOCK_SCALE
            if first in dense:
                block = expert_block or (m.width if group == "down" and m.inside > 1 else 0)
                if not m.gate and group == "gate up":
                    floor = LEAST_COMMON_SCALE
            start = time.monotonic()
            inputs = Inputs(h, block, by_inputs.doubt(len(h), tokens * len(times)), half=first in dense, minimum=floor)
            factor_seconds += time.monotonic() - start
            for name in parts:
                tell(f"rounding {name}")
                start = time.monotonic()
                q, s, floors = products(weights[name], name, inputs, reading, rows, reader, saved.taken, m.inside if name in dense else 1)
                rounding_seconds += time.monotonic() - start
                if name in dense:
                    shared[name] = q, s
                else:
                    saved.write(name + ".codes", q)
                    saved.write(name + ".scales", s)
                    saved.write(name + ".floors", np.array([(at, *found) for at, found in floors.items()]))
            del inputs

    for layer, group, total in reading:
        prefix = "" if layer is None else f"{layer}."
        if group == "experts":
            pending[layer] = total
        else:
            if selected := [prefix + k for k, v in roles.items() if group == v and prefix + k in by_name]:
                group_matrices(group, selected, total.whole())
        if layer in pending and (not m.inside or prefix + "down" in shared):
            start = time.monotonic()
            experts, common = pending.pop(layer)
            rounded(experts, common.whole(), expert_block, shared, saved, rows, *few, tell)
            del experts, common
            shared.clear()
            expert_seconds += time.monotonic() - start
        del total
    banks, made = {}, {}
    if m:
        banks = saved.tables([name for name, w in original.weights.items() if isinstance(w, Bank)])
        rounding.counts.extend(reading.counts)
    for key, name in last.items():
        if name not in dense:
            made[key] = saved.matrix(name, weights_per_scale(scales, name))
    rounding.taken = saved.taken
    timing = rounding.timings
    timing.update(reading_text=round(reading.forward_seconds, 2), rounding_matrices=round(rounding_seconds + factor_seconds, 2),
                  factor=round(factor_seconds, 2), total=round(time.monotonic()-began, 2),
                  rounding_experts=round(expert_seconds, 2))
    result = by_inputs.assembled(original, weights, made, alone, dense, banks, pool, scales, a.table, a.output_bits, head_only, rounding.eight)
    return result, saved


class Held:
    """A table or small auxiliary projection, also used later by the ordinary file writer."""

    def __init__(self, source):
        self.shape, self.name, self.path = source.shape, source.name, getattr(source, "path", None)
        self.x = source.rows(0, self.shape[0])

    def rows(self, start, count):
        return self.x[start:start+count]


class Repeated:
    """Spool shared projections on their first visit. Later visits never reopen the checkpoint."""

    def __init__(self, source, saved, name):
        self.source, self.saved, self.key = source, saved, name + ".rows"
        self.shape, self.name, self.path = source.shape, source.name, getattr(source, "path", None)

    def rows(self, start, count):
        if not (self.saved.path / self.key).exists():
            self.saved.write(self.key, self.source.rows(0, self.shape[0]))
        return self.saved.read(self.key)[start:start+count]


def staged(original, weights, alone, visits, saved, reader):
    """Share the embedding and auxiliary matrices with the writer, keeping tied identities."""
    source = original.weights.copy()
    held = {}
    for key in ["embed", *alone]:
        w = source[key]
        if id(w) not in held:
            held[id(w)] = Held(w)
        x = held[id(w)]
        source[key] = x
        if key not in weights:
            continue
        if reader:
            target = weights[key]
            if isinstance(target, spread.Reads):
                x = spread.Reads(x, target.groups)
        weights[key] = x
        if key in alone:
            alone[key] = x
    if saved.original.weights["head"] is saved.original.weights["embed"]:
        if "embed" not in weights:
            weights["head"] = spread.Reads(source["embed"], weights["head"].groups) if reader else source["embed"]
        else:
            weights["head"] = weights["embed"]
        if "head" in alone:
            alone["head"] = weights["head"]
    for names in visits.values():
        if len(names) > 1:
            x = Repeated(source[names[0]], saved, names[0])
            for name in names:
                source[name] = x
    return replace(original, weights=source)


def with_vectors(original):
    """The reader and the file writer share the same small gains, filters and biases."""
    from .condition import Row

    cache, vectors = {}, {}
    for name, vector in original.vectors.items():
        if id(vector) not in cache:
            cache[id(vector)] = Row(np.frombuffer(vector.codes(0, 1), "<f4"))
        vectors[name] = cache[id(vector)]
    return replace(original, vectors=vectors)
