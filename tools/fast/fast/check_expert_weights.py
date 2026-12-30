"""Find expert banks in the graph and compare them with independently read checkpoint rows."""
import mmap
import re
from collections import defaultdict
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from functools import partial

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import check_floors
from .check_experts import constants, is_moe, router, router_bias, router_source, scheduled_factor
from .check_file import TYPE, Refused, Unusable, _in_order
from .quantize import LEAST_BLOCK_SCALE
from .record import scheduled_layers
from .squared_relu import Folded, recover

PARTS = "gate", "up", "down"
FUSED = {"up_proj": ("up",), "gate_up_proj": ("gate", "up"), "down_proj": ("down",)}
SEPARATE = re.compile(r"(\d+)\.(gate|up|down)_proj\.weight")
# Times the error of plain rounding. Rounding with a text usually stays within a few times of it. A valid clipped row can reach far more
# where nearly all the input is in one column, so the limits leave room for that. An erased live column or two swapped ones go beyond them.
ROW_LIMIT = 128.0
MEAN_LIMIT = 7.0
LOOK = 2.0
STRETCH = 1.6  # gain of a block along the original direction
ALIGNED = 0.9  # fraction of its energy in that direction
NEARER = 0.5  # a similar row of the original is evidence only at less than half the squared distance


class Sources:
    """The locations of the expert matrices of one checkpoint layer."""

    def __init__(self, settings, gate=True):
        self.n = settings.get("num_experts") or settings.get("n_routed_experts") or settings.get("num_local_experts")
        if not self.n or not settings.get("moe_intermediate_size"):
            raise Refused("Give the number and width of the experts in config.json.")
        h, f = settings["hidden_size"], settings["moe_intermediate_size"]
        self.bias, self.inside, self.gated = None, 0, False
        self.sizes = {"gate": (f, h), "up": (f, h), "down": (h, f)}
        self.parts = {part: {} for part in (PARTS if gate else PARTS[1:])}

    def add(self, name, suffix, entry):
        from .check_rounding import NUMBERS

        path, offset, kind, shape = entry
        separate = SEPARATE.fullmatch(suffix)
        if suffix in FUSED:
            parts, experts = FUSED[suffix], range(self.n)
        elif separate and int(separate[1]) < self.n:
            parts, experts = (separate[2],), (int(separate[1]),)
        else:
            return False
        if any(part not in self.parts for part in parts) or suffix == "up_proj" and "gate" in self.parts:
            return False
        rows, columns = self.sizes[parts[0]]
        wanted = (rows, columns) if separate else (self.n, rows * len(parts), columns)
        if tuple(shape) != wanted or kind not in NUMBERS:
            raise Refused(f"The original has {name} with the wrong shape or number type.")
        size = rows * columns * np.dtype(NUMBERS[kind]).itemsize
        for expert in experts:
            for i, part in enumerate(parts):
                if expert in self.parts[part]:
                    return False
                start = offset + size * (0 if separate else expert * len(parts) + i)
                self.parts[part][expert] = CheckpointMatrix(path, start, kind, rows, columns)
        return True

    def complete(self, layer, bias=None):
        if bias is not None:
            self.bias = bias.floats(0, len(bias.data)).ravel()
            if self.bias.size != self.n or not np.isfinite(self.bias).all():
                raise Refused(f"Give layer {layer} one finite bias per expert.")
        for part, sources in self.parts.items():
            if len(sources) != self.n:
                raise Refused(f"The original has no expert {part} matrix for expert {next(e for e in range(self.n) if e not in sources)} of layer {layer}.")

    def append_dense(self, original, layer, count):
        self.inside, self.gated = count, (layer, "shared_gate") in original
        for part, readings in self.parts.items():
            rows, width = self.sizes[part]
            matrix = original.pop((layer, part), None)
            down = part == "down"
            shape = (rows, width * count) if down else (rows * count, width)
            if matrix is None or matrix.data.shape != shape:
                raise Refused(f"Give layer {layer} a dense {part} matrix of size {shape} for its {count} pieces.")
            for j, data in enumerate(np.split(matrix.data, count, axis=int(down))):
                piece = copy(matrix)
                piece.data = data
                readings[self.n + j] = DensePiece(piece)
        self.n += count


class DensePiece:
    """A view of checkpoint rows or columns already mapped by the ordinary matrix reader."""

    def __init__(self, piece):
        self.piece = piece
        self.kind = "F32" if piece.data.dtype.itemsize == 4 else "BF16" if piece.brain else "F16"

    def read(self, file):
        return self.piece


class CheckpointMatrix:
    def __init__(self, path, start, kind, rows, columns):
        self.path, self.start, self.kind, self.shape = path, start, kind, (rows, columns)

    def read(self, files):
        from .check_rounding import NUMBERS, Tensor

        file = files[self.path]
        dtype = np.dtype(NUMBERS[self.kind])
        size = self.shape[0] * self.shape[1] * dtype.itemsize
        file.seek(self.start)
        data = file.read(size)
        if len(data) != size:
            raise Unusable(f"Copy {self.path.name} again because it ends inside an expert matrix.")
        return Tensor(np.frombuffer(data, dtype), self.kind, self.shape, 1)


class Table:
    """Views of the file's row-major codes and scales, with a second axis for expert number."""

    shared = False
    common = False
    bias = None

    @property
    def minimum(self):
        return self.square.minimum if self.common else LEAST_BLOCK_SCALE

    def __init__(self, graph, sub, op, codes, scales, i, bits):
        self.codes, self.scales, self.bits = codes[:, :, 0], scales[:, :, 0], bits
        self.rows, self.n, _ = self.codes.shape
        self.rows_at_floor = np.zeros((self.n, 2), dtype="i8")
        self.width = self.codes.shape[-1] * (2 if bits == 4 else 1)
        self.block = self.width // self.scales.shape[-1]
        code, scale = (sub.tensors[t] for t in op.inputs[i:i + 2])
        self.mixed = bool(getattr(sub, "half_products", None))
        self.quantization = code.quantization
        self.scale_index = op.inputs[4 if i == 5 and op.inputs[3] == op.inputs[5] else i + 1]
        self.identity = graph._numbers(code), graph._numbers(scale), self.block

    def matches_total(self, total):
        if isinstance(self.square, Folded):
            self.square = self.square.separate(self.total, total)
            self.total = total
        return self.total == total

    def validate(self):
        q = self.quantization
        d = q.details if q else None
        if q and (q.scale is not None and len(q.scale) or q.zeroPoint is not None and len(q.zeroPoint)):
            raise Refused("Use only block scales for expert tables.")
        if not self.mixed and d is None and not (q and q.detailsType):
            return
        if (not isinstance(d, tfl.BlockwiseQuantizationT) or d.scales != self.scale_index or d.zeroPoints != -1
                or d.blockSize != self.block or tuple(d.blockShape if d.blockShape is not None else ()) != (1, 1, 1, self.block)):
            raise Refused("Link each expert table to its own block scales with zero points of zero.")

    @property
    def minimum_text(self):
        return f"2^{int(np.log2(self.minimum))}"

    def warm(self):
        # The file stores rows first. Fault in the pages in order before workers read the strided expert columns.
        for data in (self.codes, self.scales):
            if data.nbytes >= 1 << 20:
                np.bitwise_xor.reduce(data.view("u1").reshape(-1)[::mmap.PAGESIZE])

    def release(self, file):
        if file.map is not None:
            file.release(self.codes, self.scales)

    def steps(self, expert, start=0, stop=None):
        scales = self.scales[start:stop, expert].astype("f4")
        # Only the comparison with the checkpoint wants the common scale.
        if self.common:
            scales /= self.square.up
        return scales

    def floats(self, expert, start=0, stop=None):
        codes = self.codes[start:stop, expert]
        scales = self.steps(expert, start, stop)
        if self.bits == 4:
            wide = np.empty((len(codes), self.width), "i1")
            wide[:, ::2], wide[:, 1::2] = (codes << 4) >> 4, codes >> 4
            codes = wide
        return (codes.reshape(len(codes), scales.shape[-1], -1) * scales[:, :, None]).reshape(len(codes), self.width)


def top_choice(graph, sub, chosen, made):
    chosen = router_source(graph, sub, chosen, made)
    top = made.get(chosen)
    if top and graph.name(top) == "SLICE":
        source, start, size = (sub.tensors[i] for i in top.inputs)
        shape = tuple(sub.tensors[chosen].shape)
        if (len(shape) != 3 or tuple(source.shape) != (*shape[:2], shape[2] + (-shape[2] % 4))
                or graph.stored(start) is None or not np.array_equal(graph.constant(start), [0, 0, 0])
                or graph.stored(size) is None or not np.array_equal(graph.constant(size), shape)):
            raise Refused("Keep the first routed indices of each token.")
        top = made.get(chosen := top.inputs[0])
    if top and graph.name(top) == "TOPK_V2" and chosen != top.outputs[1]:
        raise Refused("Use the indices of TOPK for expert numbers.")
    return top


def routing(graph, sub, op, made, attrs):
    """Return TOPK and the number of pieces appended to its choices."""
    top = made.get(op.inputs[2])
    if not top or graph.name(top) != "CONCATENATION":
        return top_choice(graph, sub, op.inputs[2], made), 0, False
    join = made.get(op.inputs[1])
    if (len(top.inputs) != 2 or not join or graph.name(join) != "CONCATENATION" or len(join.inputs) < 2
            or any(o.builtinOptions.axis not in (2, -1) or o.builtinOptions.fusedActivationFunction for o in (top, join))):
        raise Refused("Append the dense numbers and shares after the choices along the last axis.")
    chosen, pieces = top.inputs
    top = top_choice(graph, sub, chosen, made)
    ids = sub.tensors[pieces]
    shape = tuple(sub.tensors[chosen].shape)
    k = attrs["num_active_experts"]
    count = int(k - shape[-1]) if len(shape) == 3 else 0
    n = attrs["num_experts"] - count
    product = router(graph, sub, op, made)
    if (not top or graph.name(top) != "TOPK_V2" or not 1 <= count <= 4 or count >= k
            or product is None or tuple(sub.tensors[product.inputs[1]].shape) != (n, attrs["model_dim"])
            or tuple(sub.tensors[top.inputs[0]].shape) != (*shape[:-1], n) or tuple(sub.tensors[join.inputs[0]].shape) != shape
            or any(tuple(sub.tensors[i].shape) != (*shape[:-1], k) for i in op.inputs[1:3])):
        raise Refused("Keep the router at its original width and append one to four dense pieces after TOPK.")
    if (pieces in made or ids.type != TYPE.INT32 or tuple(ids.shape) != (*shape[:-1], count) or graph.stored(ids) is None
            or not np.all(graph.constant(ids).reshape(-1, count) == np.arange(n, n + count))):
        raise Refused("Number the dense pieces in order after the routed experts for every token.")
    extra = join.inputs[1:]
    t = sub.tensors[extra[0]]
    sigmoid = made.get(extra[0])
    if sigmoid is None:
        valid = len(extra) == 1 and tuple(t.shape) == tuple(ids.shape) and graph.stored(t) is not None and np.all(graph.constant(t) == 1)
    else:
        gate = made.get(sigmoid.inputs[0])
        valid = (len(extra) == count and all(i == extra[0] for i in extra) and tuple(t.shape) == (*shape[:-1], 1)
                 and graph.name(sigmoid) == "LOGISTIC" and gate is not None and graph.name(gate) == "FULLY_CONNECTED"
                 and gate.inputs[0] == op.inputs[0] and tuple(sub.tensors[gate.inputs[1]].shape) == (1, attrs["model_dim"])
                 and sub.tensors[gate.inputs[1]].type == TYPE.FLOAT32 and graph.stored(sub.tensors[gate.inputs[1]]) is not None
                 and not getattr(gate.builtinOptions, "fusedActivationFunction", 0) and all(i < 0 for i in gate.inputs[2:]))
    if not valid or t.type != TYPE.FLOAT32:
        raise Refused("Give every dense piece the sigmoid of its layer's gate or one when there is no gate.")
    return top, count, sigmoid is not None


def tables_by_layer(graph, signature):
    """The expert constants in the order of the moe inputs, after their layer's cache and products."""
    _, places = _in_order(graph, signature)
    sub, found = graph.subgraph(signature), {}
    scheduled = scheduled_layers(graph.file.blocks, "logits" in graph.ports(signature)[1]) if getattr(graph.file, "blocks", "") else None
    made = {i: op for op in sub.operators for i in op.outputs}
    for op in sub.operators:
        if not is_moe(graph, op):
            continue
        if scheduled is not None:
            if len(found) >= len(scheduled):
                raise Refused("The graph has more expert operators than E blocks.")
            layer = scheduled[len(found)]
            readers = [other for other in sub.operators if op.outputs[0] in other.inputs]
            if len(readers) != 1 or graph.name(readers[0]) != "ADD" or readers[0].inputs[1] != op.outputs[0]:
                raise Refused(f"Use the expert result as the second input of the sum in block {layer}.")
        else:
            layer = places[op.outputs[0]][0] - 1
        if layer < 0 or layer in found:
            raise Refused("Put each expert branch behind the cache of its own layer.")
        attrs, arrays = constants(graph, sub, op)
        shared = op.inputs[3] == op.inputs[5]
        factor = float(arrays[-1].flat[0]) if shared else 1.
        if not scheduled and not np.all(arrays[-1] == factor):
            raise Refused(f"{signature} needs a factor of {factor:g} for every expert.")
        if (shared and attrs["activation"] != "gelu_tanh") or (scheduled and not shared):
            raise Refused("Use shared up codes with GELU for experts without a gate.")
        bits = int(attrs["weight_type"][3:])
        found[layer] = {part: Table(graph, sub, op, codes, scales, i, bits)
                        for part, i, codes, scales in zip(PARTS, (3, 5, 7), arrays[:6:2], arrays[1:6:2], strict=True)}
        up = found[layer]["up"]
        top, up.inside, up.gated = routing(graph, sub, op, made, attrs)
        if scheduled:
            up.total, up.square = scheduled_factor(graph, sub, op, made, arrays, up.inside)
        elif shared:
            up.square = recover(arrays[1], arrays[3], factor)
        up.shared = shared
        up.bias = router_bias(graph, sub, top, made, up.n - up.inside)
    if scheduled is not None and len(found) != len(scheduled):
        raise Refused("Use one expert operator per scheduled E block.")
    return found


def placement(c, tables):
    """The checkpoint does not say where the file put the dense part."""
    if set(tables) != set(c.expert_layers):
        raise Refused("The decode graph needs one expert operator for each expert layer of the original.")
    if not tables:
        return c
    count = next(iter(tables.values()))["up"].inside
    m = c.mixture
    for layer, parts in tables.items():
        up = parts["up"]
        if c.blocks and not up.matches_total(float(np.float32(m.total))):
            raise Refused("The routing factor differs from the original or is applied twice.")
        if (up.inside != count or up.n != m.experts + count or count and
                (layer not in c.shared_layers or (c.shared_width or c.ffn) != count * m.width or up.gated != (layer in c.gated_shared))):
            raise Refused("Give each expert layer the dense pieces and gate of the original.")
    if not m.gate:
        square = next(iter(tables.values()))["up"].square
        return replace(c, mixture=replace(m, inside=count, square=square))
    return replace(c, mixture=replace(m, inside=count)) if count != m.inside else c


class Shards(dict):
    def __getitem__(self, path):
        if path in self:
            file = self.pop(path)
        else:
            if len(self) == 16:
                self.pop(next(iter(self))).close()
            file = path.open("rb", buffering=0)
        self[path] = file
        return file

    def close(self):
        for file in self.values():
            file.close()


def compare(graph, sources, count, own, pool, threads, statistics=None, decoded=None):
    """Compare each distinct use in graph order, reading the checkpoint once per expert matrix."""
    if not sources:
        return [], []
    jobs = defaultdict(dict)
    square = None
    for signature in sorted(graph.signatures, key=lambda s: s != "decode"):
        tables = decoded if signature == "decode" and decoded is not None else tables_by_layer(graph, signature)
        end = count if signature == "decode" or "logits" in graph.ports(signature)[1] else count - 1
        expected = {i for i in range(end) if i % own in sources}
        if getattr(graph.file, "blocks", ""):
            expected = set(scheduled_layers(graph.file.blocks, "logits" in graph.ports(signature)[1]))
        if set(tables) != expected:
            return [f"{signature} has different expert layers than the original"], []
        for layer, parts in tables.items():
            bank = sources[layer % own]
            up = parts["up"]
            if getattr(graph.file, "blocks", "") and not up.matches_total(bank.total):
                return [f"{signature} has a different or repeated routing factor in layer {layer}"], []
            if (up.inside, up.gated) != (bank.inside, bank.gated):
                return [f"{signature} needs the same dense pieces and gate as layer {layer} of decode"], []
            if not np.array_equal(up.bias, bank.bias) and not (up.bias is None and bank.bias is not None and not bank.bias.any() and not graph.file.blocks):
                return [f"{signature}: the expert bias of layer {layer} is not the original's"], []
            if "gate" not in bank.parts:
                gate = parts["gate"]
                words = f"{signature}: expert up of layer {layer}"
                if not up.shared:
                    return [f"{words} needs shared codes and gelu_tanh"], []
                gate.validate()
                if gate.block != up.block:
                    return [f"{words} needs equal blocks for both sets of scales"], []
                if square is not None and up.square != square:
                    return ["Use the same expert up and gate factors in every layer and signature."], []
                square = up.square
                up.common = True
                up.identity += (gate.identity,)
            elif up.shared:
                return [f"{signature} needs separate expert gate and up codes in layer {layer}"], []
            for part in bank.parts:
                table = parts[part]
                table.validate()
                if (table.n, table.rows, table.width) != (bank.n, *bank.sizes[part]):
                    return [f"{signature} has another shape for the expert {part} table of layer {layer}"], []
                jobs[layer % own, part].setdefault(table.identity, (signature, layer, table))

    def order(job):
        layer, part = job
        return min((x.path, x.start) for x in sources[layer].parts[part].values() if isinstance(x, CheckpointMatrix))

    faults, results, files = [], {}, Shards()
    with ExitStack() as stack:
        stack.callback(files.close)
        for layer, part in sorted(jobs, key=order):
            tables = list(jobs[layer, part].values())
            readings = sources[layer].parts[part]
            if statistics is not None and all(table.bits == 4 for _, _, table in tables):
                sums, wrong = _text_part(graph.file, files, readings, part, tables, pool, threads, statistics)
            else:
                sums, wrong = _compare_part(graph.file, files, readings, part, tables, pool, threads)
            results.update((t.identity, result) for (_, _, t), result in zip(tables, sums))
            faults.extend(wrong)
    return faults, list(results.values())


def in_order(readings):
    return sorted(readings, key=lambda e: (0, readings[e].path, readings[e].start) if isinstance(readings[e], CheckpointMatrix) else (1, e))


def _compare_part(file, files, readings, part, tables, pool, threads):
    experts = in_order(readings)
    total, faults = [[0., 0, 0] for _ in tables], []
    for _, _, table in tables:
        table.warm()
    check = partial(_compare_expert, part, tables)
    for start in range(0, len(experts), threads):
        batch = experts[start:start + threads]
        # Only the main thread touches the disk handles, so a later read cannot seek past the next one.
        sources = (readings[e].read(files) for e in batch)
        for outcome in pool.map(check, batch, sources):
            for sums, (fault, steps, cuts, size) in zip(total, outcome, strict=True):
                if fault:
                    faults.append(fault)
                sums[0] = max(sums[0], steps)
                sums[1] += cuts
                sums[2] += size
    for _, _, table in tables:
        table.release(file)
    return total, faults


def _compare_expert(part, tables, expert, source):
    from .check_rounding import ROWS, _plain_rows, lost_row

    results = [[None, 0., 0, 0] for _ in tables]
    for start in range(0, source.data.shape[0], ROWS):
        stop = min(start + ROWS, source.data.shape[0])
        x = source.floats(start, stop)
        for result, (signature, layer, table) in zip(results, tables, strict=True):
            if result[0]:
                continue
            words = f"expert {expert} {part} of layer {layer}"
            scales = table.steps(expert, start, stop)
            if not np.isfinite(x).all():
                fault, steps, cuts = f"the original has a number that is not finite in {words}", 0., 0
            elif not np.isfinite(scales).all() or (scales < table.minimum).any():
                fault, steps, cuts = f"{words} needs finite scales of at least {table.minimum_text}", 0., 0
            else:
                y = table.floats(expert, start, stop)
                check_floors.count(table, expert, x, scales)
                fault, steps, cuts = _plain_rows(words, table.bits, table.block, x, y, scales, table.minimum)
            result[0] = f"{signature}: {fault}" if fault else None
            result[1] = max(result[1], steps)
            result[2] += cuts
            result[3] += x.size
    for result, (signature, layer, table) in zip(results, tables):
        if not result[0] and (fault := lost_row(table, expert, source.floats)):
            result[0] = f"{signature}: expert {expert} {part} of layer {layer} {fault}"
    return results


def _text_part(file, files, readings, part, tables, pool, threads, statistics):
    """One read in file order. Keep this part in 16 bits for the few rows that need a comparison across experts."""
    experts = in_order(readings)
    rows, width = readings[0].shape
    kept = [None] * len(experts)
    faults, results = [], []
    for _, _, table in tables:
        table.warm()

    def check(e, source):
        if source.data.dtype.itemsize == 4:
            # Keep the leading bits of F32 too. Allow for the omitted bits in the distance below.
            kept[e] = (source.data.view("<u4") >> 16).astype("<u2")
        else:
            kept[e] = source.data
        x = source.floats(0, rows)
        return [_text_matrix(x, table, e) for _, _, table in tables]

    found = [[] for _ in tables]
    for start in range(0, len(experts), threads):
        batch = experts[start:start + threads]
        sources = (readings[e].read(files) for e in batch)
        for e, outcome in zip(batch, pool.map(check, batch, sources)):
            for group, result in zip(found, outcome):
                group.append((e, *result))

    for (signature, layer, table), group in zip(tables, found):
        times = np.concatenate([t for _, _, t, _ in group])
        far = [(e, row) for e, _, _, indices in group for row in indices]
        statistics[part].append((times, len(far)))
        results.append([0., 0, len(experts) * rows * width])
        faults.extend(f"{signature}: expert {e} {part} of layer {layer} {fault}" for e, fault, _, _ in group if fault)
        if far and not faults:
            # Group by row so that even a row in question in every expert is looked up just once in each.
            by_row = defaultdict(list)
            for e, row in far:
                by_row[row].append(e)
            check_row = partial(_other_experts, table, kept, readings)
            for fault in pool.map(check_row, by_row.items()):
                if fault:
                    faults.append(f"{signature}: expert {part} of layer {layer} {fault}")
        table.release(file)
    return results, faults


def _text_matrix(x, table, e):
    from .check_rounding import ROWS, lost_row, text_ratios

    if not np.isfinite(x).all():
        return "has a number that is not finite in the original", np.empty(0), []
    scales = table.steps(e)
    if not np.isfinite(scales).all() or (scales < table.minimum).any():
        return f"needs finite scales of at least {table.minimum_text}", np.empty(0), []
    energies = np.einsum("ij,ij->i", x, x, dtype="f8")
    if fault := lost_row(table, e, lambda a, b: x[a:b], energies, scales):
        return fault, np.empty(0), []
    mean_energy = energies.mean()
    times, far, stretched = np.empty(len(x)), [], None
    for start in range(0, len(x), ROWS):
        stop = min(len(x), start + ROWS)
        own = x[start:stop]
        y = table.floats(e, start, stop)
        times[start:stop] = text_ratios(table.block, own, y, table.minimum, mean_energy)
        if stretched is None:
            wrong = _stretched(own, y, scales[start:stop])
            if wrong is not None:
                row, block = wrong
                stretched = f"has too large a scale in row {start + row}, block {block}"
        candidates = np.flatnonzero(times[start:stop] > LOOK)
        if len(candidates):
            # With a coarse scale, rows with only a few live columns may round to the same numbers.
            delta = np.abs(y[candidates] - own[candidates]).reshape(len(candidates), -1, table.block)
            outside = (delta.max(2) > scales[start + candidates]).any(1)
            if table.block == x.shape[1]:
                # Clipping alone can put a row exactly on another original. Check every code on its own grid.
                step = scales[start + candidates]
                nearest = np.clip(np.rint(own[candidates] / step), -8, 7) * step
                outside &= (nearest != y[candidates]).any(1)
            live = (np.abs(own[candidates]).max(1) > table.minimum) & y[candidates].any(1)
            far.extend((start + candidates[outside & live]).tolist())
    if not times.max() <= ROW_LIMIT:
        return f"has row {times.argmax()} more than {ROW_LIMIT:g} times as far off as with plain rounding", times, []
    if not times.mean() <= MEAN_LIMIT:
        return f"is {times.mean():.2f} times as far off as with plain rounding in the mean (allowed: {MEAN_LIMIT:g})", times, []
    if stretched:
        return stretched, times, []
    for start in range(0, len(far), ROWS):
        rows = far[start:start + ROWS]
        y = np.concatenate([table.floats(e, r, r + 1) for r in rows])
        if fault := _nearer(y, x, rows):
            row, other = fault
            return f"has row {row} nearer to row {other} of the original than to its own", times, far
    return None, times, far


def _stretched(x, y, scales):
    """A doubled scale on just one block can hide in a long row. Require a clear change of length in the same direction."""
    x, y = (a.reshape(*scales.shape, -1) for a in (x, y))
    length = np.einsum("ijk,ijk->ij", x, x)
    along = np.einsum("ijk,ijk->ij", x, y)
    suspect = along > STRETCH * length
    if suspect.any():
        energy = np.square(y[suspect]).sum(1)
        aligned = np.square(along[suspect]) > ALIGNED * length[suspect] * energy
        outside = np.abs(y[suspect] - x[suspect]).max(1) > scales[suspect]
        if (aligned & outside).any():
            return np.argwhere(suspect)[(aligned & outside).argmax()]


def _nearer(y, x, rows, truncated=None):
    """Look for a clear difference even between nearly parallel rows. Length matters as well as direction."""
    y, x = y.astype("f8"), x.astype("f8")
    norm = np.square(x).sum(1)
    distances = np.sqrt(np.maximum(0, np.square(y).sum(1)[:, None] + norm - 2 * (y @ x.T)))
    own = distances[np.arange(len(rows)), rows]
    allowance = np.zeros_like(norm) if truncated is None else np.sqrt(norm) * truncated / 128
    closer = distances + allowance < np.sqrt(NEARER) * (own - allowance[rows])[:, None]
    if closer.any():
        i, other = np.argwhere(closer)[0]
        return rows[i], other


def _other_experts(table, kept, readings, item):
    row, experts = item
    x = np.empty((len(kept), table.width), "f4")
    for e, data in enumerate(kept):
        if data.dtype == np.dtype("<u2"):
            x[e].view("<u4")[:] = data[row].astype("<u4") << 16
        else:
            x[e] = data[row]
    y = np.concatenate([table.floats(e, row, row + 1) for e in experts])
    truncated = np.array([readings[e].kind == "F32" for e in range(len(kept))])
    if fault := _nearer(y, x, experts, truncated):
        e, other = fault
        return f"has row {row} of expert {e} nearer to expert {other} of the original than to its own"


def summary(statistics):
    found = {}
    for part, groups in statistics.items():
        times = np.concatenate([t for t, _ in groups])
        if not np.isfinite(times).all():
            times = times[np.isfinite(times)]
        if len(times):
            found[part] = {"mean": float(times.mean()), "p99_99": float(np.percentile(times, 99.99, overwrite_input=True)), "max": float(times.max()),
                           "looked_at": sum(n for _, n in groups)}
    return found
