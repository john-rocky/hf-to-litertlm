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

from . import check_floors, fp8, tiles
from .check_experts import constants, is_moe, router, router_bias, scheduled_factor
from .check_file import Refused, _in_order, dense_gates
from .check_routing import UnsupportedRouter, routing, scheduled_routing
from .quantize import LEAST_BLOCK_SCALE
from .record import scheduled_layers
from .refetch import damaged
from .squared_relu import Folded, recover

PARTS = "gate", "up", "down"
FUSED = {"up_proj": ("up",), "gate_up_proj": ("gate", "up"), "down_proj": ("down",)}
SEPARATE = re.compile(r"(0|[1-9][0-9]*)\.(gate|up|down)_proj\.weight")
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

    def __init__(self, settings, gate=True, mixture=None, *, down_factor=1.):
        from .mixtures import read

        self.down_factor = down_factor
        self.mixture, self.layout = mixture or read(settings), None
        self.n = self.mixture.experts
        h, f = settings["hidden_size"], self.mixture.width
        self.bias, self.inside, self.gated, self.with_gate = None, 0, False, False
        self.sizes = {"gate": (f, h), "up": (f, h), "down": (h, f)}
        self.parts = {part: {} for part in (PARTS if gate else PARTS[1:])}

    def add(self, name, suffix, entry):
        from .check_sources import NUMBERS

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
        layout = "individual" if separate else "joined"
        if self.layout and layout != self.layout:
            raise Refused(f"The original mixes joined and individual experts at {name}.")
        self.layout = layout
        rows, columns = self.sizes[parts[0]]
        wanted = (rows, columns) if separate else (self.n, rows * len(parts), columns)
        if tuple(shape) != wanted or kind not in NUMBERS and not isinstance(kind, fp8.Scales):
            raise Refused(f"The original has {name} with the wrong shape or number type.")
        size = rows * columns * np.dtype(fp8.dtype(kind, NUMBERS)).itemsize
        for expert in experts:
            for i, part in enumerate(parts):
                if expert in self.parts[part]:
                    return False
                start = offset + size * (0 if separate else expert * len(parts) + i)
                self.parts[part][expert] = CheckpointMatrix(path, start, kind, rows, columns, self.down_factor if part == "down" else 1.)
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
        # A packed input has all the gates first, then all the up rows.
        if (layer, "gate up") in original:
            if "gate" not in self.parts or any((layer, part) in original for part in ("gate", "up")):
                raise Refused(f"Give layer {layer} either one packed dense input or separate gate and up matrices.")
            packed = original.pop((layer, "gate up"))
            rows, width = self.sizes["gate"]
            if packed.data.shape != (2 * count * rows, width):
                raise Refused(f"Give layer {layer} a packed dense input of size {(2 * count * rows, width)}.")
            original[layer, "gate"], original[layer, "up"] = packed.cut(count * rows)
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
    def __init__(self, path, start, kind, rows, columns, factor=1.):
        self.factor = factor
        self.path, self.start, self.kind, self.shape = path, start, kind, (rows, columns)

    def read(self, files, row=None):
        from .check_sources import NUMBERS, Tensor

        file = files[self.path]
        dtype = np.dtype(fp8.dtype(self.kind, NUMBERS))
        rows = self.shape[0] if row is None else 1
        size = rows * self.shape[1] * dtype.itemsize
        start = self.start + (row or 0) * self.shape[1] * dtype.itemsize
        file.seek(start)
        data = file.read(size)
        if len(data) != size:
            raise damaged(self.path.name, "ends inside an expert matrix")
        return Tensor(np.frombuffer(data, dtype), self.kind, (rows, self.shape[1]), self.factor, offset=start)


class Table:
    """Views of the file's row-major codes and scales, with a second axis for expert number."""

    shared = False
    common = False
    bias = None
    with_gate = False
    filling = 0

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
            if 1 << 20 <= data.nbytes <= tiles.current.get().bytes:
                np.bitwise_xor.reduce(data.view("u1").reshape(-1)[::mmap.PAGESIZE])

    def release(self, file):
        if file.map is not None:
            file.release(self.codes, self.scales)

    def slot(self, expert):
        return expert + self.filling if self.filling and expert >= self.real else expert

    def steps(self, expert, start=0, stop=None):
        scales = self.scales[start:stop, self.slot(expert)].astype("f4")
        # Only the comparison with the checkpoint wants the common scale.
        if self.common:
            scales /= self.square.up
        return scales

    def floats(self, expert, start=0, stop=None):
        codes = self.codes[start:stop, self.slot(expert)]
        scales = self.steps(expert, start, stop)
        if self.bits == 4:
            wide = np.empty((len(codes), self.width), "i1")
            wide[:, ::2], wide[:, 1::2] = (codes << 4) >> 4, codes >> 4
            codes = wide
        return (codes.reshape(len(codes), scales.shape[-1], -1) * scales[:, :, None]).reshape(len(codes), self.width)


def tables_by_layer(graph, signature, *, rebuild=None, mixture=None):
    """Read the tables and check appended rows. A decoder reconstruction also stands for every prompt.
    Pass False for a layout read when the arithmetic is checked separately.
    """
    found = _tables(graph, signature, rebuild, mixture)
    if rebuild and signature == "decode":
        for name in graph.signatures:
            if name != signature:
                _tables(graph, name, True, mixture, found)
    return found


def _tables(graph, signature, rebuild, mixture, decoded=None):
    from .check_router import prove

    sub, found = graph.subgraph(signature), {}
    scheduled = scheduled_layers(graph.file.blocks, "logits" in graph.ports(signature)[1]) if getattr(graph.file, "blocks", "") else None
    paths = dense_gates(graph, sub)
    _, places = _in_order(graph, signature, paths)
    made = {i: op for op in sub.operators for i in op.outputs}
    gates = {path.steps[-1].outputs[0]: path.moe.inputs[0] for path in paths.values() if path.inside}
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
        up.shared = shared
        if scheduled is not None:
            top, up.inside, up.gated = scheduled_routing(graph, sub, op, made, attrs)
            up.total, up.square = scheduled_factor(graph, sub, op, made, arrays, up.inside)
            up.bias = router_bias(graph, sub, top, made, up.n - up.inside)
            continue
        if shared:
            up.square = recover(arrays[1], arrays[3], factor)
        product = router(graph, sub, op, made)
        try:
            choice, up.inside, up.gated = routing(graph, sub, op, made, attrs, gates, product)
            note = getattr(graph.file, "model_experts", "")
            if (note or choice.real != choice.n) and note != str(choice.real):
                raise Refused("The expert count in the file notes disagrees with the router.")
            if choice.real != choice.n:
                fill = slice(choice.real, choice.n)
                for table in found[layer].values():
                    table.real, table.filling = choice.real, choice.n - choice.real
                    if table.codes[:, fill].any() or not np.all(table.scales[:, fill] == 1):
                        raise Refused("Use zero codes and unit scales for the unused experts.")
            up.with_gate, up.rank_steps = choice.cut is not None, choice.steps
            if choice.correction is not None:
                up.bias = graph.constant(sub.tensors[choice.correction])
            # Only the original's settings tell how the shares are made where a correction ranks the experts.
            if rebuild or rebuild is None and up.inside and not up.shared and choice.correction is None:
                m = decoded[layer]["up"].mixture if decoded is not None else mixture
                up.mixture = prove(graph, sub, made, op, product, choice, attrs, up, m, layer)
                up.shares = up.mixture.shares
        except (Refused, ValueError, RuntimeError, KeyError, IndexError) as why:
            reason = str(why).splitlines()[0].rstrip(".") if str(why) else "unknown operation"
            raise UnsupportedRouter(f"Cannot reproduce the router in layer {layer} of {signature} because {reason}.") from None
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
        if up.filling != m.padded - m.experts:
            raise Refused("The number of routed experts differs from the original.")
        if (up.inside != count or up.n != m.padded + count or count and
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
    if decoded is None:
        decoded = tables_by_layer(graph, "decode")
    from . import bias_proof, expert_bias

    bias_proof.checkpoint(graph.file, decoded, sources, own)
    jobs = defaultdict(dict)
    square = None
    for signature in sorted(graph.signatures, key=lambda s: s != "decode"):
        tables = decoded if signature == "decode" else tables_by_layer(graph, signature, rebuild=False)
        end = count if signature == "decode" or "logits" in graph.ports(signature)[1] else count - 1
        expected = {i for i in range(end) if i % own in sources}
        if getattr(graph.file, "blocks", ""):
            expected = set(scheduled_layers(graph.file.blocks, "logits" in graph.ports(signature)[1]))
        if set(tables) != expected:
            return [f"{signature} has different expert layers than the original"], []
        for layer, parts in tables.items():
            bank = sources[layer % own]
            if layer not in decoded or any(t.block != decoded[layer][name].block for name, t in parts.items()):
                return [f"Use the expert scales of decode in layer {layer} of {signature}."], []
            up = parts["up"]
            if getattr(graph.file, "blocks", "") and not up.matches_total(bank.total):
                return [f"{signature} has a different or repeated routing factor in layer {layer}"], []
            if (up.inside, up.gated, up.with_gate) != (bank.inside, bank.gated, bank.with_gate):
                return [f"{signature} needs the same dense pieces and gate as layer {layer} of decode"], []
            omitted = up.bias is None and bank.bias is not None and not bank.bias.any() and not graph.file.blocks
            if not np.array_equal(up.bias, decoded[layer]["up"].bias) or not (omitted or expert_bias.same(up.bias, bank.bias)):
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
                if (table.n - table.filling, table.rows, table.width) != (bank.n, *bank.sizes[part]):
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
        if fault := lost_row(table, expert, source.floats):  # this says more than a fault of its numbers
            result[0] = f"{signature}: expert {expert} {part} of layer {layer} {fault}"
    return results


def _text_part(file, files, readings, part, tables, pool, threads, statistics):
    """Only reread the suspect rows across experts."""
    experts = in_order(readings)
    rows, width = readings[0].shape
    faults, results = [], []
    for _, _, table in tables:
        table.warm()

    def check(e, source):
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
            for row, suspects in by_row.items():
                if fault := _other_experts(table, files, readings, row, suspects):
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
        times[start:stop] = text_ratios(table.block, own, y, table.minimum, mean_energy, stored=scales[start:stop])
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


def _other_experts(table, files, readings, row, suspects):
    def read(e):
        source = readings[e]
        if isinstance(source, DensePiece):
            return source.piece.floats(row, row + 1)[0]
        return source.read(files, row).floats(0, 1)[0]

    step = min(128, tiles.current.get().rows(table.width))
    for start in range(0, len(suspects), step):
        group = suspects[start:start + step]
        y = np.stack([table.floats(e, row, row + 1)[0] for e in group])
        own = [read(e) for e in group]
        for first in range(0, len(readings), step):
            others = list(range(first, min(first + step, len(readings))))
            x = np.stack(own + [read(e) for e in others])
            # Retain the old allowance for the low half of a 32-bit checkpoint.
            truncated = np.array([readings[e].kind == "F32" for e in group + others])
            x.view("<u4")[truncated] &= np.uint32(0xffff0000)
            if fault := _nearer(y, x, list(range(len(group))), truncated):
                i, j = fault
                return f"has row {row} of expert {group[i]} nearer to expert {(group + others)[j]} of the original than to its own"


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
