"""Look for hazards without reading the matrices or running the decoder."""
import copy
import json
import math

import numpy as np

from . import check_definitions, lift, precision, progress, simulate, table_lift
from .container import Container, Source
from .errors import Refused, Unusable
from .inplace import find_decoder
from .old_graph import Model, constant
from .sixteen import MissingDecode, decode_call
from .sixteen_ops import DELTA, LOOKUP, PRODUCT, SDPA
from .stored import BLOCKWISE, StoredMatrix

# Count the same blocks locally as on an HTTPS source, including gaps and alignment.
TOTAL, EXTRA = 128, 16


class Budget:
    def __init__(self, source):
        self.source = source
        self.blocks = {0, *source.blocks}
        self.extra = set()

    def read(self, at, count, weight=False):
        first, last = at // Source.BLOCK, (at + count - 1) // Source.BLOCK
        if last - first >= TOTAL:
            raise Refused("a range exceeds the graph scan budget")
        new = set(range(first, last + 1)) - self.blocks
        if weight and len(new) + len(self.extra) > EXTRA:
            return None
        if len(new) + len(self.blocks) > TOTAL:
            raise Refused("graph tables exceed the scan budget")
        self.blocks.update(new)
        if weight:
            self.extra.update(new)
        return self.source.read(at, count)

    def bytes(self):
        return sum(min(Source.BLOCK, self.source.size - i * Source.BLOCK) for i in self.blocks)


class Scan:
    def __init__(self, budget):
        self.budget = budget
        self.found, self.skipped, self.matrices = {}, set(), set()
        self.rows, self.pending = 0, []

    def note(self, kind, status, action, op, **more):
        key = kind, status
        if key not in self.found or more.get("power", 0) and more["power"] > (self.found[key].get("power") or 0):
            self.found[key] = dict(kind=kind, status=status, action=action, signature=self.name,
                                   operator=op.kind, number=op.at, **more)

    def matrix(self, op, graph):
        w = op.inputs[1]
        if w.type not in ("INT2", "INT4", "INT8") or id(w) in graph.made:
            return
        q = w.quantization
        if not q:
            self.skipped.add("matrix without scales")
            return
        if q.number(4, "B") == BLOCKWISE:
            # Even a buffer's length can lie beside megabytes of codes.
            # Inspect only a few block tables, after the inline scales.
            if len(self.pending) < 4:
                self.pending.append(op)
            else:
                self.skipped.add("block scales")
            return
        scales = q.numbers(2, "<f4")
        if len(scales) and np.isfinite(scales).all() and scales.min() >= lift.LINE:
            return
        self.stored(op, graph)

    def stored(self, op, graph):
        stored = StoredMatrix(graph, op.inputs[1])
        rows, width = stored.shape
        key = stored.at, stored.scales_at, stored.shape, stored.block, stored.bits
        if key in self.matrices:
            return
        self.matrices.add(key)
        blocks = width // stored.block if stored.block else 1
        size = stored.scale_bits // 8
        self.queue(op, stored, blocks, size)

    def queue(self, op, stored, blocks, size):
        rows, width = stored.shape
        data = self.budget.read(stored.scales_at, rows * blocks * size, weight=bool(stored.block))
        if data is None:
            self.skipped.add("block scales")
            return
        scales = np.frombuffer(data, "<f2" if size == 2 else "<f4").reshape(rows, blocks)
        if not np.isfinite(scales).all() or (scales < 0).any():
            self.note("scale", "invalid", "check the source weights", op)
            return
        stride = width * stored.bits // 8
        if not stride or stride % blocks:
            self.skipped.add("unaligned codes")
            return
        low = np.flatnonzero((scales < lift.LINE).any(1))
        if not len(low):
            return
        # Exporters often put the same tiny placeholder on hundreds of empty rows.
        # Probe isolated small scales first, but never declare a row empty by its scale.
        minima = scales[low].min(1)
        _, index, counts = np.unique(minima, return_inverse=True, return_counts=True)
        for j in np.lexsort((minima, counts[index] > 1))[:256]:
            rank = counts[index[j]] > 1, minima[j]
            r = int(low[j])
            self.probes.append((rank, op, stored, r, stride, scales[r].copy()))
        if len(low) > 256:
            self.skipped.add("rows with small scales")

    def codes(self):
        for _, op, stored, r, stride, scales in sorted(self.probes, key=lambda a: a[0]):
            if self.rows >= 256:
                self.skipped.add("rows with small scales")
                break
            data = self.budget.read(stored.at + r * stride, stride, weight=True)
            if data is None:
                self.skipped.add("rows with small scales")
                continue
            self.rows += 1
            live = np.frombuffer(data, "u1").reshape(len(scales), -1).any(1)
            if not (live & (scales < lift.LINE)).any():
                continue
            least = float(scales[live].min())
            k = -13 - math.frexp(least)[1] if least else None
            lookup = op.kind == LOOKUP
            by_row = k == lift.ROW_POWER and not stored.block and not lookup
            plain = not (len(op.inputs) > 2 and op.inputs[2]) and (lookup or not op.option(0, "b"))
            can = plain and stored.bits != 2 and k and (by_row or k <= (28 if lookup else lift.MAX_PRODUCT_POWER))
            action = "lift only small rows" if by_row else "lift lookup" if lookup else "lift product"
            self.note("lookup scale" if lookup else "product scale", "candidate" if can else "unresolved",
                      action if can else "keep fp32 pending a weight check", op, row=r, value=least, power=k)
        self.probes.clear()

    def signature(self, call):
        self.name = call.name
        graph = call.graph
        pos = {call.inputs.get("input_pos")} - {None}
        bounded, exp, small = set(), {}, {}
        self.probes = []
        limit = math.log(precision.LARGEST)
        for op in graph.operators:
            if op.added:
                continue
            kind, inputs = op.kind, op.inputs
            if kind not in simulate.COPIED and kind not in check_definitions.DEFINITIONS and kind != SDPA:
                self.skipped.add(f"unknown operator {kind}")
            if kind in (PRODUCT, LOOKUP):
                try:
                    self.matrix(op, graph)
                except (Unusable, Refused, ValueError) as e:
                    self.skipped.add(str(e))
            if kind in precision.ROTATIONS:
                if inputs[1].type.startswith("FLOAT"):
                    self.note("positions", "risk", "rebuild with integer positions", op)
                else:
                    self.note("positions", "protected", "integer rotation", op)
            if kind in ("RESHAPE", "EXPAND_DIMS", "SQUEEZE", "SLICE", "TRANSPOSE", "CAST") and inputs[0] in pos:
                pos.update(op.outputs)
                if kind == "CAST" and op.outputs[0].type.startswith("FLOAT"):
                    self.note("positions", "risk", "rebuild with integer positions or stored waves", op, first_lost=2049)
            if kind in ("SIN", "COS"):
                self.note("angles", "risk", "replace half angles with integer rotation or stored waves", op)
            if kind in ("GATHER", LOOKUP) and pos.intersection(inputs):
                self.note("positions", "protected", "position table", op)
            if kind == "odml.gated_delta_block":
                self.note("decay", "protected", "block computes softplus in fp32", op)
            if kind in DELTA and inputs[4] in exp:
                self.note("decay", "risk", "test for EXP overflow and try the fused block", exp[inputs[4]])
            if kind == "RSQRT" and inputs[0] in small:
                self.note("epsilon", "risk", "check the norm before changing precision", op, value=small[inputs[0]])
            if kind == "MUL" and any(t and t.name.startswith((lift.PREFIX.decode() + "factor_", table_lift.PREFIX)) for t in inputs):
                self.note("scales", "lift present", "verify the factors with the file checks", op)
            numbers = []
            for t in inputs:
                if not t or t.type != "FLOAT32" or math.prod(t.shape) > 4 or not constant(graph, t):
                    continue
                at, count, _ = t.place
                if count > 16:
                    self.skipped.add("malformed scalar")
                    continue
                data = self.budget.read(at, count, weight=True)
                if data is None:
                    self.skipped.add("small constants")
                    continue
                for x in np.frombuffer(data, "<f4"):
                    if precision._too_large(x):
                        self.note("constant", "risk", "keep fp32", op, value=float(x))
                    if kind == "ADD" and 0 < x <= 2.**-25:
                        small[op.outputs[0]] = float(x)
                    numbers.append(x)
            if kind == "EXP" and inputs[0] not in bounded:
                exp[op.outputs[0]] = op
            if kind == "MINIMUM" and any(x <= limit for x in numbers):
                bounded.add(op.outputs[0])
            if kind in ("ADD", "MUL", "LOG", "RESHAPE", "SLICE", "NEG", "TRANSPOSE", "SUB", "SELECT_V2"):
                for t in inputs:
                    if t in exp:
                        exp.update(dict.fromkeys(op.outputs, exp[t]))

        self.codes()
        for op in self.pending:
            try:
                self.stored(op, graph)
            except (Refused, Unusable, ValueError) as e:
                self.skipped.add(str(e))
        self.pending.clear()
        self.codes()


def report(container):
    from .pictures import text_only

    text_only(container, "sixteen")
    c = copy.copy(container)
    c.source = budget = Budget(container.source)
    scan = Scan(budget)
    section = find_decoder(c)
    model = Model(budget, section.begin, lambda group: c.weights_of(group.partition(":")[2].lower() or section.model_type))
    progress.step("checking decoder tables")
    try:
        call = decode_call(model)
        precision.check_cache(call)
        scan.signature(call)
    except (precision.ByteCache, MissingDecode):
        raise
    except (Refused, Unusable, IndexError, ValueError) as e:
        scan.skipped.add(str(e))
    return dict(graph_only=True, signature="decode", activation=section.items.get(precision.NOTE, "fp16"),
                findings=list(scan.found.values()), incomplete=sorted(scan.skipped),
                rows_read=scan.rows, range_bytes=budget.bytes(),
                coverage=dict(graph="decode", rows_read=scan.rows, positions={}, runtime_replies=False),
                next="Run sixteen on a local copy to measure KL and check the proposed graph.")


def run(args):
    if args.pieces or args.reading:
        raise Unusable("--graph-only cannot score text")
    result = report(Container(args.file))
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(f"decode    {result['activation']}, {result['range_bytes']:,} bytes in ranges, {result['rows_read']} weight rows")
        for item in result["findings"]:
            print(f"{item['kind']:<15} {item['status']}, {item['action']} ({item['signature']} {item['operator']} {item['number']})")
        for why in result["incomplete"]:
            print("unchecked", why)
        print("next     ", result["next"])
    return 0
