"""Fixed-shape replay of the pinned CPU topk selection for small expert banks."""
import torch
from torch import nn
from litert_torch.backend.experimental.torch_tfl._ops import tfl_gather, tfl_topk_v2


def heap_moves(k, top):
    """Index permutations for GNU adjust_heap on a small heap.

    The path depends only on the heap length, each sibling comparison and
    whether the saved element is at least each child's value. Tabulate those
    decisions once; each table row indexes [old heap, saved element].
    """
    import numpy as np

    pairs = (k - 1) // 2
    codes = np.arange((k + 1) << (pairs + k), dtype=np.int32)
    size = codes >> (pairs + k)
    siblings = codes >> k
    moves = np.tile(np.arange(k, dtype=np.int32), (len(codes), 1))
    hole = np.full(len(codes), top, dtype=np.int32)
    done = hole >= size
    for _ in range(k.bit_length() - 1):
        left = hole * 2 + 1
        right = left + 1
        child = np.where((right >= size) | ((siblings >> hole) & 1).astype(bool), left, right)
        # Moving lesser children up and then pushing the saved value back
        # gives this same prefix on a heap whose child subtrees are ordered.
        done |= (left >= size) | (((codes >> child) & 1) == 0)
        active = np.flatnonzero(~done)
        moves[active, hole[active]] = child[active]
        hole[active] = child[active]
    active = np.flatnonzero(top < size)
    moves[active, hole[active]] = k
    return torch.from_numpy(moves)


class SourceTopK(nn.Module):
    def __init__(self, width, k, rows):
        super().__init__()
        self.width, self.k = width, k
        self.pairs = (k - 1) // 2
        for p in range(max(1, k // 2) if k <= 8 else 0):
            self.register_buffer(f"heap_moves_{p}", heap_moves(k, p))
        if k <= 8:
            self.register_buffer("bits", 2. ** torch.arange(k, dtype=torch.float32))
        self.register_buffer("positions", torch.arange(width, dtype=torch.float32).repeat(rows, 1))

    def forward(self, scores):
        n, k = self.width, self.k
        rows = torch.arange(scores.shape[0], dtype=torch.int32)[:, None]
        pos = self.positions

        def at(table, index):
            offset = rows * table.shape[1] + index.int()
            return tfl_gather(table.flatten(), offset.flatten(), 0).reshape_as(index)

        def descending(keys):
            width = keys.shape[-1]
            if width % 4:
                keys = torch.nn.functional.pad(keys, (0, -width % 4), value=-1e9)
            return tfl_topk_v2(keys, width)[1].float()

        def select_index(mask, selected, other):
            # GPU SELECT_V2 cannot broadcast a per-row value across expert lanes.
            # Positions and their differences are small, exactly representable integers.
            return other + mask.float() * (selected - other)

        # Each row maintains its own [first,last) and permutation. The median of
        # three and both ends of the partition use strict comparisons, including
        # the exact sequence of swaps when both scans encounter equal elements.
        perm = pos
        first = pos[:, :1]
        last = first + n
        for _ in range(2 * (n.bit_length() - 1) if k * 64 > n else 0):
            active = last - first > 3
            a = (first + 1).clamp_max(n - 1)
            b = ((first + last) * .5).floor()
            c = last - 1
            values = at(scores, perm)
            va, vb, vc = at(values, a), at(values, b), at(values, c)
            ab, bc, ac = va > vb, vb > vc, va > vc
            median = torch.where(ab, torch.where(bc, b, torch.where(ac, c, a)),
                                 torch.where(ac, a, torch.where(bc, c, b)))
            moved = select_index((pos - first).abs() < .5, at(perm, median), perm)
            moved = select_index((pos - median).abs() < .5, at(perm, first), moved)
            values = at(scores, moved)
            pivot = at(values, first)
            inside = (pos > first) & (pos < last)
            left = inside & (values <= pivot)
            right = inside & (values >= pivot)
            # Pair the i-th stopped left scan with the i-th stopped right scan.
            li = descending(torch.where(left, n - pos, -pos - 1))
            ri = descending(torch.where(right, pos, -pos - 1))
            swap = (li < ri) & (at(left.float(), li) > .5) & (at(right.float(), ri) > .5)
            ldest = at(torch.where(swap, ri, li), descending(-li))
            rdest = at(torch.where(swap, li, ri), descending(-ri))
            dst = torch.where((ldest - pos).abs() > .5, ldest, rdest)
            perm = torch.where(active, at(moved, dst), perm)
            cut = select_index((left & ((ldest - pos).abs() < .5)) | ((rdest - pos).abs() > .5), pos, last).amin(1, keepdim=True)
            first = torch.where(active & (cut <= k - 1), cut, first)
            last = torch.where(active & (cut > k - 1), cut, last)

        fallback = (last - first) > 3
        def put(table, slot, value, take):
            return select_index(take & ((pos - slot).abs() < .5), value, table)

        def item(table, slot):
            return at(table, slot.clamp(0, n - 1))

        # The heap fallback is uncommon but observable on adversarial rows.
        # Keep the heap in k lanes and look up each adjust_heap permutation.
        # No scalar host branch or data-dependent tensor shape is needed.
        hp = pos[:, :k]
        size = k - first
        heap = item(perm, first + hp)

        def adjust(table, top, value, take):
            if k == 1:
                return torch.where(take, value, table)
            if k > 8:
                hole = hp[:, :1] + top
                for _ in range(k.bit_length() - 1):
                    left = hole * 2 + 1
                    right = left + 1
                    li = at(table, left.clamp_max(k-1))
                    ri = at(table, right.clamp_max(k-1))
                    use_left = (right >= size) | (at(scores, ri) > at(scores, li))
                    down = take & (left < size)
                    table = select_index(down & ((hp-hole).abs() < .5), torch.where(use_left, li, ri), table)
                    hole = torch.where(down, torch.where(use_left, left, right), hole)
                value_score = at(scores, value)
                for _ in range(k.bit_length() - 1):
                    parent = ((hole - 1) * .5).floor().clamp_min(0)
                    previous = at(table, parent)
                    up = take & (hole > top) & (at(scores, previous) > value_score)
                    table = select_index(up & ((hp-hole).abs() < .5), previous, table)
                    hole = torch.where(up, parent, hole)
                return select_index(take & ((hp-hole).abs() < .5), value, table)
            weights = at(scores, table)
            value_score = at(scores, value)
            cmp = (weights <= value_score).float()
            values = (cmp * self.bits).sum(1)
            left = weights[:, 1:2*self.pairs:2]
            right = weights[:, 2:2*self.pairs+1:2]
            sides = ((right > left).float() * self.bits[:self.pairs]).sum(1)
            code = ((size[:, 0] * (2**self.pairs) + sides) * (2**k) + values).int()
            move = tfl_gather(getattr(self, f"heap_moves_{top}"), code, 0)
            updated = at(torch.cat((table, value), dim=-1), move)
            return torch.where(take, updated, table)

        for p in range(k // 2 - 1, -1, -1):
            heap = adjust(heap, p, heap[:, p:p+1], size > 2*p + 1)
        for j in range(k, n):
            value = perm[:, j:j+1]
            take = (last > j) & (at(scores, value) > at(scores, heap[:, :1]))
            heap = adjust(heap, 0, value, take)
        end = size - 1
        swapped = select_index((hp - end).abs() < .5, heap[:, :1], heap)
        heap = select_index(hp < .5, at(heap, end), swapped)
        from_heap = at(heap, (pos - first).clamp(0, k-1))
        perm = torch.where(fallback & (pos >= first) & (pos < k), from_heap, perm)

        # Insertion-sort the terminal interval. The selected values must align
        # with the native TOPK softmax. Equal selected values have equal weights.
        for hi in (1, 2, 1):
            lo = hi - 1
            a, b = item(perm, first + lo), item(perm, first + hi)
            take = (~fallback) & (first + hi < last) & (at(scores, b) > at(scores, a))
            perm = put(perm, first + lo, b, take)
            perm = put(perm, first + hi, a, take)
        chosen = perm[:, :k]
        vals = at(scores, chosen)
        v = vals[:, :, None]
        greater = vals[:, None, :] > v
        tied = ~(greater | (vals[:, None, :] < v))
        before = greater | (tied & (pos[:, None, :k] < pos[:, :k, None]))
        rank = before.float().sum(-1)
        return at(chosen, descending(-rank)).int()


def rewrite_router_indices(path, destination):
    """Inline each fixed-shape selector after quantization, sharing its constants across layers."""
    from copy import copy
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import litert_torch
    from ai_edge_litert import schema_py_generated as fb
    from suppress_logits import load_tflite, write_tflite

    model, data_start, size = load_tflite(path)
    templates = {}

    def template(shape, k, tmp):
        key = (*shape, k)
        if key not in templates:
            n = shape[-1]
            file = Path(tmp) / "route.tflite"
            selector = SourceTopK(n, k, shape[0]).eval()
            litert_torch.signature("route", selector, sample_kwargs={"scores": torch.zeros(shape)}).convert().export(str(file))
            block, external, _ = load_tflite(file)
            if external or len(block.subgraphs) != 1:
                raise ValueError("unexpected external data or control flow in top-k selector")
            codes = []
            for c in block.operatorCodes:
                for i, known in enumerate(model.operatorCodes):
                    if ((c.builtinCode, c.deprecatedBuiltinCode, c.version) ==
                            (known.builtinCode, known.deprecatedBuiltinCode, known.version)):
                        break
                else:
                    i = len(model.operatorCodes)
                    model.operatorCodes.append(c)
                codes.append(i)
            buffers = [0]
            for buf in block.buffers[1:]:
                buffers.append(len(model.buffers))
                model.buffers.append(buf)
            templates[key] = block.subgraphs[0], buffers, codes
        return templates[key]

    with TemporaryDirectory(dir=Path(path).parent) as tmp:
        for graph in model.subgraphs:
            original = graph.operators or []
            fc = {op.outputs[0] for op in original
                  if model.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.FULLY_CONNECTED}
            graph.operators = []
            for op in original:
                graph.operators.append(op)
                if model.operatorCodes[op.opcodeIndex].builtinCode != fb.BuiltinOperator.TOPK_V2 or op.inputs[0] not in fc:
                    continue
                scores, ids = op.inputs[0], op.outputs[1]
                shape = tuple(int(d) for d in graph.tensors[scores].shape)
                k = int(graph.tensors[ids].shape[-1])
                block, buffers, codes = template(shape, k, tmp)
                # Keep TOPK's original sorted values for the source softmax.
                # Route its index consumers to the selector's output instead.
                unused = copy(graph.tensors[ids])
                unused.name = b"native_topk_indices"
                op.outputs[1] = len(graph.tensors)
                graph.tensors.append(unused)
                indices = {}
                for i, item in enumerate(block.tensors):
                    if i == block.inputs[0]:
                        indices[i] = scores
                    elif i == block.outputs[0]:
                        indices[i] = ids
                    else:
                        tensor = copy(item)
                        tensor.buffer = buffers[item.buffer]
                        indices[i] = len(graph.tensors)
                        graph.tensors.append(tensor)
                for instruction in block.operators:
                    node = copy(instruction)
                    node.opcodeIndex = codes[instruction.opcodeIndex]
                    node.inputs = [indices[v] if v >= 0 else v for v in instruction.inputs]
                    node.outputs = [indices[v] for v in instruction.outputs]
                    graph.operators.append(node)
    if not templates:
        raise ValueError("missing FP32 router projection followed by TOPK_V2")
    write_tflite(model, path, data_start, size, destination)
