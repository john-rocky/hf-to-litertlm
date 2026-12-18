"""Give the operators that a GPU can place wrongly four-dimensional operands.

    python promote_rank4.py IN.tflite OUT.tflite TAG

LiteRT's GPU code maps every tensor to four dimensions, and a runtime tensor and a constant of lower rank are not always
mapped the same way (https://github.com/google-ai-edge/LiteRT/issues/10445). The graph then runs entirely on the GPU and
returns wrong values without an error. This pass rewrites, in every subgraph:

  - an elementwise operator whose operands differ in rank, or with two rank-2 operands of which one is a constant
  - a BATCH_MATMUL of two rank-3 runtime tensors
  - a SOFTMAX of a rank-3 tensor

Each gets operands and a result with leading dimensions of size 1, through RESHAPE or, for a constant, a second tensor
over the same buffer. Values do not change, so the CPU result stays the same. TAG goes into the printed summary.
"""
import collections
import mmap
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "gpu_graph"))
from tfl_rank4 import ELEMWISE, Graph, rank4, s, unique_names, write  # noqa: E402


class Model(Graph):
    """tfl_rank4.Graph for a file with more than one subgraph; self.sg is the one being rewritten."""

    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.m = s.ModelT.InitFromPackedBuf(self.mm, 0)
        self.new_data, self.added = {}, set()
        for sg in self.m.subgraphs:
            for t in sg.tensors:
                t.shape = [int(x) for x in t.shape] if t.shape is not None else []
            for x in [sg, *sg.operators]:
                x.inputs = [int(i) for i in x.inputs]
                x.outputs = [int(i) for i in x.outputs]
        self.sg = self.m.subgraphs[0]


def selected(g, op):
    name = g.opname(op)
    ranks = [len(g.sg.tensors[i].shape) for i in op.inputs]
    consts = [g.is_const(i) for i in op.inputs]
    if name in ELEMWISE:
        return ranks[0] != ranks[1] or (ranks == [2, 2] and sum(consts) == 1)
    if name == "BATCH_MATMUL":
        return ranks == [3, 3] and not any(consts)
    return name == "SOFTMAX" and ranks[0] == 3


def promote(src, dst, tag):
    g = Model(src)
    count = collections.Counter()
    for j, sg in enumerate(g.m.subgraphs):
        g.sg = sg
        chosen = {k for k, op in enumerate(sg.operators) if selected(g, op)}
        # Results that something outside the rewritten operators still reads at their old rank.
        need = set(sg.outputs)
        for k, op in enumerate(sg.operators):
            if k not in chosen:
                need.update(op.inputs)
        ops, lifted = [], {}

        def lift(i):
            t = sg.tensors[i]
            if len(t.shape) == 4:
                return i
            if i not in lifted:
                const = g.is_const(i)
                n = g.add_tensor(rank4(t.shape), t.type, f"p5_s{j}_t{i}", t.buffer if const else 0)
                if not const:
                    ops.append(g.reshape_op(i, n))
                lifted[i] = n
            return lifted[i]

        for k, op in enumerate(sg.operators):
            if k not in chosen:
                ops.append(op)
                continue
            count[g.opname(op)] += 1
            op.inputs = [lift(i) for i in op.inputs]
            (out,) = op.outputs
            t = sg.tensors[out]
            low = len(t.shape) < 4
            if low:
                lifted[out] = g.add_tensor(rank4(t.shape), t.type, f"p5_s{j}_t{out}")
                op.outputs = [lifted[out]]
            ops.append(op)
            if low and out in need:
                ops.append(g.reshape_op(lifted[out], out))
        sg.operators = ops
        unique_names(g)
    write(g, dst)
    print(tag, sum(count.values()), "operators rewritten:", dict(count), flush=True)


if __name__ == "__main__":
    promote(*sys.argv[1:4])
