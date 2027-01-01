"""Operator and tensor counts for picture encoder variants."""
from math import prod

COMMON = ("picture_mask.in_scores", "picture_rotation.shared", "picture_patches.one_filter")
PARTS = ("picture_parts.few", "picture_parts.many")
AXES = {"RESHAPE", "TRANSPOSE", "MEAN", "REDUCE_MAX"}


def count(graph):
    """Count numbers at operator boundaries and products inside each call."""
    reads = writes = products = 0
    for op in graph.operators:
        kind, inputs = op.kind, op.inputs
        size = sum(prod(t.shape) for t in op.outputs)
        writes += size
        if kind == "SLICE":
            reads += size
        else:
            if kind in AXES:
                inputs = inputs[:1]
            elif kind == "ONE_HOT":
                inputs = inputs[:1] + inputs[2:]
            reads += sum(prod(t.shape) for t in inputs if t is not None)
        if kind in ("BATCH_MATMUL", "FULLY_CONNECTED"):
            transpose = kind == "BATCH_MATMUL" and op.option(0, "?")
            products += size * inputs[0].shape[-2 if transpose else -1]
        elif kind == "MUL":
            products += size
        elif kind == "odml.rms_norm":
            products += 3*size
        elif kind == "odml.swiglu":
            products += 2*size
    return len(graph.operators), reads, writes, products


def variants(own):
    yield "default", ()
    for form in (*COMMON, *PARTS, own):
        yield form, (form,)
    for part in PARTS:
        yield "all " + part, (*COMMON, own, part)
