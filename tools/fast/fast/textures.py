"""Matrix packing observed on the WebGPU path of LiteRT-LM 0.21.0."""
from math import prod

LIMIT = 8192


def packed(rows, inner, columns, transposed):
    """Two other kernels handle small matrices and short, aligned vector products."""
    if transposed and rows <= 8 and inner % 4 == columns % 4 == 0:
        return False
    depth, width = (inner+3)//4, (columns+3)//4
    return depth > 16 or width > 32 or depth*width > 128


def size(batch, inner, columns):
    """The reduction and output dimensions of the product, after adjoints."""
    return 2*((columns+7)//8), batch*((inner+3)//4)


def heads_per_group(heads, keys, width):
    """Budget for the values and for the keys if they take the packed path."""
    height = size(1, keys, width)[1]
    if packed(keys, width, keys, True):
        height = max(height, size(1, width, keys)[1])
    limit = max(1, LIMIT // height)
    groups = -(-heads // limit)
    return -(-heads // groups)


def transposed(rows, tensor):
    """A score or value product reading a transposed cache or matrix."""
    if len(tensor.shape) >= 2:
        *batch, columns, inner = tensor.shape
        return needed(rows, tensor, prod(batch), inner, columns, True)


def needed(rows, tensor, batch, inner, columns, adjoint):
    if tensor.type in ("FLOAT32", "FLOAT16") and packed(rows, inner, columns, adjoint):
        return size(batch, inner, columns)


def attention(op):
    """SwiftShader can decompose SDPA into the same two products as written attention."""
    q, k, v = op.inputs[:3]
    if len(q.shape) == len(k.shape) == len(v.shape) == 4 and k.shape[1]:
        if op.kind == "odml.scaled_dot_product_attention":  # the older spelling: heads behind the rows, and values that are not transposed
            batch, keys, heads, width = k.shape
            shapes = needed(q.shape[1], k, batch*heads, width, keys, True), needed(q.shape[1], v, batch*heads, keys, width, False)
        else:
            rows = q.shape[1]*q.shape[2] // k.shape[1]
            shapes = (transposed(rows, t) for t in (k, v))
        return max(filter(None, shapes), key=max, default=None)


def product(op):
    """Texture of the RHS, if this product uses the ordinary float packing path.

    Inspect only real operators of a signature. A composite's CPU body does
    not describe the GPU cache or expert kernel. Quantized weights have
    their own kernels. Unbound writer weights have no storage yet.
    """
    if op.kind not in ("BATCH_MATMUL", "FULLY_CONNECTED", "CONV_2D", "odml.runtime_bmm"):
        return
    weight = op.inputs[1]
    if weight is None or weight.type not in ("FLOAT32", "FLOAT16"):
        return
    if weight.name.startswith("weight:") and not weight.place:
        return
    shape = weight.shape
    out = op.outputs[0].shape
    if len(shape) < 2 or len(out) < 2:
        return
    if op.kind == "odml.runtime_bmm" or op.kind == "BATCH_MATMUL" and op.option(1, "?"):
        return transposed(out[-2], weight)
    if op.kind == "BATCH_MATMUL":
        inner, columns = shape[-2:]
        if packed(out[-2], inner, columns, False):
            return size(prod(shape[:-2]), inner, columns)
    elif op.kind == "CONV_2D" and shape[1:-1] != (1, 1):
        return size(prod(shape[1:-1]), shape[-1], shape[0])
    else:
        columns, inner = shape[0], shape[-1]
        if packed(prod(out[:-1]), inner, columns, True):
            return size(1, inner, columns)
