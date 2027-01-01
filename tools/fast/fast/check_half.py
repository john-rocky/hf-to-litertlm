"""Check the product boundaries in the file. Only the CPU gets a graph without them."""
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np

from .check_experts import is_moe
from .check_file import TYPE, Line, Refused
from .container import Container
from .half_products import KIMI, ROLES, refusal
from .pack import packed, write_sections

F16, F32 = TYPE.FLOAT16, TYPE.FLOAT32


def eligible(file):
    g = file.decoder
    experts = any(is_moe(g, op) for op in g.subgraph("decode").operators)
    reason = refusal(file, experts=experts)
    variant = getattr(file, "kimi_products", "")
    if variant and (not file.half_products or variant not in ("only", "also")):
        raise Refused("Check the half-width query projections in the decoder header.")
    if file.half_products:
        if reason:
            raise Refused(reason)
        if not file.only_on_a_gpu:
            raise Refused("Give products.fp16 a GPU-only decoder.")
    return not reason


def fault(file):
    if not any(getattr(file, key, None) for key in ("half_products", "kimi_products", "activation_note")):
        return
    try:
        if eligible(file):
            for sub in file.decoder.model.subgraphs:
                boundaries(file.decoder, sub, file.half_products)
    except (Refused, ValueError, IndexError, AttributeError, TypeError) as error:
        return Line(False, f"Check products.fp16 in the decoder. {error}")


def boundaries(graph, sub, mixed):
    """Match casts by their producers and all their consumers, including in truncated prompts."""
    tensors = sub.tensors
    made, readers, casts, scales = {}, defaultdict(list), {}, set()
    expert_codes, expert_scales = set(), set()
    kind = lambda i: tensors[i].type
    where = sub.name.decode() if sub.name else "operator body"

    def require(condition, message):
        if not condition:
            raise Refused(f"{where} needs {message}.")

    positions = {id(op): i for i, op in enumerate(sub.operators)}
    for op in sub.operators:
        for i in op.inputs:
            readers[i].append(op)
        for i in op.outputs:
            require(i not in made, f"one producer of tensor {i}")
            made[i] = op
        if is_moe(graph, op):
            expert_codes.update(op.inputs[3:9:2])
            expert_scales.update(op.inputs[4:9:2])
        if mixed:
            other_types(graph, sub, op, require)
        if graph.name(op) != "CAST":
            continue
        x, = op.inputs
        y, = op.outputs
        if F16 not in (kind(x), kind(y)):
            require((kind(x), kind(y)) != (F32, F32), "no redundant CAST")
            continue
        options = op.builtinOptions
        require(mixed and {kind(x), kind(y)} == {F16, F32} and np.array_equal(tensors[x].shape, tensors[y].shape)
                and getattr(options, "inDataType", None) == kind(x) and getattr(options, "outDataType", None) == kind(y),
                "a CAST of the stated shape and types")
        require(x not in casts, f"only one CAST of tensor {x}")
        casts[x] = y

    half, used, products = set(), set(), set()
    norms = {}
    scheduled = bool(graph.file.blocks)
    variant = getattr(graph.file, "kimi_products", "")
    half_roles = set() if variant == "only" else ROLES | {"moe"}
    if variant:
        half_roles.update(KIMI)
    known = ROLES | KIMI | {"head", "back", "expert_router", "channel_gate", "head_gate", "shared_gate",
                           "moe", "b", "forget", "output_gate", "kva"}
    for op in sub.operators:
        for i in op.inputs:
            require(i not in made or positions[id(made[i])] < positions[id(op)], "producers before their readers")
        if is_moe(graph, op):
            role = "moe"
            layer = tensors[op.inputs[3]].name.decode().removeprefix("weight:").split(".")[0]
            require(kind(op.inputs[1]) == kind(op.inputs[-1]) == F32, "32-bit routing shares and factors")
        elif graph.name(op) == "FULLY_CONNECTED":
            layer, _, role = tensors[op.inputs[1]].name.decode().removeprefix("weight:").rpartition(".")
        else:
            continue
        x, y = op.inputs[0], op.outputs[0]
        if mixed and "verify" in graph.signatures and (layer in ("draft", "look") or layer.startswith("d") and layer[1:].isdigit()):
            require(kind(x) == kind(y) == F32, "32-bit input and output in the draft model")
            continue
        if mixed and role == "abc":
            # A short convolution keeps its three input projections in float32.
            width = tensors[x].shape[-1]
            require(layer.isdecimal() and where in graph.signatures and f"kv_cache_c_{layer}" in graph.ports(where)[0]
                    and tuple(tensors[op.inputs[1]].shape) == (3 * width, width)
                    and kind(x) == kind(y) == F32, "a 32-bit projection for the short convolution")
            continue
        if mixed:
            require(role in known, "a known matrix role for every product")
        feed = role in ("gate", "up", "gu", "moe", "expert_router", "shared_gate")
        norm = f"{layer}.post_norm" if feed and not scheduled else f"{layer}.in_norm"
        if variant and role in KIMI:
            require(kind(op.inputs[1]) == TYPE.INT4, f"four-bit weights for {role}")
            if role == "qb":
                norm = f"{layer}.qn"
        if mixed and role in ("expert_router", "shared_gate"):
            require(norms.setdefault(norm, x) == x, "the shared norm as the router input")
        if not mixed or role not in half_roles:
            require(kind(x) == kind(y) == F32, f"32-bit input and output for {role}")
            continue
        require(kind(x) == kind(y) == F16, f"16-bit input and output for {role}")
        require(x in made and graph.name(made[x]) == "CAST", f"a CAST before {role}")
        source = made[x].inputs[0]
        require(casts.get(source) == x and source in made, f"a CAST from the activation before {role}")
        if role not in ("o", "down"):
            require(graph.name(made[source]) == "odml.rms_norm" and norms.setdefault(norm, source) == source,
                    f"one shared norm for layer {layer}")
            gain = tensors[made[source].inputs[1]].name.decode()
            require(gain == norm, f"the norm of layer {layer} before {role}")
        require(y in casts and len(readers[y]) == 1 and readers[casts[y]], f"one CAST back after {role}")
        half.update((x, y))
        used.update((source, y))
        products.add(id(op))

    require(used == casts.keys(), "only the CASTs used by products")
    for i, t in enumerate(tensors):
        q = t.quantization
        if q and hasattr(q.details, "scales") and i not in expert_codes:
            scales.add(q.details.scales)
    for i, t in enumerate(tensors):
        if i in expert_scales and i not in scales and t.type == F32:
            continue
        require((t.type == F16) == (i in half or i in scales or i in expert_scales), f"the expected type of tensor {i}")
        if i in half:
            require(i not in sub.inputs and i not in sub.outputs and not t.buffer and not t.externalBuffer,
                    "16-bit values only inside product boundaries")
            if i not in casts:
                require(all(id(op) in products and op.inputs[0] == i and i not in op.inputs[1:] for op in readers[i]),
                        f"only product readers of tensor {i}")
    return casts


def other_types(graph, sub, op, require):
    """Outside the boundaries, preserve integer indices, masks and full-width activations."""
    kind = graph.name(op)
    inputs = [sub.tensors[i].type for i in op.inputs if i >= 0]
    outputs = [sub.tensors[i].type for i in op.outputs]
    if is_moe(graph, op):
        require(inputs[2] == TYPE.INT32 and all(t in (TYPE.INT4, TYPE.INT8) for t in inputs[3:9:2]), "integer expert indices and codes")
        return
    if kind == "FULLY_CONNECTED":
        matrix = sub.tensors[op.inputs[1]]
        if matrix.type == F32 and (matrix.buffer or matrix.externalBuffer):
            # A small matrix that is kept whole, such as the low-rank ones of linear attention.
            require(inputs[0] == F32 and outputs == [F32], "32-bit values around a 32-bit matrix")
            return
        require(inputs[1] in (TYPE.INT4, TYPE.INT8), "4-bit, 8-bit or stored 32-bit matrix weights")
        return
    if kind == "CAST":
        if F16 not in inputs + outputs:
            require((inputs[0], outputs[0]) in ((TYPE.BOOL, F32), (TYPE.INT32, F32), (F32, TYPE.INT32), (TYPE.BOOL, TYPE.INT32)), "a mask or index CAST")
        return
    if kind == "SELECT_V2":
        require(inputs[0] == TYPE.BOOL and inputs[1] == inputs[2] and outputs == inputs[1:2], "matching choices for SELECT_V2")
        return
    if kind == "ARG_MAX":
        require(outputs == [TYPE.INT32], "integer token indices")
        return
    if kind == "TOPK_V2":
        require(outputs == [F32, TYPE.INT32], "32-bit scores and integer choices")
        return
    if kind in ("SLICE", "RESHAPE", "TRANSPOSE", "GATHER", "DYNAMIC_UPDATE_SLICE", "PACK", "CONCATENATION", "ADD", "SUB", "MINIMUM", "MAXIMUM", "DIV", "MUL"):
        expected = inputs[0]
        if kind in ("PACK", "CONCATENATION", "ADD", "SUB", "MINIMUM", "MAXIMUM", "DIV", "MUL"):
            require(len(set(inputs)) == 1, f"matching input types for {kind}")
        if kind in ("SLICE", "RESHAPE", "TRANSPOSE", "GATHER"):
            require(all(t == TYPE.INT32 for t in inputs[1:]), f"integer indices for {kind}")
    elif kind == "QUANTIZE" or kind == "odml.cache_update" and inputs[3:5] == [TYPE.INT8, TYPE.INT8]:
        expected = TYPE.INT8
    elif kind in ("REDUCE_ANY", "NOT_EQUAL", "EQUAL", "LESS", "GREATER", "LOGICAL_AND", "LOGICAL_OR", "LESS_EQUAL", "GREATER_EQUAL"):
        expected = TYPE.BOOL
    else:
        expected = F32
    require(all(t == expected for t in outputs), f"the expected output type of {kind}")
    if kind.startswith("odml."):
        body = graph.model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex]
        require(inputs == [body.tensors[i].type for i in body.inputs], f"matching input types in the body of {kind}")


class OutOfRange(Refused):
    """The full-width comparison found a value the GPU cannot store."""

    def __init__(self, name, old=False):
        self.old = old
        which = "old" if old else "new"
        super().__init__(f"In the {which} file, {name} exceeds the FLOAT16 range.")


def finite_product(name, *values, old=False):
    with np.errstate(over="ignore", invalid="ignore"):
        for x in values:
            rows = x.reshape(-1, x.shape[-1] if x.ndim > 1 else 1)
            for start in range(0, len(rows), 256):
                if not np.isfinite(rows[start:start + 256].astype("f2")).all():
                    raise OutOfRange(name, old)


def range_check(program, *, experts=True):
    if getattr(program.sub, "half_products", None):
        source = getattr(program.graph.file, "original_file", None)
        if experts and getattr(source, "kimi_products", "") == "only":
            return None
        return getattr(program.graph.file, "check_range", finite_product)


def check_product(question, product, result):
    program = question.program
    if question.wrong or product.target not in getattr(program.sub, "half_products", ()):
        return
    layer, _, role = product.matrix.label.removeprefix("weight:").rpartition(".")
    blocks = program.graph.file.blocks
    if blocks and blocks[int(layer)] == "E":
        role = "shared " + role
    if role == "in_proj":
        role = "the joined input"
    range_check(program, experts=False)(f"{role} of layer {layer}", question.values[product.source], result)


def for_cpu(file, *, old=False):
    """Copy the graph structure. Keep references to the original constants and their offsets."""
    if not getattr(file, "half_products", False):
        return file
    eligible(file)
    result = copy(file)
    result.original_file = file
    result.check_range = partial(finite_product, old=old)
    graph = result.decoder = copy(file.decoder)
    graph.file = result
    graph.model = copy(graph.model)
    graph.model.subgraphs = list(graph.model.subgraphs)
    for sig in graph.signatures.values():
        index = sig.subgraphIndex
        sub = graph.model.subgraphs[index] = copy(graph.model.subgraphs[index])
        casts = boundaries(graph, sub, True)
        back = {x: y for x, y in casts.items() if sub.tensors[x].type == F16}
        before = {y: x for x, y in casts.items() if x not in back}
        sub.half_products = set(back.values())
        sub.tensors = list(sub.tensors)
        for i in back.keys() | before.keys():
            sub.tensors[i] = copy(sub.tensors[i])
            sub.tensors[i].type = F32
        ops, sub.operators = sub.operators, []
        for op in ops:
            if graph.name(op) == "CAST" and op.inputs[0] in casts:
                continue
            if op.outputs[0] in back:
                op = copy(op)
                op.inputs, op.outputs = op.inputs.copy(), op.outputs.copy()
                op.inputs[0], op.outputs[0] = before[op.inputs[0]], back[op.outputs[0]]
            sub.operators.append(op)
    result.kimi_products = ""
    result.half_products = result.only_on_a_gpu = False
    return result


@contextmanager
def cpu_path(file):
    """Give the released processor runtime a temporary file. The weights stay byte-identical."""
    if not file.half_products:
        yield file.path
        return
    container = Container(file.path)
    graph = for_cpu(file).decoder
    header = packed(graph.model, b"TFL3")
    parts = []
    for section in container.sections:
        notes = dict(section.items)
        data = file.bytes[section.begin:section.end]
        if section.begin == graph.begin:
            notes.pop("products")
            notes.pop("kimi_products", None)
            notes.pop("backend_constraint")
            start = min((b.offset for b in graph.model.buffers if b.offset), default=len(data))
            if len(header) > start:
                raise Refused("The CPU graph would overlap the stored weights.")
            pieces = header, bytes(start - len(header)), data[start:]
        else:
            pieces = (data,)
        parts.append((section.kind, notes, lambda pieces=pieces: pieces))
    with tempfile.TemporaryDirectory(prefix="fast-products-") as folder:
        path = Path(folder) / "cpu.litertlm"
        write_sections(path, parts, container.system, container.version)
        yield path
