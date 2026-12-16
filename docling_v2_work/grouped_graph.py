"""Group the lowered decoder's FC inputs before wi8fc chooses its per-row scales."""
import copy
import re

import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.tools import flatbuffer_utils
from litert_quantizer.model_modifier import ModelModifier, _PackedBufferData

from docling_v2_work.quantization import GROUP_WIDTH


def order_key(output_name):
    name = output_name.decode()
    # When the head feeds the signature directly, the converter uses its output name.
    if "Linear_lm_head" in name or name == "decode_logits_output":
        return "lm_head"
    layer = re.search(r"GraniteDecoderLayer_(\d+)/", name)
    projections = re.findall(r"Linear_(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)", name)
    if not layer or not projections:
        raise ValueError(f"unknown lowered Granite projection {name}")
    kind = projections[-1]
    return int(layer[1]), {"k_proj": "q_proj", "v_proj": "q_proj", "gate_proj": "up_proj"}.get(kind, kind)


def column_groups(weight, order, group_width=GROUP_WIDTH):
    if (weight.ndim != 2 or order.ndim != 1 or weight.shape[1] != len(order)
            or group_width < 1 or len(order) % group_width):
        raise ValueError(f"incompatible projection {weight.shape} and channel order {order.shape}")
    if not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError("channel order must be a permutation of the input channels")
    ordered = weight[:, order]
    return np.split(ordered, len(order) // group_width, axis=1)


def append(items, item):
    items.append(item)
    return len(items) - 1


class DecoderGroups:
    def __init__(self, model, orders, group_width):
        self.group_width = group_width
        self.model = model
        self.codes = {code.builtinCode: i for i, code in enumerate(model.operatorCodes)}
        self.orders = {key: order.numpy().astype(np.int32, copy=False) for key, order in orders.items()}
        self.axis = self.buffer(np.array([-1], dtype=np.int32))
        self.permutations = {}
        self.weights = {}

    def buffer(self, data):
        buf = fb.BufferT()
        buf.data = np.ascontiguousarray(data).view(np.uint8).ravel()
        return append(self.model.buffers, buf)

    def operator(self, name, inputs, outputs, options):
        number = getattr(fb.BuiltinOperator, name)
        if number not in self.codes:
            code = fb.OperatorCodeT()
            code.builtinCode = code.deprecatedBuiltinCode = number
            self.codes[number] = append(self.model.operatorCodes, code)
        op = fb.OperatorT()
        op.opcodeIndex = self.codes[number]
        op.inputs, op.outputs = inputs, outputs
        op.builtinOptions = options
        op.builtinOptionsType = getattr(fb.BuiltinOptions, type(options).__name__.removesuffix("T"))
        return op

    def weight_buffers(self, tensor, key):
        # The six prefills and decode share constants. Store each partition once.
        index = tensor.buffer
        if index not in self.weights:
            order = self.orders[key]
            data = np.frombuffer(self.model.buffers[index].data, np.float32).reshape(tensor.shape)
            blocks = column_groups(data, order, self.group_width)
            buffers = [index, *[self.buffer(block) for block in blocks[1:]]]
            self.model.buffers[index].data = np.ascontiguousarray(blocks[0]).view(np.uint8).ravel()
            self.weights[index] = key, buffers
        owner, buffers = self.weights[index]
        if owner != key:
            raise ValueError("shared projection weights have inconsistent calibration orders")
        return buffers

    def rewrite(self, graph, graph_id):
        def tensor_like(index, suffix, width=None):
            tensor = copy.copy(graph.tensors[index])
            tensor.name += suffix.encode()
            if width is not None:
                tensor.shape = [*tensor.shape[:-1], width]
                if tensor.shapeSignature is not None:
                    tensor.shapeSignature = [*tensor.shapeSignature[:-1], width]
            return append(graph.tensors, tensor)

        def index_tensor(name, shape, buffer):
            tensor = fb.TensorT()
            tensor.name, tensor.type, tensor.shape = name, fb.TensorType.INT32, shape
            tensor.buffer, tensor.hasRank = buffer, True
            return append(graph.tensors, tensor)

        ops, activations, weights = [], {}, {}
        axis = None
        for op in graph.operators:
            if self.model.operatorCodes[op.opcodeIndex].builtinCode != fb.BuiltinOperator.FULLY_CONNECTED:
                ops.append(op)
                continue
            x, w = op.inputs[:2]
            y, = op.outputs
            weight = graph.tensors[w]
            if weight.shape[-1] <= self.group_width and w not in weights:
                ops.append(op)
                continue
            key = order_key(graph.tensors[y].name)
            if (op.builtinOptions.fusedActivationFunction or weight.type != fb.TensorType.FLOAT32
                    or graph.tensors[x].shape[-1] != len(self.orders[key])):
                raise ValueError("expected a float32 Granite projection with an unfused activation")
            buffers = self.weight_buffers(weight, key)
            if w not in weights:
                weights[w] = [w]
                for i, buf in enumerate(buffers[1:], 1):
                    part = tensor_like(w, f"/g{i}", self.group_width)
                    graph.tensors[part].buffer = buf
                    weights[w].append(part)
            if x not in activations:
                if axis is None:
                    axis = index_tensor(f"group_axis_{graph_id}".encode(), [], self.axis)
                if key not in self.permutations:
                    self.permutations[key] = self.buffer(self.orders[key])
                indices = index_tensor(graph.tensors[x].name + b"/perm", [len(self.orders[key])], self.permutations[key])
                ordered = tensor_like(x, "/sorted")
                gather = fb.GatherOptionsT()
                gather.axis = -1
                ops.append(self.operator("GATHER", [x, indices], [ordered], gather))
                split = fb.SplitOptionsT()
                split.numSplits = len(buffers)
                parts = [tensor_like(x, f"/g{i}", self.group_width) for i in range(len(buffers))]
                ops.append(self.operator("SPLIT", [axis, ordered], parts, split))
                activations[x] = key, parts
            owner, parts = activations[x]
            if owner != key:
                raise ValueError("shared projection inputs have inconsistent calibration orders")

            partials = []
            for i, (activation, weight_id) in enumerate(zip(parts, weights[w], strict=True)):
                fc = copy.copy(op)
                fc.inputs = [activation, weight_id, *op.inputs[2:]]
                if i and len(fc.inputs) > 2:
                    fc.inputs[2] = -1  # Apply a bias only once.
                fc.outputs = [tensor_like(y, f"/g{i}")]
                ops.append(fc)
                partials.extend(fc.outputs)
            total = partials[0]
            for i, partial in enumerate(partials[1:], 1):
                dest = y if i == len(partials) - 1 else tensor_like(y, f"/sum{i}")
                ops.append(self.operator("ADD", [total, partial], [dest], fb.AddOptionsT()))
                total = dest

        for w in weights:
            tensor = graph.tensors[w]
            tensor.shape = [*tensor.shape[:-1], self.group_width]
            if tensor.shapeSignature is not None:
                tensor.shapeSignature = [*tensor.shapeSignature[:-1], self.group_width]
        graph.operators = ops


def fold_projection_scales(model):
    """Evaluate the lightweight exporter's scalar multiplies on FC weights once per shared buffer."""
    scaled = {}
    originals = set()
    for graph in model.subgraphs:
        weights = {op.inputs[1] for op in graph.operators
                   if model.operatorCodes[op.opcodeIndex].builtinCode == fb.BuiltinOperator.FULLY_CONNECTED}
        kept, sources = [], set()
        for op in graph.operators:
            if model.operatorCodes[op.opcodeIndex].builtinCode != fb.BuiltinOperator.MUL or op.outputs[0] not in weights:
                kept.append(op)
                continue
            left, right = (graph.tensors[i] for i in op.inputs)
            result = graph.tensors[op.outputs[0]]
            pair = (left.buffer, right.buffer)
            if (op.builtinOptions.fusedActivationFunction or len(left.shape) != 2
                    or tuple(result.shape) != tuple(left.shape) or np.prod(right.shape) != 1
                    or any(t.type != fb.TensorType.FLOAT32 for t in (left, right, result))
                    or any(model.buffers[i].data is None for i in pair)):
                raise ValueError("expected a float32 projection matrix multiplied by a scalar constant")
            if pair not in scaled:
                matrix, scalar = (np.frombuffer(model.buffers[i].data, np.float32) for i in pair)
                buffer = fb.BufferT()
                buffer.data = (matrix * scalar).view(np.uint8)
                scaled[pair] = append(model.buffers, buffer)
            result.buffer = scaled[pair]
            sources.add(op.inputs[0])
            originals.add(left.buffer)
        graph.operators = kept
        live = {i for op in kept for i in op.inputs} | set(graph.inputs) | set(graph.outputs)
        for i in sources - live:
            graph.tensors[i].buffer = 0
    # Other signatures can still use an unscaled matrix.
    referenced = {t.buffer for graph in model.subgraphs for t in graph.tensors}
    for i in originals - referenced:
        model.buffers[i] = fb.BufferT()


def group_projections(source, dest, orders, *, group_width=GROUP_WIDTH, fold_scales=False):
    model = flatbuffer_utils.read_model(source)
    if fold_scales:
        fold_projection_scales(model)
    grouping = DecoderGroups(model, orders, group_width)
    for i, graph in enumerate(model.subgraphs):
        grouping.rewrite(graph, i)
    # Use the pinned quantizer's external-buffer writer for the large constants.
    for buf in model.buffers:
        if isinstance(buf.data, memoryview):
            buf.data = np.frombuffer(buf.data, np.uint8)
    ModelModifier(model)._serialize_model(model, _PackedBufferData(model), str(dest))
