"""Bind the same per-row int8 constants to both signatures, one checkpoint matrix at a time."""
from collections import defaultdict

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb
from ai_edge_quantizer import qtyping
from ai_edge_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uq
from safetensors import safe_open
import torch


class WeightInputs(torch.nn.Module):
    """Keep matrices as named inputs during lowering, so the float graph fits in memory."""
    def __init__(self, signature):
        super().__init__()
        self.signature = signature

    def forward(self, tokens, input_pos, mask, kv_cache, weights):
        return torch.func.functional_call(self.signature, weights, (tokens, input_pos, mask, kv_cache))


def structure(model):
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return builder.Output()


def promote_gpu_scalars(model, graph):
    """Keep singleton operands after lowering has folded broadcasts and introduced scalar axes."""
    scalar = {i for i, tensor in enumerate(graph.tensors) if tensor.shape is not None and len(tensor.shape) == 0}
    if scalar.intersection(graph.inputs) or scalar.intersection(graph.outputs):
        raise ValueError("unexpected scalar in Coatl signature")
    builtin = fb.BuiltinOperator
    codes = {code.builtinCode: i for i, code in enumerate(model.operatorCodes)}
    elementwise = {builtin.ADD, builtin.SUB, builtin.MUL, builtin.MINIMUM, builtin.MAXIMUM,
                   builtin.GREATER, builtin.CAST}
    aliases = {}
    operators = []
    for op in graph.operators:
        code = model.operatorCodes[op.opcodeIndex].builtinCode
        if code == builtin.RESHAPE and op.outputs[0] in scalar:
            # input_pos[0] squeezes an already sliced [1] position to []. Keep the slice.
            index, = op.outputs
            if list(graph.tensors[op.inputs[0]].shape) != [1]:
                raise ValueError("unexpected input shape for Coatl scalar reshape")
            aliases[index] = op.inputs[0]
            continue
        if code == builtin.PACK and scalar.intersection(op.inputs):
            # Stacking scalar cache offsets on axis 0 becomes concatenating [1] offsets.
            if op.builtinOptions.axis != 0 or not all(i in scalar for i in op.inputs):
                raise ValueError("unexpected Coatl scalar pack")
            op.opcodeIndex = codes[builtin.CONCATENATION]
            op.builtinOptionsType = fb.BuiltinOptions.ConcatenationOptions
            op.builtinOptions = fb.ConcatenationOptionsT(axis=0)
        elif scalar.intersection(op.inputs) or scalar.intersection(op.outputs):
            # CUMSUM reads a one-element axis. RESHAPE preserves the number of elements.
            if code not in elementwise and code not in (builtin.CUMSUM, builtin.RESHAPE):
                raise ValueError(f"unexpected scalar on Coatl builtin {code}")
        if aliases.keys() & set(op.inputs):
            op.inputs = [aliases.get(i, i) for i in op.inputs]
        operators.append(op)
    graph.operators = operators
    for i in scalar:
        graph.tensors[i].shape = [1]


def bind_weights(snapshot, graph, output, *, gpu=False):
    model = fb.ModelT.InitFromPackedBuf(graph.read_bytes(), 0)
    sites = defaultdict(list)
    for sig in model.signatureDefs:
        sg = model.subgraphs[sig.subgraphIndex]
        if gpu:
            promote_gpu_scalars(model, sg)
        weights = {entry.tensorIndex: entry.name.removeprefix(b"weights_model.").decode()
                   for entry in sig.inputs if entry.name.startswith(b"weights_model.")}
        for op in sg.operators:
            code = model.operatorCodes[op.opcodeIndex].builtinCode
            for slot, index in enumerate(op.inputs):
                if index in weights and (slot != 1 or code not in (
                        fb.BuiltinOperator.FULLY_CONNECTED, fb.BuiltinOperator.EMBEDDING_LOOKUP)):
                    raise ValueError(f"{weights[index]} used by unexpected operator {code}, operand {slot}")
        sig.inputs = [entry for entry in sig.inputs if entry.tensorIndex not in weights]
        sg.inputs = [index for index in sg.inputs if index not in weights]
        for index, name in weights.items():
            sites[name].append(sg.tensors[index])

    # Reserve space for the structure with each external offset and per-row scale present.
    # Its packed length then stays fixed as we fill in the real offsets and scales.
    for tensors in sites.values():
        buf = fb.BufferT()
        buf.size, buf.offset = int(np.prod(tensors[0].shape)), 1
        qp = fb.QuantizationParametersT()
        qp.scale = np.ones(tensors[0].shape[0], np.float32)
        qp.zeroPoint = np.zeros(qp.scale.size, np.int64)
        for tensor in tensors:
            tensor.buffer, tensor.type, tensor.quantization = len(model.buffers), fb.TensorType.INT8, qp
        model.buffers.append(buf)

    header_size = len(structure(model))
    with output.open("wb") as stream:
        stream.seek(header_size)
        pending = set(sites)
        for shard in sorted(snapshot.glob("*.safetensors")):
            with safe_open(shard, framework="pt") as checkpoint:
                for name in sorted(pending.intersection(checkpoint.keys())):
                    tensors = sites[name]
                    weight = checkpoint.get_tensor(name).float().numpy()
                    if any(tuple(t.shape) != weight.shape for t in tensors):
                        raise ValueError(f"shape mismatch for {name}")
                    zp, scale = uq.tensor_zp_scale_from_min_max(weight.min(1), weight.max(1), 8, True,
                                                               qtyping.QuantGranularity.CHANNELWISE)
                    params = qtyping.UniformQuantParams(num_bits=8, quantized_dimension=0, scale=scale,
                                                        zero_point=zp, symmetric=True)
                    quantized = uq.uniform_quantize(weight, params)
                    tensors[0].quantization.scale = scale
                    buffer = model.buffers[tensors[0].buffer]
                    buffer.offset = (stream.tell() + 63) // 64 * 64
                    stream.seek(buffer.offset)
                    stream.write(quantized)
                    pending.remove(name)
        header = structure(model)
        if pending or len(header) != header_size:
            raise ValueError(f"incomplete graph structure or missing weights {sorted(pending)}")
        stream.seek(0)
        stream.write(header)
