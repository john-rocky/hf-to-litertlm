"""Use explicit token axes and bounded convolution scratch in the BEN3 export."""
from contextlib import ExitStack
from copy import copy

import numpy as np

from irodori_tts_work.graph_tools import fb, open_model, pack


def preserve_token_axes(model, graph, kinds):
    # Both attention.out_proj and mlp.down_proj feed a rank-three LayerScale
    # multiply. Keep the leading singleton through the projections themselves.
    token_shape = [1, 4101, 768]
    shape_id = None
    for op in graph.operators:
        output = graph.tensors[op.outputs[0]]
        if tuple(output.shape) != (4101, 768):
            continue
        features = graph.tensors[op.inputs[0]]
        kind = kinds[op.opcodeIndex]
        if kind == fb.BuiltinOperator.RESHAPE and tuple(features.shape) == (1, 4101, 12, 64):
            if shape_id is None:
                shape_id = len(graph.tensors)
                graph.tensors.append(fb.TensorT(shape=[3], type=fb.TensorType.INT32,
                                                buffer=len(model.buffers), name=b"attention_output_shape",
                                                hasRank=True))
                model.buffers.append(fb.BufferT(data=np.array(token_shape, "<i4").view(np.uint8)))
            op.inputs = [op.inputs[0], shape_id]
        elif (kind == fb.BuiltinOperator.FULLY_CONNECTED
              and tuple(features.shape) in ((1, 4101, 768), (1, 4101, 3072))):
            consumers = [c for c in graph.operators if op.outputs[0] in c.inputs]
            if (len(consumers) != 1 or kinds[consumers[0].opcodeIndex] != fb.BuiltinOperator.MUL
                    or list(graph.tensors[consumers[0].outputs[0]].shape) != token_shape):
                raise ValueError("Unexpected consumer of BEN3 token projection")
            op.builtinOptions.keepNumDims = True
        else:
            raise ValueError("Unexpected producer of flattened BEN3 tokens")
        output.shape = token_shape
        if output.shapeSignature is not None:
            output.shapeSignature = token_shape


def pad_refinement_kernel(model, graph, op):
    # For the 1024x1024 refinement, ML Drift's 6x6 Winograd transform requires
    # a 288 MiB FP16 temporary. A zero column selects direct convolution.
    kernel = graph.tensors[op.inputs[1]]
    opts = op.builtinOptions
    if (tuple(kernel.shape) != (64, 3, 3, 64) or opts.padding != fb.Padding.SAME
            or (opts.strideW, opts.dilationWFactor) != (1, 1)
            or sum(t.buffer == kernel.buffer for t in graph.tensors) != 1):
        raise ValueError("Unexpected BEN3 mask refinement convolution")
    buf = model.buffers[kernel.buffer]
    weights = buf.data.view("<f4").reshape(kernel.shape)
    # SAME pads one column on the left for both widths 3 and 4.
    padded = np.pad(weights, ((0, 0), (0, 0), (0, 1), (0, 0)))
    kernel.shape = list(padded.shape)
    buf.data = padded.view(np.uint8).ravel()


def subpixel_weights(weights, stride, padding):
    """Pack an OHWI transpose filter for NHWC DEPTH_TO_SPACE (phase-major)."""
    channels, height, width, inputs = weights.shape
    if height != width or (height, stride, padding) not in (
        (4, 4, fb.Padding.VALID), (2, 2, fb.Padding.VALID), (4, 2, fb.Padding.SAME),
    ):
        raise ValueError("Unexpected BEN3 transposed convolution kernel, stride or padding")
    pad = (height - stride) // 2
    radius = 1 if pad else 0
    side = 2 * radius + 1
    packed = np.zeros((stride, stride, channels, side, side, inputs), dtype=weights.dtype)
    for y in range(height):
        for x in range(width):
            # A tap at y sends input i to stride*i + y - pad. In the
            # corresponding phase, the stride-one correlation reads i.
            dy, phase_y = divmod(y - pad, stride)
            dx, phase_x = divmod(x - pad, stride)
            packed[phase_y, phase_x, :, radius - dy, radius - dx, :] = weights[:, y, x, :]
    return packed.reshape(stride * stride * channels, side, side, inputs)


def replace_upsamplers(model, graph, kinds):
    def opcode(kind):
        if kind not in kinds:
            kinds.append(kind)
            model.operatorCodes.append(fb.OperatorCodeT(deprecatedBuiltinCode=kind, builtinCode=kind, version=1))
        return kinds.index(kind)

    ops = []
    for op in graph.operators:
        if kinds[op.opcodeIndex] != fb.BuiltinOperator.TRANSPOSE_CONV:
            ops.append(op)
            continue
        shape_id, filter_id, input_id, bias_id = op.inputs
        kernel, bias, features = (graph.tensors[i] for i in (filter_id, bias_id, input_id))
        output, = op.outputs
        target = graph.tensors[output]
        stride = op.builtinOptions.strideH
        batch, height, width, channels = map(int, features.shape)
        expected = (batch, height * stride, width * stride, kernel.shape[0])
        shape = model.buffers[graph.tensors[shape_id].buffer].data
        if (stride != op.builtinOptions.strideW or tuple(target.shape) != expected
                or shape is None or tuple(shape.view("<i4")) != expected
                or kernel.shape[-1] != channels or tuple(bias.shape) != (kernel.shape[0],)):
            raise ValueError("Unexpected BEN3 transposed convolution dimensions")
        # Reuse private filter and bias buffers so the original weights aren't duplicated.
        for index, tensor in ((filter_id, kernel), (bias_id, bias)):
            if (tensor.type != fb.TensorType.FLOAT32 or model.buffers[tensor.buffer].data is None
                    or sum(index in consumer.inputs for consumer in graph.operators) != 1
                    or sum(other.buffer == tensor.buffer for other in graph.tensors) != 1):
                raise ValueError("Expected private float32 BEN3 upsampler weights")
        weights = model.buffers[kernel.buffer].data.view("<f4").reshape(kernel.shape)
        packed = subpixel_weights(weights, stride, op.builtinOptions.padding)
        biases = np.tile(model.buffers[bias.buffer].data.view("<f4"), stride * stride)
        for tensor, data in ((kernel, packed), (bias, biases)):
            tensor.shape = list(data.shape)
            model.buffers[tensor.buffer].data = data.ravel().view(np.uint8)

        phase_id = len(graph.tensors)
        phases = copy(target)
        phases.name = target.name + b"/phases"
        phases.shape = [batch, height, width, packed.shape[0]]
        phases.shapeSignature = None
        phases.buffer = 0
        graph.tensors.append(phases)
        ops.append(fb.OperatorT(opcodeIndex=opcode(fb.BuiltinOperator.CONV_2D), inputs=[input_id, filter_id, bias_id],
                                outputs=[phase_id], builtinOptionsType=fb.BuiltinOptions.Conv2DOptions,
                                builtinOptions=fb.Conv2DOptionsT(padding=fb.Padding.SAME, strideH=1, strideW=1,
                                                                 dilationHFactor=1, dilationWFactor=1)))
        ops.append(fb.OperatorT(opcodeIndex=opcode(fb.BuiltinOperator.DEPTH_TO_SPACE), inputs=[phase_id],
                                outputs=[output], builtinOptionsType=fb.BuiltinOptions.DepthToSpaceOptions,
                                builtinOptions=fb.DepthToSpaceOptionsT(blockSize=stride)))
    graph.operators = ops


def rewrite(source, destination, *, upsample="transpose"):
    with ExitStack() as stack:
        model = open_model(stack, source)
        graph, = model.subgraphs
        kinds = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]
        preserve_token_axes(model, graph, kinds)
        ops = []
        for op in graph.operators:
            kind = kinds[op.opcodeIndex]
            ops.append(op)
            output = graph.tensors[op.outputs[0]]
            if kind == fb.BuiltinOperator.CONV_2D and tuple(output.shape) == (1, 1024, 1024, 64):
                pad_refinement_kernel(model, graph, op)
            if kind != fb.BuiltinOperator.TRANSPOSE_CONV:
                continue
            if len(op.inputs) != 4 or output.type != fb.TensorType.FLOAT32:
                raise ValueError("Expected BEN3 biased float transposed convolution")
            activation = op.builtinOptions.fusedActivationFunction
            if activation == fb.ActivationFunctionType.RELU:
                # Preserve the original output ID for all consumers of the ReLU.
                raw = copy(output)
                raw.name = output.name + b"/before_relu"
                raw_id = len(graph.tensors)
                graph.tensors.append(raw)
                ops.append(fb.OperatorT(opcodeIndex=kinds.index(fb.BuiltinOperator.RELU),
                                        inputs=[raw_id], outputs=op.outputs))
                op.outputs = [raw_id]
                op.builtinOptions.fusedActivationFunction = fb.ActivationFunctionType.NONE
            elif activation != fb.ActivationFunctionType.NONE:
                raise ValueError("Unexpected BEN3 transposed convolution activation")
            model.operatorCodes[op.opcodeIndex].version = 3  # bias, no fused activation
        graph.operators = ops
        if upsample == "subpixel":
            replace_upsamplers(model, graph, kinds)
        # Keep float32 weights inline for the route's dynamic-int8 quantizer.
        destination.write_bytes(pack(model))
