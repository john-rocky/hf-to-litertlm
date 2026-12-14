"""Preserve the quantized CPU graph as the decomposition of native vision GPU ops."""
import copy

import numpy as np

from tools.gpu_graph import gpu_graph_retrofit as tfl


def require(condition, message):
    if not condition:
        raise ValueError(f"Unexpected Docling vision export: {message}")


class VisionGraph(tfl.Graph):
    def __init__(self, model, source):
        super().__init__(model, model.subgraphs[0])
        self.source = source
        self.replacements = {}
        self.removed = set()

    def constant(self, tensor, dtype):
        data = tfl.buffer_bytes(self.model, self.tensor(tensor).buffer, self.source)
        return np.frombuffer(data, dtype=dtype)

    def predecessor(self, tensor, kind):
        op = self.sg.operators[self.producer[tensor]]
        require(self.opcode(op) == kind, f"expected {tfl.BN[kind]} producing tensor {tensor}")
        return op

    def successor(self, op, kind):
        idx, = self.consumers[op.outputs[0]]
        result = self.sg.operators[idx]
        require(self.opcode(result) == kind, f"expected {tfl.BN[kind]} consuming {op.outputs[0]}")
        return result

    def composite(self, name, inputs, output, attrs, expected):
        # Trace only the path between these endpoints. Q/K/V projections can
        # interleave with reshapes in the serialized graph.
        region = set()
        pending = [output]
        while pending:
            tensor = pending.pop()
            if tensor in inputs or tfl.is_const(self.model, self.sg, tensor):
                continue
            require(tensor in self.producer, f"extra runtime input to {name}")
            idx = self.producer[tensor]
            if idx not in region:
                region.add(idx)
                pending.extend(self.sg.operators[idx].inputs)
        require(region.isdisjoint(self.removed), f"overlapping {name} decompositions")
        ops = [self.sg.operators[i] for i in sorted(region)]
        require(sorted(tfl.BN[self.opcode(op)] for op in ops) == sorted(expected.split()), name)
        for op in ops:
            require(getattr(op.builtinOptions, "fusedActivationFunction", 0) == 0, f"{name} fused activation")
            for tensor in op.outputs:
                if tensor != output:
                    require(set(self.consumers[tensor]) <= region and tensor not in self.sg.outputs,
                            f"{name} intermediate {tensor} escapes the decomposition")
        # Reuse the original constant buffers, quantization, and operator options.
        ids = dict.fromkeys(t for op in ops for t in op.inputs + op.outputs)
        local = {t: i for i, t in enumerate(ids)}
        sub = tfl.fb.SubGraphT()
        sub.name = f"{name}.impl_{len(self.model.subgraphs)}"
        sub.tensors = [self.tensor(t) for t in ids]
        sub.inputs = [local[t] for t in inputs]
        for i in sub.inputs:
            sub.tensors[i] = copy.copy(sub.tensors[i])
            sub.tensors[i].buffer = 0
        sub.outputs = [local[output]]
        sub.operators = []
        for op in ops:
            clone = copy.copy(op)
            clone.inputs = [local[t] for t in op.inputs]
            clone.outputs = [local[t] for t in op.outputs]
            sub.operators.append(clone)
        template = tfl.make_op(self.model, tfl.OP.STABLEHLO_COMPOSITE, [], [])
        self.replacements[max(region)] = tfl.composite_op(
            self.model, template, name, len(self.model.subgraphs), attrs, inputs, [output])
        self.model.subgraphs.append(sub)
        self.removed.update(region)
        return sub, local

    def layer_norm(self, square):
        op = tfl.OP
        x, mean_view = square.inputs
        mean = self.predecessor(self.predecessor(mean_view, op.RESHAPE).inputs[0], op.MEAN)
        variance = self.successor(square, op.MEAN)
        require(mean.inputs[0] == x and mean.inputs[1] == variance.inputs[1], "normalization axes")
        shape = self.shape(x)
        axes = self.constant(mean.inputs[1], np.int32)
        require(len(shape) == 3 and shape[0] == 1 and set(axes) in ({2}, {0, 2}),
                "expected normalization over channels")
        offset = self.successor(variance, op.ADD)
        epsilon = float(self.constant(offset.inputs[1], np.float32).item())
        rsqrt = self.successor(offset, op.RSQRT)
        # The lowering computes x*r + (0 - mean*r).
        terms = {self.opcode(self.sg.operators[i]): self.sg.operators[i]
                 for i in self.consumers[rsqrt.outputs[0]]}
        scaled_mean = terms[op.MUL]
        require(set(scaled_mean.inputs) == {rsqrt.outputs[0], mean.outputs[0]}, "mean times rsqrt")
        neg = self.successor(scaled_mean, op.SUB)
        require(neg.inputs[1] == scaled_mean.outputs[0] and self.constant(neg.inputs[0], np.float32).item() == 0,
                "expected negative scaled mean")
        scaled_x = self.successor(terms[op.RESHAPE], op.MUL)
        result = self.successor(scaled_x, op.ADD)
        require(x in scaled_x.inputs and self.successor(neg, op.RESHAPE).outputs[0] in result.inputs,
                "expected normalized output")
        inputs = [x]
        kinds = "MEAN RESHAPE SQUARED_DIFFERENCE MEAN ADD RSQRT MUL SUB RESHAPE MUL RESHAPE ADD"
        # Some affine parameters were folded into the next linear layer by
        # the exporter. Include them where the quantized graph retained them.
        for kind in (op.MUL, op.ADD):
            consumers = self.consumers[result.outputs[0]]
            if len(consumers) != 1:
                break
            nxt = self.sg.operators[consumers[0]]
            if self.opcode(nxt) != kind or nxt.inputs[0] != result.outputs[0]:
                break
            param = nxt.inputs[1]
            if self.shape(param) != [shape[-1]] or not tfl.is_const(self.model, self.sg, param):
                break
            inputs.append(param)
            kinds += " " + tfl.BN[kind]
            result = nxt
        sub, local = self.composite("odml.group_norm", inputs, result.outputs[0], {
            "sub_type": 1, "num_groups": 1, "channel_axis": 2, "epsilon": epsilon}, kinds)
        if epsilon < np.finfo(np.float16).tiny:
            # Native group_norm accumulates in float32. The primitive fallback
            # can round epsilon away. For zero variance the centered result is
            # zero, so a unit denominator also avoids overflowing x * rsqrt.
            var = local[variance.outputs[0]]
            denom = local[offset.outputs[0]]
            zero = local[neg.inputs[0]]
            one = tfl.add_tensor(self.model, sub, "one", tfl.TT.FLOAT32, [], np.array(1, np.float32))
            shape = sub.tensors[var].shape
            constant = tfl.add_tensor(self.model, sub, "zero_variance", tfl.TT.BOOL, shape)
            guarded = tfl.add_tensor(self.model, sub, "safe_denominator", tfl.TT.FLOAT32, shape)
            index = next(i for i, node in enumerate(sub.operators) if node.outputs == [local[rsqrt.outputs[0]]])
            sub.operators[index].inputs = [guarded]
            sub.operators[index:index] = [
                tfl.make_op(self.model, op.EQUAL, [var, zero], [constant]),
                tfl.make_op(self.model, op.SELECT_V2, [constant, one, denom], [guarded]),
            ]

    def attention(self, softmax):
        op = tfl.OP
        scale = self.predecessor(self.predecessor(softmax.inputs[0], op.RESHAPE).inputs[0], op.MUL)
        scores = self.predecessor(scale.inputs[0], op.BATCH_MATMUL)
        probabilities = self.successor(softmax, op.RESHAPE)
        values = self.successor(probabilities, op.BATCH_MATMUL)
        require(values.inputs[0] == probabilities.outputs[0], "attention value-product operands")
        result = self.successor(self.successor(values, op.RESHAPE), op.TRANSPOSE)
        require(softmax.builtinOptions.beta == 1 and
                all(not v.builtinOptions.adjX and not v.builtinOptions.adjY for v in (scores, values)),
                "attention options")
        qkv = []
        permutations = ([0, 2, 1, 3], [0, 2, 3, 1], [0, 2, 1, 3])
        for t, perm in zip([*scores.inputs, values.inputs[1]], permutations, strict=True):
            trans = self.predecessor(self.predecessor(t, op.RESHAPE).inputs[0], op.TRANSPOSE)
            require(self.constant(trans.inputs[1], np.int32).tolist() == perm, "attention permutation")
            qkv.append(trans.inputs[0])
        require(len(self.shape(qkv[0])) == 4 and self.constant(result.inputs[1], np.int32).tolist() == [0, 2, 1, 3] and
                all(self.shape(t) == self.shape(result.outputs[0]) for t in qkv), "attention output layout")
        self.composite("odml.scaled_dot_product_attention", qkv, result.outputs[0],
                       {"scale": float(self.constant(scale.inputs[1], np.float32).item())},
                       "TRANSPOSE RESHAPE TRANSPOSE RESHAPE TRANSPOSE RESHAPE BATCH_MATMUL "
                       "MUL RESHAPE SOFTMAX RESHAPE BATCH_MATMUL RESHAPE TRANSPOSE")


def prepare_graph(source, target, *, encoder, layers, taps):
    model, start, size = tfl.load_tflite(source)
    g = VisionGraph(model, source)
    norms = attentions = 0
    for op in g.sg.operators:
        if g.opcode(op) == tfl.OP.SQUARED_DIFFERENCE:
            g.layer_norm(op)
            norms += 1
        elif g.opcode(op) == tfl.OP.SOFTMAX:
            g.attention(op)
            attentions += 1
    expected = (2 * layers + 1, layers) if encoder else (3 + taps, 0)
    require((norms, attentions) == expected, "normalization or attention count")
    ops = []
    for idx, op in enumerate(g.sg.operators):
        if idx in g.replacements:
            ops.append(g.replacements[idx])
        elif idx not in g.removed:
            ops.append(op)
    g.sg.operators = ops
    tfl.write_tflite(model, source, start, size, target)
