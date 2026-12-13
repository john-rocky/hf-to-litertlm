"""Singleton operand shapes for mobile GPU decoders."""
from ai_edge_litert import schema_py_generated as fb


def promote_gpu_scalars(model, graph):
    """Replace scalar intermediates and constants by numerically equivalent [1] tensors."""
    scalar = {i for i, t in enumerate(graph.tensors) if t.shape is not None and len(t.shape) == 0}
    if scalar.intersection(graph.inputs) or scalar.intersection(graph.outputs):
        raise ValueError("unexpected scalar decoder signature input or output")
    builtin = fb.BuiltinOperator
    codes = {max(c.builtinCode, c.deprecatedBuiltinCode): i for i, c in enumerate(model.operatorCodes)}
    singleton_safe = {builtin.ADD, builtin.SUB, builtin.MUL, builtin.MINIMUM, builtin.MAXIMUM,
                      builtin.GREATER, builtin.EQUAL, builtin.NOT_EQUAL, builtin.CAST, builtin.SELECT_V2,
                      builtin.CUMSUM, builtin.RESHAPE}
    aliases = {}
    ops = []
    for op in graph.operators:
        code = model.operatorCodes[op.opcodeIndex]
        kind = max(code.builtinCode, code.deprecatedBuiltinCode)
        if kind == builtin.RESHAPE and op.outputs[0] in scalar:
            # input_pos[0] is already a slice of length one.
            if list(graph.tensors[op.inputs[0]].shape) != [1]:
                raise ValueError("unexpected scalar reshape")
            aliases[op.outputs[0]] = op.inputs[0]
            continue
        if kind == builtin.PACK and scalar.intersection(op.inputs):
            # Concatenating singleton offsets gives the same KV offset vector.
            if op.builtinOptions.axis != 0 or not all(i in scalar for i in op.inputs):
                raise ValueError("unexpected scalar pack")
            op.opcodeIndex = codes[builtin.CONCATENATION]
            op.builtinOptionsType = fb.BuiltinOptions.ConcatenationOptions
            op.builtinOptions = fb.ConcatenationOptionsT(axis=0)
        elif kind == builtin.SUM and op.outputs[0] in scalar:
            if len(graph.tensors[op.inputs[0]].shape) != 1:
                raise ValueError("unexpected scalar reduction")
            op.builtinOptions.keepDims = True
        elif (scalar.intersection(op.inputs) or scalar.intersection(op.outputs)) and kind not in singleton_safe:
            raise ValueError(f"unexpected scalar on builtin {kind}")
        if any(i in aliases for i in op.inputs):
            op.inputs = [aliases.get(i, i) for i in op.inputs]
        ops.append(op)
    graph.operators = ops
    for i in scalar:
        graph.tensors[i].shape = [1]
