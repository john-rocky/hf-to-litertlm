"""Quantize the decoder's fully connected weights to int8, keep in_proj_a and in_proj_b in float32, share the projection of stable_softplus."""
import argparse
from pathlib import Path
import sys

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as schema

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "minicpm5_work")]
from quantize_minicpm5 import build_recipe
from quantizer_compat import Quantizer


def share_projection(model, graph):
    # The converter folds relu(x) into a second FC with the same inputs as
    # x = in_proj_a(h) + dt_bias. Keep the FC without RELU and apply RELU to x.
    by_inputs = {}
    for i, op in enumerate(graph.operators):
        code = model.operatorCodes[op.opcodeIndex]
        if code.builtinCode != schema.BuiltinOperator.FULLY_CONNECTED:
            continue
        weight = graph.tensors[op.inputs[1]]
        if list(weight.shape) != [16, 1024]:
            continue
        assert weight.type == schema.TensorType.FLOAT32
        if b"Linear_in_proj_a;" in graph.tensors[op.outputs[0]].name:
            by_inputs.setdefault(tuple(op.inputs), []).append(i)
    count = 0
    for indices in by_inputs.values():
        if len(indices) == 1:
            continue
        first, second = indices
        raw, fused = sorted((graph.operators[i] for i in indices),
                            key=lambda op: op.builtinOptions.fusedActivationFunction)
        a, b = raw.builtinOptions, fused.builtinOptions
        assert a.fusedActivationFunction == schema.ActivationFunctionType.NONE
        assert b.fusedActivationFunction == schema.ActivationFunctionType.RELU
        assert (a.weightsFormat, a.keepNumDims) == (b.weightsFormat, b.keepNumDims)
        assert np.array_equal(graph.tensors[raw.outputs[0]].shape,
                              graph.tensors[fused.outputs[0]].shape)
        if graph.operators[first] is fused:
            assert not any(fused.outputs[0] in op.inputs for op in graph.operators[first+1:second])
        code = schema.OperatorCodeT()
        code.builtinCode = code.deprecatedBuiltinCode = schema.BuiltinOperator.RELU
        code.version = 1
        relu = schema.OperatorT()
        relu.opcodeIndex = next((i for i, c in enumerate(model.operatorCodes)
                                 if c.builtinCode == code.builtinCode), len(model.operatorCodes))
        if relu.opcodeIndex == len(model.operatorCodes):
            model.operatorCodes.append(code)
        relu.inputs, relu.outputs = raw.outputs, fused.outputs
        graph.operators[first], graph.operators[second] = raw, relu
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reuse-quantized", action="store_true")
    args = parser.parse_args()
    src = args.directory / "model.tflite"
    intermediate = args.directory / "wi8.tflite"
    if not args.reuse_quantized:
        recipe = build_recipe("wi8fc", float_fc_regexes=["Linear_in_proj_(a|b);"])
        qt = Quantizer(str(src), recipe)
        assert not qt.need_calibration
        qt.quantize(serialize_to_path=str(intermediate), enable_progress_bar=False)
        del qt
    model = schema.ModelT.InitFromPackedBuf(intermediate.read_bytes(), 0)
    # The int8 decoder is small enough to place all constants in the flatbuffer.
    from litert.tools.externalize_tflite_flatbuffer import _materialize_appended_buffer_data
    if any(b.offset for b in model.buffers):
        _materialize_appended_buffer_data(model, intermediate.read_bytes())
    assert not model.externalBuffers
    for sig in model.signatureDefs:
        print(sig.signatureKey, "shared projections", share_projection(model, model.subgraphs[sig.subgraphIndex]))
    builder = flatbuffers.Builder(intermediate.stat().st_size)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    out = args.directory / "prefill_decode_wi8.tflite"
    out.write_bytes(builder.Output())
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
