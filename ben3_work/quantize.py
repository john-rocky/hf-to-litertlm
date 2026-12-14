"""Store smaller weights in the exported BEN3 graph."""
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def restore_score_mean(source, target):
    """Store the original classifier kernel before rounding its weights to half."""
    from irodori_tts_work.graph_tools import fb, open_model, write_model

    with ExitStack() as stack:
        model = open_model(stack, source)
        graph = model.subgraphs[0]
        code = [max(c.builtinCode, c.deprecatedBuiltinCode) for c in model.operatorCodes]
        # The converter folds the global mean's 1/(512*512) into the first
        # score projection. Rounding that tiny product to half loses ranking precision.
        reductions = [op for op in graph.operators if code[op.opcodeIndex] == fb.BuiltinOperator.SUM]
        if len(reductions) != 1:
            raise ValueError("Expected the BEN3 score reduction")
        reduction = reductions[0]
        consumers = [op for op in graph.operators if reduction.outputs[0] in op.inputs]
        if len(consumers) != 1 or code[consumers[0].opcodeIndex] != fb.BuiltinOperator.FULLY_CONNECTED:
            raise ValueError("Expected the pooled score features to feed one linear layer")
        linear = consumers[0]
        features, axes = (graph.tensors[i] for i in reduction.inputs)
        kernel = graph.tensors[linear.inputs[1]]
        dims = model.buffers[axes.buffer].data.view("<i4")
        if (linear.inputs[0] != reduction.outputs[0] or tuple(features.shape) != (1, 512, 512, 256)
                or sorted(dims) != [1, 2] or tuple(kernel.shape) != (64, 256)):
            raise ValueError("Unexpected BEN3 score reduction shape")
        reduction.opcodeIndex = code.index(fb.BuiltinOperator.MEAN)
        weights = model.buffers[kernel.buffer].data.view("<f4")
        # A new buffer preserves any other tensor that references the folded data.
        original = weights * np.float32(512 * 512)
        kernel.buffer = len(model.buffers)
        model.buffers.append(fb.BufferT(data=original.view(np.uint8)))
        write_model(model, target)


def quantize(source, dest, precision):
    if precision == "fp16":
        from irodori_tts_work.graph_tools import fp16

        with TemporaryDirectory(dir=dest.parent) as work:
            restored = Path(work) / "score-mean.tflite"
            restore_score_mean(source, restored)
            # Keep the fixed rotary coordinates in FP32. They are computed constants.
            print(fp16(restored, dest, preserve_shapes={(1, 1, 4096, 64)}), flush=True)
    elif precision == "int8":
        from sam3_work.quantize import quantize as quantize_affine_weights

        quantize_affine_weights(source, dest)
    else:
        raise ValueError(f"Unsupported weight precision {precision}")


if __name__ == "__main__":
    quantize(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
