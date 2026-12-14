"""Build the generator-only dynamic int8 experiment from a checked float32 file."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/gpu_graph"))
from fc_int8 import quant_rows
from gpu_graph_retrofit import OP, TT, fb, load_tflite, pack_model


def quantize(source, target):
    model, first_weight, _ = load_tflite(source)
    if not first_weight:
        raise ValueError("Expected the offset-backed float32 generator")
    model.description = "Magenta RealTime 3 dynamic int8 affine weights and activations, one 25 Hz frame"
    (graph,) = model.subgraphs
    weights = {}
    uses = Counter()
    sites = 0
    for op in graph.operators:
        uses.update(op.inputs)
        code = model.operatorCodes[op.opcodeIndex]
        if max(code.builtinCode, code.deprecatedBuiltinCode) == OP.FULLY_CONNECTED:
            weight_index = op.inputs[1]
            weight = graph.tensors[weight_index]
            if weight.type != TT.FLOAT32 or len(weight.shape) != 2:
                raise ValueError("Expected a float32 affine weight matrix")
            tensor_index, count = weights.get(weight.buffer, (weight_index, 0))
            if tensor_index != weight_index:
                raise ValueError("Unexpected weight alias in the generator")
            weights[weight.buffer] = (weight_index, count + 1)
            code.version = max(code.version, 12)
            op.builtinOptions.asymmetricQuantizeInputs = True
            sites += 1
    if not weights:
        raise ValueError("Generator contains no affine weights")

    # One float32 scale and one int64 zero point per output channel.
    quant_param_bytes = 12 * sum(int(graph.tensors[idx].shape[0]) for idx, _ in weights.values())
    data_start = (first_weight + quant_param_bytes + (1 << 20) + 16383) & ~16383
    with source.open("rb") as src, target.open("xb") as dst:
        dst.seek(data_start)
        for i, buf in enumerate(model.buffers):
            if not buf.offset:
                continue
            src.seek(buf.offset)
            payload = src.read(buf.size)
            if len(payload) != buf.size:
                raise ValueError(f"Truncated external buffer {i}")
            if i in weights:
                idx, count = weights[i]
                if uses[idx] != count:
                    raise ValueError("Generator affine matrix has another consumer")
                tensor = graph.tensors[idx]
                matrix = np.frombuffer(payload, "<f4").reshape(tensor.shape)
                quantized, scales = quant_rows(matrix)
                tensor.type = TT.INT8
                tensor.quantization = fb.QuantizationParametersT()
                tensor.quantization.scale = scales
                tensor.quantization.quantizedDimension = 0
                tensor.quantization.zeroPoint = np.zeros(len(scales), np.int64)
                payload = memoryview(quantized).cast("B")
            buf.offset = (dst.tell() + 63) & ~63
            buf.size = len(payload)
            dst.seek(buf.offset)
            dst.write(payload)
        metadata = pack_model(model)
        if len(metadata) > data_start:
            raise ValueError("Generator quantization tables exceed reserved size")
        dst.seek(0)
        dst.write(metadata)
    print(f"Quantized {len(weights)} distinct matrices at {sites} fully connected sites", flush=True)


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    for name in ("ATTRIBUTION.md", "LICENSE", "MODEL-CARD.md"):
        contents = (source.parent / name).read_bytes()
        notice = target.parent / name
        try:
            with notice.open("xb") as stream:
                stream.write(contents)
        except FileExistsError:
            if notice.read_bytes() != contents:
                raise FileExistsError(f"Existing attribution file differs: {notice}") from None
    quantize(source, target)
