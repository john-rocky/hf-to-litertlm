"""Per-output-channel dynamic int8 kernels for SAM 3 affine and convolution layers."""
from collections import Counter
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/gpu_graph"))
from fc_int8 import quant_rows
from gpu_graph_retrofit import fb, OP, TT, load_tflite, pack_model


def quantize(src, dst):
    model, external, _ = load_tflite(src)
    if external:
        raise ValueError("SAM 3 stage requires inline buffers")
    owners = Counter(t.buffer for sg in model.subgraphs for t in sg.tensors)
    for sg in model.subgraphs:
        quantize_weights(src, model, sg, owners)
    dst.write_bytes(pack_model(model))


def quantize_weights(src, model, sg, owners):
    converted = set()
    for op in sg.operators:
        code = model.operatorCodes[op.opcodeIndex]
        kind = max(code.builtinCode, code.deprecatedBuiltinCode)
        if kind not in (OP.CONV_2D, OP.FULLY_CONNECTED):
            continue
        w = sg.tensors[op.inputs[1]]
        if not w.buffer:
            continue
        # Keep the final 1x1 semantic projection in float32 at the mask threshold.
        if src.name == "mask.tflite" and b"/torch.nn.modules.conv.Conv2d_semantic_projection;" in w.name:
            continue
        code.version = max(code.version, 5 if kind == OP.CONV_2D else 12)
        if kind == OP.FULLY_CONNECTED:
            op.builtinOptions.asymmetricQuantizeInputs = True
        if op.inputs[1] in converted:
            continue
        if w.type != TT.FLOAT32:
            raise ValueError(f"unexpected weight type in {src}: {w.name}")
        buf = model.buffers[w.buffer]
        rows = int(w.shape[0])
        values = buf.data.view(np.float32).reshape(rows, -1)
        q, scales = quant_rows(values)
        w.type = TT.INT8
        w.quantization = fb.QuantizationParametersT()
        w.quantization.scale = scales
        w.quantization.quantizedDimension = 0
        w.quantization.zeroPoint = np.zeros(rows, np.int64)
        if owners[w.buffer] > 1:
            # Another tensor may read the bytes as floats or with a different row shape.
            owners[w.buffer] -= 1
            w.buffer = len(model.buffers)
            buf = fb.BufferT()
            model.buffers.append(buf)
        buf.data = q.view(np.uint8).ravel()
        converted.add(op.inputs[1])
    print(src.name, len(converted), "dynamic int8 weights", flush=True)


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3])
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.tflite")):
        quantize(path, dst / path.name)
