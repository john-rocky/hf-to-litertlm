"""WebGPU fallback for an int4 LM shard. Preserve the stored weights exactly."""

import argparse
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as fb


def expand(source, destination):
    model = fb.ModelT.InitFromObj(fb.Model.GetRootAs(source.read_bytes()))
    (sg,) = model.subgraphs
    count = 0
    for op in sg.operators:
        code = model.operatorCodes[op.opcodeIndex]
        if code.builtinCode != fb.BuiltinOperator.FULLY_CONNECTED:
            continue
        weight = sg.tensors[op.inputs[1]]
        if weight.type != fb.TensorType.INT4:
            continue
        params = weight.quantization.details
        scales = sg.tensors[params.scales]
        if params.blockSize != 32 or params.zeroPoints != -1 or scales.type != fb.TensorType.FLOAT16:
            raise ValueError("expected symmetric int4/32")
        scale = model.buffers[scales.buffer].data.view("<f2").astype(np.float32)
        buf = model.buffers[weight.buffer]
        packed = buf.data.view(np.int8)
        values = np.empty(packed.size * 2, np.float32)
        values[::2] = (packed << 4) >> 4
        values[1::2] = packed >> 4
        values.reshape(-1, 32)[:] *= scale[:, None]
        buf.data = values.view(np.uint8)
        weight.type = fb.TensorType.FLOAT32
        weight.quantization = None
        op.builtinOptions.asymmetricQuantizeInputs = False
        code.version = 5
        count += 1
    if count == 0:
        raise ValueError("no int4 projections")
    builder = flatbuffers.Builder(sum(b.data.nbytes for b in model.buffers if b.data is not None) + 2**20)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    with destination.open("wb") as f:
        f.write(memoryview(builder.Bytes)[builder.Head() :])
    print(destination, count, destination.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    expand(**vars(parser.parse_args()))
