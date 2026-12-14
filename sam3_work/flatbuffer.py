"""Preserve LiteRT signatures while giving tensors stable names for CPU runners."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/gpu_graph"))
from gpu_graph_retrofit import load_tflite, pack_model


def name_io(path, inputs, outputs):
    model, external, _ = load_tflite(path)
    # Small exported stages can inline their buffers, including constants that
    # the Torch exporter may have appended after the FlatBuffer.
    if external is not None:
        with path.open("rb") as stream:
            for buffer in model.buffers:
                if buffer.offset > 1:
                    stream.seek(buffer.offset)
                    buffer.data = np.frombuffer(stream.read(buffer.size), np.uint8)
                    buffer.size = buffer.offset = 0
    sg = model.subgraphs[0]
    sig, = model.signatureDefs
    for records, names in ((sig.inputs, inputs), (sig.outputs, outputs)):
        def ordinal(record):
            return int(record.name.decode().split("_")[-1])
        for record, name in zip(sorted(records, key=ordinal), names, strict=True):
            sg.tensors[record.tensorIndex].name = name
            record.name = name
    path.write_bytes(pack_model(model))
