"""Build SpectroStream's residual nearest-neighbor search and codebook lookup."""

from pathlib import Path
import sys
from copy import copy

import numpy as np

from interface import signature
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixai_work.export import Graph, TT, add_tensor, fb


def export(weights, path, norms, generation=3):
    graph = Graph()
    graph.model.description = f"Magenta RealTime {generation} SpectroStream residual vector quantizer"
    graph.sg.name = "quantizer"
    encoded = add_tensor(graph.model, graph.sg, "encoded", TT.FLOAT32, (1, 256))
    source_codes = add_tensor(graph.model, graph.sg, "decode_codes", TT.INT32, (12,))
    graph.sg.inputs = [encoded, source_codes]
    residual = encoded
    tables = load_file(weights)["params/soundstream/quantizer/embedding"]
    if tables.shape != (64, 1024, 256):
        raise ValueError(f"Unexpected SpectroStream codebooks {tables.shape}")
    tokens = []
    embedding = None
    for i, table in enumerate(tables):
        weights_i = graph.const(table, f"codebook_{i}")
        # FC kernels can undergo dynamic int8 quantization independently of the float lookup table.
        fc_weight = copy(graph.sg.tensors[weights_i])
        fc_weight.name = f"search_{i}"
        fc_index = len(graph.sg.tensors)
        graph.sg.tensors.append(fc_weight)
        doubled = graph.binary("MUL", residual, graph.const(-2.0))
        dots = graph.op("FULLY_CONNECTED", [doubled, fc_index, -1], (1, 1024))
        norm = graph.op(
            "SUM",
            [graph.binary("MUL", residual, residual), graph.const([1], dtype=np.int32)],
            (1, 1),
            "ReducerOptions",
            keepDims=True,
        )
        distance = graph.binary("ADD", graph.binary("ADD", norm, dots), graph.const(norms[i]))
        code = graph.op("ARG_MIN", [distance, graph.const(1, dtype=np.int32)], (1,), outputType=TT.INT32)
        graph.sg.tensors[code].type = TT.INT32
        tokens.append(code)
        if i + 1 < len(tables):
            entry = graph.op("GATHER", [weights_i, code], (1, 256), axis=0)
            residual = graph.binary("SUB", residual, entry)
        if i < 12:
            index = graph.op("GATHER", [source_codes, graph.const([i], dtype=np.int32)], (1,), axis=0)
            graph.sg.tensors[index].type = TT.INT32
            entry = graph.op("GATHER", [weights_i, index], (1, 256), axis=0)
            embedding = entry if embedding is None else graph.binary("ADD", embedding, entry)
    codes = graph.op("CONCATENATION", tokens, (64,), axis=0)
    graph.sg.tensors[codes].type = TT.INT32
    graph.sg.tensors[codes].name = "codes"
    graph.sg.tensors[embedding].name = "dequantized"
    graph.sg.outputs = [codes, embedding]
    signature(graph.model, graph.sg, fb)
    graph.write(path)
