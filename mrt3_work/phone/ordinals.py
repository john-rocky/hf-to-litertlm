"""Map fixture tensor indices to the CPU runner's input and output positions."""

import mmap
from pathlib import Path


def input_positions(path):
    from ai_edge_litert import schema_py_generated as fb

    with Path(path).open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = fb.Model.GetRootAsModel(data)
        if model.SignatureDefsLength():
            signature = model.SignatureDefs(0)
            order = [signature.Inputs(i).TensorIndex() for i in range(signature.InputsLength())]
        else:
            subgraph = model.Subgraphs(0)
            order = [subgraph.Inputs(i) for i in range(subgraph.InputsLength())]
        return {int(index): i for i, index in enumerate(order)}
