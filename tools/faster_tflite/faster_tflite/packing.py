"""FlatBuffer I/O with one quantization table per distinct value in a file."""

import flatbuffers
from ai_edge_litert.tools import flatbuffer_utils
from ai_edge_litert.tools.flatbuffer_utils import convert_bytearray_to_object, update_packed_buffer


class _Shared:
    def __init__(self, value):
        self.value = value
        self.offset = None

    def Pack(self, builder):
        if self.offset is None:
            self.offset = self.value.Pack(builder)
        return self.offset


def _key(value):
    # Compare the wire value, including the details union and the bits of each float.
    builder = flatbuffers.Builder(128)
    builder.Finish(value.Pack(builder))
    return bytes(builder.Output())


def convert_object_to_bytearray(model):
    shared, originals = {}, []
    try:
        for graph in model.subgraphs:
            for tensor in graph.tensors:
                value = tensor.quantization
                if value is not None and not isinstance(value, _Shared):
                    originals.append((tensor, value))
                    tensor.quantization = shared.setdefault(_key(value), _Shared(value))
        return flatbuffer_utils.convert_object_to_bytearray(model)
    finally:
        # Offsets belong to one builder only. The same model may be packed again.
        for tensor, value in originals:
            tensor.quantization = value
