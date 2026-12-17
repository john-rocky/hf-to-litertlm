"""Avoid two simultaneous copies of the 95 GiB float32 decoder on disk.

The custom MoE op consumes flattened expert constants unchanged. Keep the
edges of those buffers (for identification) and their SHA-256s, release their
middle pages in V2's temporary params.bin, then stream them back directly
into the native writer's FlatBuffer from the same checkpoint resolver.
Never quantize a file with a missing, ambiguous or changed buffer.
"""

import ctypes
import hashlib
import mmap
from pathlib import Path

from litert_lm_builder import tflite_schema_py_generated as schema

EDGE = 4096


class Experts:
    def __init__(self):
        self.entries = {}

    def compact(self, registry, path, loader):
        if loader is None:
            return
        libc = ctypes.CDLL(None, use_errno=True)
        libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
        with Path(path).open("r+b") as f:
            for key, tensor, name in registry.unique_params:
                if ".mlp.experts.flattened_" not in name:
                    continue
                size = tensor.numel() * tensor.element_size()
                if size <= 3 * EDGE:
                    continue
                offset = registry.id_to_offset[key]
                f.seek(offset)
                digest = hashlib.sha256()
                for pos in range(0, size, 4 << 20):
                    digest.update(f.read(min(4 << 20, size - pos)))
                # Preserve both ends; zero only whole pages between them.
                begin = (offset + 2 * EDGE - 1) // EDGE * EDGE
                end = (offset + size - EDGE) // EDGE * EDGE
                if end <= begin:
                    continue
                f.seek(offset)
                first = f.read(EDGE)
                f.seek(offset + size - EDGE)
                index = (size, first, f.read(EDGE))
                if index in self.entries:
                    raise ValueError(f"ambiguous expert buffer for {name}")
                self.entries[index] = (name, digest.digest())
                # FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE, only on this temporary file.
                if libc.fallocate(f.fileno(), 3, begin, end - begin):
                    raise OSError(ctypes.get_errno(), "cannot release temporary expert pages")
        self.loader = loader

    def destinations(self, model, data):
        # moe_fp32 lowerings take gate, up and down in slots 3..5. Multiple
        # signatures and loop passes can refer to the same buffer index.
        indices = set()
        for i in range(model.SubgraphsLength()):
            graph = model.Subgraphs(i)
            for j in range(graph.OperatorsLength()):
                op = graph.Operators(j)
                if model.OperatorCodes(op.OpcodeIndex()).CustomCode() != b"moe":
                    continue
                for slot in (3, 4, 5):
                    if slot >= op.InputsLength() or op.Inputs(slot) < 0:
                        raise ValueError("missing float MoE weight")
                    indices.add(graph.Tensors(op.Inputs(slot)).Buffer())

        found = {}
        for i in sorted(indices):
            buf = model.Buffers(i)
            if buf.DataLength():
                size = buf.DataLength()
                offset = buf._tab.Vector(buf._tab.Offset(4))
            else:
                size, offset = buf.Size(), buf.Offset()
            if size <= 3 * EDGE:
                continue
            end = offset + size
            if end > len(data):
                raise ValueError("truncated expert buffer")
            index = (size, data[offset : offset + EDGE], data[end - EDGE : end])
            if index not in self.entries:
                continue
            if index in found:
                raise ValueError(f"ambiguous destination for {self.entries[index][0]}")
            found[index] = offset
        if found.keys() != self.entries.keys():
            raise ValueError(f"located {len(found)} of {len(self.entries)} expert weights")
        return found

    def restore(self, path):
        if not self.entries:
            return
        with Path(path).open("r+b") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            found = self.destinations(schema.Model.GetRootAs(data, 0), data)
            for index, offset in found.items():
                size = index[0]
                name, digest = self.entries[index]
                tensor = self.loader(name).float().contiguous()
                raw = memoryview(tensor.numpy()).cast("B")
                if len(raw) != size or hashlib.sha256(raw).digest() != digest:
                    raise ValueError(f"expert bytes changed for {name}")
                f.seek(offset)
                if f.write(raw) != size:
                    raise OSError(f"short write for {name}")
                del tensor, raw
        self.loader.close()
        print(f"Restored {len(found)} verified expert buffers")
        self.entries.clear()
