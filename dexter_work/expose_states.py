"""Turn the backbone's 36 recurrent states into graph inputs and outputs: backbone_fp16.tflite -> backbone_states.tflite.

LiteRT's GPU accelerator needs the gated-delta and short-convolution states in float32 buffers that the caller owns.
Each composite gets an input kv_cache_{c,r}_<layer>_in and an output kv_cache_{c,r}_<layer>_out; the caller zeroes them
before every step. Weight bytes are copied unchanged.
"""
import copy
import mmap
from pathlib import Path

import ai_edge_litert.schema_py_generated as S
import flatbuffers

OPS = {v: k for k, v in vars(S.BuiltinOperator).items() if type(v) == int}


def read_model(path):
    with open(path, "rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return S.ModelT.InitFromObj(S.Model.GetRootAsModel(data, 0)), data


def opname(m, o):
    return OPS[m.operatorCodes[o.opcodeIndex].builtinCode]


def layer_ends(m):
    g = m.subgraphs[0]
    L = g.tensors[g.inputs[0]].shape[1]
    adds = [i for i, o in enumerate(g.operators)
            if opname(m, o) == "ADD" and tuple(g.tensors[o.outputs[0]].shape) == (L, 1024)]
    assert len(adds) == 48
    return adds[1::2]


def expose(m):
    g = m.subgraphs[0]
    ends = layer_ends(m)
    g.inputs, g.outputs = list(g.inputs), list(g.outputs)
    for i, o in enumerate(g.operators):
        if opname(m, o) != "STABLEHLO_COMPOSITE":
            continue
        kind = o.builtinOptions2.name.decode()
        if kind == "odml.sdpa_transposed":
            continue
        slot, letter, shape = {"odml.short_conv_step": (1, "c", (1, 3, 6144)),
                               "odml.gated_delta_block": (5, "r", (1, 16, 128, 128))}[kind]
        label = f"kv_cache_{letter}_{sum(e < i for e in ends)}"
        state = copy.copy(g.tensors[o.inputs[slot]])
        state.buffer = 0
        state.name = label + "_in"
        o.inputs = o.inputs.copy()
        o.inputs[slot] = len(g.tensors)
        g.inputs.append(len(g.tensors))
        g.tensors.append(state)
        out = g.tensors[o.outputs[1]]
        assert state.type == out.type == 0 and tuple(state.shape) == tuple(out.shape) == shape
        out.name = label + "_out"
        g.outputs.append(o.outputs[1])
    assert len(g.inputs) == 40 and len(g.outputs) == 37


def write(m, data, path):
    """Drop the tensors nothing uses any more, then write the flatbuffer and the weights after it."""
    g = m.subgraphs[0]
    used = set(g.inputs) | set(g.outputs)
    for o in g.operators:
        used.update(o.inputs)
        used.update(o.outputs)
    ids = sorted(t for t in used if t >= 0)
    remap = {old: new for new, old in enumerate(ids)}
    remap[-1] = -1
    g.tensors = [g.tensors[i] for i in ids]
    for x in [g, *g.operators]:
        x.inputs = [remap[i] for i in x.inputs]
        x.outputs = [remap[i] for i in x.outputs]
    live = {t.buffer for sg in m.subgraphs for t in sg.tensors}
    m.buffers = [b if i in live else S.BufferT() for i, b in enumerate(m.buffers)]

    def pack():
        b = flatbuffers.Builder(2**20)
        b.Finish(m.Pack(b), file_identifier=b"TFL3")
        return b.Output()

    pos = (len(pack()) + 127) // 64 * 64
    ext = []
    for buf in m.buffers:
        if buf.offset:
            ext.append((pos, buf.offset, buf.size))
            buf.offset = pos
            pos += (buf.size + 63) // 64 * 64
    head = pack()
    assert len(head) < ext[0][0]
    with open(path + ".tmp", "wb") as f:
        f.write(head)
        for dst, src, n in ext:
            f.seek(dst)
            assert f.write(memoryview(data)[src:src + n]) == n
        f.truncate(pos + 64)
    Path(path + ".tmp").replace(path)
    print(path, len(g.operators), "ops", len(g.inputs), "inputs", len(g.outputs), "outputs", pos + 64, "bytes", flush=True)


if __name__ == "__main__":
    model, data = read_model("backbone_fp16.tflite")
    expose(model)
    write(model, data, "backbone_states.tflite")
