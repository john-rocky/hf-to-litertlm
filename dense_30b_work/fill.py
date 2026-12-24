"""The second half of pack.py --fill: put every layer's own weights behind the packed graph.

The builder has externalized the shared graph: each weight tensor has its own external-buffer entry, all pointing at
layer 0's data. Here each entry gets its layer's place in quant_layers.py's code file, each tensor its layer's scales,
each norm stand-in its real values; lm_head (and K2's token table) are copied behind the layers. Nothing else changes."""
import hashlib
import os
import re
from pathlib import Path

import numpy as np
from litert_lm_builder import externalize_tflite_flatbuffer as ext, tflite_schema_py_generated as tfl

from common import MODELS, ROLES, layout, norm_tag, put
from policy_block import BLOCK

SCOPE = re.compile(r"DecoderLayer_(\d+)/.*Linear_(\w+?)_proj")


def fill(name, n, form, graph, blob, folder, out):
    """graph, blob = the builder's externalized model and its weights. Returns the code file, its length and sha256."""
    m, block, h = MODELS[name], BLOCK[form], MODELS[name]["hidden"]
    plan, total, scale_total = layout(name, n, block)
    codes, scales = folder / f"{form}.codes", folder / f"{form}.scales"
    assert codes.stat().st_size == total and scales.stat().st_size == scale_total, "not as quant_layers.py left it"
    sc = np.memmap(scales, np.uint8, "r")
    norms = np.fromfile(folder / "norms.f32", "<f4")
    assert norms.size == 2 * n * h
    raw = graph.read_bytes()
    model = tfl.ModelT.InitFromPackedBuf(raw, 0)
    appended = ext._materialize_appended_buffer_data(model, raw)
    group = ext._find_group(model, "tflite_weights")
    entries = {int(e.id): e for e in model.externalBuffers}
    old = np.memmap(blob, np.uint8, "r")
    tail, count, buffers, used = {}, {}, {}, set()
    end = total
    fd = os.open(codes, os.O_RDWR)
    for g in model.subgraphs:
        for op in g.operators:
            kind = ext._builtin_code(model.operatorCodes[op.opcodeIndex])
            if kind not in (tfl.BuiltinOperator.FULLY_CONNECTED, tfl.BuiltinOperator.EMBEDDING_LOOKUP):
                continue
            t, scope = g.tensors[op.inputs[1]], g.tensors[op.outputs[0]].name.decode()
            if not t.externalBuffer:
                assert t.type == tfl.TensorType.FLOAT32 and "RopeTable" in scope, scope  # 0.9B's cos and sin, inside the graph
                continue
            e = entries[int(t.externalBuffer)]
            if int(e.group) != group:
                continue  # the token table that lives in the embedder's section
            got = SCOPE.search(scope) if kind == tfl.BuiltinOperator.FULLY_CONNECTED else None
            assert int(e.id) not in used, "two ops share one weight entry"
            used.add(int(e.id))
            if not got:  # lm_head, token table: as the library wrote them
                key = (int(e.offset), int(e.length))
                if key not in tail:
                    end = (end + 63) // 64 * 64
                    put(fd, old[key[0]:key[0] + key[1]], end)
                    tail[key], end = end, end + key[1]
                e.offset = tail[key]
                count["kept"] = count.get("kept", 0) + 1
                continue
            at = int(got[1]), got[2]
            off, size, s_off, s_len = plan[at]
            assert int(e.length) == size, (scope, e.length, size)
            e.offset = off
            count[at] = count.get(at, 0) + 1
            q = t.quantization
            if block:
                st = g.tensors[q.details.scales]
                assert q.details.blockSize == block and len(model.buffers[st.buffer].data) == s_len, scope
                if at not in buffers:
                    b = tfl.BufferT()
                    b.data = np.asarray(sc[s_off:s_off + s_len])
                    model.buffers.append(b)
                    buffers[at] = len(model.buffers) - 1
                    appended.add(buffers[at])
                st.buffer = buffers[at]
            else:
                new = np.frombuffer(sc[s_off:s_off + s_len].tobytes(), "<f4")
                assert len(q.scale) == len(new), scope
                q.scale = new
    assert set(plan) <= set(count) and len({v for k, v in count.items() if k != "kept"}) <= 2, count
    if block:  # the shared scale buffers have no reader left
        live = {t.buffer for g in model.subgraphs for t in g.tensors}
        for i, b in enumerate(model.buffers):
            if i and i not in live and b.data is not None:
                b.data = None
                appended.discard(i)
    tags = {norm_tag(name, i, j).tobytes(): (i, j) for i in range(n) for j in range(2)}
    seen = set()
    for b in model.buffers:
        if b.data is not None and len(b.data) == 4 * h:
            at = tags.get(bytes(memoryview(b.data)))
            if at:
                k = (2 * at[0] + at[1]) * h
                b.data = np.frombuffer(norms[k:k + h].tobytes(), np.uint8)
                seen.add(at)
    assert seen == set(tags.values()), f"{len(seen)} of {len(tags)} norm weights found in the graph"
    ext._write_model(model, appended, out)
    os.truncate(codes, end)
    os.fdatasync(fd)
    os.close(fd)
    sha = hashlib.sha256()
    with open(codes, "rb") as f:
        while chunk := f.read(16 << 20):
            sha.update(chunk)
    print("FILLED", dict(layers=n, graph=out.stat().st_size, weights=end, entries=len(used), kept=count.get("kept"), norms=len(seen)), flush=True)
    return codes, end, sha.hexdigest()
