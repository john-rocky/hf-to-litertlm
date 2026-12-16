"""Resolve the weights in consumer order and check the pairing using dequantized values."""
from collections import defaultdict
from hashlib import sha256

import numpy as np
from ai_edge_litert.schema_py_generated import TensorType as T
from graph import encode, same


class Weight:
    def __init__(self, graph, root, tensor):
        self.root, self.t = root, tensor
        self.shape = tuple(map(int, tensor.shape))
        size = int(np.prod(self.shape))
        self.raw = graph.payload(tensor)
        self.offset = graph.ext[tensor.externalBuffer].offset if tensor.externalBuffer else -1
        self.scale_tensor = self.scales = None
        q = tensor.quantization
        if tensor.type == T.INT4:
            assert q.quantizedDimension == 0 and q.scale is q.zeroPoint is None and q.detailsType == 2
            d = q.details
            assert d.zeroPoints == -1 and d.blockSize == 32 and d.blockShape is None
            s = self.scale_tensor = root.tensors[d.scales]
            assert s.type == T.FLOAT16 and list(s.shape) == [self.shape[0], self.shape[1] // 32]
            self.scales = np.frombuffer(graph.payload(s), '<f2')
            assert self.scales.size == size // 32 and len(self.raw) == size // 2
        elif tensor.type == T.INT8:
            assert q.quantizedDimension == q.detailsType == 0 and np.all(q.zeroPoint == 0)
            self.scales = q.scale
            assert q.scale.dtype == '<f4' and len(q.zeroPoint) == q.scale.size == self.shape[0]
            assert len(self.raw) == size
        else:
            assert tensor.type == T.FLOAT32 and self.shape == (2048,) and len(self.raw) == size * 4
            assert not q or q.scale is q.zeroPoint is None
        if self.scales is not None:
            assert np.isfinite(self.scales).all() and self.scales.min() >= 0

    def location(self):
        return self.offset, self.t.buffer, self.scale_tensor.buffer if self.scale_tensor else None

    def values(self, start, count):
        if self.t.type == T.FLOAT32:
            return np.frombuffer(self.raw, '<f4').astype('d')
        if self.t.type == T.INT8:
            codes = np.frombuffer(self.raw, 'i1', count, start)
            block = self.shape[1]
        else:
            packed = np.frombuffer(self.raw, 'i1', count // 2, start // 2)
            codes = np.empty(count, 'i1')
            codes[::2], codes[1::2] = (packed << 4) >> 4, packed >> 4
            block = 32
        scale = self.scales[start // block:(start + count) // block].astype('f')
        return (codes.reshape(-1, block) * scale[:, None]).ravel().astype('d')

    def equals(self, other):
        assert self.shape == other.shape and self.t.type == other.t.type
        same(self.raw, other.raw)
        if self.scales is not None:
            same(memoryview(self.scales).cast('B'), memoryview(other.scales).cast('B'))
        if self.t.type == T.INT8:
            assert encode(self.t.quantization) == encode(other.t.quantization)


def bindings(graph, key):
    root = graph.m.subgraphs[graph.sigs[key].subgraphIndex]
    result = [Weight(graph, root, t) for t in graph.weights(key)]
    assert sum(t.type in (T.INT4, T.INT8) for t in root.tensors) == sum(w.scales is not None for w in result)
    return result


def shared(graph, key):
    ref = bindings(graph, key)
    for sig in graph.sigs:
        if sig == key:
            continue
        # Published prefills stop after the last layer's input norm, K and V.
        expected = ref[:370] + ref[371:373] if len(ref) == 380 else ref
        for x, y in zip(expected, bindings(graph, sig), strict=True):
            assert x.location() == y.location()
            assert x.t.type == y.t.type and x.shape == y.shape
            if x.t.type == T.INT8:
                x.equals(y)
    return ref


def measure(x, y):
    size = int(np.prod(x.shape))
    sx = sy = xx = yy = xy = delta = 0.
    for start in range(0, size, 1 << 20):
        n = min(size - start, 1 << 20)
        a, b = x.values(start, n), y.values(start, n)
        d = a - b
        sx += a.sum()
        sy += b.sum()
        xx += a @ a
        yy += b @ b
        xy += a @ b
        delta += d @ d
    corr = (xy - sx * sy / size) / np.sqrt((xx - sx**2 / size) * (yy - sy**2 / size))
    return corr, np.sqrt(delta / xx)


def match(published, exported):
    groups = defaultdict(list)
    hashes = set()
    assert len(published) == len(exported) == 381
    for i, (x, y) in enumerate(zip(published, exported, strict=True)):
        assert x.shape == y.shape
        assert x.t.type == (T.INT8 if i == 0 else y.t.type)
        if x.t.type == T.FLOAT32:
            x.equals(y)
        else:
            assert y.t.type == T.INT4 and y.offset >= 0
            if i:
                assert x.scales.min() >= 2**-14
        hashes.add((sha256(x.raw).digest(), sha256(x.scales).digest() if x.scales is not None else None))
        corr, error = measure(x, y)
        assert corr > .9 and error < .5, (i, corr, error)
        groups[x.shape].append((x, y, corr, error))
    assert len(hashes) == 381

    # Compare every same-shape alternative at the same positions, in both directions.
    for shape, pairs in groups.items():
        n = len(pairs)
        size = int(np.prod(shape))
        indices = [0] if size == 2048 else np.random.default_rng(42).choice(size // 2048, 16, replace=False)
        samples = [np.concatenate([p[side].values(j * 2048, 2048) for j in indices])
                   for side in (0, 1) for p in pairs]
        scores = np.corrcoef(samples)[:n, n:]
        for axis in (0, 1):
            assert np.array_equal(scores.argmax(axis), np.arange(n))
        print(shape, n, "minimum correlation", min(p[2] for p in pairs),
              "maximum relative error", max(p[3] for p in pairs))
