"""Make power-of-two controls for a Qwen3 decoder with row scales.

Run in tools/fast with PYTHONPATH=.:tests. The source has its weights outside
the graph. Each copy keeps the output matrix's scales, even on a tied model.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from flatbuffers import flexbuffers

from fast import lift, pack, sixteen
from fast.container import Container
from fast.graph import encoded, tfl
from fast.inplace import find_decoder
from test_sixteen import cpu


def scaled(container, folder, k, data):
    section = find_decoder(container)
    model = tfl.ModelT.InitFromPackedBuf(data, 0)
    factor = 2.**k
    for sub in model.subgraphs:
        for t in sub.tensors:
            if t.name == b"embed" or (t.name or b"").endswith((b".down", b".o")):
                assert t.type == tfl.TensorType.INT8
                t.quantization.scale = t.quantization.scale * factor
        for op in sub.operators or ():
            a = op.builtinOptions2
            if a is None or a.name != b"odml.rms_norm" or sub.tensors[op.inputs[0]].shape[-1] != 1024:
                continue
            settings = flexbuffers.Loads(a.compositeAttributes.tobytes())
            settings["epsilon"] *= factor**2
            a.compositeAttributes = np.frombuffer(encoded(settings), "u1")
            body = model.subgraphs[a.decompositionSubgraphIndex]
            for t in body.tensors:
                if t.buffer and (b := model.buffers[t.buffer]).data is not None and b.data.size == 4 and b.data.view("f4")[0] == np.float32(1e-6):
                    new = tfl.BufferT()
                    new.data = np.array([settings["epsilon"]], "f4").view("u1")
                    t.buffer = len(model.buffers)
                    model.buffers.append(new)
    target = folder / f"power{k}.litertlm"
    pack.write_sections(target, [(s.number, s.items, lambda s=s: [pack.packed(model, b"TFL3") if s is section else container.data(s)])
                                 for s in container.sections], container.system, container.version)
    return target


class Measured(sixteen.Walk):
    def check(self, x, small, *args, **kwargs):
        # After overflow, finish only the reference. Discard the second column.
        if not small:
            self.full = x
        elif hasattr(self, "broken"):
            return self.full
        try:
            return super().check(x, small, *args, **kwargs)
        except sixteen.Broken as e:
            if not small:
                raise
            self.broken = str(e)
            return self.full

    def scores(self, xs):
        self.logits = []
        return super().scores(xs)

    def product(self, xs, shape):
        y = super().product(xs, shape)
        if hasattr(self, "logits"):
            self.logits.append(y[0])
        return y


def main(source, folder):
    c = Container(source)
    lifted = lift.inspect(c, find_decoder(c))
    data = b"".join(lifted.write())
    ids = sixteen.samples(c, 32)["chat0"][:13]
    with ThreadPoolExecutor(5) as pool:
        def trial(k):
            target = scaled(c, folder, k, data)
            call = sixteen.decoder(Container(target)).signature("decode")
            w = Measured(call, {"chat": ids}, pool)
            line = sixteen.judge(w, *w.run())
            print(k, getattr(w, "broken", sixteen.words(line)), flush=True)
            return target, np.concatenate(w.logits, 1), w.peaks

        base, scores, peaks = trial(0)
        actual = cpu(base, ids[:5])
        gap = np.abs(actual - scores[:4]).max()
        print("LiteRT max and relative", gap, gap / np.abs(actual).max(), flush=True)
        edge = int(np.floor(np.log2(65504 / peaks["ADD"])))
        for k in (edge, edge + 1, -1, -2, -3):
            _, more, _ = trial(k)
            print("change", abs(scores - more).max(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
