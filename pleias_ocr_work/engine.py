"""Run the exported folder with the pinned host and NumPy-in, NumPy-out LiteRT sessions."""
import json
from pathlib import Path
import sys

from ai_edge_litert.interpreter import Interpreter
import numpy as np

if __package__:
    from .shapes import CANVASES, DEC_BATCH, LINES, MEMORY, STEPS, STRIPS
else:
    from shapes import CANVASES, DEC_BATCH, LINES, MEMORY, STEPS, STRIPS


def pad(x, axis, size, value=0):
    n = x.shape[axis]
    if n > size:
        raise ValueError(f"axis {axis} of {x.shape} exceeds {size}")
    if n == size:
        return x
    pads = [(0, 0)] * x.ndim
    pads[axis] = (0, size - n)
    return np.pad(x, pads, constant_values=value)


def bias(n, limit):
    return pad(np.zeros(n, np.float32), 0, limit, -1e9)


def merge(chunks, axes):
    return [np.concatenate(parts, axis=axis) for parts, axis in zip(zip(*chunks), axes, strict=True)]


class Session:
    def __init__(self, folder, name, threads):
        self.path = folder / f"{name}.tflite"
        self.name = name
        self.threads = threads
        self.interpreter = None

    def invoke(self, key, *args):
        if self.interpreter is None:
            self.interpreter = Interpreter(model_path=str(self.path), num_threads=self.threads)
        run = self.interpreter.get_signature_runner(key)
        inputs = {f"args_{i}": np.ascontiguousarray(x) for i, x in enumerate(args)}
        outputs = run(**inputs)
        return [outputs[f"output_{i}"] for i in range(len(outputs))]

    def __call__(self, *args):
        try:
            return self.run(*args)
        except Exception as exc:
            raise RuntimeError(f"{self.name} {[a.shape for a in args]}: {exc}") from exc

    def run(self, *args):
        x = args[0]
        if self.name == "det":
            h, w = x.shape[-2:]
            if (h, w) not in CANVASES:
                raise ValueError("unsupported detector canvas")
            return self.invoke(f"page_{h}_{w}", x)
        if self.name in STRIPS:
            return self.strips(*args)
        if self.name == "math_dec":
            return self.decode(*args)
        if self.name == "route_v2_page":
            n = len(x)
            out = self.invoke("page", *(pad(a, 0, LINES) for a in args), bias(n + 1, LINES + 1))
            return [a[:n] for a in out[:3]] + [out[3]]
        if self.name == "rel2":
            n = x.shape[1]
            out = self.invoke("page", *(pad(a, 1, LINES) for a in args), bias(n, LINES))
            out = [a[:, :n] for a in out]
            # The end-of-chain score is always the last column.
            out[0] = np.concatenate((out[0][:, :, :n], out[0][:, :, -1:]), axis=2)
            for i in (2, 3, 5, 6, 7):
                out[i] = out[i][:, :, :n]
            return out
        expected = {"orient2_page": (512, 512), "linenet": (1600, 1120)}[self.name]
        if x.shape != (1, 1, *expected):
            raise ValueError(f"expected a {expected} canvas")
        return self.invoke("page", x)

    def strips(self, x, widths):
        w = x.shape[-1]
        for batch, height, size in STRIPS[self.name]:
            if w <= size and height == x.shape[2]:
                break
        else:
            raise ValueError("unsupported strip size")
        mask = (np.arange(size) < w).astype(np.float32)
        chunks = []
        for i in range(0, len(x), batch):
            rows = x[i:i + batch]
            b = len(rows)
            pixels = pad(pad(rows, 0, batch), -1, size)
            lengths = pad(widths[i:i + b].astype(np.int32), 0, batch, 1)
            out = self.invoke(f"width_{size}", pixels, lengths, mask)
            if self.name == "math_enc":
                t = w // 8
                chunks.append([out[0][:, :b, :, :t], out[1][:, :b, :, :t], out[2][:b, :t]])
            else:
                if self.name.startswith("rec_"):
                    out[0] = out[0][:, :w // 4]
                    out[1] = out[1].astype(np.int64)
                chunks.append([a[:b] for a in out])
        return merge(chunks, [1, 1, 0] if self.name == "math_enc" else [0] * len(out))

    def decode(self, token, pos, sk, sv, ck, cv, mask):
        t = sk.shape[3]
        if t != pos.item() or t >= STEPS:
            raise ValueError("invalid formula cache position")
        # The torch step appends the current token after the padded history.
        attention = bias(t, STEPS)
        attention[-1] = 0
        chunks = []
        for i in range(0, len(token), DEC_BATCH):
            rows = slice(i, i + DEC_BATCH)
            b = len(token[rows])
            caches = [pad(pad(a[:, rows], 1, DEC_BATCH), 3, size)
                      for a, size in ((sk, STEPS - 1), (sv, STEPS - 1), (ck, MEMORY), (cv, MEMORY))]
            cross = pad(pad(mask[rows], 0, DEC_BATCH), 1, MEMORY, -1e9)
            logits, k, v = self.invoke("step", pad(token[rows].astype(np.int32), 0, DEC_BATCH),
                                       pos.astype(np.int32), *caches, cross, attention)
            chunks.append([logits[:b], k[:, :b, :, -1:], v[:, :b, :, -1:]])
        logits, k, v = merge(chunks, [0, 1, 1])
        return [logits, np.concatenate((sk, k), 3), np.concatenate((sv, v), 3)]


def load(folder, threads=4):
    """Bind the author's pipeline to LiteRT only. No torch imports or ONNX sessions."""
    folder = Path(folder).resolve()
    sys.path.insert(0, str(folder))
    from pleias_ocr.engine import PleiasOCR
    from pleias_ocr.layout import RelV2Layout
    from pleias_ocr.math1d import Math1DReader
    from pleias_ocr.rec import LazyLineNet, TextRecognizer
    from pleias_ocr.route import UnifiedRouterV2

    def session(name):
        return Session(folder, name, threads)

    class PleiasOCRLiteRT(PleiasOCR):
        def __init__(self):
            self.bundle = folder
            self.device = "cpu"
            self.threads = threads
            self.manifest = json.loads((folder / "manifest.json").read_text())
            self.cfg = cfg = self.manifest["defaults"]
            files = self.manifest["configs"]

            def config(name):
                return json.loads((folder / files[name]).read_text())

            self.det = session("det")
            self.orient_page = session("orient2_page")
            self.orient_line = session("orient2_line")
            self.router = UnifiedRouterV2(session("route_v2_enc"), session("route_v2_page"),
                                          cfg["route_window"], cfg["route_max_w"], cfg["dark_line"])
            self.linenet = LazyLineNet(session("linenet"))
            vocabs = config("vocabs")
            self.recognizer = TextRecognizer(
                models={g: session("rec_" + g) for g in ("base", "cjk", "rtl", "world")},
                vocabs=vocabs, hw_models={"base": session("rec_hw_latin")},
                hw_vocabs={"base": vocabs["hw_latin"]}, cfg=cfg)
            self.math_reader = Math1DReader(session("math_enc"), session("math_dec"),
                                            folder / files["math_vocab"], config("math_config"),
                                            config("pregate"), config("accept"), cfg)
            self.layout = RelV2Layout(session("rel2"), str(folder / "rel2_gemb.npy"), cfg)

    return PleiasOCRLiteRT()


if __name__ == "__main__":
    import cv2

    cv2.setNumThreads(1)
    ocr = load(Path(__file__).parent)
    for image in sys.argv[1:]:
        print(ocr.predict_file(image)["markdown"])
