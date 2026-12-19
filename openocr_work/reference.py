"""Run only reviewed bytes, in the isolated reference interpreter."""

import hashlib
import json
import sys
import types
from pathlib import Path


def offline(event, args):
    """Supplement HF_HUB_OFFLINE with a Python socket audit hook. Native code can bypass it."""
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.bind"):
        raise PermissionError("offline OCR reference")


sys.addaudithook(offline)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import torch
from contract import CODE, PAGES, canvases, pages, save, vet
from PIL import Image
from safetensors.torch import load_file


def reviewed(source):
    # Never put a Hub directory on sys.path or read bytecode from it.
    files = {name: (source / name).read_bytes() for name in CODE}
    vet({name: hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() for name, b in files.items()})
    for name, data in files.items():
        module = types.ModuleType(Path(name).stem)
        sys.modules[module.__name__] = module
        exec(compile(data, name, "exec"), module.__dict__)  # noqa: S102 - verified bytes above
        yield module


def load(folder, config, model):
    net = model(config(**json.loads((folder / "config.json").read_text())))
    net.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    return net.cpu().float().eval()


class FixedDetector:
    def __init__(self, module, net, shape):
        self.module, self.net, self.shape = module, net, shape

    def detect(self, images, batch_size):
        (rgb,) = images
        height, width = self.shape
        if height == width:
            x, scale, hw = self.module.detection_tensor(rgb, height)
        else:
            h, w = rgb.shape[:2]
            ratio = min(height / h, width / w)
            nh, nw = max(1, round(h * ratio)), max(1, round(w * ratio))
            x = np.zeros((1, 3, height, width), np.float32)
            content = x[0, :, :nh, :nw]
            content[:] = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)).transpose(2, 0, 1)
            content -= self.module.MEAN[:, None, None]
            content /= self.module.STD[:, None, None]
            scale, hw = np.float32([nw / w, nh / h]), (nh, nw)
        return self.module.decode_detection(
            self.net(torch.from_numpy(x)), self.net.basis, self.net.config.decode_config, hw, scale
        )


@torch.inference_mode()
def main(source, output):
    cv2.setNumThreads(1)
    torch.set_num_interop_threads(1)
    d, r = reviewed(source)
    det = load(source / "det", d.OpenOCRv2DetConfig, d.OpenOCRv2DetModel)
    rec = load(source / "rec_ctc", r.OpenOCRv2RecConfig, r.OpenOCRv2RecCTCModel)
    peaks = {}

    def record(name):
        def hook(module, inputs):
            peak = inputs[0].square().amax().item()
            peaks[name] = max(peak, peaks.get(name, 0))

        return hook

    for name, module in rec.model.named_modules():
        if isinstance(module, r.RMSNorm):
            module.register_forward_pre_hook(record(name))
    results = {}
    cases = pages()
    for profile, shape in canvases(vars(det.config)).items():
        pipeline = d.OCRPipeline(FixedDetector(d, det, shape), rec)
        results[profile] = {}
        for page in cases:
            name = page["file"]
            row = pipeline(str(PAGES / name))
            results[profile][name] = row
            print("reference", profile, name, len(row["text"]), flush=True)
    save(output, dict(pages=results, square_max=peaks))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
