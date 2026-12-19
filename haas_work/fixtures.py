"""Tiny numerical goldens. Regenerate with the frozen reference project, no checkpoint."""
import json
from pathlib import Path
import zlib

import numpy as np
import torch

from .archive import shapes

HERE = Path(__file__).parent


def inputs():
    weights = {}
    for key, shape in shapes(["default"], False).items():
        if key.startswith(("decoder.", "joint.")):
            rng = np.random.default_rng(zlib.crc32(key.encode()))
            x = rng.standard_normal(shape, dtype=np.float32) * .03
            if "norm" in key and key.endswith(".weight"):
                x += 1
            if "_conv1d" in key:
                x *= 10
            weights[key] = torch.from_numpy(x)
    rng = np.random.default_rng(16)
    weights["preprocessor.featurizer.window"] = torch.from_numpy(np.hanning(400).astype("f"))
    weights["preprocessor.featurizer.fb"] = torch.from_numpy(rng.random((1, 128, 257), dtype=np.float32))
    return weights, rng.standard_normal(2573, dtype=np.float32), rng.standard_normal((1, 640), dtype=np.float32)


@torch.inference_mode()
def generate():
    from haas_asr.prednet import KDATransducerDecoder
    from omegaconf import OmegaConf

    w, audio, enc = inputs()
    x = torch.from_numpy(audio)
    x = torch.cat((x[:1], x[1:] - .97 * x[:-1]))
    spec = torch.stft(x, 512, 160, 400, w["preprocessor.featurizer.window"],
                      pad_mode="constant", return_complex=True)
    mel = torch.log(w["preprocessor.featurizer.fb"] @ spec.abs().square() + 2**-24)[:, :, :16]
    mel = (mel - mel.mean(-1, keepdim=True)) / (mel.std(-1, keepdim=True) + 1e-5)
    result = {"mel": mel[0, ::16].tolist()}
    cfg = json.loads((HERE / "layout.json").read_text())
    model = KDATransducerDecoder(OmegaConf.create(cfg["decoder"]["prednet"]), 3072).eval()
    model.load_state_dict({k.removeprefix("decoder."): t for k, t in w.items() if k.startswith("decoder.")})
    state = None
    for i, label in enumerate([3072, 4, 6]):
        y, state = model.predict(y=torch.tensor([[label]]), state=state, add_sos=False)
        def linear(x, k):
            return torch.nn.functional.linear(x, w[k + ".weight"], w[k + ".bias"])
        logits = linear((linear(y.reshape(1, 640), "joint.pred") + torch.from_numpy(enc)).relu(),
                        "joint.joint_net.2")
        result[str(i)] = dict(pred=y.flatten()[::40].tolist(), logits=logits.flatten()[::192].tolist(),
                              rec=state[0].flatten()[::1024].tolist(),
                              conv=state[1][:, :, :3840].flatten()[3::320].tolist())
    (HERE / "golden.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    generate()
