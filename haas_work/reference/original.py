"""Run only the pinned author's NeMo model on unpadded float32 clips."""
import contextlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from clips import prepare


def main(work, parquet, digest):
    settings = json.loads((work / "runner.json").read_text())
    rows = prepare(parquet, digest, work, settings["speaker"])
    import haas_asr

    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = haas_asr.load_model(work / "reference.nemo", device="cpu", dtype=torch.float32, kda_backend="torch")
    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("expected float32 CPU reference")
    modes = getattr(model, "modes", ["default"])
    if modes != settings["modes"]:
        raise RuntimeError("mode list differs")
    if settings["speaker"]:
        vp = haas_asr.embed_speaker(model, np.load(work / "enroll.npy"))
        np.save(work / "voiceprint", vp.numpy())
    with torch.inference_mode(), (work / "reference.jsonl").open("w") as log:
        for row in rows:
            key = row["id"]
            x = np.load(work / (key + ".npy"))
            with model.use_speaker(vp) if key == "mix" else contextlib.nullcontext():
                mel, ml = model.preprocessor(input_signal=torch.from_numpy(x)[None],
                                             length=torch.tensor([len(x)]))
                y, yl = model.encoder(audio_signal=mel, length=ml)
            if int(yl.item()) != (len(x) // 160 + 7) // 8:
                raise RuntimeError(f"wrong frame count for {key}")
            result = {"id": key}
            for mode in modes:
                if mode != "default":
                    model.set_mode(mode)
                hyp = model.decoding.rnnt_decoder_predictions_tensor(y, yl, return_hypotheses=True)[0]
                result[mode] = dict(ids=list(map(int, hyp.y_sequence)), text=hyp.text.strip())
            print(json.dumps(result, ensure_ascii=False), file=log, flush=True)
            print("reference", key, len(x), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
