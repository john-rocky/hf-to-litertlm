"""Record the author's CPU sampler inputs and outputs, before codec decoding."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

from environment import CHECKPOINT, CODEC, SAMPLE_RATE
import numpy as np
import soundfile as sf
import torch
from irodori_tts import generation
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest


REQUESTS = [
    dict(text="今日は朝からとてもいい天気です。"),
    dict(text="駅の近くに新しい店ができました。"),
    dict(text="温かいお茶を飲んで休みましょう。"),
    dict(text="窓を開けると海の音が聞こえます。"),
    dict(text="明日は電車で図書館に行きます。"),
    dict(text="帰りにスーパーで牛乳を買ってください。"),
    dict(text="春になると公園の桜が咲きます。", style_caption="明るく楽しそうに"),
    dict(text="雨が降る前に家に帰りましょう。", clone=0),
]


def main(folder):
    torch.set_num_threads(3)
    folder.mkdir(parents=True, exist_ok=True)
    runtime = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(CHECKPOINT), model_device="cpu", codec_repo=str(CODEC), codec_device="cpu",
        model_precision="fp32", codec_precision="fp32",
    ))
    name = "sample_euler_meanflow" if runtime.is_meanflow else "sample_euler_rf_cfg"
    sampler = getattr(generation, name)
    requests = [dict(seed=0, **req) for req in REQUESTS]
    (folder / "requests.json").write_text(json.dumps(requests, indent=2, ensure_ascii=False))

    for i, req in enumerate(requests):
        options = req.copy()
        if "clone" in options:
            options["ref_wav"] = str(folder / f"reference_{options.pop('clone')}.wav")

        def record(*args, initial_noise, **kwargs):
            np.save(folder / f"noise_{i}.npy", initial_noise.cpu().numpy())
            latent = sampler(*args, initial_noise=initial_noise, **kwargs)
            np.save(folder / f"reference_{i}.npy", latent.float().cpu().numpy())
            print(f"reference {i}: {latent.shape[1]} frames", flush=True)
            return latent

        with patch.object(generation, name, record):
            result = runtime.synthesize(SamplingRequest(**options))
        assert result.sample_rate == SAMPLE_RATE
        sf.write(folder / f"reference_{i}.wav", result.audio.flatten().cpu().numpy(), SAMPLE_RATE, subtype="FLOAT")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
