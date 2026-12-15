"""Run the pinned CPU source on both complete Inworld demonstration clips."""
from pathlib import Path
import sys

import numpy as np
import torch
from inworld.voice_isolation import Stream, load_audio, load_model

from host import BLOCK, HOP, RATE


def offline(net, audio):
    outputs = []
    for offset in range(0, len(audio), RATE):
        start = min(offset, len(audio) - RATE)
        result = net(audio[None, start:start + RATE])
        outputs.append(result[0, offset - start:])
    return torch.cat(outputs)


def realtime(net, audio):
    stream = Stream(net, block_frames=BLOCK)
    outputs = [stream.push(chunk) for chunk in audio.split(BLOCK * HOP)]
    outputs.append(stream.flush())
    return torch.cat(outputs)


@torch.inference_mode()
def reference(snapshot, examples, dest):
    dest.mkdir(exist_ok=True)
    for name, run in (("denoiser", offline), ("denoiser_realtime", realtime)):
        net = load_model(str(snapshot / f"{name}.safetensors"), "cpu")
        for clip in ("sample_14", "sample_15"):
            audio, sr = load_audio(str(examples / f"{clip}.wav"))
            if sr != RATE or audio.ndim != 1 or len(audio) < RATE:
                raise ValueError(f"Unexpected input for {clip}")
            np.save(dest / f"{clip}.npy", audio.numpy())
            result = run(net, audio)
            np.save(dest / f"{name}-{clip}.npy", result.numpy())
            print(name, clip, len(result), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    reference(*map(Path, sys.argv[1:]))
