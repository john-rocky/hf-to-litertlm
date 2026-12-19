"""Rebuild small offline parity inputs with uv run --frozen --project diarization_work/reference."""

import json
import os
from pathlib import Path

os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
import numpy as np
from pyannote.audio.models.embedding.wespeaker import WeSpeakerResNet34
from pyannote.audio.utils.vbx import cluster_vbx
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
import torch
from torchaudio.compliance import kaldi


def annotation(rows):
    a = Annotation()
    for i, (start, end, speaker) in enumerate(rows):
        a[Segment(start, end), i] = speaker
    return a


def generate():
    rng = np.random.default_rng(13)
    wave = rng.normal(0, 0.1, 3200).astype("f")
    features = WeSpeakerResNet34().compute_fbank(torch.tensor(wave[None, None])).numpy()[0]
    mel = np.pad(
        kaldi.get_mel_banks(80, 512, 16000, 20.0, 0.0, 100.0, -500.0, 1.0)[0].numpy(), ((0, 0), (0, 1))
    )
    window = torch.hamming_window(400, periodic=False).numpy()
    labels = np.tile([0, 1, 2], 12)
    x = rng.normal(size=(36, 12)) + rng.normal(size=(3, 12))[labels] * 2.5
    phi = np.linspace(0.5, 2, 12)
    q, prior = cluster_vbx(labels, x, phi, 0.07, 0.8)
    examples = []
    metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    for _ in range(10):

        def turns():
            return [
                (i * 2.0, i * 2.0 + rng.uniform(1.0, 3.0), str(i % 3))
                for i in range(10)
                if rng.random() < 0.8
            ]

        r, h = turns(), turns()
        examples.append((r, h, float(metric(annotation(r), annotation(h)))))
    np.savez(
        Path(__file__).with_name("test.npz"),
        wave=wave,
        features=features,
        mel=mel,
        window=window,
        labels=labels,
        x=x,
        phi=phi,
        q=q,
        prior=prior,
        der=json.dumps(examples),
    )


if __name__ == "__main__":
    generate()
