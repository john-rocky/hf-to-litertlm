"""Enroll a local audio clip into a Kokoro voice pack using INNO LiteRT graphs."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .speak import Stage
else:
    from speak import Stage


class LiteTuner:
    def __init__(self, model, threads=4):
        model = Path(model)
        self.speaker = Stage(model / "speaker.tflite", threads)
        self.style = Stage(model / "style_head.tflite", threads)
        cfg = json.loads((model / "enrollment.json").read_text())
        self.names = cfg["names"]
        self.gate = cfg["gate"]
        self.scale = np.array(cfg["scale"])
        self.grade_pen = cfg["grade_pen"]
        self.tilt_norm = cfg["tilt_norm"]
        with np.load(model / "enrollment-tables.npz") as data:
            self.rows, self.stats, self.grades = (data["blend." + k] for k in ("rows", "stats", "grades"))
            self.tilt_dir = data["tilt_dir"]
            self.head = {k.removeprefix("head."): data[k] for k in data if k.startswith("head.")}

    def embed(self, waveform):
        from inno_kokoro.fbank import fbank

        (embedding,) = self.speaker(fbank(waveform))
        (style,) = self.style(embedding)
        return embedding[0], style[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("clip", type=Path)
    ap.add_argument("pack", type=Path)
    args = ap.parse_args()
    from inno_kokoro.enroll import enroll, read

    packed, _ = enroll(*read(args.clip), LiteTuner(args.model))
    packed.astype("<f4").tofile(args.pack)


if __name__ == "__main__":
    main()
