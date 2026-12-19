"""Write the selected static graphs and the runner assets."""
import json
from pathlib import Path
import shutil

from .export import Export
from .graph import Model
from .speaker import B6

HERE = Path(__file__).parent
PRECISIONS = {"fp16": "f16", "f32": "f32", "int8": "i8"}


def shared(work, options, weights, tokenizer, variant):
    settings = dict(options, sample_rate=16000, windows=[10, 30], min_samples=320,
                    blank=3072, durations=list(range(5)), max_symbols=10, variant=variant)
    (work / "runner.json").write_text(json.dumps(settings, indent=2) + "\n")
    (work / "tokenizer.model").write_bytes(tokenizer)
    for name in ("transcribe.py", "Apache-2.0.txt", "NOTICE.txt"):
        shutil.copyfile(HERE / name, work / name)
    if "intended" in options["modes"]:
        weights["mode_tags.prednet_term"].float().numpy().tofile(work / "intended.f32")
    if options["speaker"]:
        shutil.copyfile(HERE / "ReDimNet2.txt", work / "ReDimNet2.txt")
        prefix = "speaker_embedder.net."
        model = Model("f32")
        B6(model, "serving_default", {k[len(prefix):]: v for k, v in weights.items()
                                      if k.startswith(prefix)}).build()
        model.write(work / "speaker5_f32.tflite")
    for seconds in (10, 30):
        model = Model("f32")
        Export(model, "serving_default", weights).mel(seconds)
        model.write(work / f"mel{seconds}_f32.tflite")


def decoder(work, weights, variant):
    model = Model(PRECISIONS[variant])
    Export(model, "predict", weights).predict()
    Export(model, "joint", weights).joint()
    model.write(work / f"decoder_{variant}.tflite")


def encoder(work, weights, variant, seconds):
    model = Model(PRECISIONS[variant])
    Export(model, "serving_default", weights).encoder(seconds)
    path = work / f"encoder{seconds}_{variant}.tflite"
    model.write(path)
    return path
