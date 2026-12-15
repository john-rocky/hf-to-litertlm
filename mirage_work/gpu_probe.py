"""Replay one CPU invocation of each graph through GPU-only LiteRT and compare outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .run import Mirage


class Probe:
    """Capture the first real inputs, including the prompt's populated cross cache."""

    def __init__(self, engine):
        self.engine = engine
        self.example = None

    def __getattr__(self, key):
        return getattr(self.engine, key)

    def invoke(self):
        self.engine.invoke()
        if self.example is None:
            self.example = [[self.engine.get_tensor(d["index"]) for d in details]
                            for details in (self.get_input_details(), self.get_output_details())]


def compare(path, example, fp32):
    from ai_edge_litert.compiled_model import CompiledModel, GpuOptions, HardwareAccelerator, Options

    args, expected = example
    opts = Options(HardwareAccelerator.GPU, gpu_options=GpuOptions(enforce_f32=fp32))
    with CompiledModel.from_file(str(path), options=opts) as model:
        inputs = model.create_input_buffers(0)
        outputs = model.create_output_buffers(0)
        for buf, data in zip(inputs, args, strict=True):
            buf.write(data)
        model.run_by_index(0, inputs, outputs)
        errors = []
        for buf, ref in zip(outputs, expected, strict=True):
            actual = buf.read(ref.size, np.float32).reshape(ref.shape)
            errors.append(float(np.abs(actual-ref).max()) if np.isfinite(actual).all() else None)
        return dict(delegated=model.is_fully_accelerated(), max_abs=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--default-precision", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model = Mirage(args.folder)
    graphs = dict(vision=model.vision, reader=model.reader, cross=model.cross, decode=model.step)
    for graph in graphs.values():
        graph.engine = Probe(graph.engine)
    fixture = Path(__file__).resolve().parents[1] / "docling_v2_work/fixtures/list.png"
    with Image.open(fixture) as image:
        model.page(image)
    results = {}
    for name, graph in graphs.items():
        try:
            results[name] = compare(args.folder / (name + ".tflite"), graph.engine.example,
                                    not args.default_precision)
        except RuntimeError as e:
            results[name] = dict(error=str(e))
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    if not all(m.get("delegated") and all(e is not None and e < .01 for e in m["max_abs"])
               for m in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
