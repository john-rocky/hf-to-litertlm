"""Diagnostic for one clip on LiteRT WebGPU. Builds float32 graphs specialized to this clip's shapes."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator, GpuOptions, Options
from safetensors import safe_open

from granite_nar import padded, collapse, slots, rotary

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asr_route import NAR_SOURCE
from granite_nar_writer import NarWriter, NarGraph, encoder, projector, editor, TABLE


class FixedGraph(NarGraph):
    def __init__(self, weights, name, length):
        super().__init__(NarWriter(weights, "float32"), name)
        self.length = length

    def input(self, name, *shape, **kwargs):
        return self.tensor([self.length, *shape[1:]], name=name)

    def matmul(self, x, y, adj_x=False, adj_y=False):
        if self.shape(y) == [399, 128]:
            # The delegate mis-infers the output width of the constant Shaw BMM.
            assert adj_y and not adj_x
            return self.op("FULLY_CONNECTED", [x, y, -1], [self.shape(x)[0], 399], "FullyConnected")
        if self.shape(y)[:2] == [4, 1]:
            # Avoid broadcasting KV over the four query heads per group.
            k = self.view(self.concat([y] * 4, 1), 16, -1, 128)
            q = self.view(x, 16, self.length, -1)
            return self.view(super().matmul(q, k, adj_x, adj_y), 4, 4, self.length, -1)
        return super().matmul(x, y, adj_x, adj_y)

    def fc(self, x, name):
        if name not in ("encoder.out_bpe", TABLE.removesuffix(".weight")):
            return super().fc(x, name)
        # Stay below llvmpipe's 128 MiB storage buffer binding limit.
        parts = []
        source = self.writer.weights.get_slice(name + ".weight")
        for i in range(0, 100352, 8192):
            weight = source[i:i+8192].float().numpy()
            bias = self.const(self.small_weight(name + ".bias")[i:i+8192]) if name == "encoder.out_bpe" else -1
            parts.append(self.op("FULLY_CONNECTED", [x, self.const(weight), bias],
                                 [self.shape(x)[0], len(weight)], "FullyConnected"))
        return self.concat(parts, 1)


def run(g, inputs, args):
    name = g.graph.name
    path = args.out / (name + ".tflite")
    g.writer.save(path)
    opts = Options(HardwareAccelerator.GPU, gpu_options=GpuOptions(enforce_f32=True))
    with CompiledModel.from_file(str(path), options=opts) as model:
        if not model.is_fully_accelerated():
            raise RuntimeError(f"{name} was only partially delegated")
        ins = {k: model.create_input_buffer_by_name(name, k) for k in inputs}
        for key, value in inputs.items():
            ins[key].write(np.ascontiguousarray(value))
        shapes = {t.name: g.shape(t.tensorIndex) for t in g.signature.outputs}
        outs = {k: model.create_output_buffer_by_name(name, k) for k in shapes}
        model.run_by_name(name, ins, outs)
        if args.software:
            # llvmpipe dispatches asynchronously and readback can time out on the larger graphs.
            for _ in range(240):
                start = time.process_time()
                time.sleep(1)
                if time.process_time() - start < 0.05:
                    break
        return {k: outs[k].read(int(np.prod(s)), np.float32).reshape(s) for k, s in shapes.items()}


def probe(args, weights, ref):
    features = ref["features"][0]
    n = len(features)
    x, valid = padded(features, 200)
    g = FixedGraph(weights, "encoder", len(x))
    encoder(g)
    enc = run(g, dict(features=x, valid=valid), args)
    draft = collapse(enc["logits"][:(n + 3) // 4])
    layers, valid = padded(enc["layers"][:n], 15)
    g = FixedGraph(weights, "projector", len(layers))
    projector(g)
    projected = run(g, dict(layers=layers, valid=valid), args)["projected"]
    # Read just the selected rows on the CPU to avoid a second oversized GPU binding.
    text = weights.get_tensor(TABLE)[slots(draft)].float().numpy()
    hidden = np.concatenate([projected[:n // 5], text * 12])
    cos, sin = rotary(len(hidden))
    for i in range(4):
        g = FixedGraph(weights, f"edit{i}", len(hidden))
        editor(g, 10 * i)
        hidden = run(g, dict(hidden=hidden, cos=cos, sin=sin), args)["output"]
    g = FixedGraph(weights, "classify", len(text))
    x = g.input("hidden", len(text), 2048)
    logits = g.mul(g.fc(x, TABLE.removesuffix(".weight")), g.const(1/8))
    g.signature_io(dict(hidden=x), dict(logits=logits))
    edited = run(g, dict(hidden=hidden[n // 5:]), args)["logits"]
    np.testing.assert_array_equal(draft, ref["draft"])
    np.testing.assert_array_equal(collapse(edited), ref["preds"])
    for name, actual in (("encoder_logits", enc["logits"][:(n+3)//4]), ("projected", projected), ("logits", edited)):
        np.testing.assert_allclose(actual, ref[name].reshape(actual.shape), atol=0.01, rtol=0)
        print(name, np.max(np.abs(actual - ref[name])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("reference", type=Path, help="one clip from reference_granite_nar.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--software", action="store_true", help="wait for llvmpipe before readback")
    args = parser.parse_args()
    with args.weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != NAR_SOURCE["model.safetensors"]:
            parser.error("expected the pinned model.safetensors")
    args.out.mkdir(parents=True, exist_ok=True)
    with safe_open(args.weights, framework="pt") as weights, np.load(args.reference) as ref:
        probe(args, weights, ref)
