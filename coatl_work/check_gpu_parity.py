"""Compare the packed GPU operators, run with the original fp32 matrices, to the pinned author's logits."""
import argparse
import gc
import hashlib
import json
import mmap
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert import schema_py_generated as fb
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from safetensors import safe_open

from coatl_ext import load
from coatl_weights import structure
from convert_coatl import export_graph

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "tools/gpu_graph"), str(HERE.parent / "scripts")]
from check_gpu_graph import model_offsets
from remote_code import RECIPES, author_template, vet


class FloatProgram:
    def __init__(self, bundle, signature, snapshot):
        offset, = model_offsets(bundle)
        with bundle.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            root = fb.Model.GetRootAsModel(mm, offset)
            # Only the small FlatBuffer structure precedes the streamed weight buffers.
            size = min((b.Offset() for i in range(root.BuffersLength())
                        if (b := root.Buffers(i)).Offset() > 1), default=len(mm) - offset)
            model = fb.ModelT.InitFromPackedBuf(mm[offset:offset + size], 0)
        sig, = (s for s in model.signatureDefs if s.signatureKey.decode() == signature)
        graph = model.subgraphs[sig.subgraphIndex]
        model.signatureDefs, model.subgraphs, sig.subgraphIndex = [sig], [graph], 0
        self.inputs = {e.name.decode(): e.tensorIndex for e in sig.inputs}
        self.outputs = {e.name.decode(): e.tensorIndex for e in sig.outputs}
        self.state = [k for k in self.inputs if k.startswith("kv_cache_")]
        self.cache = int(graph.tensors[self.inputs[self.state[0]]].shape[2])
        self.width = int(graph.tensors[self.inputs["tokens"]].shape[1])
        # Supply one fp32 matrix at a time to the original operator operand. Preserve
        # all non-weight constants, indices, operators, options and cache signatures.
        weights = {}
        prefix = f"{signature}_weights_model.".encode()
        inputs = list(graph.inputs)
        for i, tensor in enumerate(graph.tensors):
            if (tensor.name or b"").startswith(prefix):
                weights[tensor.name[len(prefix):].decode()] = i
                if tensor.type == fb.TensorType.INT8:
                    tensor.type, tensor.buffer, tensor.quantization = fb.TensorType.FLOAT32, 0, None
                    inputs.append(i)
                elif tensor.type != fb.TensorType.FLOAT32 or i not in inputs:
                    raise ValueError(f"unexpected weight form for {tensor.name!r}")
        if not weights or any(model.buffers[t.buffer].offset > 1 for t in graph.tensors):
            raise ValueError("unrecognized checkpoint matrices")
        for buffer in model.buffers:
            buffer.offset, buffer.size = 0, 0
        graph.inputs = inputs
        self.vm = Interpreter(model_content=bytes(structure(model)), num_threads=torch.get_num_threads(),
                              experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.vm.allocate_tensors()
        for shard in sorted(snapshot.glob("*.safetensors")):
            with safe_open(shard, framework="pt") as f:
                for name in sorted(weights.keys() & set(f.keys())):
                    self.vm.set_tensor(weights.pop(name), f.get_tensor(name).float().numpy())
        if weights:
            raise ValueError(f"missing weights {sorted(weights)}")

    def reset(self, prefix=None):
        for name in self.state:
            target = self.vm.tensor(self.inputs[name])()
            target.fill(0)
            if prefix is not None:
                target[:, :, :prefix[name].shape[2]] = prefix[name]

    def prefix(self, n):
        result = {}
        for name in self.state:
            data = self.vm.tensor(self.inputs[name])()
            if np.any(data[:, :, n:]):
                raise ValueError(f"{name} changed beyond position {n - 1}")
            result[name] = data[:, :, :n].copy()
        return result

    def step(self, ids, start):
        positions = np.arange(start, start + self.width, dtype=np.int32)
        mask = np.where(np.arange(self.cache) <= positions[:, None], np.float32(0), np.finfo(np.float32).min)
        self.vm.set_tensor(self.inputs["input_pos"], positions)
        self.vm.set_tensor(self.inputs["tokens"], np.array([ids], dtype=np.int32))
        self.vm.set_tensor(self.inputs["mask"], mask[None, None])
        self.vm.invoke()
        for name in self.state:
            self.vm.tensor(self.inputs[name])()[:] = self.vm.tensor(self.outputs[name])()
        if "logits" in self.outputs:
            return self.vm.get_tensor(self.outputs["logits"])[0, -1]


@torch.inference_mode()
def reference(snapshot, rows):
    cfg = json.loads((snapshot / "config.json").read_text())
    blobs = {}
    for name in RECIPES["coatl"].code_blobs:
        raw = (snapshot / name).read_bytes()
        blobs[name] = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    names = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    template = author_template(names, lambda n: (snapshot / n).read_text())
    vet("coatl", cfg, blobs, "text-generation", template)

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                 trust_remote_code=True, dtype=torch.float32).eval()
    return [model(torch.tensor([row["prompt_ids"]]), use_cache=False).logits[0].numpy() for row in rows]


def evaluate(graph, snapshot, rows):
    print(f"Running {graph.name} prefill in float32", flush=True)
    prefill = FloatProgram(graph, "prefill_128", snapshot)
    width = prefill.width
    prefixes = []
    for row in rows:
        prefill.reset()
        prefill.step(row["prompt_ids"][:width], 0)
        prefixes.append(prefill.prefix(width))
    del prefill
    gc.collect()

    print(f"Running {graph.name} decode in float32", flush=True)
    decode = FloatProgram(graph, "decode", snapshot)
    prompts = [row["prompt_ids"] for row in rows]
    common = next(i for i, ids in enumerate(zip(*prompts)) if len(set(ids)) > 1)
    decode.reset()
    shared_logits = [decode.step([token], i) for i, token in enumerate(prompts[0][:common])]
    shared_cache = decode.prefix(common)
    result = []
    for prompt, prefilled in zip(prompts, prefixes, strict=True):
        decode.reset(shared_cache)
        logits = np.stack(shared_logits + [decode.step([prompt[i]], i) for i in range(common, len(prompt))])
        decode.reset(prefilled)
        suffix = np.stack([decode.step([prompt[i]], i) for i in range(width, len(prompt))])
        result.append((logits, suffix))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="pinned Coatl-1 snapshot, including the vetted author's Python")
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    rows = json.loads((HERE / "reference_8q.json").read_text())["prompts"][:3]
    print("Computing author logits in float32", flush=True)
    author = reference(args.snapshot, rows)
    gc.collect()
    # The author's SDPA and LiteRT's builtin kernels accumulate in different orders.
    # Compare all logits to the old program in the same interpreter to isolate the rewrite.
    with tempfile.TemporaryDirectory() as work:
        old_graph = Path(work) / "original.tflite"
        model = load(args.snapshot, defer_matrices=True)
        export_graph(model, 128, 4096, old_graph)
        del model
        original = evaluate(old_graph, args.snapshot, rows)
    rewritten = evaluate(args.bundle, args.snapshot, rows)
    passed = True
    for row, expected, old, new in zip(rows, author, original, rewritten, strict=True):
        for path, before, got in zip(("decode", "prefill+decode"), old, new, strict=True):
            want = expected[-len(got):]
            agree = int(np.count_nonzero(got.argmax(-1) == want.argmax(-1)))
            error = float(np.max(np.abs(got - want)))
            change = float(np.max(np.abs(got - before)))
            print(f"{row['label']} {path} {agree}/{len(want)} top tokens, "
                  f"max |GPU - author| {error:.8g}, max |GPU - original LiteRT| {change:.8g}", flush=True)
            passed &= agree == len(want) and np.isfinite(want).all() and np.allclose(
                got, before, rtol=1e-6, atol=1e-6)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
