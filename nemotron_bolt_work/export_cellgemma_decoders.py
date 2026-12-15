#!/usr/bin/env python3
"""Export and check the expression MLPs in a local google/cellgemma-e4b snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import flatbuffers
import litert_torch
import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter
from safetensors.torch import load_file
import torch
from torch import nn


class ExpressionDecoder(nn.Module):
    """Pinned CellGemma README lines 144–170, with the same parameter names."""

    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, width = [self.bn0], input_dim + 1
        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(directory):
    config = json.loads((directory / "config.json").read_text())
    model = ExpressionDecoder(**config)
    model.load_state_dict(load_file(directory / "model.safetensors"))
    return model.eval()


def check(model, path):
    # README lines 258–271. Random valid rank, list lengths, sign and baseline.
    rng = np.random.default_rng(42)
    interpreter = Interpreter(model_path=str(path), num_threads=1)
    run = interpreter.get_signature_runner("decode")
    largest = 0.0
    for _ in range(100):
        up, down = rng.integers(1, 1001, size=2)
        sign = rng.integers(2)
        rank = rng.integers(up if sign else down)
        features = np.array([[sign, rank, up, down] + [0]*7 + [1]], dtype=np.float32)
        baseline = rng.uniform(0, 10, size=1).astype(np.float32)
        expected = model(torch.from_numpy(features), torch.from_numpy(baseline)).numpy()
        actual = run(features=features, control_expression=baseline)["output_0"]
        if actual.shape != expected.shape or actual.dtype != np.float32:
            raise ValueError(f"{path}: unexpected output {actual.shape}, {actual.dtype}")
        diff = float(np.abs(actual - expected).max())
        if not np.isfinite(diff):
            raise ValueError(f"{path}: nonfinite error")
        largest = max(largest, diff)
    return largest


def restore_gene_axis(path, trace_rows):
    """Restore the dynamic leading axis and the README baseline reshape after tracing."""
    # The pinned JAX bridge requires concrete shapes while lowering. All operations
    # in this eval-mode MLP act independently on each gene. Only view(-1, 1)
    # materializes the example row count as a graph constant.
    model = schema.ModelT.InitFromPackedBuf(path.read_bytes())
    graph, = model.subgraphs
    row_tensors = set(graph.inputs)
    reshapes = []
    for op in graph.operators:
        row_tensors.update(op.outputs)
        if model.operatorCodes[op.opcodeIndex].builtinCode == schema.BuiltinOperator.RESHAPE:
            reshapes.append(op)
    reshape, = reshapes
    baseline, target_shape = reshape.inputs
    if baseline not in graph.inputs or list(graph.tensors[baseline].shape) != [trace_rows]:
        raise ValueError("expected the baseline input reshape")
    buffer = model.buffers[graph.tensors[target_shape].buffer]
    if list(np.frombuffer(buffer.data, dtype="<i4")) != [trace_rows, 1]:
        raise ValueError("unexpected baseline reshape dimensions")
    buffer.data = np.array([-1, 1], dtype="<i4").view(np.uint8)
    for index in row_tensors:
        tensor = graph.tensors[index]
        if tensor.shape[0] != trace_rows:
            raise ValueError(f"expected a leading gene axis on {tensor.name!r}")
        tensor.shapeSignature = [-1, *tensor.shape[1:]]
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    path.write_bytes(builder.Output())


def export_one(source, output):
    model = load_decoder(source)
    # Rows are independent in evaluation mode, so a phone can pass any gene count.
    sample = dict(features=torch.zeros(2, 12), control_expression=torch.ones(2))
    with TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / "model.tflite"
        with torch.no_grad():
            litert_torch.signature("decode", model, sample_kwargs=sample).convert().export(str(path))
            restore_gene_axis(path, sample["features"].shape[0])
            error = check(model, path)
        result = dict(dataset=source.name, samples=100, max_abs_diff=error,
                      bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(json.dumps(result), flush=True)
        if error > 1e-5:
            raise ValueError(f"{source.name}: maximum absolute error {error} exceeds 1e-5")
        dest = output / source.name
        dest.mkdir(exist_ok=True)
        for name in ("config.json", "mean_delta_global.json"):
            shutil.copyfile(source / name, dest / name)
        path.replace(dest / path.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path, help="destination decoders directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    directories = sorted((args.snapshot / "decoders").glob("*/config.json"))
    if not directories:
        parser.error("snapshot has no decoders")
    results = [export_one(cfg.parent, args.output) for cfg in directories]
    (args.output / "checks.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
