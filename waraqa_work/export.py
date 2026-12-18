"""Build the fixed shapes from the strict inference state dict."""
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .reader import Reader


def build(path, config):
    model = Reader(**config)
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval()


def inspect(path):
    """Check constants in every serialized subgraph and measure shared storage."""
    from ai_edge_litert import schema_py_generated as fb

    raw = Path(path).read_bytes()
    model = fb.Model.GetRootAsModel(raw)
    types = fb.TensorType
    dtypes = {types.FLOAT32: "<f4", types.FLOAT16: "<f2", types.FLOAT64: "<f8",
              types.INT32: "<i4", types.INT64: "<i8", types.INT8: "i1", types.UINT8: "u1",
              types.INT16: "<i2", types.BOOL: "?"}
    sizes, graphs, int8 = {}, [], set()
    peak = 0
    for i in range(model.SubgraphsLength()):
        graph = model.Subgraphs(i)
        used = set()
        for j in range(graph.TensorsLength()):
            t = graph.Tensors(j)
            index = t.Buffer()
            buffer = model.Buffers(index)
            if not buffer.DataLength() and not buffer.Size():
                continue
            used.add(index)
            if t.Type() == types.INT8:
                int8.add(index)
            data = (buffer.DataAsNumpy() if buffer.DataLength()
                    else memoryview(raw)[buffer.Offset():buffer.Offset() + buffer.Size()])
            sizes[index] = len(data)
            values = np.frombuffer(data, dtype=dtypes[t.Type()])
            lo, hi = float(values.min()), float(values.max())
            if not -65504 <= lo <= hi <= 65504:
                raise ValueError(f"{path.name} graph {i} constant {j} outside half range: [{lo}, {hi}]")
            peak = max(peak, -lo, hi)
        graphs.append(used)
    shared = set.intersection(*graphs) if len(graphs) > 1 else set()
    return dict(bytes=len(raw), max_abs_constant=peak, constant_bytes=sum(sizes.values()),
                shared_bytes=sum(sizes[k] for k in shared), int8_bytes=sum(sizes[k] for k in int8))


def export(model, out, signatures):
    import litert_torch
    from litert_quantizer import quantizer, recipe

    def convert(shapes):
        chain = litert_torch
        for key, shape in shapes.items():
            sample = dict(image=torch.zeros(shape), width=torch.tensor([shape[-1]], dtype=torch.int32))
            chain = chain.signature(key, model, sample_kwargs=sample)
        chain.convert().export(str(fp))

    def quantize():
        stats = {"f32": inspect(fp)}
        q = quantizer.Quantizer(str(fp))
        q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        quant.write_bytes(q.quantize().quantized_model)
        stats["int8"] = inspect(quant)
        if not stats["int8"]["int8_bytes"]:
            raise ValueError("no int8 weight buffers after quantization")
        return stats

    fp, quant = (out / f"reader-{kind}.tflite" for kind in ("f32", "int8"))
    old = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        result = dict(parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))
        try:
            convert(signatures)
        except (RuntimeError, ValueError) as exc:
            result["fallback"] = f"long_line only: dual export failed ({exc})"
        else:
            stats = quantize()
            if all(s["shared_bytes"] * 2 >= s["constant_bytes"] for s in stats.values()):
                return dict(result, graphs=stats)
            result.update(fallback="long_line only: exporter duplicated weights", dual_graphs=stats)
        del signatures["line"]
        convert(signatures)
        return dict(result, graphs=quantize())
    finally:
        torch.backends.mha.set_fastpath_enabled(old)
