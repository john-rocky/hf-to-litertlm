"""Export the pinned torch engine's callables, including both halves of Math1D."""
import operator
from pathlib import Path
import shutil
import sys

import litert_torch
import numpy as np
import torch

from .shapes import CANVASES, DEC_BATCH, LINES, MEMORY, STEPS, STRIPS


def networks(engine):
    rec = engine.recognizer
    return {
        "orient2_page": engine.orient_page,
        "det": engine.det,
        "orient2_line": engine.orient_line,
        "route_v2_enc": engine.router.enc,
        "route_v2_page": engine.router.page_head,
        **{"rec_" + k: v for k, v in rec.models.items()},
        "rec_hw_latin": rec.hw_models["base"]._loader(),
        "linenet": engine.linenet.sess._loader(),
        "math_enc": engine.math_reader.enc,
        "math_dec": engine.math_reader.dec,
        "rel2": engine.layout.sess,
    }


class Method(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.model = fn.__self__
        self.method = fn.__name__

    def forward(self, *args):
        return getattr(self.model, self.method)(*args)


def masked(module, args, name):
    """Insert a host mask into the original torch forward, retaining its weights and outputs."""
    traced = torch.export.export(module, args).module()
    graph = traced.graph
    strip = name in STRIPS
    last_input = [n for n in graph.nodes if n.op == "placeholder"][-1]
    with graph.inserting_after(last_input):
        mask = graph.placeholder("padding_mask")
    for node in list(graph.nodes):
        with graph.inserting_before(node):
            if strip and node.target == torch.ops.aten.conv2d.default:
                # Beyond the original batch boundary even a zero pixel can become
                # nonzero after batch norm. Restore zero before each spatial filter.
                x = node.args[0]
                width = x.meta["val"].shape[-1]
                stride = args[0].shape[-1] // width
                if stride == 1 or node.args[1].meta["val"].shape[-1] == 1:
                    continue
                keep = graph.call_function(operator.getitem, (mask, slice(stride - 1, None, stride)))
                value = graph.call_function(torch.mul, (x, keep))
            elif not strip and node.target == torch.ops.aten.softmax.int:
                x = node.args[0]
                # Cross attention already receives the encoder mask.
                if name == "math_dec" and x.meta["val"].shape[-1] != STEPS:
                    continue
                value = graph.call_function(torch.add, (x, mask))
            else:
                continue
            node.replace_input_with(x, value)
    if not mask.users:
        raise ValueError(f"{name}: no mask sites found")
    graph.set_codegen(torch.fx.graph.CodeGen())
    return torch.fx.GraphModule(traced, graph).eval()


def signatures(name):
    zeros = torch.zeros
    if name == "det":
        for h, w in CANVASES:
            yield f"page_{h}_{w}", (zeros(1, 1, h, w),), None
    elif name in STRIPS:
        for b, h, w in STRIPS[name]:
            yield f"width_{w}", (zeros(b, 1, h, w), torch.full((b,), w, dtype=torch.int32)), torch.ones(w)
    elif name == "route_v2_page":
        yield "page", (zeros(LINES, 128), zeros(LINES, 8)), zeros(LINES + 1)
    elif name == "rel2":
        yield "page", (zeros(1, LINES, 34), zeros(1, LINES, 192), zeros(1, LINES, 192),
                       zeros(1, LINES)), zeros(LINES)
    elif name == "math_dec":
        def cache(n):
            return zeros(3, DEC_BATCH, 8, n, 24)

        yield "step", (zeros(DEC_BATCH, dtype=torch.int32), zeros(1, dtype=torch.int32),
                       cache(STEPS - 1), cache(STEPS - 1), cache(MEMORY), cache(MEMORY),
                       zeros(DEC_BATCH, MEMORY)), zeros(STEPS)
    else:
        h, w = {"orient2_page": (512, 512), "linenet": (1600, 1120)}[name]
        yield "page", (zeros(1, 1, h, w),), None


def export_one(name, fn, path):
    module = fn if isinstance(fn, torch.nn.Module) else Method(fn).eval()
    converter = litert_torch
    for key, args, mask in signatures(name):
        model = module
        if mask is not None:
            model = masked(module, args, name)
            args = (*args, mask)
        converter = converter.signature(key, model, args)
    converter.convert().export(str(path))


def build(source, folder):
    sys.path.insert(0, str(source))
    from pleias_ocr.torch_engine import PleiasOCRTorch

    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(0)
    engine = PleiasOCRTorch(source / "torch", device="cpu")
    folder.mkdir(exist_ok=True)
    for name, net in networks(engine).items():
        print(f"Exporting {name}", flush=True)
        try:
            export_one(name, net.fn, folder / f"{name}.tflite")
        except Exception:
            (folder / "blocking-network.txt").write_text(name)
            raise
    np.save(folder / "rel2_gemb.npy", engine.layout.gemb)
    for filename in ["manifest.json", *engine.manifest["configs"].values()]:
        shutil.copyfile(engine.bundle / filename, folder / filename)
    for filename in ("engine.py", "shapes.py"):
        shutil.copyfile(Path(__file__).with_name(filename), folder / filename)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
