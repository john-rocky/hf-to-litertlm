"""Export the extracted Granite decoder with the three per-token DeepStack inputs."""
from contextlib import ExitStack, nullcontext
from functools import partialmethod
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
from litert_torch._convert.interface import Converter
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.export import export

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "wevisone_work/tools"), str(ROOT / "qwen35vl_work"), str(ROOT / "scripts")]
from docling_v2_work.grouped_graph import group_projections
from docling_v2_work.quantization import GroupedEmbedding
from export_qwen35vl_decoder import find_tflites, quant_wi8fc
from granite_docling_route import decoder_group_width
from vlm_route import PREFILL
from wv_patch import install_classes, install_deepstack


@torch.no_grad()
def back_large_weights(model, directory):
    # The converter edits float constants in place. Shared file mappings let Linux
    # reclaim these pages once a particular weight has been lowered.
    for index, param in enumerate(model.parameters()):
        if param.nbytes < 1024 ** 2:
            continue
        mapped = torch.from_file(str(directory / str(index)), shared=True,
                                 size=param.numel(), dtype=param.dtype).view(param.shape)
        mapped.copy_(param)
        param.data = mapped


def main(checkpoint, out, orders_path, num_taps):
    out.mkdir(parents=True, exist_ok=True)
    width = json.loads((checkpoint / "config.json").read_text())["hidden_size"]
    load = export_lib.load_model

    def load_granite(*args, **kwargs):
        artifacts = load(*args, **kwargs)
        model = artifacts.model
        model.set_input_embeddings(GroupedEmbedding(model.get_input_embeddings()))
        install_deepstack(model.model.layers, width, num_taps)
        if width == 2048:
            back_large_weights(model, mapped_dir)
        return artifacts

    with ExitStack() as stack:
        stack.callback(install_classes(width, (1 + num_taps) * width))
        stack.enter_context(patch.object(export_lib, "load_model", load_granite))
        if width == 2048:
            mapped_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="docling-weights-")))
            # Keep resource constants in the graph. Folding them all in one
            # interpreter would also materialize its complete model in memory.
            convert = partialmethod(Converter.convert, runtime_constant_folding=False)
            stack.enter_context(patch.object(Converter, "convert", convert))
        export(model=str(checkpoint), output_dir=str(out), quantization_recipe="", externalize_embedder=True,
               single_token_embedder=True, cache_length=4096, prefill_lengths=list(map(int, PREFILL.split(","))),
               # GPU defaults round the KV length up to 4099 and fuse projections before grouping.
               apply_gpu_composites=False, prefill_logits=False, use_rope_composite=False,
               bundle_litert_lm=False, keep_temporary_files=True, use_jinja_template=False,
               experimental_lightweight_conversion=width == 2048)
    embedder, decoder = find_tflites(out)
    # Keep the large intermediate off the output volume when TMPDIR is separate.
    staging = tempfile.TemporaryDirectory(prefix="docling-projections-") if width == 2048 else nullcontext(out)
    with staging as directory:
        grouped = Path(directory) / "grouped_decoder.tflite"
        group_projections(decoder, grouped, torch.load(orders_path, weights_only=True),
                          group_width=decoder_group_width(width), fold_scales=width == 2048)
        if width == 2048:
            Path(decoder).unlink()
        for src, name in [(embedder, "embedder_wi8"), (str(grouped), "prefill_decode_wi8")]:
            quant_wi8fc(src, str(out / f"{name}.tflite"))
            if width == 2048:
                Path(src).unlink()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), num_taps=int(sys.argv[4]) if len(sys.argv) > 4 else 3)
