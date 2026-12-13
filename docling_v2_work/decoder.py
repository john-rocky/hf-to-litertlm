"""Export the extracted Granite decoder with the three per-token DeepStack inputs."""
import json
from pathlib import Path
import sys

import torch
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.export import export

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "wevisone_work/tools"), str(ROOT / "qwen35vl_work"), str(ROOT / "scripts")]
from docling_v2_work.grouped_graph import group_projections
from docling_v2_work.quantization import GroupedEmbedding
from export_qwen35vl_decoder import find_tflites, quant_wi8fc
from vlm_route import PREFILL
from wv_patch import install_classes, install_deepstack


def main(checkpoint, out, orders_path):
    out.mkdir(parents=True, exist_ok=True)
    width = json.loads((checkpoint / "config.json").read_text())["hidden_size"]
    load = export_lib.load_model

    def load_granite(*args, **kwargs):
        artifacts = load(*args, **kwargs)
        model = artifacts.model
        model.set_input_embeddings(GroupedEmbedding(model.get_input_embeddings()))
        install_deepstack(artifacts.model.model.layers, width, 3)
        return artifacts

    export_lib.load_model = load_granite
    install_classes(width, 4 * width)
    export(model=str(checkpoint), output_dir=str(out), quantization_recipe="", externalize_embedder=True,
           single_token_embedder=True, cache_length=4096, prefill_lengths=list(map(int, PREFILL.split(","))),
           bundle_litert_lm=False, keep_temporary_files=True, use_jinja_template=False, use_rope_composite=False)
    embedder, decoder = find_tflites(out)
    grouped = out / "grouped_decoder.tflite"
    group_projections(decoder, grouped, torch.load(orders_path, weights_only=True))
    for src, name in [(embedder, "embedder_wi8"), (str(grouped), "prefill_decode_wi8")]:
        quant_wi8fc(src, str(out / f"{name}.tflite"))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
