"""Reproduce a public-geometry trial with local settings and deterministic random weights.

From tools/fast, with the Vulkan driver selected, for example
    python -B -m tests.vision_trials FOLDER 3x2
FOLDER holds the settings of a model (config.json and the files beside it), as openbmb/MiniCPM-OCR-1.0 has them.
Use "one" for no grid or a cell count for the other families. Each invocation
builds a real picture section beside a small decoder of the corresponding type.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import litert_lm as lm
import numpy as np

from fast import metadata, minicpm_eye, minicpm_graph, ocr_eye, ocr_graph, pack, picture_graph, pictures, pixtral, qwen_eye, qwen_graph
from fast.container import Container
from fast.passes import needs_ynnpack
from tests import ocr_model, picture_model, test_lighton, test_minicpm_pictures as mini, test_qwen3_vl, test_qwen_pictures
from tests.test_original import run_model
from tests.test_pictures import png


def base(folder, kind, light):
    if kind in minicpm_eye.KINDS:
        mini.checkpoint(folder, kind)
    elif kind == "mistral3":
        if light:
            test_lighton.lighton(folder)
        else:
            picture_model.checkpoint(folder, static=False)
    elif kind == "qwen3_5":
        test_qwen_pictures.small(folder)
    elif kind == "qwen3_vl":
        test_qwen3_vl.small(folder)
    else:
        ocr_model.checkpoint(folder, 128, "UnlimitedOCR" if kind == "unlimited_ocr" else "DeepseekOCR")
    opts = [] if kind in ("deepseek_vl_v2", "unlimited_ocr") else ["--picture-cells", 4]
    src = folder/"base.litertlm"
    bits = 4 if kind in minicpm_eye.KINDS else 8
    status, said = run_model(folder, src, "--pictures", "--bits", bits, "--context", 3072,
                             "--threads", 1, "--prompt-lengths", 128, *opts)
    if status:
        raise ValueError(said)
    return Container(src)


def geometry(config, size, outer):
    kind = outer["model_type"]
    text = SimpleNamespace(hidden=64, vocab=1000000, norm_eps=1e-6)
    if kind in minicpm_eye.KINDS:
        grid = pictures.grid(size) if size != "one" else ()
        args = SimpleNamespace(automatic_cells=True, picture_grid=grid, picture_forms=frozenset(), picture_bits=8)
        c = minicpm_eye.settings(config, text, args, outer)
        return replace(c, layers=1, insert=0 if c.insert >= 0 else -1)
    if kind == "mistral3":
        return replace(pixtral.settings(config, text, int(size), 8), layers=1)
    if kind in ("qwen3_5", "qwen3_vl"):
        text.hidden = outer["vision_config"]["out_hidden_size"]
        c = qwen_eye.settings(config, text, int(size), 8)
        return replace(c, text=64, layers=2 if c.deepstack else 1, deepstack=(0, 1, 2) if c.deepstack else ())
    text.hidden = outer["projector_config"]["n_embed"]
    c = ocr_eye.settings(config, text, [int(size)], 8, frozenset())
    if isinstance(c, ocr_eye.QueryVision):
        return replace(c, text=64, layers=2, global_layers=(1,), query_layers=2)
    return replace(c, text=64, layers=2, global_layers=(1,), clip_layers=1)


def random_weights(c):
    rng = np.random.default_rng(358)
    for name, shape in c.shapes():
        x = rng.standard_normal(shape, dtype="f4")
        x *= .07 if len(shape) == 1 or "pos" in name else .6/np.sqrt(np.prod(shape[1:]))
        if len(shape) == 1 and name.endswith("weight"):
            x += 1
        yield name, x


def qwen(c, weights):
    if not c.deepstack:
        return qwen_graph.encoder(c, weights)
    # The tiny decoder expects three DeepStack projections. Use two blocks
    # and project the second block twice, through distinct trained shapes.
    merge = qwen_graph.merge

    def taps(g, c, w, state, name):
        one = merge(g, c, w, state, name)
        if name == qwen_eye.merger(1):
            return g.concat([one, merge(g, c, w, state, qwen_eye.merger(2))], 2)
        return one

    with patch.object(qwen_graph, "merge", taps):
        return qwen_graph.encoder(c, weights)


def sections(c, meta):
    weights = dict(random_weights(c))
    marks = np.random.default_rng(49).normal(0, .1, (5, c.text)).astype("f4")
    result = {}
    if isinstance(c, ocr_eye.Vision):
        page = meta.llm_model_type.generic_model
        page.image_tensor_height, page.image_tensor_width = c.image
        eye = ocr_graph.encoder(c, weights)
    else:
        q = meta.llm_model_type.qwen4
        q.max_num_patches, q.patch_width, q.patch_height = 4*c.cells, c.patch, c.patch
        if isinstance(c, minicpm_eye.Vision):
            eye = minicpm_graph.encoder(c, weights, marks)
            result[pictures.ADAPTER] = minicpm_graph.adapter(c)
        elif isinstance(c, pixtral.Vision):
            eye = picture_graph.encoder(c, weights, marks[:2])
            result[pictures.ADAPTER] = picture_graph.output_rows(c.cells, c.text, "serving_default")
        else:
            eye = qwen(c, weights)
    result[pictures.ENCODER] = b"".join(eye.graph())
    return result


def build(box, path, c):
    meta = metadata.LlmMetadata.FromString(bytes(next(box.data(s) for s in box.sections if s.kind == "LlmMetadataProto")))
    helper = sections(c, meta)

    def data(s):
        if s.kind == "LlmMetadataProto":
            return [meta.SerializeToString()]
        return [helper[s.model_type] if s.model_type in helper else box.data(s)]

    pack.write_sections(path, [(s.kind, s.items, lambda s=s: data(s)) for s in box.sections], box.system)


def reply(path, image, gpu, cpu_text=False):
    vision = lm.Backend.GPU() if gpu else lm.Backend.CPU(thread_count=1)
    text = lm.Backend.CPU(thread_count=1) if cpu_text else vision
    lm.ExperimentalFlags.enable_debugger = True
    opts = {} if gpu and not cpu_text else dict(enable_ynnpack=needs_ynnpack(path))
    greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
    with tempfile.TemporaryDirectory(dir=path.parent) as cache, lm.Engine(
            str(path), backend=text, vision_backend=vision, max_num_images=1, cache_dir=cache,
            activation_data_type=lm.ActivationDataType.FLOAT32, enable_benchmark=True, **opts) as engine:
        with engine.create_conversation(sampler_config=greedy) as chat:
            chat.send_message(dict(role="user", content=[image, dict(type="text", text="What is here?")]), max_output_tokens=5)
            art = chat.get_debug_artifacts()
            tokens = [v for line in art.trace_log_path.read_text().splitlines() for v in json.loads(line)["token_ids"][0]]
            return tokens, chat.get_benchmark_info().last_prefill_token_count


def run(config, size, folder, cpu_text):
    outer = json.loads((config/"config.json").read_text())
    c = geometry(config, size, outer)
    box = base(folder, outer["model_type"], config.name.startswith("Light"))
    path = folder/"public.litertlm"
    build(box, path, c)
    w, h = 96, 64
    if isinstance(c, minicpm_eye.Vision) and c.grid:
        h, w = (v*48 for v in c.grid)
    image = png(folder/"image.png", w, h)
    cpu = reply(path, image, False)
    print("CPU", cpu, flush=True)
    gpu = reply(path, image, True, cpu_text)
    print("GPU vision and CPU text" if cpu_text else "GPU", gpu, flush=True)
    if not cpu[0] or cpu != gpu:
        raise ValueError("The token IDs or the number of prompt tokens differ.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("size")
    parser.add_argument("--cpu-text", action="store_true", help="keep the decoder on CPU to isolate the picture encoder")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        run(args.config, args.size, Path(work), args.cpu_text)
