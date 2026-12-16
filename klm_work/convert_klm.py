#!/usr/bin/env python3
"""convert_klm.py SNAPSHOT OUT_DIR [--prefill 128] [--cache N] [--recipe int8|int4|fp32|gpu]

Converts a KLM checkpoint (MinimaLabs/KLM-1.6-Chat: model_type `klm`, remote code) into one .litertlm with
klm_ext.py, the static writer: never imports the repo's Python, reads config.json, generation_config.json,
tokenizer files and model.safetensors.

  1. the writer, filled from model.safetensors (klm_ext.load; every tensor used);
  2. signatures prefill_<T> and decode (litert-torch's Converter, export_hf's post pass), fp32 weights;
  3. int8: export_hf's quantizer with `dynamic_wi8_afp32`, except the one-output residual queries stay in float32;
     the vetted GPU-compatible int8 revisions use the GPU recipe's float32 lookup tables;
     int4: the same quantizer with recipes/klm_int4_ffn_block32_octav.json: int8 channelwise weights as above,
     and int4 blockwise-32 OCTAV weights on the SwiGLU gate, up and down projections (52 M of the 99 M
     parameters). The stock int4 recipe (int4 on every fully connected weight) stops on the prefill's 16 x 16 constant
     (an input dimension blocks of 32 cannot cut); with every weight under 1,024 values left in float32 it
     builds and scores 3 of 8 (klm_work/README.md);
  4. the bundle: LlmMetadata (stop ids from generation_config.json: <|im_end|> and <eos>; pad <pad> = 0, the id the
     prefill graph masks; no start token: add_bos_token false and the template writes none; generic_model;
     the sampler the author's generate() uses: generation_config.json (top-p 0.9, temperature 0.7) and
     transformers' default top-k 50 where it is silent, and its suppress_tokens (in the logits for GPU and GPU-compatible int8); the template
     chat_template.lite.jinja: the author's with LiteRT-LM's format_content on each
     content read and its split written for the runtime's minijinja, proven byte for byte by check_template.py),
     ExecutorMetadata (the state buffers klm_ext writes), the repo's tokenizer.json byte for byte, the graph.
     KLM-1.6 base has a 2048-position limit, one stop ID (<eos>) and no chat template.

Writes OUT_DIR/<name>_<recipe>.litertlm and OUT_DIR/build.json (inputs, sha256, the metadata as text).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from tempfile import TemporaryDirectory
from pathlib import Path

import httpx
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(HERE).parent))
sys.path.insert(0, str(Path(HERE).parent / "scripts"))
from remote_code import KLM_BASE, KLM_GPU_INT8, verify_snapshot
from suppress_logits import suppress_logits
from install_bundle import install_bundle

_spec = importlib.util.spec_from_file_location("klm_ext", os.path.join(HERE, "klm_ext.py"))
ke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ke)
INT4_RECIPE = os.path.join(os.path.dirname(HERE), "recipes", "klm_int4_ffn_block32_octav.json")
GPU_RECIPE = os.path.join(os.path.dirname(HERE), "recipes", "klm_gpu.json")
AUTHOR_TEMPLATE_SHA256 = "548f6325967910da34f6df2bbd2d421eb7b9318e97646bb9764ab06c337d82e3"  # KLM-1.6-Chat @8fb7672a


def sha256(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for c in iter(lambda: f.read(64 << 20), b""):
      h.update(c)
  return h.hexdigest()


def author_template(snap):
  """The chat template transformers 5.14.1 loads: chat_template.jinja when the repo has one, else
  tokenizer_config.json's chat_template (tokenization_utils_base: the standalone file wins). A repo with
  named templates (a *.jinja directly in additional_chat_templates/, which transformers loads) is refused:
  none was proven."""
  extra = os.path.join(snap, "additional_chat_templates")
  if os.path.isdir(extra) and any(f.endswith(".jinja") for f in os.listdir(extra)):
    raise SystemExit("the repo carries named chat templates (additional_chat_templates/*.jinja); "
                     "only a single template was proven")
  f = os.path.join(snap, "chat_template.jinja")
  if os.path.exists(f):
    return open(f).read()
  tc = json.load(open(os.path.join(snap, "tokenizer_config.json"))).get("chat_template")
  if tc is not None and not isinstance(tc, str):
    raise SystemExit("tokenizer_config.json carries named chat templates; only a single template was proven")
  return tc


def build_model(snap, prefill):
  cfg = json.load(open(os.path.join(snap, "config.json")))
  model = ke.KLMStatic(cfg, prefill).eval()
  ke.load(model, snap)
  return cfg, model


def export_tflite(model, prefill, cache, out_path):
  from litert_torch._convert import interface as converter_utils
  from litert_torch.generative.export_hf.core.mu import mu_pass_lib
  pre, dec = ke.Prefill(model).eval(), ke.Decode(model).eval()
  conv = converter_utils.Converter()
  for t in prefill:
    conv.add_signature(f"prefill_{t}", pre, sample_kwargs=ke.sample_inputs(model, t, cache))
  conv.add_signature("decode", dec, sample_kwargs=ke.sample_inputs(model, 1, cache))
  with torch.no_grad():
    lrt = conv.convert(strict_export=False)
  lrt = mu_pass_lib.update_model(lrt)
  lrt.export(out_path)
  return out_path


def bundle(snap, cfg, model, tflite, cache, template, out_path, act="fp32", *, start_token=None, gpu=False):
  if not gpu:
    return _pack(snap, cfg, model, tflite, cache, template, out_path, act, start_token, gpu)
  from gpu_recipe import check_graph_limits
  dest = Path(out_path)
  with TemporaryDirectory(dir=dest.parent) as tmp:
    staged = Path(tmp) / dest.name
    info = _pack(snap, cfg, model, tflite, cache, template, str(staged), act, start_token, gpu)
    check_graph_limits(staged, require_decode=True)
    install_bundle(staged, dest.parent)
    if Path(info["tflite"]).parent == staged.parent:
      info["tflite"] = str(dest.parent / Path(info["tflite"]).name)
    return info


def _pack(snap, cfg, model, tflite, cache, template, out_path, act, start_token, gpu):
  from bundle_types import build_bundle, model_type
  import litert_lm_builder as lb
  from google.protobuf import text_format
  from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em
  from litert_lm_builder.runtime.proto import llm_metadata_pb2
  from litert_lm_builder.runtime.proto import sampler_params_pb2

  gen = json.load(open(os.path.join(snap, "generation_config.json")))
  eos = gen["eos_token_id"] if "eos_token_id" in gen else cfg["eos_token_id"]
  eos = eos if isinstance(eos, list) else [eos]
  md = llm_metadata_pb2.LlmMetadata()
  if start_token is not None:
    md.start_token.token_ids.ids.append(start_token)
  for e in eos:
    md.stop_tokens.add().token_ids.ids.append(int(e))
  md.pad_token.token_ids.ids.append(ke.PAD_ID)
  md.max_num_tokens = cache
  md.llm_model_type.generic_model.SetInParent()
  if gen.get("do_sample"):
    # transformers 5 samples with its global defaults where generation_config.json is silent
    # (GenerationConfig._get_default_generation_params: top_k 50, top_p 1.0, temperature 1.0), and
    # LiteRT-LM's top-p sampler refuses k = 0 on every message ("k must be positive").
    from transformers import GenerationConfig
    dflt = GenerationConfig._get_default_generation_params()  # pylint: disable=protected-access
    sp = md.sampler_params
    k = int(gen["top_k"] if gen.get("top_k") is not None else dflt["top_k"])
    sp.k = k if k > 0 else int(cfg["vocab_size"])  # top_k 0 = no top-k filter in transformers
    sp.p = float(gen["top_p"] if gen.get("top_p") is not None else dflt["top_p"])
    sp.temperature = float(gen["temperature"] if gen.get("temperature") is not None else dflt["temperature"])
    sp.type = sampler_params_pb2.SamplerParameters.TOP_P
  if gpu:
    from klm_work.check_gpu import check
    tflite = suppress_logits(tflite, Path(out_path).with_suffix(".suppressed.tflite"), gen.get("suppress_tokens"))
    if check(Path(tflite), listing=False, gpu_weights=True):
      raise ValueError("KLM GPU graph check failed")
  else:
    for s in gen.get("suppress_tokens") or []:
      md.suppress_tokens.ids.append(int(s))
  if template is not None:
    md.jinja_prompt_template = template
    if gpu and template == (Path(HERE) / "chat_template.lite.jinja").read_text():
      # This template opens <think> in the default generation prompt. Declare
      # its channel before hashing the bundle so its build record stays valid.
      md.channels.add(channel_name="thought", start="<think>", end="</think>", is_reasoning_channel=True)
  base = os.path.splitext(out_path)[0]
  md_path = base + ".llm_metadata.pb"
  open(md_path, "wb").write(md.SerializeToString())
  shown = llm_metadata_pb2.LlmMetadata()
  shown.CopyFrom(md)
  shown.ClearField("jinja_prompt_template")

  ex = em.ExecutorMetadata()
  lm = ex.llm_executor_metadata
  layout = []
  for name in model.state_shapes(cache):
    kind = name.split("_")[0]
    typ = {"k": em.StateBuffer.TYPE_GLOBAL_KEY_CACHE, "v": em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE}.get(
        kind, em.StateBuffer.TYPE_LINEAR_ATTENTION)
    b = lm.state_buffers.add()
    b.prefill_input_name = b.prefill_output_name = b.decode_input_name = b.decode_output_name = f"kv_cache_{name}"
    b.policy = em.StateBuffer.POLICY_DEFAULT
    b.type = typ
    if kind in ("k", "v"):
      b.sequence_axis = 2
      b.maximum_sequence_length = cache
    layout.append(f"kv_cache_{name}")
  ex_path = base + ".executor_metadata.pb"
  open(ex_path, "wb").write(ex.SerializeToString())

  tok = os.path.join(snap, "tokenizer.json")
  bld = lb.LitertLmFileBuilder()
  bld.add_system_metadata(lb.Metadata(key="Authors", value="", dtype=lb.DType.STRING))
  bld.add_llm_metadata(md_path)
  bld.add_executor_metadata(ex_path)
  bld.add_hf_tokenizer(tok)
  bld.add_tflite_model(tflite, model_type("prefill_decode"), prefer_activation_type=act)
  with open(out_path, "wb") as f:
    build_bundle(bld, f)
  return {"tflite": tflite, "tflite_sha256": sha256(tflite),
          "llm_metadata_text": text_format.MessageToString(shown),
          "executor_metadata_text": text_format.MessageToString(ex), "state_buffers": layout,
          "tokenizer_sha256": sha256(tok)}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("snap")
  ap.add_argument("out")
  ap.add_argument("--prefill", default="128")
  ap.add_argument("--cache", type=int, help="default: the checkpoint's position limit, up to 4096")
  ap.add_argument("--recipe", default="int8", choices=["int8", "int4", "fp32", "gpu"])
  ap.add_argument("--source-id", default=KLM_BASE,
                  help="repo@commit to verify for GPU or GPU-compatible int8")
  ap.add_argument("--gpu-compatible-int8", action="store_true",
                  help="use KLM's GPU lookup tables and suppress tokens in decoder logits")
  ap.add_argument("--template", help="a jinja file for the bundle (default: chat_template.lite.jinja, used only "
                                     "when the author's template is the one it was proven against)")
  ap.add_argument("--name", default="KLM-1.6-Chat")
  a = ap.parse_args()
  if a.gpu_compatible_int8:
    if a.recipe != "int8":
      ap.error("--gpu-compatible-int8 requires --recipe int8")
    if a.source_id not in KLM_GPU_INT8:
      ap.error("--gpu-compatible-int8 requires a reviewed source revision")
  if a.gpu_compatible_int8 or a.recipe == "gpu":
    snap = Path(a.snap)
    files = {p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()}
    try:
      verify_snapshot(snap, files, a.source_id)
    except (ValueError, OSError, httpx.HTTPError) as e:
      ap.error(f"cannot verify {a.source_id}: {e}")
  weight_recipe = "gpu" if a.gpu_compatible_int8 else a.recipe
  prefill = [int(x) for x in a.prefill.split(",")]
  os.makedirs(a.out, exist_ok=True)
  if weight_recipe == "gpu":
    out = Path(a.out)
    with TemporaryDirectory(dir=out) as tmp:
      a.out = tmp
      path = convert(a, prefill, weight_recipe)
      install_bundle(path, out)
  else:
    convert(a, prefill, weight_recipe)
  return 0


def convert(a, prefill, weight_recipe):
  t0 = time.time()
  author = author_template(a.snap)
  template_path = a.template
  if not template_path and author is not None:
    got = hashlib.sha256(author.encode()).hexdigest()
    if got != AUTHOR_TEMPLATE_SHA256:
      raise SystemExit(f"the author's chat template is sha256 {got}, chat_template.lite.jinja was proven against "
                       f"{AUTHOR_TEMPLATE_SHA256}: run check_template.py on it first (or pass --template)")
    template_path = os.path.join(HERE, "chat_template.lite.jinja")
  template = open(template_path).read() if template_path else None
  cfg, model = build_model(a.snap, prefill)
  if a.cache is None:
    a.cache = min(4096, cfg.get("max_position_embeddings", 2048))
  fp32 = os.path.join(a.out, "klm_fp32.tflite")
  export_tflite(model, prefill, a.cache, fp32)
  t_export = round(time.time() - t0)
  tfl = fp32
  floor = None
  if a.recipe == "int4":
    # scripts/convert.py's guard on its own int4 path: a zero or subnormal block scale stops XNNPACK
    spec = importlib.util.spec_from_file_location(
        "convert", os.path.join(os.path.dirname(HERE), "scripts", "convert.py"))
    cv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv)
    floor = {"decisions": {}}
    cv.install_int4_scale_floor(floor)
  quantization = None
  if weight_recipe == "int8":
    from minima_int8 import QUANTIZATION, quantize
    tfl = os.path.join(a.out, "klm_fp32_quantized.tflite")
    quantize(fp32, tfl)
    quantization = QUANTIZATION
  elif weight_recipe != "fp32":
    from litert_torch.generative.export_hf.core import export_lib
    recipe_path = {"int4": INT4_RECIPE, "gpu": GPU_RECIPE}[weight_recipe]
    from quant_recipes import legacy_quantization
    with legacy_quantization():
      tfl = export_lib.quantize_model(fp32, recipe_path)
    quantization = os.path.basename(recipe_path).removesuffix(".json")
  out = os.path.join(a.out, f"{a.name}_{a.recipe}.litertlm")
  info = bundle(a.snap, cfg, model, tfl, a.cache, template, out, gpu=weight_recipe == "gpu")
  rec = {"snapshot": os.path.abspath(a.snap), "bundle": out, "bytes": os.path.getsize(out),
         "bundle_sha256": sha256(out), "recipe": a.recipe,
         "prefill": prefill, "cache": a.cache, "chunk": ke.CHUNK, "template_sha256":
         hashlib.sha256(template.encode()).hexdigest() if template is not None else None, "export_seconds": t_export,
         "wall_seconds": round(time.time() - t0), "torch": torch.__version__,
         "int4_scale_floor": floor and floor["decisions"]["int4_scale_floor"],
         "quantization": quantization, **info}
  json.dump(rec, open(os.path.join(a.out, "build.json"), "w"), indent=1)
  print("KLM_BUNDLE_DONE", out, rec["bytes"], "B", rec["bundle_sha256"][:16])
  return Path(out)


if __name__ == "__main__":
  sys.exit(main())
