#!/usr/bin/env python3
"""convert_raon.py SNAPSHOT OUT_DIR [--prefill 128] [--cache 4096] [--recipe int8|fp32] [--template T]

Converts KRAFTON/Raon-1-nano (model_type `raon1_nano`, remote code) into one .litertlm with raon_ext.py, the static
writer; the repo's Python is never imported (config.json, generation_config.json, tokenizer.json, the safetensors).
  1. the writer, filled from the safetensors (raon_ext.load; every tensor used but the MTP head the author loads only
     on request);
  2. signatures prefill_<T> and decode (litert-torch's Converter, export_hf's post pass), fp32 weights;
  3. int8 (default): export_hf's quantizer with `dynamic_wi8_afp32`;
  4. the bundle: LlmMetadata (stop ids and pad from generation_config.json; no start token: the template writes
     none; generic_model; the sampler of the author's generate(): temperature 0.1 from generation_config.json and
     transformers' defaults where it is silent, top-k 50 and top-p 1.0 — its presence_penalty 1.5 has no field in
     LlmMetadata and is left out), ExecutorMetadata (raon_ext's state buffers), the repo's tokenizer.json, the
     template chat_template.lite.jinja (the author's without its two {%- generation %} training markers, proven
     byte for byte by check_template.py, used only when the author's template has the sha256 it was proven
     against), the graph.
Writes OUT_DIR/<name>_<recipe>.litertlm and OUT_DIR/build.json.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
_spec = importlib.util.spec_from_file_location("raon_ext", os.path.join(HERE, "raon_ext.py"))
re_ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(re_)
AUTHOR_TEMPLATE_SHA256 = "fea045381c5719db567f34771a4e7d1daefc33571b18898e6ff22be14522ddc8"  # Raon-1-nano @b2ad9e4b


def sha256(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for c in iter(lambda: f.read(64 << 20), b""):
      h.update(c)
  return h.hexdigest()


def export_tflite(model, prefill, cache, out_path):
  from litert_torch._convert import interface as converter_utils
  from litert_torch.generative.export_hf.core.mu import mu_pass_lib
  pre, dec = re_.Prefill(model).eval(), re_.Decode(model).eval()
  conv = converter_utils.Converter()
  for t in prefill:
    conv.add_signature(f"prefill_{t}", pre, sample_kwargs=re_.sample_inputs(model, t, cache))
  conv.add_signature("decode", dec, sample_kwargs=re_.sample_inputs(model, 1, cache))
  with torch.no_grad():
    lrt = conv.convert(strict_export=False)
  lrt = mu_pass_lib.update_model(lrt)
  lrt.export(out_path)


def bundle(snap, model, tflite, cache, template, out_path):
  from bundle_types import build_bundle, model_type
  import litert_lm_builder as lb
  from google.protobuf import text_format
  from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em
  from litert_lm_builder.runtime.proto import llm_metadata_pb2
  from litert_lm_builder.runtime.proto import sampler_params_pb2
  from transformers import GenerationConfig
  gen = json.load(open(os.path.join(snap, "generation_config.json")))
  md = llm_metadata_pb2.LlmMetadata()
  eos = gen["eos_token_id"]
  for e in (eos if isinstance(eos, list) else [eos]):
    md.stop_tokens.add().token_ids.ids.append(int(e))
  md.pad_token.token_ids.ids.append(int(gen["pad_token_id"]))
  md.max_num_tokens = cache
  md.llm_model_type.generic_model.SetInParent()
  if gen.get("do_sample"):
    dflt = GenerationConfig._get_default_generation_params()  # pylint: disable=protected-access
    sp = md.sampler_params
    k = int(gen["top_k"] if gen.get("top_k") is not None else dflt["top_k"])
    sp.k = k if k > 0 else int(model.cfg["vocab_size"])
    sp.p = float(gen["top_p"] if gen.get("top_p") is not None else dflt["top_p"])
    sp.temperature = float(gen["temperature"] if gen.get("temperature") is not None else dflt["temperature"])
    sp.type = sampler_params_pb2.SamplerParameters.TOP_P
  md.jinja_prompt_template = template
  base = os.path.splitext(out_path)[0]
  open(base + ".llm_metadata.pb", "wb").write(md.SerializeToString())
  shown = llm_metadata_pb2.LlmMetadata()
  shown.CopyFrom(md)
  shown.ClearField("jinja_prompt_template")
  ex = em.ExecutorMetadata()
  for name in model.state_shapes(cache):
    kind = name.split("_")[0]
    b = ex.llm_executor_metadata.state_buffers.add()
    b.prefill_input_name = b.prefill_output_name = b.decode_input_name = b.decode_output_name = f"kv_cache_{name}"
    b.policy = em.StateBuffer.POLICY_DEFAULT
    b.type = {"k": em.StateBuffer.TYPE_GLOBAL_KEY_CACHE, "v": em.StateBuffer.TYPE_GLOBAL_VALUE_CACHE}.get(
        kind, em.StateBuffer.TYPE_LINEAR_ATTENTION)
    if kind in ("k", "v"):
      b.sequence_axis = 2
      b.maximum_sequence_length = cache
  open(base + ".executor_metadata.pb", "wb").write(ex.SerializeToString())
  tok = os.path.join(snap, "tokenizer.json")
  bld = lb.LitertLmFileBuilder()
  bld.add_system_metadata(lb.Metadata(key="Authors", value="", dtype=lb.DType.STRING))
  bld.add_llm_metadata(base + ".llm_metadata.pb")
  bld.add_executor_metadata(base + ".executor_metadata.pb")
  bld.add_hf_tokenizer(tok)
  bld.add_tflite_model(tflite, model_type("prefill_decode"), prefer_activation_type="fp32")
  with open(out_path, "wb") as f:
    build_bundle(bld, f)
  return {"llm_metadata_text": text_format.MessageToString(shown),
          "executor_metadata_text": text_format.MessageToString(ex), "tokenizer_sha256": sha256(tok)}


def author_template(snap):
  """The chat template transformers loads, by convert.py's own resolver (scripts/remote_code.author_template:
  chat_template.jinja when the repo has one, else tokenizer_config.json's chat_template)."""
  from remote_code import Refused, author_template as resolve
  names = {os.path.relpath(os.path.join(d, f), snap).replace(os.sep, "/") for d, _, fs in os.walk(snap) for f in fs}

  def read(name):
    try:
      return open(os.path.join(snap, name)).read()
    except OSError:
      return None

  try:
    return resolve(names, read)
  except Refused as e:
    raise SystemExit(f"{e.detail}: {e.action}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("snap")
  ap.add_argument("out")
  ap.add_argument("--template")
  ap.add_argument("--prefill", default="128")
  ap.add_argument("--cache", type=int, default=4096)
  ap.add_argument("--recipe", default="int8", choices=["int8", "fp32"])
  ap.add_argument("--name", default="Raon-1-nano")
  a = ap.parse_args()
  prefill = [int(x) for x in a.prefill.split(",")]
  os.makedirs(a.out, exist_ok=True)
  if not a.template:  # the bundled template only for the author's template it was proven against
    author = author_template(a.snap)
    got = hashlib.sha256(author.encode()).hexdigest() if author is not None else None
    if got != AUTHOR_TEMPLATE_SHA256:
      raise SystemExit(f"the author's chat template is sha256 {got}, chat_template.lite.jinja was proven against "
                       f"{AUTHOR_TEMPLATE_SHA256}: run check_template.py on it first (or pass --template)")
  template = open(a.template or os.path.join(HERE, "chat_template.lite.jinja")).read()
  t0 = time.time()
  cfg = json.load(open(os.path.join(a.snap, "config.json")))
  model = re_.RaonStatic(cfg, prefill).eval()
  re_.load(model, a.snap)
  fp32 = os.path.join(a.out, "raon_fp32.tflite")
  export_tflite(model, prefill, a.cache, fp32)
  t_export = round(time.time() - t0)
  tfl = fp32
  if a.recipe == "int8":
    from litert_torch.generative.export_hf.core import export_lib
    from quant_recipes import legacy_quantization
    with legacy_quantization():
      tfl = export_lib.quantize_model(fp32, "dynamic_wi8_afp32")
    os.remove(fp32)  # the float graph is the size of the model in float32: free the disk before the bundle
  out = os.path.join(a.out, f"{a.name}_{a.recipe}.litertlm")
  info = bundle(a.snap, model, tfl, a.cache, template, out)
  rec = {"snapshot": os.path.abspath(a.snap), "bundle": out, "bytes": os.path.getsize(out),
         "bundle_sha256": sha256(out), "tflite": tfl, "recipe": a.recipe, "prefill": prefill, "cache": a.cache,
         "template_sha256": hashlib.sha256(template.encode()).hexdigest(), "export_seconds": t_export,
         "wall_seconds": round(time.time() - t0), "torch": torch.__version__, **info}
  json.dump(rec, open(os.path.join(a.out, "build.json"), "w"), indent=1)
  print("RAON_BUNDLE_DONE", out, rec["bytes"], "B", rec["bundle_sha256"][:16])
  return 0


if __name__ == "__main__":
  sys.exit(main())
