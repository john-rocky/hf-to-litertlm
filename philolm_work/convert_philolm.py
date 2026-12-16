#!/usr/bin/env python3
"""convert_philolm.py SNAPSHOT OUT_DIR [--prefill 128] [--cache 4096] [--recipe int8|fp32] [--name NAME]

Converts a PhiloLM checkpoint (gustavecortal/PhiloLM: model_type `philolm`, remote code) into one .litertlm with
philolm_ext.py, the static writer. It never imports the repo's Python; it reads config.json,
generation_config.json, tokenizer.json and model.safetensors.

  1. the writer, filled from model.safetensors (philolm_ext.load; every tensor used);
  2. signatures prefill_<T> and decode (litert-torch's Converter, export_hf's post pass), fp32 weights;
  3. int8: export_hf's quantizer with `dynamic_wi8_afp32` (int8 weights, fp32 activations), as scripts/convert.py;
  4. the bundle: LlmMetadata (start token 0: the author continues a text as a new document, `[eos] + ids`, as
     generate.py does; stop and pad 0; generic_model; the sampler of generation_config.json: temperature 0.7,
     top-k 20, top-p 0.8; its presence penalty has no LlmMetadata field; no chat template: a base model),
     ExecutorMetadata (the state buffers philolm_ext writes), the repo's tokenizer.json byte for byte, the graph.

Writes OUT_DIR/<name>_<recipe>.litertlm and OUT_DIR/build.json (inputs, sha256, the metadata as text).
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
_spec = importlib.util.spec_from_file_location("philolm_ext", os.path.join(HERE, "philolm_ext.py"))
pe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe)


def sha256(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for c in iter(lambda: f.read(64 << 20), b""):
      h.update(c)
  return h.hexdigest()


def build_model(snap, prefill, cache):
  cfg = json.load(open(os.path.join(snap, "config.json")))
  model = pe.PhiloLMStatic(cfg, prefill, cache).eval()
  pe.load(model, snap)
  return cfg, model


def export_tflite(model, prefill, cache, out_path):
  from litert_torch._convert import interface as converter_utils
  from litert_torch.generative.export_hf.core.mu import mu_pass_lib
  pre, dec = pe.Prefill(model).eval(), pe.Decode(model).eval()
  conv = converter_utils.Converter()
  for t in prefill:
    conv.add_signature(f"prefill_{t}", pre, sample_kwargs=pe.sample_inputs(model, t, cache))
  conv.add_signature("decode", dec, sample_kwargs=pe.sample_inputs(model, 1, cache))
  with torch.no_grad():
    lrt = conv.convert(strict_export=False)
  lrt = mu_pass_lib.update_model(lrt)
  lrt.export(out_path)
  return out_path


def bundle(snap, cfg, model, tflite, cache, out_path, act="fp32"):
  from bundle_types import build_bundle, model_type
  import litert_lm_builder as lb
  from google.protobuf import text_format
  from litert_lm_builder.runtime.proto import executor_metadata_pb2 as em
  from litert_lm_builder.runtime.proto import llm_metadata_pb2
  from litert_lm_builder.runtime.proto import sampler_params_pb2

  gen = json.load(open(os.path.join(snap, "generation_config.json")))
  eos = gen.get("eos_token_id", cfg["eos_token_id"])
  eos = eos if isinstance(eos, list) else [eos]
  assert eos == [pe.EOS] and cfg["eos_id"] == pe.EOS and gen.get("pad_token_id", pe.PAD_ID) == pe.PAD_ID
  md = llm_metadata_pb2.LlmMetadata()
  md.start_token.token_ids.ids.append(pe.EOS)
  for e in eos:
    md.stop_tokens.add().token_ids.ids.append(int(e))
  md.pad_token.token_ids.ids.append(pe.PAD_ID)
  md.max_num_tokens = cache
  md.llm_model_type.generic_model.SetInParent()
  if gen.get("do_sample"):
    sp = md.sampler_params
    sp.k = int(gen["top_k"])
    sp.p = float(gen["top_p"])
    sp.temperature = float(gen["temperature"])
    sp.type = sampler_params_pb2.SamplerParameters.TOP_P
  base = os.path.splitext(out_path)[0]
  md_path = base + ".llm_metadata.pb"
  open(md_path, "wb").write(md.SerializeToString())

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
  return {"llm_metadata_text": text_format.MessageToString(md),
          "executor_metadata_text": text_format.MessageToString(ex), "state_buffers": layout,
          "tokenizer_sha256": sha256(tok)}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("snap")
  ap.add_argument("out")
  ap.add_argument("--prefill", default="128")
  ap.add_argument("--cache", type=int, default=4096)
  ap.add_argument("--recipe", default="int8", choices=["int8", "fp32"])
  ap.add_argument("--name", default="PhiloLM")
  a = ap.parse_args()
  prefill = [int(x) for x in a.prefill.split(",")]
  os.makedirs(a.out, exist_ok=True)
  t0 = time.time()
  cfg, model = build_model(a.snap, prefill, a.cache)
  fp32 = os.path.join(a.out, "philolm_fp32.tflite")
  export_tflite(model, prefill, a.cache, fp32)
  t_export = round(time.time() - t0)
  tfl = fp32
  if a.recipe == "int8":
    from litert_torch.generative.export_hf.core import export_lib
    from quant_recipes import legacy_quantization
    with legacy_quantization():
      tfl = export_lib.quantize_model(fp32, "dynamic_wi8_afp32")
  out = os.path.join(a.out, f"{a.name}_{a.recipe}.litertlm")
  info = bundle(a.snap, cfg, model, tfl, a.cache, out)
  rec = {"snapshot": os.path.abspath(a.snap), "bundle": out, "bytes": os.path.getsize(out),
         "bundle_sha256": sha256(out), "tflite": tfl, "tflite_sha256": sha256(tfl), "recipe": a.recipe,
         "prefill": prefill, "cache": a.cache, "export_seconds": t_export, "wall_seconds": round(time.time() - t0),
         "torch": torch.__version__, **info}
  json.dump(rec, open(os.path.join(a.out, "build.json"), "w"), indent=1)
  print("PHILOLM_BUNDLE_DONE", out, rec["bytes"], "B", rec["bundle_sha256"][:16])
  return 0


if __name__ == "__main__":
  sys.exit(main())
