"""Export the Qwen3.5 hybrid text decoder for the fast_vlm bundle:

  EMBEDDER       : token_ids [1,1] -> [1,1,hidden_size (+4 with QWEN35_MROPE=1)]   (single_token_embedder)
  PREFILL_DECODE : embeddings + states -> logits + states   (externalize_embedder)

Runs on the patched worktree (qwen35_work/litert-torch-qwen35 = 115a136 +
qwen35_hybrid_litert_torch.patch, which now includes the position-monotonicity
valid-mask fallback: externalized-embedder graphs carry no token ids, so the
gated-delta pad guard derives the mask from `position_ids[1:] > position_ids[:-1]`
— the same contract upstream 0.9.3 uses, proven in production by LFM2.5-VL).

Float export first (house rule: convs + delta-rule stay float), then post-hoc
wi8fc (FULLY_CONNECTED + EMBEDDING_LOOKUP int8) on BOTH tflites — the embedder
is its own tflite so bundle-level recipes never reach it (the same gap the LFM2.5-VL bundles hit: VLM exports split the embedder into its own tflite).

    CACHE=4096 PYTHONPATH=qwen35_work/litert-torch-qwen35 \
      .venv-092/bin/python qwen35vl_work/export_qwen35vl_decoder.py \
      Qwen/Qwen3.5-2B out/qwen35vl-decoder
"""
from contextlib import nullcontext
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "minicpm5_work"))
from quantize_minicpm5 import build_recipe  # noqa: E402

def find_tflites(d):
  """Return (embedder, prefill_decode) among raw tflites by kv/state inputs."""
  from ai_edge_litert.interpreter import Interpreter
  emb, dec = None, None
  for f in sorted(os.listdir(d)):
    if not f.endswith(".tflite") or f.endswith("_wi8.tflite"):
      continue
    p = os.path.join(d, f)
    it = Interpreter(model_path=p)
    sigs = it.get_signature_list()
    has_state = any("kv_cache" in n for sig in sigs.values() for n in sig["inputs"])
    if has_state:
      dec = p
    else:
      emb = p
  return emb, dec


def quant_decoder(src, dst, form="wi8fc", algo="minmax"):
  """form, of build_recipe: wi8fc (int8 dynamic FULLY_CONNECTED + int8 EMBEDDING_LOOKUP) or wi4b32_wi8 (int4 block-32
  FULLY_CONNECTED by algo, minmax | octav; int8 output head and EMBEDDING_LOOKUP). QWEN35_FLOAT_FC_REGEX (optional, ';;'-separated regexes) keeps the
  matching FULLY_CONNECTED ops float on top of that - the same lever as qwen35_work/convert_qwen35_hybrid.py: the GatedDeltaNet decay/gate
  heads could not take the CPU backend's run-time int8 activation quantization (2026-10-11 2B, 2026-10-12 0.8B); the shipped VL files carry
  'Linear_in_proj_(a|b);'. The scope a regex is matched against is the op's output tensor name + ';' (anchor with ';', not '$')."""
  from quantizer_compat import Quantizer
  float_fc = [rx for rx in os.environ.get("QWEN35_FLOAT_FC_REGEX", "").split(";;") if rx]
  recipe = build_recipe(form, algo=algo, float_fc_regexes=float_fc)
  if form != "wi8fc":
    # a block of 32 near-zero weights gets a zero or subnormal scale, which XNNPACK refuses (scripts/convert.py)
    from convert import install_int4_scale_floor
    install_int4_scale_floor({"decisions": {}})
  q = Quantizer(src, recipe)
  q.quantize().export_model(dst)
  return round(os.path.getsize(dst) / 1e6, 1)


def quant_wi8fc(src, dst):
  return quant_decoder(src, dst)


def main():
  MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-2B"
  OUT = sys.argv[2] if len(sys.argv) > 2 else "out/qwen35vl-decoder"
  os.makedirs(OUT, exist_ok=True)
  CACHE = int(os.environ.get("CACHE", "4096"))
  PREFILL = [int(x) for x in os.environ.get(
      "PREFILL", "1024,512,256,128,64,32,16,8,4,2,1").split(",")]

  if os.environ.get("SKIP_EXPORT") != "1":
    from quantizer_compat import checkout_export
    export = checkout_export()

    from mrope import install
    with install() if os.environ.get("QWEN35_MROPE") == "1" else nullcontext():
      export(
          model=MODEL,
          output_dir=OUT,
          quantization_recipe="",        # float; post-hoc wi8fc below (house rule)
          externalize_embedder=True,
          single_token_embedder=True,
          cache_length=CACHE,
          prefill_lengths=PREFILL,
          bundle_litert_lm=False,        # raw tflites; hand-assembled FastVlm bundle
          keep_temporary_files=True,
          use_jinja_template=False,
      )
    print("DECODER_EXPORT_DONE")

  print("tflites:", [f for f in os.listdir(OUT) if f.endswith(".tflite")])
  emb, dec = find_tflites(OUT)
  assert emb and dec, (emb, dec)
  print("embedder:", emb, "\nprefill_decode:", dec)

  res = {"embedder": emb, "prefill_decode": dec}
  form = os.environ.get("QWEN35_DECODER_RECIPE", "wi8fc")
  algo = os.environ.get("QWEN35_INT4_ALGO", "minmax")
  res["decoder_recipe"] = [form, algo]
  # the _wi8 names are what build_qwen35vl_bundle.py reads; with wi4b32_wi8 the decoder's linears are int4
  res["emb_wi8_mb"] = quant_decoder(emb, os.path.join(OUT, "embedder_wi8.tflite"), form, algo)
  res["dec_wi8_mb"] = quant_decoder(dec, os.path.join(OUT, "prefill_decode_wi8.tflite"), form, algo)
  print("QUANT_DONE", json.dumps(res))
  with open(os.path.join(OUT, "export_result.json"), "w") as f:
    json.dump(res, f, indent=2)


if __name__ == "__main__":
  main()
