#!/bin/bash
# One-command reproduction of every dense / reasoning LLM .litertlm shipped from this repo.
#
#   bash scripts/reproduce_llm.sh <model-key>     # reproduce one model -> out/<key>/model.litertlm
#   bash scripts/reproduce_llm.sh --list          # list model keys + one-line recipe
#   bash scripts/reproduce_llm.sh --all           # reproduce every model serially (heavy)
#
# Recipes reconstructed 2026-07-06 from cards/ + reports/ (see REPRODUCE.md
# for the full table, sources, and per-model caveats). The engine is
# scripts/export_simple_template.py; recipe legend:
#   BOCTAV4     = blockwise-32  int4 + OCTAV + int8 embedding  (best quality; Mac/Android)
#   BOCTAV4_128 = blockwise-128 int4 + OCTAV + int8 embedding  (iPhone / 4B: fits <2GiB section)
#   BMIX4 / BMIX4_128 = blockwise int4 (min-max, no OCTAV) + int8 embedding
# ENV: FORCE_SPM (BPE->SP tokenizer, auto FIX_ADDED_TOKENS for <think> models),
#      EXTERNALIZE_EMBEDDER (split embedding so 3B+ loads on iPhone), PHI3_STATIC_ROPE (Phi),
#      GPTQREC_GCD_FIX (GPTQ ingest), CACHE (KV length), PREFILL.
set -euo pipefail
# litert-torch writes the stop tokens in the iteration order of a Python set of strings, and LiteRT-LM 0.17.0+
# keeps or drops a reply's final punctuation mark by that order: pin the hash seed for every export below
# (scripts/convert.py does the same). `python -I` ignores it, so the exports here do not run under -I.
export PYTHONHASHSEED=0
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/venvs/ltconv040dev/bin/python}"
source_id=
if [[ "${1:-}" == --snapshot ]]; then
  # convert.py supplies the indexed key, its Hub id, the pinned snapshot and a
  # fresh workspace. Keep out/ and any model preparation local to this run.
  root=$PWD
  key=$2; source_id=$3; snapshot=$4
  mkdir "$5"
  cd "$5"
  for dir in scripts templates tools spark_work; do ln -s "$root/$dir" "$dir"; done
  mkdir src_models
  interpreter=$PY
  snapshot_python() {
    local arg
    local -a args=()
    for arg in "$@"; do
      if [[ "$arg" == "$source_id" ]]; then arg=$snapshot; fi
      args+=("$arg")
    done
    "$interpreter" "${args[@]}"
  }
  PY=snapshot_python
  set -- "$key"
fi
EXPORT="$PY scripts/export_simple_template.py"
SM=src_models

dl() { # dl <hf_id> <local_dir>  — download once if missing
  if [[ "$1" == "$source_id" ]]; then
    # The preparation may edit its copy (Phi edits config.json).
    cp -RL "$snapshot" "$2"
    return
  fi
  [ -d "$2" ] || $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$1', local_dir='$2')"
}

reproduce() {
  local key="$1"
  case "$key" in
  # ---- clean single-command exports ----
  fastcontext-4b)      EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT microsoft/FastContext-1.0-4B-SFT out/$key templates/chatml_simple.jinja BOCTAV4 ;;
  granite42-3b)        dl ibm-granite/granite-4.2-3b $SM/granite-4.2-3b
                       NO_START_TOKEN=1 EXTERNALIZE_EMBEDDER=1 CACHE=4096 PREFILL=1024,256,64,16,4,1 \
                         $EXPORT $SM/granite-4.2-3b out/$key templates/granite42_think.jinja BOCTAV4
                       $PY tools/add_thought_channel.py out/$key/model.litertlm out/$key/model_thought.litertlm --start '<think>' --end '</think>' ;;  # int8 ship = same env, recipe dynamic_wi8_afp32; thinking model — the channel add is part of the recipe
  minicpm5-2b)         RECIPES="int4 int8" OUT=out/$key bash minicpm_work/convert_minicpm5_2b.sh ;;  # shipped mlboydaisuke/MiniCPM5-2B-LiteRT (int8 ship = fp32 activations declared via scripts/set_activation_type.py); hybrid thinking; verbatim jinja (USE_JINJA) + thought channel; int4 needs the in-place zero-scale fix (13 dead layer-0 MLP rows); int8 = desktop/Android (2.33 GB main section); the int4 file is also litert-community/MiniCPM5-2B's int4
  minicpm5-2b-readme-int8) bash minicpm_work/export_minicpm5_2b_readme.sh dynamic_wi8_afp32 out/$key ;;  # litert-community/MiniCPM5-2B's int8 (2026-09-13): the LiteRT-LM models/minicpm5 README command as written, pbtext pinned to b5e34ab1; released litert-torch 0.9.4 (PY=<that venv>); in-graph int8 embedding + lm_head, one prefill signature (128), canonical template (thinking off unless the app turns it on)
  nanbeige4.1-3b)      FORCE_SPM=1 EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT Nanbeige/Nanbeige4.1-3B out/$key templates/chatml_simple.jinja BOCTAV4 ;;
  nanbeige4.2-3b)      FORCE_SPM=1 EXTERNALIZE_EMBEDDER=1 CACHE=4096 $PY scripts/convert_nanbeige42.py Nanbeige/Nanbeige4.2-3B out/$key templates/chatml_think.jinja BOCTAV4 ;;  # looped transformer (num_loops=2, 44 KV slots); dedicated script; sampling REQUIRED (temp 0.6/topk 20, greedy collapses); CPU backend (GPU delegate miscomputes this graph)
  olmo2-1b)            CACHE=4096 $EXPORT allenai/OLMo-2-0425-1B-Instruct out/$key templates/olmo2_simple.jinja BOCTAV4 ;;
  olmo2-7b)            CACHE=4096 EXTERNALIZE_EMBEDDER=1 $EXPORT allenai/OLMo-2-1124-7B-Instruct out/$key templates/olmo2_simple.jinja BOCTAV4 ;;  # desktop-only (>2GiB section)
  polaris-4b)          FORCE_SPM=1 EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT POLARIS-Project/Polaris-4B-Preview out/$key templates/qwen3_think.jinja BOCTAV4_128 ;;  # FORCE_SPM added 2026-08-25: the published bundle carries an SP_Tokenizer section, and FORCE_SPM is the only path that makes one from a BPE source
  qwen3-1.7b)          CACHE=4096 $EXPORT Qwen/Qwen3-1.7B out/$key templates/qwen3_think.jinja BOCTAV4 ;;  # ship dropped→private
  qwen3-4b-thinking)   EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT Qwen/Qwen3-4B-Thinking-2507 out/$key templates/qwen3_think.jinja BOCTAV4_128 ;;  # block128 ONLY
  qwen3-0.6b-wi4b32)   bash qwen3_work/export_qwen3_06b_wi4b32.sh out/$key ;;  # litert-community/Qwen3-0.6B's Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm (2026-09-20 refresh): stock litert-torch main 731ef0a export_hf with the GPU composites, pbtext pinned to a8178d7d (PY=<a litert-torch main venv>; the 0.9.4 wheel lacks --use_swiglu_composite); REF=<published file> compares every section
  qwen3-32b)           PY=$PY bash qwen3_32b_work/convert_qwen3_32b.sh out/$key; echo "REPRODUCED $key -> out/$key/qwen3_32b_int8_ekv4096.litertlm"; return ;;  # litert-community/Qwen3-32B (2026-11-09): stock litert-torch 0.10.0 export_hf with GPU composites from an F32 copy of the checkpoint and the fused q||k||v / gate||up written once as a file (prefuse_qwen3.py), int8 per-channel min-max weights for every FULLY_CONNECTED and the token table, fp32 GPU activations declared, LiteRT-LM v0.19.1's models/qwen3 LlmMetadata; PY = an env from mnn_pocket_work/requirements.txt; about 430 GB of disk at the quantize step's peak (F32_DIR / PREFUSED / EXPORT_DIR move the large files); REF=<published file> compares every section and its header items; QUANT=b128 / b32 builds the int4 variants that failed the accuracy check
  oc-e-non-v1)         PY=$PY bash ocenon_work/convert_oc_e_non_v1.sh out/$key; echo "REPRODUCED $key -> out/$key/i8, b32, b32h"; return ;;  # mlboydaisuke/Oc-e-Non-v1-LiteRT (2026-11-15): the qwen3-32b recipe run three times from one export of the bf16 checkpoint (no F32 copy, no prefused file): int8, Mixed INT4 b32, and the same Mixed INT4 with fp16 GPU activations declared (Q32_ACT=fp16); PY = an env from mnn_pocket_work/requirements.txt
  gpt-oss-120b)        PY=$PY bash gpt_oss_120b_work/convert_gpt_oss_120b.sh out/$key; echo "REPRODUCED $key -> out/$key/gpt_oss_120b_mixed_int4_ekv4096.litertlm"; return ;;  # litert-community/gpt-oss-120b (2026-11-10): the decoder written with the LiteRT Tensor API (one moe op per layer, int4 experts, GELU tanh without the clamps); ~300 GB of disk at the peak; PY = a venv with gpt_oss_120b_work/tools/requirements.txt; LAYERS=2 tests the later steps on ~6 GB of reads (fetch still downloads the 65.3 GB snapshot)
  mnn-pocket-0.3b)     PY=$PY bash mnn_pocket_work/convert_mnn_pocket_0_3b.sh out/$key; echo "REPRODUCED $key -> out/$key/MNN-Pocket-0.3B_int8.litertlm"; return ;;  # litert-community/MNN-Pocket-0.3B (2026-11-06): stock litert-torch 0.10.0 export_hf, int8 channelwise, GPU composites, prefill 128 / 1,024, KV 4,096, the source tokenizer.json, templates/mnn_pocket_0_3b.jinja (content parts + an empty-messages guard); PY = an env from mnn_pocket_work/requirements.txt (litert-lm-builder 0.18.1); REF=<published file> compares every section and its header items; ACT=fp32 LITERT_LM=<a litert-lm 0.19.1 CLI> declares fp32 GPU activations (scripts/set_activation_type.py)
  mnn-pocket-0.3b-attn-kv4096) ATTN=1 TYPE=generic_model KV=4096 PY=$PY bash mnn_pocket_work/convert_mnn_pocket_0_3b.sh out/$key; echo "REPRODUCED $key -> out/$key/MNN-Pocket-0.3B_int8.litertlm"; return ;;  # litert-community/MNN-Pocket-0.3B, the file of 2026-11-07 that replaced the first one: the same export with the attention composites (qkv_norm_rope, sdpa) and model type generic_model, KV 4,096; PY / REF as for mnn-pocket-0.3b
  mnn-pocket-0.3b-attn-kv2048) ATTN=1 TYPE=generic_model KV=2048 PY=$PY bash mnn_pocket_work/convert_mnn_pocket_0_3b.sh out/$key; echo "REPRODUCED $key -> out/$key/MNN-Pocket-0.3B_int8_ekv2048.litertlm"; return ;;  # the same repo's MNN-Pocket-0.3B_int8_ekv2048.litertlm (2026-11-07): as mnn-pocket-0.3b-attn-kv4096 with KV 2,048 (--cache_length and max_num_tokens)
  mnn-pocket-0.3b-npu) PY=$PY bash mnn_pocket_work/npu/convert_mnn_pocket_0_3b_npu.sh out/$key; echo "REPRODUCED $key -> out/$key/MNN-Pocket-0.3B_qualcomm_npu_ekv2048.litertlm"; return ;;  # the same repo's Qualcomm NPU file (SM8850): litert-torch npu_export stages 1-3 at commit 6d4c622 + mnn_pocket_work/npu's mask patch and rope range; PY = an environment of mnn_pocket_work/npu/requirements.txt (Python 3.14)
  mnn-pocket-0.3b-npu-sm8850) bash mnn_pocket_work/npu/aot_sm8850.sh out/$key; echo "REPRODUCED $key -> out/$key/MNN-Pocket-0.3B_qualcomm_sm8850_ekv2048.litertlm"; return ;;  # the same repo's SM8850 file (2026-11-07): the published NPU file compiled ahead of time for the SM8850 in docker (the image of lfm3audio_work/npu/Dockerfile, QAIRT 2.47.0); with REF= it compares the result with the published file by aot_compare.py and exits 1 unless they are the same computation
  r1-distill-qwen-1.5b) CACHE=4096 $EXPORT deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B out/$key templates/deepseek_r1_simple.jinja BOCTAV4 ;;
  r1-distill-qwen-7b)  CACHE=4096 EXTERNALIZE_EMBEDDER=1 $EXPORT deepseek-ai/DeepSeek-R1-Distill-Qwen-7B out/$key templates/deepseek_r1_simple.jinja BOCTAV4 ;;  # desktop-only
  smollm3-3b)          CACHE=4096 EXTERNALIZE_EMBEDDER=1 $EXPORT HuggingFaceTB/SmolLM3-3B out/$key templates/smollm3_think.jinja BOCTAV4 ;;
  twil-lm3)            # A SmolLM3-3B finetune, so it rides the smollm3 rail unchanged - only the
                       # model id differs. Non-commercial upstream license (webAI NC v1.0): if you
                       # redistribute the result, its SS3.1 requires you to carry LICENSE.md with it.
                       CACHE=4096 EXTERNALIZE_EMBEDDER=1 $EXPORT webAI-Official/TwIL-LM3 out/$key templates/smollm3_think.jinja BOCTAV4 ;;
  jan-nano)            EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT Menlo/Jan-nano out/$key templates/qwen3_think.jinja BOCTAV4_128 ;;  # template: qwen3_think (card didn't name it; chatml_simple = alt)
  vibethinker-3b)      CACHE=4096 EXTERNALIZE_EMBEDDER=1 $EXPORT WeiboAI/VibeThinker-3B out/$key templates/chatml_simple.jinja BOCTAV4 ;;  # block32 ONLY; runtime stop-token eos=[151643,151645]
  falcon3-3b)          CACHE=2048 $EXPORT tiiuae/Falcon3-3B-Instruct out/$key templates/falcon_simple.jinja BMIX4_128 ;;  # ship withheld/private (int4≠parity)
  llama32-3b)          EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT meta-llama/Llama-3.2-3B-Instruct out/$key templates/llama_simple.jinja BMIX4 ;;  # shipped via official litert-torch main
  spark-x2.5-1.7b)     # remote-code arch (spark2_5): patch the vendor modeling file for export first (attention-interface
                       # dispatch + transformers-5 fixes; eager math bit-identical), then the jinja-path driver. int8 = ship
                       # quality file; int4 (block-32, EXTERNALIZE_EMBEDDER required: tied vocab) = phone file.
    dl XHToken/Spark-X2.5-1.7B $SM/Spark-X2.5-1.7B
    python3 spark_work/patch_modeling.py $SM/Spark-X2.5-1.7B $SM/Spark-X2.5-1.7B-export
    $PY spark_work/convert_spark.py $SM/Spark-X2.5-1.7B-export out/$key-int8 templates/spark25_think.jinja dynamic_wi8_afp32
    EXTERNALIZE_EMBEDDER=1 $PY spark_work/convert_spark.py $SM/Spark-X2.5-1.7B-export out/$key templates/spark25_think.jinja BOCTAV4 ;;
  spark-x2.5-4b)       # same recipe; 6-signature ladder (every signature is charged engine memory on iOS), int4 = block-128
    dl XHToken/Spark-X2.5-4B $SM/Spark-X2.5-4B
    python3 spark_work/patch_modeling.py $SM/Spark-X2.5-4B $SM/Spark-X2.5-4B-export
    PREFILL=1024,256,64,16,4,1 $PY spark_work/convert_spark.py $SM/Spark-X2.5-4B-export out/$key-int8 templates/spark25_think.jinja dynamic_wi8_afp32
    PREFILL=1024,256,64,16,4,1 EXTERNALIZE_EMBEDDER=1 $PY spark_work/convert_spark.py $SM/Spark-X2.5-4B-export out/$key templates/spark25_think.jinja BOCTAV4_128 ;;
  spark-x2.6-1.7b)     # the X2.5 recipe on the X2.6 weights + the X2.6 template; int8 + int4-mlp (attention / MLP down /
                       # lm_head int8, MLP gate / up int4 b32), fp32 GPU activations, GPU-composite graph (needs PYT and
                       # LITERT_LM_CLI = the litert-lm 0.19.0 CLI; see REPRODUCE.md). Writes out/Spark-X2.6-1.7B_*.litertlm
    PY=$PY bash spark_work/x26_build.sh 1.7b; return ;;
  spark-x2.6-4b)       # same; int8 (the CPU file, no graph rewrite) + int4 b128 (GPU-composite graph), fp32 repack with
                       # the litert-lm 0.17.0 CLI (LITERT_LM_0170). Writes out/Spark-X2.6-4B_*.litertlm
    PY=$PY bash spark_work/x26_build.sh 4b; return ;;
  sarashina22-0.5b)    $PY sarashina_work/convert_sarashina.py sbintuitions/sarashina2.2-0.5b-instruct-v0.1 out/$key templates/sarashina_simple.jinja dynamic_wi8_afp32 ;;  # int8 ship; int4 ship = same line with BOCTAV4. Wrapper = HF tokenizer.json + NO_START_TOKEN + ladder/4096
  sarashina22-1b)      $PY sarashina_work/convert_sarashina.py sbintuitions/sarashina2.2-1b-instruct-v0.1 out/$key templates/sarashina_simple.jinja dynamic_wi8_afp32 ;;    # same

  # ---- needs a PREP step (extract text decoder / patch config / GPTQ ingest) ----
  ministral3-3b)       # Mistral3 multimodal -> extract text decoder first (generic extractor, same as reasoning)
    [ -f $SM/ministral3-3b-text/config.json ] || $PY scripts/extract_text_backbone.py mistralai/Ministral-3-3B-Instruct-2512 $SM/ministral3-3b-text
    EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT $SM/ministral3-3b-text out/$key templates/mistral_simple.jinja BOCTAV4 ;;
  ministral3-3b-reasoning)
    [ -d $SM/ministral-3-3b-reasoning-text ] || $PY scripts/extract_text_backbone.py mistralai/Ministral-3-3B-Reasoning-2512 $SM/ministral-3-3b-reasoning-text
    EXTERNALIZE_EMBEDDER=1 FORCE_SPM=1 CACHE=4096 $EXPORT $SM/ministral-3-3b-reasoning-text out/$key templates/mistral_simple.jinja BOCTAV4 ;;
  phi4-mini-reasoning) # LongRoPE->static (env) + sliding_window=None (config edit) before export
    dl microsoft/Phi-4-mini-reasoning $SM/phi4-mini-reasoning
    $PY -c "import json;p='$SM/phi4-mini-reasoning/config.json';c=json.load(open(p));c['sliding_window']=None;json.dump(c,open(p,'w'),indent=2)"
    PHI3_STATIC_ROPE=1 EXTERNALIZE_EMBEDDER=1 CACHE=4096 $EXPORT $SM/phi4-mini-reasoning out/$key templates/phi_simple.jinja BOCTAV4 ;;
  qwen25-3b)           # 2-step: dequantize the official GPTQ-int4 ckpt (fp32clip lands the grid on
                       # the +/-7 levels), then BMIX4_128 min-max re-derives those scales exactly.
                       # (The original ship used recipes/gptqrec_int4_block128.json + GPTQREC_GCD_FIX,
                       # but current ai_edge_quantizer rejects blockwise dequant-recovery; BMIX4_128 is
                       # the version-robust path the ingest script's own docstring recommends.)
    [ -d $SM/qwen25-3b-gptq-dequant ] || $PY scripts/ingest_gptq_dequant.py Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 Qwen/Qwen2.5-3B-Instruct $SM/qwen25-3b-gptq-dequant fp32clip
    CACHE=4096 $EXPORT $SM/qwen25-3b-gptq-dequant out/$key templates/chatml_simple.jinja BMIX4_128 ;;  # personal-namespace only (NC license)

  decider-0.8b)        bash decider_work/reproduce.sh out/$key ;;  # fp16 exact + dynamic int8; System One decision model, readout = decider_work/scripts/systemone_litert.py (probability gate, not the 8-question gate)
  s1-mini)             $PY s1mini_work/convert_s1mini.py out/$key ;;  # int8 ONLY (int4 flips punctuation + slower); dedicated script: bakes required system prompt + non-thinking scaffold, strips composite token_str stops; gate with s1mini_work/gate_normalize.py, NOT the 8-question gate

  agents-a1-4b)       "$PY" agents_a1_work/build_bundles.py --prepare --download --output "out/$key"; return ;;  # same float parent -> int8 + mixed int4 b32; dual-form XML/tools/thinking template, fp32 activations
  qwen35-4b-3d-coder-kv16k) QWEN35_CACHE_LENGTH=16384 QWEN35_PREFILL_LADDER=256,16,1 bash qwen35_work/convert_qwen35_4b_int4.sh ccore/Qwen3.5-4B-3D-Coder "out/$key"; return ;;  # litert-community/Qwen3.5-4B-3D-Coder, the KV 16,384 file (prefill 256,16,1); Mixed INT4 b32, repo tokenizer.json, thinking-off template, fp32 activations; env QWEN35_PY / RUN_PY / LITERT_LM / CHECK_PY / EXEC_META_LITERT_LM (REPRODUCE.md)
  qwen35-0.8b-gpu-composite) bash qwen35_work/export_qwen35_08b_gpu_composite.sh out/$key ;;  # the 2026-11-05 file for the GPU on litert-lm 0.19.0; 8 to 25 min on an M4 Max, up to 22.6 GB resident, + the venv and the checkpoint
  qwen35-4b-gpu-composite) bash qwen35_work/export_qwen35_4b_gpu_composite.sh "out/$key"; return ;;  # the two 2026-11-14 files for the GPU on litert-lm 0.19.x (int8, Mixed INT4) from one float export; about 60 GB of disk, 25 GB of memory
  qwen35-9b-gpu-composite) bash qwen35_work/export_qwen35_9b_gpu_composite.sh "out/$key"; return ;;  # the two 2026-11-14 files for the GPU on litert-lm 0.19.x (int8, Mixed INT4) from one float export; about 145 GB of disk, 48 GB of memory
  qwen35-4b-3d-coder-kv32k) QWEN35_CACHE_LENGTH=32768 QWEN35_PREFILL_LADDER=1024,256,64,16,4,1 bash qwen35_work/convert_qwen35_4b_int4.sh ccore/Qwen3.5-4B-3D-Coder "out/$key"; return ;;  # the same repo's KV 32,768 file (the Qwen3.5-4B ladder)
  *) echo "unknown model key: '$key' (run --list)"; return 2 ;;
  esac
  echo "REPRODUCED $key -> out/$key/model.litertlm"
}

KEYS="agents-a1-4b qwen3-32b oc-e-non-v1 mnn-pocket-0.3b mnn-pocket-0.3b-attn-kv4096 mnn-pocket-0.3b-attn-kv2048 mnn-pocket-0.3b-npu mnn-pocket-0.3b-npu-sm8850 qwen35-0.8b-gpu-composite qwen35-4b-gpu-composite qwen35-9b-gpu-composite qwen35-4b-3d-coder-kv16k qwen35-4b-3d-coder-kv32k fastcontext-4b granite42-3b minicpm5-2b s1-mini nanbeige4.1-3b nanbeige4.2-3b olmo2-1b olmo2-7b polaris-4b qwen3-0.6b-wi4b32 qwen3-1.7b qwen3-4b-thinking \
r1-distill-qwen-1.5b r1-distill-qwen-7b smollm3-3b twil-lm3 jan-nano vibethinker-3b falcon3-3b llama32-3b \
ministral3-3b ministral3-3b-reasoning phi4-mini-reasoning qwen25-3b spark-x2.5-1.7b spark-x2.5-4b spark-x2.6-1.7b spark-x2.6-4b"

case "${1:-}" in
  --list|"") echo "model keys:"; for k in $KEYS; do echo "  $k"; done;
             echo; echo "see REPRODUCE.md for the full recipe table + caveats" ;;
  --all)     for k in $KEYS; do echo "=== $k ==="; reproduce "$k"; done ;;
  *)         reproduce "$1" ;;
esac
