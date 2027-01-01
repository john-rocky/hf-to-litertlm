#!/usr/bin/env python3
"""Thin gated wrapper around the stock litert-torch export.

    uv sync
    uv run python scripts/convert.py <hf_model_id> [--revision SHA] [--recipe int8|int4]
                                     [--out DIR] [--min-correct N] [--smoke] [--check] [--task text|asr|vlm|tts|image-tagger|ocr-line-reader|forecast|parler-tts|document|multimodal-embed|overtone]

-> out/<name>/<name>_<recipe>.litertlm, <name>.lock.json, convert_report.json.

Qwen3.5 with vision_config and vision tensors builds a fast_vlm image bundle and runs CPU text and image checks.
--task vlm requires that route. --task text selects the decoder alone for Qwen3.5.
--task asr (or a standalone speech recognition model_type in config.json) takes scripts/asr_route.py
instead: a Parakeet, Cohere Transcribe or Whisper checkpoint -> one .litertlm with Speech2TextMetadata, the form of
litert-torch PR #1426, gated through MediaPipe's AudioTranscriber (docs/asr-route.md).
Qwen3-ASR uses an audio-in LLM bundle checked against transformers on CPU.
The pinned Granite Speech NAR route writes LiteRT graphs and a host (docs/granite-nar.md).

Chotu-TTS uses scripts/chotu_route.py (streaming ONNX, docs/chotu-tts.md).
Caramel-2 uses scripts/caramel_route.py (two 48 kHz voices, docs/caramel-tts.md).
Full VoxCPM2 checkpoints use scripts/voxcpm2_route.py (48 kHz default voice, docs/voxcpm2.md).
--task tts (or model_type qwen3_tts / spero-tts in config.json) takes scripts/tts_route.py: a Qwen3-TTS 12 Hz
checkpoint, or a LoRA release on one, -> the talker / code predictor / codec .tflite files and host tables that
tts/qwen3_tts_runner.py drives, gated against the author's qwen-tts output (docs/tts-route.md).

The lock (docs/one-command-lock.md) pins the source (repo, commit, size and sha256 of every
file the export read, each checked against the Hub's tree), the export call, the toolchain
(every installed package, uv.lock's sha256) and the output (file and section sha256). The
builder's random uuid and now() timestamp are replaced in this process by values derived from
the source, so `scripts/verify_lock.py <lock>` can rebuild the same bytes. A failure ends with
one line on stderr, `FAIL <stage>: <op or first error line> -> next: <hint>` (hints:
scripts/failure_hints.json), and the same fields in convert_report.json["failure"].

Measured basis (2026-08-24): stock `export(model, output_dir)` with no other
arguments converts untouched finetunes correctly on both the model_ext path
(qwen3: QVikhr-3-1.7B) and the generic path (smollm3: a SmolLM3-3B finetune;
2026-08-25 adds MiniCPM5-1B derivatives — plain llama, default path, 7/8,
template byte-equal, A≡B) —
the derivative's own chat template is embedded verbatim (including a
`chat_template.jinja` that tokenizer_config.json doesn't reference) and the
runtime applies it (greedy A/B/C proof). So this wrapper adds NO per-model
template or architecture handling (item 6 is one generic, proven content-form
adaptation for the runtime). It adds only:

  1. an entry gate — refuse, with a structured reason, what stock export
     cannot convert honestly (gated repos, remote-code architectures,
     pre-quantized weights); never convert on a guess. "Remote-code" means
     auto_map for a model_type transformers does NOT register: when it does
     register one, the repo's Python is a back-compat shim that never loads
     (measured 2026-08-25 on Nemotron-3-Nano-4B).
     Adapter (LoRA/PEFT)
     repos are no longer refused: the adapter is merged into its base
     (peft merge_and_unload, measured 2026-08-24 bitwise == W + (a/r)*BA)
     into a temporary hub-format dir and stock-exported from there — unless
     the BASE is gated/remote-code/pre-quantized, which still refuses;
  2. two opt-ins — EXTERNALIZE_EMBEDDER when the model is >=3B params (keeps
     the main weights section under the iOS ~2GiB mmap limit), and the proven
     int4 recipe (blockwise-32 OCTAV + int8 embedding) behind --int4;
  3. an exit gate — for a base checkpoint or a model with no chat template, compare eight raw-text
     continuations with the source model in float32 on CPU. Otherwise run scripts/verify_quality.py
     (8 questions, bar 6/8, or the source
     model's own score when --reference gives its float32 answers and it is lower). A failed
     chat check on a stock or family bundle compares the pinned, unchanged source in float32
     when it has a chat template and transformers can load it without repo code. The report
     and failure line give the source score and any lost correct answers, or why the comparison
     could not run. The automatic source load for both gates and --source-check allows known
     counts up to 4B. Above 4B through 8.5B it needs four bytes per parameter plus 6 GiB
     available at the time of the load, using Linux MemAvailable and any tighter cgroup v2 limit.
     Without a memory reading only known counts up to 4B are allowed. The chat comparison
     never lowers the bar. With --source-check the source model is
     screened before the export, its replies cut short unless one starts to loop, and for a
     template that ends a turn with one special token, a source whose whole final answer
     loops is refused unconverted. The chat check uses a
     3200-token budget for <think> models so a long thought is not scored as
     degeneracy; plus a template lint that WARNS (does not block) when the
     embedded Jinja needs Python-style methods — current runtimes render
     them (verified 2026-08-24 on Mac 0.16.0 and an Android main build),
     pre-2026 runtimes may die on the first message;
  4. hybrid routing (HYBRID_STOCK) — architectures the stock export handles
     only in specific envs (Qwen3.5/GatedDeltaNet: litert-torch main, not any
     released wheel) are refused with the env action when the installed
     litert-torch lacks the model_ext, gate on --backend cpu (their stock
     bundles are not GPU-delegable), and at >=3B export with the shipped 4B's
     reduced 7-signature prefill ladder. Measured 2026-08-24: base 0.8B 6/8;
     numind/NuExtract3 (4.5B finetune) 8/8 with template byte-equal and
     greedy A/B/C proven.

  5. one source normalization — hunyuan_v1_dense's `rope_scaling` or `rope_parameters` (dynamic +
     alpha) resolves to a STATIC rope in transformers, but the leftover
     data-dependent growth branch kills torch.export; the baked-theta
     snapshot it exports instead is bitwise-equal to the HF reference
     (measured 2026-08-27, see normalize_static_alpha_rope).
  6. the template the 0.18 runtime can render — litert-lm 0.18.0 renders on
     native minijinja values: content is a list of text parts and a map has no
     Python methods, so a transformers template drops the message (Qwen3-1.7B:
     the user turn rendered empty), raises (SmolLM2: str + list; gemma-4-E2B-it:
     "map has no method named get") or prints the list. Only when it must, the
     template gets .get('k') -> ['k'] and then the dual form (LiteRT-LM's
     format_content on every content read), and goes into the export only once
     the runtime's render equals transformers' byte for byte on four
     conversations; after the export the runtime's own render must equal it too
     (prepare_template, check_runtime_template, scripts/chat_template_dual.py).
  7. one toolchain-skew shim — litert-torch 0.9.4 writes a Gemma4 metadata
     field litert-lm-builder 0.18.0 dropped; the one assignment is skipped
     when both are installed. 0.11.1 no longer assigns it (builder_compat).
  8. remote-code families with a static writer in this repo (scripts/remote_code.py
     RECIPES; klm -> klm_work/, raon1_nano -> raon_work/, coatl -> coatl_work/): the recipe reads the repo's config,
     tokenizer and safetensors, never its Python, and the bundle gates on CPU. Each
     recipe is pinned to the git blob ids of the repo code it was written from and
     checked against (8 of 8 questions with identical greedy ids); a repo whose code
     differs is refused as remote code, as is every other remote-code architecture.

Exit codes: 0 = converted and gate passed, 1 = converted but gate (or check) failed,
2 = stopped at the entry gate (fetch / gate stage; refusals also print their JSON),
3 = failed in the pipeline (load / trace / convert / quantize / bundle, or past --max-minutes),
75 = Hub rate limit persisted after two waits.
Every run writes <out>/convert_report.json with the decisions taken.
"""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout, suppress
import datetime
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from subprocess import PIPE
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundle_types import export_bundle, pack_bundle  # noqa: E402
from chat_turns import TIMEOUT as CHAT_TURN_TIMEOUT  # noqa: E402
from chat_turns import (check_in_child as check_chat_turns, failure_message as chat_turn_failure,
                        packed_llm_metadata, skipped as skip_chat_turns)  # noqa: E402
from runtime_tokenizer import clear_tokenizer_batch_options  # noqa: E402
from source_files import verified_tree_files  # noqa: E402
from failure_line import failure, first_line, format_line  # noqa: E402
import hub_retry  # noqa: E402
from verify_quality import DEFAULT_VERIFIER  # noqa: E402
import asr_route  # noqa: E402
import w2v_ctc_route  # noqa: E402
import inkling2_route  # noqa: E402
import trelis_stream_route  # noqa: E402
import chronos3_route  # noqa: E402
import kokoro_route  # noqa: E402
import diarization_route  # noqa: E402
import parler_route  # noqa: E402
import phonon_tts_route  # noqa: E402
import chotu_route  # noqa: E402
import caramel_route  # noqa: E402
import irodori_route  # noqa: E402
import mrt3_route  # noqa: E402
import sam3_route  # noqa: E402
import mirage_route  # noqa: E402
import paddleocr_vl_route  # noqa: E402
import unlimited_ocr_route  # noqa: E402
import pleias_ocr_route  # noqa: E402
import nemoparse_route  # noqa: E402
import needle3_route  # noqa: E402
import mmembed_route  # noqa: E402
import segmentation_route  # noqa: E402
import pixai_route  # noqa: E402
import waraqa_route  # noqa: E402
import openocrv2_route  # noqa: E402
import voice_isolator_route  # noqa: E402
import overtone_route  # noqa: E402
import vlm_route  # noqa: E402
import tts_route  # noqa: E402
import voxcpm2_route  # noqa: E402
import gemma4_v2  # noqa: E402
import remote_code  # noqa: E402
# Keep the EOS helpers available to callers of the converter.
from chat_template_dual import inline_eos_token, prove, replace_eos_variable  # noqa: E402, F401

REPO_ROOT = Path(__file__).resolve().parent.parent
INT4_RECIPE = REPO_ROOT / "recipes" / "qwen3_int4_block32_octav.json"
VERIFY = REPO_ROOT / "scripts" / "verify_quality.py"
CLI_VERIFIER = REPO_ROOT / "scripts" / "litert_lm_cli_verifier.py"
CURATED_INDEX = REPO_ROOT / "recipes" / "curated_index.json"
PINNED_ENV = REPO_ROOT / ".venv"
# The hf-to-litertlm package (pypi/) runs these files from its own unpacked copy and sets
# HF_TO_LITERTLM_PACKAGE to its version: outputs then go under the caller's directory.
PACKAGE = os.environ.get("HF_TO_LITERTLM_PACKAGE")
OUT_ROOT = Path.cwd() / "out" if PACKAGE else REPO_ROOT / "out"
PACKAGE_COMMAND = "hf-to-litertlm"
REPO_COMMAND = "uv run python scripts/convert.py"
COMMAND = PACKAGE_COMMAND if PACKAGE else REPO_COMMAND
REPO_URL = "https://github.com/john-rocky/hf-to-litertlm"
CAPPED_CHILD_ENV = "HF_TO_LITERTLM_CAPPED_CHILD"
FUSED_WORK_ENV = "HF_TO_LITERTLM_FUSED_WORK"
# PYTHONHASHSEED of every run (see the __main__ block); the lock records it
HASH_SEED = os.environ.get("HF_TO_LITERTLM_HASH_SEED", "0")
LOCK_VERSION = 1

# --recipe -> the export's quantization_recipe. int8 is the export's own default
# (dynamic_wi8_afp32); int4 is the proven blockwise-32 OCTAV recipe file. int8-wo is
# litert-quantizer's weight_only_wi8_afp32: the same channelwise int8 weights, dequantized to
# float32 before each layer, so no activation is quantized. It is for a model whose greedy text
# leaves the float32 source's under dynamic int8 at a token the source picks by a clear margin
# (a dynamic int8 graph moved such a winner by 0.25 logits; the weight-only graph kept it).
# It is slower on the CPU than int8.
RECIPES = {"int8": "dynamic_wi8_afp32", "int8-wo": "weight_only_wi8_afp32",
           "int4": str(INT4_RECIPE), "gpu": str(REPO_ROOT / "recipes" / "fp16_gpu.json")}
QUANT_NAMES = {"int8": "default_int8", "int8-wo": "weight_only_int8", "int4": "int4_block32_octav",
               "gpu": "fp16_gpu"}
# The export's defaults (litert-torch 0.9.4 ExportableModuleConfig), passed explicitly so the
# lock pins them even if a later release moves a default.
# Use the source tokenizer and generation config. A 0.11 family metadata
# override bypasses build_llm_metadata, including the GPU suppression hook.
# A zero token override keeps the actual cache length. None would be
# discarded by export(), restoring its unconditional 4096-token override.
SOURCE_METADATA = {"litert_lm_llm_metadata_override": None, "use_jinja_template": True,
                   "llm_metadata_max_num_tokens_override": 0}
EXPORT_DEFAULTS = {**SOURCE_METADATA, "prefill_lengths": [128], "cache_length": 4096,
                   "externalize_weights": False, "apply_gpu_composites": False, "prefill_logits": False}
# Top-level files the stock export reads besides the weights (configs, tokenizer, template).
SOURCE_SUFFIXES = (".json", ".txt", ".model", ".jinja", ".tiktoken")
# The decisions of the post-export guards; they change bytes, so the lock carries them.
POST_EXPORT_KEYS = ("stop_tokens_added", "start_token", "start_token_bos", "executor_metadata", "thought_channel")

_REPORT = None  # the run's report, so fail() can record the failure in it
_T0 = time.time()

# Python-style constructs in vendor Jinja that old minijinja builds could not
# render. Current runtimes render all of these (measured 2026-08-24).
PY_METHOD_RE = re.compile(
    r"\.(get|startswith|endswith|split|rsplit|replace|strip|lstrip|rstrip|items|keys|values|append)\s*\("
)

# Hybrid architectures the stock export converts correctly, but only in specific
# environments — keyed by config.json model_type, value = the model_ext module
# the export needs. Measured 2026-08-24 on Qwen/Qwen3.5-0.8B:
#   - released litert-torch 0.9.3 has no qwen3_5 model_ext; its generic path
#     dies mid-trace (LiteRTLMConvCacheLayer.update_conv_state TypeError).
#     litert-torch main (0.10.0.dev, pip install from git) exports it stock,
#     template embedded verbatim, ExecutorMetadata emitted, CPU gate 6/8 PASS.
#   - released 0.9.4 DOES ship the qwen3_5 exportables (the ext check passes
#     there), but its stock output is degenerate — endless token repetition on
#     a 2B export, cause not isolated (measured 2026-08-25). The exit gate
#     catches it; until isolated, export Qwen3.5 from main.
#   - the stock bundle is CPU-only: the GPU delegate rejects the GatedDeltaNet
#     kernel (invalid TRANSPOSE permutation) and the verifier's default engine
#     path fails outright instead of falling back — the exit gate must run
#     --backend cpu. (The GPU-delegable shipped models come from the per-model
#     recipe in qwen35_work/, not from this stock path.)
HYBRID_STOCK = {
    "lfm2_moe": "litert_torch.generative.export_hf.model_ext.lfm2.short_conv",
    "qwen3_5": "litert_torch.generative.export_hf.model_ext.qwen3_5",
    "qwen3_5_text": "litert_torch.generative.export_hf.model_ext.qwen3_5",
}

def native_model_type(model_type):
    """True when the installed transformers registers this model_type natively.
    A repo that declares auto_map AND a registered model_type ships the repo
    code as a back-compat shim for older transformers: without
    trust_remote_code the library implementation loads and the repo code is
    never imported (measured 2026-08-25 on nvidia/NVIDIA-Nemotron-3-Nano-4B-
    BF16 — AutoConfig returns transformers' native NemotronHConfig). Only an
    UNREGISTERED model_type actually requires executing the repo's code."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    return model_type in CONFIG_MAPPING_NAMES


def causal_model_types():
    """Read the installed literal table without importing the modeling stack."""
    import ast
    import importlib.util

    if "transformers.models.auto.modeling_auto" not in sys.modules:
        try:
            root = Path(importlib.util.find_spec("transformers").origin).parent
            source = (root / "models/auto/modeling_auto.py").read_text(encoding="utf-8")
            for node in ast.parse(source).body:
                match node:
                    case ast.Assign(targets=[ast.Name(id="MODEL_FOR_CAUSAL_LM_MAPPING_NAMES")],
                                    value=ast.Call(func=ast.Name(id="OrderedDict"), args=[pairs])):
                        return dict(ast.literal_eval(pairs))
        except Exception:
            pass  # Fall back to the public mapping for other installation layouts.
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    return MODEL_FOR_CAUSAL_LM_MAPPING_NAMES


def has_exporter_extension(model, cfg):
    """Check registered types, then checkpoint metadata, as in export.py:368-413."""
    # Imported before the redirect, because its progress output looks for color support on stdout at import.
    import litert_torch  # noqa: F401

    # Transformers prints [ERROR] lines about its own docstrings to stdout on this first import.
    with redirect_stdout(io.StringIO()):
        from litert_torch.generative.export_hf.model_ext.extension import (
            get_model_extension, infer_model_type_from_extensions, text_config_dict,
        )

    for candidate in (cfg.get("model_type"), text_config_dict(cfg).get("model_type")):
        if candidate and get_model_extension(candidate) is not None:
            return True

    # export.py:96-101. With no root model_index.json, text_to_image uses the root config too.
    for task in (None, "text_to_image", "text_to_speech", "any_to_any"):
        inferred = infer_model_type_from_extensions(model, task=task, config_dict=dict(cfg))
        if inferred:
            return get_model_extension(inferred) is not None
    return False


def check_text_loader(report, cfg, info):
    """Refuse automatic text dispatch only when the root config rules out a loader."""
    decisions = report["decisions"]
    mt = cfg.get("model_type")
    if "model_type" in cfg and not isinstance(mt, str):
        decisions["loader_check_skipped"] = "model_type is not a string"
        return
    if (mt in HYBRID_STOCK or mt in HYBRID_RECIPE or mt in HYBRID_EXEC_RETROFIT
            or mt in ("qwen3_5_moe", "qwen3_5_moe_text", "qwen3_vl")):
        return
    if "configuration_files" in cfg:
        decisions["loader_check_skipped"] = "configuration_files"
        return
    # export.py:307-329,393-399 can match text_to_image using a separate model_index.json.
    try:
        siblings = info.siblings
        names = [s.rfilename for s in siblings] if isinstance(siblings, (list, tuple)) else None
    except Exception:
        names = None
    if names is None or not all(isinstance(name, str) and name for name in names):
        decisions["loader_check_skipped"] = "file listing unavailable"
        return
    if "model_index.json" in names:
        decisions["loader_check_skipped"] = "model_index.json"
        return
    if mt:
        try:
            if mt in causal_model_types():
                return
        except Exception as exc:
            decisions["loader_check_skipped"] = type(exc).__name__
            return
    try:
        if has_exporter_extension(report["model"], cfg):
            return
    except Exception as exc:
        decisions["exporter_lookup_unavailable"] = dict(model_type=mt, exception=type(exc).__name__)
        return

    try:
        known = mt and native_model_type(mt)
        tag = getattr(info, "pipeline_tag", None)
    except Exception as exc:
        decisions["loader_check_skipped"] = type(exc).__name__
        return
    if not isinstance(tag, str):
        tag = None
    hint = None
    if tag == "automatic-speech-recognition":
        hint = "see README.md for the speech recognition models that this converter takes"
    elif tag in ("text-to-speech", "text-to-audio"):
        hint = "see README.md for the speech synthesis models that this converter takes"
    elif tag in ("feature-extraction", "sentence-similarity"):
        hint = "for supported text encoders run python scripts/convert_encoder.py <repo> --out <dir> in a checkout"
    elif tag == "time-series-forecasting":
        hint = "choose amazon/chronos-3-base or amazon/chronos-3-large, the two checkpoints that --task forecast converts"
    elif tag == "image-classification":
        hint = "choose pixai-labs/pixai-tagger-v1.0, the checkpoint that --task image-tagger converts"
    note = f" (Hub task is {tag})" if hint else ""
    hint = hint or "in a checkout see 'From the original model' in tools/fast/README.md for the model types that tools/fast can convert; if it does not take yours, choose a checkpoint with a model_type supported by AutoModelForCausalLM"
    if not mt:
        reason, detail = "no_model_type", "config.json has no model_type"
        if "model_type" in cfg:
            detail = "config.json has an empty model_type"
        elif "pretrained_cfg" in cfg:
            detail += ". Its pretrained_cfg identifies a timm image model (timm_wrapper)"
    elif not known:
        reason = "unknown_model_type"
        detail = f"installed Transformers does not recognize model_type {mt!r}{note}"
    else:
        reason = "no_causal_lm"
        detail = f"Transformers has no AutoModelForCausalLM for model_type {mt!r}{note}"
        inner = cfg.get("text_config")
        if mt == "mistral3" and isinstance(inner, dict) and inner.get("model_type") == "ministral3":
            hint = ("use --curated in a checkout for the indexed recipe (converts the language decoder only)"
                    if decisions.get("curated_recipe") else
                    "in a checkout run python scripts/extract_ministral3_text.py <snapshot> <out>, then export <out> as REPRODUCE.md shows for ministral3-3b")
    refuse(report, reason, detail, hint + ". --task text skips this check")


def repo_only_class(cfg, files):
    """The model class the config names when only the repo's own modeling file can hold it and no auto_map says so.
    transformers then builds the model_type's class in silence: 1bitLLM/bitnet_b1_58-3B (BitnetForCausalLM on
    model_type llama, weights rounded to -1/0/1 in forward) loaded as a plain Llama writes nonsense, and a bundle
    of it agrees with that source on every check. An auto_map repo has its own rules."""
    import transformers
    if cfg.get("auto_map") or not any(re.search(r"(^|/)modeling_[^/]+\.py$", f) for f in files):
        return None
    names = cfg.get("architectures")
    names = [a for a in names if a and isinstance(a, str)] if isinstance(names, list) else []
    if any(isinstance(getattr(transformers, a, None), type) for a in names):  # an alias beside a library class
        return None
    return names[0] if names else None


# Hybrid families NO released litert-torch converts at all — the wheels ship
# no Mamba2 cache layer (0.9.4: zero mamba support; measured 2026-08-25 on a
# granite-4.0-h-350m finetune: the generic path maps the mamba layers to the
# qwen3.5-era linear-attention cache and dies before tracing with
# AttributeError: 'GraniteMoeHybridConfig' object has no attribute
# 'linear_key_head_dim'). This repo carries a pinned patched checkout + a
# family recipe script instead; convert.py routes to it when the checkout is
# present and refuses with the exact setup command when it is not.
HYBRID_RECIPE = {
    "granitemoehybrid": {
        "script": "granite_work/convert_granite4h.py",
        "checkout": "granite_work/litert-torch-granite",
        "setup": (
            "cd granite_work && "
            "git clone https://github.com/google-ai-edge/litert-torch litert-torch-granite && "
            "git -C litert-torch-granite fetch origin 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-granite checkout 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-granite apply \"$(pwd)/granite_hybrid_litert_torch.patch\""
        ),
        # granite's template has no leading BOS; the engine-prepended
        # start_token measurably flips 350M-scale greedy decoding
        # (REPRODUCE: the granite-4.0-h-350m start_token lesson)
        "drop_start_token": "granite_work/drop_start_token.py",
    },
    "falcon_h1": {
        "script": "falcon_h1_work/convert_falcon_h1.py",
        "checkout": "falcon_h1_work/litert-torch-falcon",
        "setup": (
            "cd falcon_h1_work && "
            "git clone https://github.com/google-ai-edge/litert-torch litert-torch-falcon && "
            "git -C litert-torch-falcon fetch origin 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-falcon checkout 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-falcon apply \"$(pwd)/falcon_h1_litert_torch.patch\""
        ),
        # no start_token drop: the shipped Falcon-H1 bundles keep it and gate
        # clean (6-8/8 with HF-identical text) at every size
    },
    "zamba2": {
        "script": "zamba2_work/convert_zamba2.py",
        "checkout": "zamba2_work/litert-torch-zamba2",
        "setup": (
            "cd zamba2_work && "
            "git clone https://github.com/google-ai-edge/litert-torch litert-torch-zamba2 && "
            "git -C litert-torch-zamba2 fetch origin 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-zamba2 checkout 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-zamba2 apply \"$(pwd)/zamba2_litert_torch.patch\""
        ),
    },
    "nemotron_h": {
        "script": "nemotron_h_work/convert_nemotron_h.py",
        "checkout": "nemotron_h_work/litert-torch-nemotron",
        "setup": (
            "cd nemotron_h_work && "
            "git clone https://github.com/google-ai-edge/litert-torch litert-torch-nemotron && "
            "git -C litert-torch-nemotron fetch origin 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-nemotron checkout 115a13607c730c81018bb9789138a3e5e5119e3d && "
            "git -C litert-torch-nemotron apply \"$(pwd)/nemotron_h_litert_torch.patch\""
        ),
    },
}


def zamba2_preport_guard(report, cfg):
    """Zamba2 derivatives finetuned from Zyphra's ORIGINAL release are
    serialized in the pre-transformers-port format: config vocabulary from the
    4.43 era (layers_block_type ['m','g'], state_size, use_mamba_kernels...)
    AND the old weight layout (model.mamba_layers.*). Current transformers
    rejects the config outright (strict validate_layer_type), and under a
    translated config the state_dict is still a different generation
    (measured 2026-08-25 on ssmits/Zamba2-1.2B-instruct-Dutch: 684 missing /
    404 unexpected keys). No thin bridge is honest here — refuse before
    downloading a checkpoint no modern stack can construct."""
    lbt = (cfg or {}).get("layers_block_type") or []
    if set(lbt) & {"m", "g"}:
        refuse(report, "preport_serialization",
               "the checkpoint is serialized in the pre-port Zamba2 format "
               "(transformers 4.4x-era config vocabulary and model.mamba_layers.* "
               "weight layout) — current transformers cannot construct it, so no "
               "converter downstream of transformers can either",
               "ask the model author to re-serialize: load with transformers <=4.48 "
               "and save_pretrained with >=4.49, then convert the re-serialized repo")

def normalize_static_alpha_rope(report, model_id, cfg, out_dir, revision=None, *, check=False):
    """hunyuan_v1_dense ships dynamic alpha in rope_scaling or rope_parameters, but
    transformers 5.14.1 resolves it STATICALLY at init —
    modeling_hunyuan_v1_dense ("DynamicNTKAlphaRotary - unique to this model")
    computes base = rope_theta * alpha**(head_dim/(head_dim-2)) once. The
    forward still carries the generic @dynamic_rope_update growth branch, and
    its data-dependent `seq_len > max_seq_len_cached` guard is what kills
    torch.export (GuardOnDataDependentSymNode on Eq(u0, 1), measured
    2026-08-27 on tencent/Hy-MT2-1.8B). Baking the resolved base into
    rope_theta and dropping rope_scaling / rope_parameters is bitwise-identical to the HF
    reference (inv_freq and teacher-forced logits, measured) for all
    seq_len <= max_position_embeddings — the dropped branch only fires past
    that, far beyond any bundle context. Returns a local hub-format dir whose
    config carries the baked value; everything else symlinks into the HF
    cache."""
    if cfg.get("model_type") != "hunyuan_v1_dense" or not cfg.get("head_dim"):
        return None
    rope = cfg.get("rope_scaling")
    # Resaved configs keep theta inside rope_parameters. The initial alpha frequencies
    # cover the whole export when its cache cannot reach the growth branch.
    if not rope and EXPORT_DEFAULTS["cache_length"] <= (cfg.get("max_position_embeddings") or 0):
        rope = cfg.get("rope_parameters")
    if not rope or rope.get("rope_type", rope.get("type")) != "dynamic" or not rope.get("alpha"):
        return None
    if check:
        report["decisions"]["rope_normalization"] = "would_apply_static_alpha_bake"
        return None

    from huggingface_hub import snapshot_download
    from transformers.models.hunyuan_v1_dense.configuration_hunyuan_v1_dense import HunYuanDenseV1Config
    snap = Path(snapshot_download(model_id, revision=revision,
                                  ignore_patterns=["*.png", "*.jpg", "train/*"]))
    norm = out_dir / "rope_normalized_src"
    norm.mkdir(parents=True, exist_ok=True)
    for f in snap.iterdir():
        if f.name == "config.json" or f.is_dir():
            continue
        dst = norm / f.name
        if not dst.exists():
            dst.symlink_to(f.resolve())
    dim = cfg["head_dim"]
    theta = rope.get("rope_theta", cfg.get("rope_theta", HunYuanDenseV1Config.default_theta))
    baked = theta * rope["alpha"] ** (dim / (dim - 2))
    norm_cfg = {k: v for k, v in cfg.items() if k not in ("rope_scaling", "rope_parameters")}
    norm_cfg["rope_theta"] = baked
    (norm / "config.json").write_text(json.dumps(norm_cfg, indent=1))
    report["decisions"]["rope_normalization"] = {
        "from": dict(rope),
        "baked_rope_theta": baked,
        "faithful_up_to": cfg.get("max_position_embeddings"),
    }
    print(f"NOTE: dynamic RoPE alpha={rope['alpha']} "
          f"resolves statically in transformers — baked rope_theta={baked:.6g} and "
          "dropped the untraceable growth branch (bitwise-equal below "
          f"{cfg.get('max_position_embeddings')} positions)")
    return norm


def extract_qwen3vl_text(report, model_id, cfg, out_dir, revision=None):
    """qwen3_vl (Qwen3-VL and its finetunes) has no AutoModelForCausalLM class, so the
    stock export cannot load it. Its text decoder is a Qwen3 decoder whose rotary
    embedding is interleaved M-RoPE (mrope_section over t/h/w); with text only, the three
    position rows are equal, so every frequency rotates by the same position and M-RoPE
    is plain RoPE. DeepStack only adds visual features at image positions. Writes the
    decoder as a Qwen3ForCausalLM folder: text_config as a qwen3 config, the tensors
    under model.language_model.* renamed to model.*, lm_head as is, the vision tower
    left out, every other file linked from the pinned snapshot. Measured 2026-12-08 on
    Qwen/Qwen3-VL-2B-Instruct: logits on two chat prompts equal to Qwen3VLForConditional-
    Generation's (max |d| 0.0, float32) and the same greedy text. Text in, text out:
    the bundle carries no vision encoder."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    snap = Path(snapshot_download(model_id, revision=revision,
                                  ignore_patterns=["*.png", "*.jpg", "*.gif", "*.mp4"]))
    dst = out_dir / "qwen3vl_text_src"
    dst.mkdir(parents=True, exist_ok=True)
    tc = dict(cfg["text_config"])
    rope = tc.pop("rope_scaling", None) or tc.pop("rope_parameters", None) or {}
    theta = tc.get("rope_theta", rope.get("rope_theta"))
    text_cfg = {k: v for k, v in tc.items()
                if k not in ("model_type", "architectures", "rope_parameters")}
    text_cfg.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"], rope_theta=theta,
                    tie_word_embeddings=cfg.get("tie_word_embeddings",
                                                tc.get("tie_word_embeddings", False)))
    (dst / "config.json").write_text(json.dumps(text_cfg, indent=1))
    weight_map, kept = {}, 0
    for f in sorted(snap.glob("*.safetensors")):
        tensors = {}
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                if k.startswith("model.language_model."):
                    tensors["model." + k[len("model.language_model."):]] = h.get_tensor(k)
                elif k == "lm_head.weight":
                    tensors[k] = h.get_tensor(k)
        if tensors:
            save_file(tensors, str(dst / f.name), metadata={"format": "pt"})
            weight_map.update({k: f.name for k in tensors})
            kept += len(tensors)
        del tensors
    if not kept:
        fail("qwen3_vl: no model.language_model.* tensors in the checkpoint", stage="load")
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    for f in snap.iterdir():
        if f.is_dir() or f.name == "config.json" or f.name.endswith(".safetensors") \
                or f.name == "model.safetensors.index.json":
            continue
        link = dst / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    report["decisions"]["vlm_text_extraction"] = {
        "from": "qwen3_vl", "to": "qwen3", "tensors": kept,
        "mrope": {k: rope.get(k) for k in ("mrope_section", "mrope_interleaved")},
        "vision": "not included"}
    print(f"NOTE: qwen3_vl: wrote the text decoder ({kept} tensors) as a qwen3 checkpoint; "
          "text-only M-RoPE equals RoPE, the vision tower is not in the bundle")
    return dst


# State-carrying hybrids whose stock export succeeds on the RELEASED litert-torch
# (the lfm2 model_ext ships since 0.9.1) but whose 0.9.3 bundling emits no
# ExecutorMetadata section — litert-lm >= 0.15 then fails at inference with
# "missing some output TensorBuffers". Measured 2026-08-24 on an LFM2.5-1.2B
# finetune: export 64 s, 3 sections; after the retrofit the SAME bundle gates
# 8/8 (CPU ~75 tok/s, GPU probe fine — no gate backend override needed).
# NOTE: transformers 5.15.x breaks the lfm2 export on 0.9.3 AND 0.9.4
# (Lfm2ShortConv.L_cache AttributeError) — pin transformers 5.14.x. Released
# 0.9.4 emits ExecutorMetadata natively (measured 2026-08-25); the retrofit
# then detects the existing section and no-ops.
HYBRID_EXEC_RETROFIT = {"lfm2", "lfm2_moe"}


def stock_gpu_options(model_type):
    # 0.11 enables extra fusions, dynamic cache lengths and external weights
    # with GPU composites. Keep the fixed shapes and projection boundaries
    # used by the per-op recipes and the decoder checks.
    options = dict(**SOURCE_METADATA, apply_gpu_composites=True, externalize_weights=False,
                   prefill_logits=False, enable_gpu_dynamic_cache=False, use_sdpa_composite=False,
                   use_rope_composite=False, fuse_qkv=False, fuse_gate_up=False,
                   use_bool_mask=model_type in {"qwen2", "lfm2", "gpt_neox", "granitemoe"})
    if model_type in {"phi", "qwen2", "lfm2", "gpt_neox", "gpt2"}:
        # This recipe targets only FULLY_CONNECTED and EMBEDDING_LOOKUP weights.
        options["quantization_recipe"] = str(REPO_ROOT / "recipes" / "lfm25_int8_linears_only.json")
    elif model_type == "granitemoe":
        options.update(externalize_embedder=True,
                       quantization_recipe=str(REPO_ROOT / "recipes" / "granite_moe_gpu.json"))
    elif model_type == "ernie4_5":
        # Use OCTAV row scales for the projections and both copies of the vocabulary table.
        options.update(externalize_embedder=True,
                       quantization_recipe=str(REPO_ROOT / "recipes" / "ernie_gpu_int8.json"))
    return options


def check_gpu_family(report, cfg):
    family = cfg.get("model_type")
    report["decisions"]["model_type"] = family
    if family not in {"lfm2", "qwen2", "qwen3", "gemma3_text", "llama", "ernie4_5", "phi", "granitemoe", "gpt_neox", "gpt2"}:
        refuse(report, "gpu_composites_unsupported",
               f"no stock GPU composite recipe for model_type {family!r}",
               "use the int8 recipe for this source")


def hybrid_gate_backend(report, cfg):
    """Entry check for HYBRID_STOCK architectures. Returns the exit-gate
    backend override (None = verifier default), refusing when the installed
    litert-torch lacks the model_ext the architecture needs — before any
    download or merge work."""
    model_type = (cfg or {}).get("model_type")
    report["decisions"]["model_type"] = model_type
    ext = HYBRID_STOCK.get(model_type)
    if not ext:
        return None
    import importlib.util
    if model_type == "lfm2_moe":
        if report["recipe"] != "int8":
            refuse(report, "unsupported_recipe",
                   f"lfm2_moe supports CPU int8 only, got --recipe {report['recipe']}",
                   "rerun with --recipe int8")
        try:
            available = importlib.util.find_spec(ext) is not None
        except ModuleNotFoundError:
            available = False
        if not available:
            refuse(report, "lfm2_short_conv_missing", "lfm2_moe needs the LFM2 short-conv extension",
                   "use the pinned litert-torch 0.11.1 environment")
    elif importlib.util.find_spec(ext) is None:
        refuse(report, "model_ext_missing",
               f"model_type {model_type} needs the {ext.rsplit('.', 1)[-1]} model_ext, "
               "which this litert-torch does not ship (the released 0.9.3 generic path "
               "dies mid-trace: LiteRTLMConvCacheLayer.update_conv_state TypeError)",
               "install litert-torch from main into a fresh venv and rerun there: "
               "pip install 'litert-torch @ git+https://github.com/google-ai-edge/"
               "litert-torch.git' (measured 2026-08-24 @ 8379afb)")
    report["decisions"]["gate_backend"] = "cpu"
    return "cpu"


def ensure_thought_channel(bundle, report):
    """Declare the reasoning the packaged template has already opened for the model."""
    import tempfile
    from google.protobuf import text_format
    from litert_lm_builder import unpack_litertlm_file

    from chat_template_dual import messages, render_native
    from check_bundle import THINKING_MARKERS

    meta = packed_llm_metadata(bundle)
    if meta is None or meta.channels:
        return
    # With only role affixes, the runtime chooses a fallback template by model type.
    # Some fallbacks ignore those affixes. Check the actual prompt before declaring a channel.
    has_jinja = meta.HasField("jinja_prompt_template")
    template = meta.jinja_prompt_template if has_jinja else str(meta.prompt_templates)
    candidates = [(start, end) for start, end in THINKING_MARKERS if end in template]
    if not candidates:
        return
    turns = [("user", "Hello")]
    try:
        if has_jinja:
            prompt = render_native(template, messages(turns, "parts"), add_generation_prompt=True)
        else:
            import litert_lm
            with litert_lm.Engine(str(bundle), backend=litert_lm.Backend.CPU(), cache_dir=":nocache") as engine:
                with engine.create_conversation() as chat:
                    prompt = chat.render_message_to_string(messages(turns, "string")[0])
    except Exception as e:  # A failed probe provides no evidence for a new declaration.
        report["decisions"]["thought_channel_probe_error"] = f"{type(e).__name__}: {e}"
        return
    prompt = prompt.rstrip()
    for start, end in candidates:
        if prompt.endswith(start):
            break
    else:
        return

    channel = dict(channel_name="thought", start=start, end=end, is_reasoning_channel=True)
    meta.channels.add(**channel)
    with tempfile.TemporaryDirectory(dir=bundle.parent) as td:
        toml = unpack_litertlm_file(str(bundle), td)
        (Path(td) / "LlmMetadataProto.pbtext").write_text(text_format.MessageToString(meta))
        fixed = Path(td) / "fixed.litertlm"
        pack_bundle(toml, str(fixed))
        fixed.replace(bundle)
    reason = f"generation prompt ends in {start} and the packaged template contains {end}"
    report["decisions"]["thought_channel"] = {**channel, "reason": reason}
    print(f"declared thought channel: {reason}")


def ensure_turn_end_stop(bundle, tokenizer_src, report):
    """Keep the bundle's existing stop sequences and add any single-token stops the source uses."""
    import tempfile
    from google.protobuf import text_format
    from litert_lm_builder import unpack_litertlm_file
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata
    from transformers import AutoTokenizer
    from transformers.utils import cached_file

    from chat_template_dual import messages
    from source_reference import stop_ids, turn_end_all
    from verify_quality import QUESTIONS, SUFFIX

    revision = report.get("revision")
    tok = AutoTokenizer.from_pretrained(tokenizer_src, revision=revision)
    cfg_path = cached_file(tokenizer_src, "config.json", revision=revision)
    gen_path = cached_file(tokenizer_src, "generation_config.json", revision=revision,
                           _raise_exceptions_for_missing_entries=False)
    cfg = json.loads(Path(cfg_path).read_text())
    gen = json.loads(Path(gen_path).read_text()) if gen_path else {}
    # Use the same content form and conservative turn-end probe as the float32 source run.
    template = report["decisions"].get("template") or {}
    form = (template.get("basis") or {}).get("c1", "string")
    turn_end = None
    if tok.chat_template:
        turn_end = turn_end_all(tok, (messages([("user", q + SUFFIX)], form) for _, q, _ in QUESTIONS))
    required = stop_ids(gen, cfg, tok.eos_token_id, turn_end)
    if not required:
        return

    with tempfile.TemporaryDirectory(dir=bundle.parent) as td:
        toml = unpack_litertlm_file(str(bundle), td)
        pb = Path(td) / "LlmMetadataProto.pbtext"
        meta = text_format.Parse(pb.read_text(), LlmMetadata())
        declared = {s.token_ids.ids[0] for s in meta.stop_tokens if len(s.token_ids.ids) == 1}
        strings = {s.token_str for s in meta.stop_tokens if s.HasField("token_str")}
        missing = [i for i in required if i not in declared and tok.convert_ids_to_tokens(i) not in strings]
        if not missing:
            return
        for token_id in missing:
            meta.stop_tokens.add().token_ids.ids.append(token_id)
        pb.write_text(text_format.MessageToString(meta))
        fixed = Path(td) / "fixed.litertlm"
        pack_bundle(toml, str(fixed))
        fixed.replace(bundle)
    report["decisions"]["stop_tokens_added"] = missing
    print(f"stop-token guard: added source stop ids {missing} to the bundle's stop_tokens")


def in_pinned_env():
    """True when this interpreter is the uv.lock environment (`uv run` from the repo)."""
    return PINNED_ENV.exists() and Path(sys.prefix).resolve() == PINNED_ENV.resolve()


def in_gemma4_env():
    return Path(sys.prefix).resolve() == (gemma4_v2.PROJECT / ".venv").resolve()


def resolve_litert_lm_cli():
    """A litert-lm >= 0.15 CLI: $LITERT_LM_CLI, else the pinned environment's
    own CLI when convert.py runs in it (litert-lm 0.20.1 from uv.lock), else
    the ~/venvs/lt0160run default, else `litert-lm` on PATH (last — which() can
    surface a pyenv shim that exits 127, so the known venv wins)."""
    pinned_cli = Path(sys.executable).parent / "litert-lm"
    if in_gemma4_env():
        return str(pinned_cli)
    default_cli = Path.home() / "venvs/lt0160run/bin/litert-lm"
    return (os.environ.get("LITERT_LM_CLI")
            or (str(pinned_cli) if in_pinned_env() and pinned_cli.exists() else None)
            or (str(default_cli) if default_cli.exists() else None)
            or shutil.which("litert-lm"))


def ensure_executor_metadata(bundle, report):
    """Post-export guard for HYBRID_EXEC_RETROFIT: retrofit the ExecutorMetadata
    section the released exporter omits (see the dict's comment), reusing the
    shipped lfm_work/add_executor_metadata.py. No-op when the section exists."""
    cli = resolve_litert_lm_cli()
    tool = REPO_ROOT / "lfm_work" / "add_executor_metadata.py"
    fixed = bundle.parent / (bundle.name + ".execfix")
    proc = subprocess.run(
        [sys.executable, str(tool), str(bundle), str(fixed),
         "--litert-lm", cli, "--python", sys.executable],
        capture_output=True, text=True)
    if proc.returncode == 0:
        fixed.replace(bundle)
        report["decisions"]["executor_metadata"] = "retrofitted"
        print("executor-metadata guard: section retrofitted "
              "(released stock bundling omits it for this architecture)")
    elif "already has" in (proc.stdout + proc.stderr):
        report["decisions"]["executor_metadata"] = "present"
    else:
        fail("add_executor_metadata failed: " + (proc.stdout + proc.stderr)[-500:], stage="bundle")

def recipe_checkout(recipe):
    """The family's pinned patched litert-torch checkout. A run from a git
    worktree (one per conversion) finds it in its own tree first, then in the
    repository's main working tree, so one setup per machine serves every
    worktree. The checkout is untracked and never copied into a worktree."""
    own = REPO_ROOT / recipe["checkout"]
    if (own / "litert_torch").exists():
        return own
    try:
        common = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return own
    main = Path(common).parent / recipe["checkout"]
    return main if (main / "litert_torch").exists() else own


def checked_recipe_checkout(report, recipe, args):
    checkout = recipe_checkout(recipe)
    if args.recipe != "int8":
        refuse(report, "recipe_no_int4",
               "this family's recipe ships post-hoc int8 over linears+embedding only "
               "(export-time conv-int8 measurably costs quality on it)",
               f"rerun without --recipe {args.recipe}")
    if not (checkout / "litert_torch").exists():
        refuse(report, "recipe_checkout_missing",
               f"model_type {report['decisions']['model_type']} converts only via the "
               f"pinned patched litert-torch checkout in {recipe['checkout']} — no "
               "released litert-torch ships a Mamba2 cache layer (measured 2026-08-25 "
               "on 0.9.4: dies at cache construction, GraniteMoeHybridConfig has no "
               "attribute 'linear_key_head_dim')",
               "one-time setup: " + recipe["setup"] + " ; then rerun")
    return checkout


def convert_via_recipe(report, recipe, export_src, out_dir, checkout):
    """HYBRID_RECIPE path: run the family recipe converter as a subprocess with
    the pinned patched litert-torch checkout on PYTHONPATH, then the family's
    post-steps (start_token drop). Returns the bundle path; these families gate
    on CPU (the Mamba2 5-D SSM ops exceed the GPU delegate's rank limit)."""
    script = REPO_ROOT / recipe["script"]
    print(f"recipe export ({recipe['script']}, pinned checkout): {export_src} -> {out_dir}")
    env = dict(os.environ, PYTHONPATH=str(checkout))
    # the recipe's sub-steps shell out to litert-lm-builder / litert-lm by bare
    # name — put the interpreter's venv bin and the resolved CLI's dir on PATH
    # so the routed path works from a clean shell (measured: exit 127 otherwise)
    bindirs = [str(Path(sys.executable).parent)]
    cli = resolve_litert_lm_cli()
    if cli:
        bindirs.append(str(Path(cli).parent))
    env["PATH"] = os.pathsep.join(bindirs + [env.get("PATH", "")])
    # ≥3B recipe models get the same reduced 7-signature prefill ladder as the
    # stock path (convert.py's stock-path comment has the three measured
    # reasons; the 12 GB-iPhone jetsam datapoint there IS a hybrid 4B of this
    # family). The drivers read PREFILL_LENGTHS and default to the full ladder.
    if (report["decisions"].get("params") or 0) >= 3e9:
        env["PREFILL_LENGTHS"] = "1024,256,64,16,4,1"
        report["decisions"]["prefill_ladder"] = "reduced_7sig_3b"
    # the recipe drivers keep the embedding in the main section — record that
    # honestly instead of the stock-path opt-in set earlier
    if report["decisions"].get("externalize_embedder"):
        report["decisions"]["externalize_embedder"] = "not_on_recipe_path"
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(script), export_src, str(out_dir)],
                          env=env, text=True)
    if proc.returncode:
        report["status"] = "export_failed"
        write_report(report)
        fail(f"recipe converter failed (exit {proc.returncode})", stage="convert")
    report["export_seconds"] = round(time.time() - t0)
    bundle = out_dir / (Path(export_src).name + "_int8.litertlm")
    if not bundle.exists():
        fail(f"recipe converter finished without producing {bundle.name}", stage="bundle")
    # the recipe scripts leave their float export and the int8 file before its metadata section beside the
    # bundle; the queue and the publish step take the one .litertlm a run leaves, so both go once the bundle is
    # written (measured 2026-12-17: granite-4.0-1b left three, 6.5 GB of them stage files, and was not taken)
    for stage in ("model.litertlm", "model_wi8fc.litertlm"):
        left = out_dir / stage
        if left != bundle and left.is_file() and not left.is_symlink():
            left.unlink()
    if recipe.get("drop_start_token"):
        dropped = bundle.parent / (bundle.name + ".nobos")
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / recipe["drop_start_token"]),
             str(bundle), str(dropped)], env=env, text=True)
        if proc.returncode:
            fail("drop_start_token failed", stage="bundle")
        dropped.replace(bundle)
        report["decisions"]["start_token"] = "dropped"
        print("start-token guard: dropped (family template has no leading BOS)")
    report["decisions"]["recipe"] = recipe["script"]
    return bundle


def vet_remote_recipe(report, api, model_id, revision, cfg, pipeline_tag):
    """A remote-code repo whose family has a static writer here (remote_code.RECIPES): the
    recipe, or a refusal when its modality, config, code or chat template differs from what the
    writer was checked against. Reads the git blob ids of the repo's .py files from the Hub tree
    and the template files; imports none."""
    tree = list(api.list_repo_tree(model_id, revision=revision, recursive=True))
    blobs = {f.path: getattr(f, "blob_id", None) for f in tree if f.path.endswith(".py")}
    names = {f.path for f in tree}
    source = f"{model_id}@{revision}"
    try:
        template = remote_code.author_template(names, lambda n: hub_text(model_id, n, revision), source)
        rc = remote_code.vet(cfg["model_type"], cfg, blobs, pipeline_tag, template, source)
    except remote_code.Refused as e:
        refuse(report, e.reason, e.detail, e.action)
    report["decisions"]["remote_template_sha256"] = rc.template_sha256
    report["decisions"]["remote_recipe"] = {"model_type": cfg["model_type"], "script": rc.script,
                                            "code_blobs": {name: blobs[name] for name in rc.code_blobs},
                                            "measured": rc.measured,
                                            "leaves_out": rc.leaves_out}
    print(f"NOTE: config declares auto_map for {cfg['model_type']!r} (not in transformers); this repo "
          f"carries a static writer of it ({rc.script}) — the repo code is never downloaded")
    return rc, template


def convert_via_remote_recipe(report, rc, model_id, revision, out_dir, name, quant="int8"):
    from tempfile import TemporaryDirectory

    source = f"{model_id}@{revision}"
    klm_int8 = quant == "int8" and source in remote_code.KLM_GPU_INT8
    minspark_int8 = quant == "int8" and source in (remote_code.MINSPARK_16, remote_code.MINSPARK_17)
    if quant != "gpu" and not klm_int8 and not minspark_int8:
        return run_remote_writer(report, rc, model_id, revision, out_dir, name, quant)

    from gpu_recipe import check_graph_limits
    from install_bundle import install_bundle
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as tmp:
        stage = Path(tmp)
        bundle = run_remote_writer(report, rc, model_id, revision, stage, name, quant)
        ensure_thought_channel(bundle, report)
        try:
            if source == remote_code.MINSPARK_16:
                check_graph_limits(bundle, require_decode=True, prefill_length=remote_code.MINSPARK_PREFILL,
                                   vocab_size=rc.requires["vocab_size"])
            else:
                check_graph_limits(bundle, require_decode=True)
        except ValueError as exc:
            refuse(report, "gpu_form_incomplete", str(exc),
                   "use the int8 recipe for this source or extend its GPU export")

        return install_bundle(bundle, out_dir)


def run_remote_writer(report, rc, model_id, revision, out_dir, name, quant):
    """Download the repo without its .py files and run the family's static writer on it."""
    import os
    from huggingface_hub import snapshot_download
    report["stage"] = "fetch"
    # Aurora2's bf16/ and fp16/ directories are alternate copies of the root weights.
    family = report["decisions"]["remote_recipe"]["model_type"]
    skip = ["bf16/*", "fp16/*"] if family == "aurora2" else None
    snap = Path(snapshot_download(model_id, revision=revision, ignore_patterns=skip,
                                  allow_patterns=["*" + suffix for suffix in remote_code.SNAPSHOT_SUFFIXES]))
    names = {str(p.relative_to(snap)) for p in snap.rglob("*") if p.is_file()}
    try:
        template = remote_code.author_template(names, lambda n: (snap / n).read_text(), f"{model_id}@{revision}")
    except remote_code.Refused as e:
        refuse(report, e.reason, e.detail, e.action)
    got = hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None
    if got != rc.template_sha256:
        refuse(report, "remote_recipe_template",
               f"the repo's chat template is sha256 {got}; the recipe's template was proven against "
               f"{rc.template_sha256}",
               "not converted: prove the recipe's template against this one first")
    report["stage"] = "convert"
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    print(f"recipe export ({rc.script}): {snap} -> {out_dir}")
    t0 = time.time()
    cmd = [sys.executable, str(REPO_ROOT / rc.script), str(snap), str(out_dir), "--recipe", quant, "--name", name]
    if family == "klm" and quant == "int8" and f"{model_id}@{revision}" in remote_code.KLM_GPU_INT8:
        cmd += ["--gpu-compatible-int8", "--source-id", f"{model_id}@{revision}"]
    if family in ("olala", "aurora2", "minspark", "lfm3") or (family == "klm" and quant == "gpu"):
        cmd += ["--source-id", f"{model_id}@{revision}"]
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode:
        report["status"] = "export_failed"
        write_report(report)
        fail(f"recipe converter failed (exit {proc.returncode})", stage="convert")
    report["export_seconds"] = round(time.time() - t0)
    bundle = out_dir / f"{name}_{quant}.litertlm"
    if not bundle.exists():
        fail(f"recipe converter finished without producing {bundle.name}", stage="bundle")
    report["decisions"]["recipe"] = rc.script
    # the writer builds its own graph: record the signatures it built
    build = out_dir / "build.json"
    if build.exists():
        built = json.loads(build.read_text())
        prefill = built.get("prefill") or []
        report["decisions"]["signatures"] = [f"prefill_{t}" for t in prefill] + ["decode"]
        if built.get("quantization"):  # a family recipe that quantizes with its own recipe file names it
            report["decisions"]["quantization"] = built["quantization"]
    return bundle


def _render_template(source, bos, msgs):
    """Render a chat template the way a given consumer binds `bos_token`.

    `{% generation %}` is a transformers-only tag (assistant masking) that
    emits nothing, so dropping it leaves the rendered text unchanged.
    """
    import jinja2

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
    env.globals["strftime_now"] = lambda f: "01 Jan 2026"
    source = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", source)
    return env.from_string(source).render(messages=msgs, add_generation_prompt=True,
                                          bos_token=bos, eos_token="", tools=None)


def _leading(text, token):
    """How many times `token` repeats at the very start of `text`."""
    n = 0
    while token and text.startswith(token):
        text = text[len(token):]
        n += 1
    return n


def start_token_counts(source, bos):
    """Leading BOS counts in the reference and in the bundle with its metadata start token."""
    if not source:
        return None
    msgs = [{"role": "user", "content": "x"}]
    reference = _render_template(source, bos, msgs)
    runtime = _render_template(source, "", msgs)
    return _leading(reference, bos), _leading(runtime, bos) + 1


def drop_start_token_in_process(bundle):
    """granite_work/drop_start_token.py's edit (remove the leading start_token
    block of LlmMetadata) through litert_lm_builder's unpack/pack in this
    process — the functions the `litert-lm unpack` / `pack` CLI wraps — so the
    pinned system metadata (pin_system_metadata) applies to the repack too.
    False when the bundle has no leading start_token."""
    import tempfile
    from litert_lm_builder import litertlm_builder

    with tempfile.TemporaryDirectory(dir=bundle.parent) as td:
        toml = litertlm_builder.unpack(str(bundle), td)
        pb = Path(td) / "LlmMetadataProto.pbtext"
        text = pb.read_text()
        if not text.startswith("start_token {"):
            return False
        depth, quoted, prev = 0, False, ""
        for i, ch in enumerate(text):  # the block's own closing brace, quotes skipped
            if ch == '"' and prev != "\\":
                quoted = not quoted
            elif not quoted:
                depth += (ch == "{") - (ch == "}")
                if ch == "}" and depth == 0:
                    break
            prev = "" if prev == "\\" else ch
        pb.write_text(text[i + 1:].lstrip("\n"))
        dropped = bundle.parent / (bundle.name + ".nobos")
        dropped.unlink(missing_ok=True)
        pack_bundle(toml, str(dropped))
        dropped.replace(bundle)
    return True


def ensure_no_spurious_start_token(bundle, tokenizer_src, report, in_process=False):
    """Post-export guard: the bundling writes LlmMetadata start_token from
    tokenizer.bos_token without consulting add_bos_token or the chat template,
    and the engine prepends that start_token to every rendered prompt.

    Everything below is measured on the runtime itself (2026-08-27 audit of all
    88 published bundles, reports/bos_audit_20260827.md in the source repo):

      R1  the assembled prompt is [start_token] + tokenize(render), the start
          token contributing exactly ONE token (prefill 16 vs 15 with/without).
      R2  the engine renders the template with minijinja, which leaves
          `bos_token` UNBOUND — `{{ bos_token }}` renders EMPTY. Only a BOS
          written as a LITERAL in the template survives into the prompt.
      R3  the engine's own encode adds no special tokens, so the tokenizer's
          add_bos_token / post-processor never applies on device.

    So the count the model actually receives is

        (1 if start_token is the bos) + literal BOS at the head of the render

    and the reference it should equal is what transformers serves, which is the
    same template with `bos_token` BOUND (the chat path encodes with
    add_special_tokens=False, so add_bos_token does not enter there either).

    Rendering the template twice — bos bound and bos empty — separates the two
    shapes that used to be conflated:
      - `{{ bos_token }}` (Falcon-H1, LFM2.5, gemma): the renders differ, the
        engine contributes nothing, the start_token supplies the single BOS.
        KEEP — dropping it would ship a bundle with no BOS at all.
      - a literal BOS (Hy-MT2, Zamba2, SmolVLM2): the renders are identical,
        the template supplies one and the start_token a second. DROP.
      - no BOS anywhere upstream (granite, Nemotron-H, Phi-4): reference 0,
        bundle 1. DROP.
    """
    import os
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_src)
    if tok.bos_token is None:
        return
    bos = tok.bos_token
    source = single_template(getattr(tok, "chat_template", None))[0]
    try:
        counts = start_token_counts(source, bos)
    except Exception as e:
        counts = None
        report["decisions"]["start_token_guard"] = f"unverified ({type(e).__name__})"
    if counts is None:
        print("start-token guard: template did not render — left alone")
        return
    want, have = counts
    report["decisions"]["start_token_bos"] = {"reference": want, "bundle": have}
    if have == want:
        report["decisions"].setdefault("start_token", "kept_matches_reference")
        print(f"start-token guard: kept (BOS count {have} matches the reference)")
        return
    if have < want:
        # Cannot happen while a start_token exists and the template renders the
        # BOS as a literal; surfaced rather than silently shipped.
        fail(f"start-token guard: bundle would feed {have} BOS but the reference "
             f"has {want} — the template renders BOS through a variable and no "
             f"start_token supplies it", stage="bundle")
    decision = ("dropped_duplicate_bos" if want >= 1 else "dropped_spurious_bos")
    note = (f"start-token guard: dropped (bundle would feed {have} leading BOS, "
            f"the reference has {want})")
    if in_process:
        if drop_start_token_in_process(bundle):
            report["decisions"]["start_token"] = decision
            print(note)
        else:
            report["decisions"].setdefault("start_token", "absent")
        return
    cli = resolve_litert_lm_cli()
    env = dict(os.environ)
    if cli:
        env["PATH"] = str(Path(cli).parent) + os.pathsep + env.get("PATH", "")
    dropped = bundle.parent / (bundle.name + ".nobos")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "granite_work" / "drop_start_token.py"),
         str(bundle), str(dropped)], env=env, text=True, capture_output=True)
    if proc.returncode == 0:
        dropped.replace(bundle)
        report["decisions"]["start_token"] = decision
        print(note)
    elif "no leading start_token" in (proc.stdout + proc.stderr):
        # setdefault, not assignment: on the recipe path a family that already
        # dropped its start token must keep saying "dropped", not "absent"
        report["decisions"].setdefault("start_token", "absent")
    else:
        fail("drop_start_token failed: " + (proc.stdout + proc.stderr)[-300:], stage="bundle")


# The adapter merge MUST run in its own process: loading/merging the model with
# peft+transformers and then calling the stock export in the SAME process
# produces a corrupted bundle (measured 2026-08-24 — identical merged dir,
# deterministic garbage output; the same dir exported by a fresh process is
# correct). argv: base_dir adapter_dir merged_dir info_json_path
MERGE_CHILD = """
import json, shutil, sys
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_dir, adapter_dir, merged_dir, info_path = map(Path, sys.argv[1:5])
model = AutoModelForCausalLM.from_pretrained(base_dir, dtype="auto")
model = PeftModel.from_pretrained(model, adapter_dir)
model = model.merge_and_unload()
model.save_pretrained(merged_dir)
tok_src = adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_dir
AutoTokenizer.from_pretrained(tok_src).save_pretrained(merged_dir)
for extra in ("chat_template.jinja", "generation_config.json"):
    if (adapter_dir / extra).exists():
        shutil.copy(adapter_dir / extra, merged_dir / extra)

# template inheritance: if neither the adapter tokenizer nor its repo carried
# a chat template, the derivative renders with the base's
template_source = "adapter"
tc = json.loads((merged_dir / "tokenizer_config.json").read_text())
if not tc.get("chat_template") and not (merged_dir / "chat_template.jinja").exists():
    template_source = "base"
    if (base_dir / "chat_template.jinja").exists():
        shutil.copy(base_dir / "chat_template.jinja", merged_dir / "chat_template.jinja")
    else:
        bt = json.loads((base_dir / "tokenizer_config.json").read_text()).get("chat_template")
        if isinstance(bt, str) and bt.strip():
            (merged_dir / "chat_template.jinja").write_text(bt)

info_path.write_text(json.dumps({
    "tokenizer_source": "adapter" if tok_src == adapter_dir else "base",
    "template_source": template_source,
}))
"""


def fail(msg, *, stage, context="", code=3, hint=None):
    """Stop with the FAIL line of docs/one-command-lock.md (stage + op or first
    error line + hint), recorded in the open report as `failure`."""
    f = failure(stage, msg, context=context, hint=hint, **failure_fields())
    if _REPORT is not None:
        _REPORT["status"] = "failed"
        _REPORT["failure"] = f
        write_report(_REPORT)
    if stage != "route":
        print(f"ERROR: {msg}", file=sys.stderr)
    print(f["line"], file=sys.stderr)
    sys.exit(code)


def failure_fields():
    """seconds since the start and the toolchain id, for a table of failures."""
    tid = ((_REPORT or {}).get("toolchain") or {}).get("id")
    if tid is None:
        try:
            tid = toolchain_info()["id"]
        except Exception:  # noqa: BLE001 — the failure line must still print
            tid = None
    return {"seconds": round(time.time() - _T0), "toolchain": tid}


# Refusals that happen before any file is read are the fetch stage; the rest are the gate.
REFUSAL_STAGE = {"trelis_source": "fetch", "trelis_digest": "fetch",
                 "pleias_source": "fetch", "pleias_digest": "fetch", "pleias_precision": "fetch",
                 "pleias_check": "check", "mirage_source": "fetch", "mirage_digest": "fetch", "mirage_check": "check",
                 "mirage_precision": "fetch", "nemoparse_source": "fetch", "nemoparse_digest": "fetch", "nemoparse_check": "check",
                 "nemoparse_precision": "fetch", "ben3_source": "fetch", "ben3_config": "fetch", "ben3_digest": "fetch",
                 "ben3_precision": "fetch", "ben3_check": "check", "ben3_dependency": "route",
                 "mrt2_source": "fetch", "mrt2_precision": "fetch", "mrt2_check": "check",
                 "isolator_source": "fetch", "isolator_precision": "fetch", "isolator_check": "check",
                 "isolator_int8": "check",
                 "overtone_source": "fetch", "overtone_precision": "check", "overtone_check": "check",
                 "mrt3_source": "fetch", "mrt3_precision": "fetch", "mrt3_check": "check",
                 "sam3_weights": "fetch", "sam3_source": "fetch", "sam3_precision": "fetch",
                 "sam3_check": "fetch", "sam3_local_source": "fetch", "sam3_digest": "fetch",
                 "parler_access": "fetch", "parler_precision": "fetch",
                 "gated": "fetch", "adapter_base_gated": "fetch", "adapter_base_missing": "fetch"}


# The entry gate reads the repo's own gated flag, so a token does not change a gated refusal.
GATED_ACTION = ("gated repos are not converted, with or without a token; for a model that "
                "needs no sign-in, start from a converted one at "
                "https://huggingface.co/litert-community, such as "
                "litert-community/gemma-4-E2B-it-litert-lm")


def refuse(report, reason, detail, action, *, print_details=True, print_report=False):
    report["status"] = "refused"
    report["refusal"] = {"reason": reason, "detail": detail, "action": action}
    report["failure"] = failure(
        REFUSAL_STAGE.get(reason, "gate"), f"{reason}: {detail}",
        context=f"model_type={report['decisions'].get('model_type')}", hint=action,
        **failure_fields())
    if print_details:
        print(json.dumps(report if print_report else report["refusal"], indent=2))
    write_report(report)
    print(report["failure"]["line"], file=sys.stderr)
    sys.exit(2)


def write_report(report):
    """convert_report.json, written whole or not at all (a --max-minutes kill mid-write leaves the last one)."""
    out = Path(report["output_dir"])
    if "finer_int8" in report:
        from int8_picked import output_path
        out = output_path(out / "convert_report.json").parent
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f".convert_report.json.{uuid.uuid4().hex[:8]}"
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(out / "convert_report.json")


def hub_text(model_id, filename, revision):
    """A small file of the repo at `revision`, through hf_hub_download (it
    sends the stored token and caches; anonymous raw/ requests get
    rate-limited, HTTP 429 measured 2026-10-19). None when it is not there."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError
    try:
        return Path(hf_hub_download(model_id, filename, revision=revision)).read_text()
    except (EntryNotFoundError, HfHubHTTPError, OSError):
        return None


def single_template(tmpl):
    """(template string or None, names or None) of a chat_template value. tokenizer_config.json may hold a list of
    named templates ([{"name": "default", "template": ...}, {"name": "tool_use", ...}], NousResearch/Hermes-2-Pro-
    Mistral-7B), which transformers loads as a dict; litert-torch's builder then takes the set for its tuple form and
    stops at packaging, an hour into the run ("not enough values to unpack (expected 3, got 2)", host-queue #182,
    2026-12-09). The export embeds one template: the "default" one, transformers' own pick when no tools are passed.
    names is None for a single string (or no template)."""
    if isinstance(tmpl, list):
        tmpl = {t.get("name"): t.get("template") for t in tmpl if isinstance(t, dict)}
    if isinstance(tmpl, dict):
        default = tmpl.get("default")
        return (default if isinstance(default, str) and default.strip() else None), sorted(str(k) for k in tmpl)
    return (tmpl if isinstance(tmpl, str) and tmpl.strip() else None), None


def get_chat_template(src, revision=None):
    """The template stock export will embed: tokenizer_config's chat_template (its "default" one when it is a set of
    named templates), else chat_template.jinja (both observed in the wild). `src` is the local dir the export reads,
    or a Hub id read at `revision`."""
    local = Path(src).is_dir()
    read = ((lambda name: (Path(src) / name).read_text() if (Path(src) / name).exists() else None)
            if local else (lambda name: hub_text(src, name, revision)))
    tc = read("tokenizer_config.json")
    if tc:
        try:
            t, _ = single_template(json.loads(tc).get("chat_template"))
            if t:
                return t
        except json.JSONDecodeError:
            pass
    return read("chat_template.jinja")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_source_files(files):
    """The top-level files the stock export reads: configs, tokenizer files and
    the chat template (SOURCE_SUFFIXES), and the weights — model*.safetensors,
    else any top-level *.safetensors, else pytorch_model*.bin. Subfolders
    (onnx/, original/, runs/) are never fetched (SmolLM2-1.7B-Instruct carries
    15 GB of ONNX files next to its 3.4 GB checkpoint)."""
    top = sorted(f for f in files if "/" not in f)
    st = [f for f in top if f.endswith(".safetensors")]
    weights = ([f for f in st if f.startswith("model")] or st
               or [f for f in top if f.startswith("pytorch_model") and f.endswith(".bin")])
    return sorted(set(weights) | {f for f in top if f.endswith(SOURCE_SUFFIXES)})


def image_task(args, report, api, files, family):
    """Resolve an image config against the weights from the same commit."""
    revision = report["revision"]
    index = "model.safetensors.index.json"
    vision_prefixes = ("model.vision_model.",) if family == "granite_docling" else ("model.visual.", "visual.")
    weights = [f for f in pick_source_files(files) if f.endswith(".safetensors")]
    # from_pretrained prefers model.safetensors if both layouts are present.
    if "model.safetensors" in files:
        weights = ["model.safetensors"]
    try:
        if index in files and "model.safetensors" not in files:
            data = json.loads(hub_text(args.model, index, revision) or "null")
            weight_map = data.get("weight_map") if isinstance(data, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"{index} has no nonempty weight_map")
            shards = set(weights)
            vision_by_shard = {}
            for key, shard in weight_map.items():
                if shard not in shards:
                    fail(f"inconsistent checkpoint: {index} maps {key} to absent shard {shard}", stage="fetch", code=2)
                if key.startswith(vision_prefixes):
                    vision_by_shard.setdefault(shard, []).append(key)
            for shard, expected in vision_by_shard.items():
                header = api.parse_safetensors_file_metadata(args.model, shard, revision=revision)
                for key in expected:
                    if key not in header.tensors:
                        fail(f"inconsistent checkpoint: {shard} is missing indexed tensor {key}", stage="fetch", code=2)
            has_vision = bool(vision_by_shard)
        else:
            if len(weights) != 1:
                raise ValueError("expected a safetensors index or a single safetensors file")
            keys = api.parse_safetensors_file_metadata(args.model, weights[0], revision=revision).tensors
            has_vision = any(key.startswith(vision_prefixes) for key in keys)
    except Exception as exc:
        fail(f"could not inspect {family} weights at {revision}: {exc}", stage="fetch", code=2)
    if has_vision:
        return "vlm"
    reason = "vision_config is present but the pinned checkpoint has no vision tensors"
    if args.task == "vlm":
        option = "--image-size" if getattr(args, "image_size", None) is not None else "--task vlm"
        refuse(report, "vlm_weights", f"{option}: {reason}", "use --task text or an image-text checkpoint")
    report["decisions"]["task_reason"] = f"Selected text: {reason}"
    return "text"


def download_source(report, model_id, revision, names, *, max_workers=8):
    """snapshot_download of exactly `names` at the pinned commit (xet off: it
    stalls on multi-GB pulls on this host). Returns the snapshot dir."""
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    cached = {n for n in names
              if isinstance(try_to_load_from_cache(model_id, n, revision=revision), str)}
    t0 = time.time()
    snap = Path(snapshot_download(model_id, revision=revision, max_workers=max_workers,
                                  allow_patterns=[re.sub(r"([*?\[])", r"[\1]", n) for n in names]))
    report["download"] = {"seconds": round(time.time() - t0, 1), "files": len(names),
                          "files_already_cached": len(cached)}
    return snap, cached


def verify_source(report, api, model_id, revision, snap, names, cached):
    """Size and hash of every fetched file against the Hub's tree at the
    commit: an LFS file by its sha256 (the LFS oid), any other by its git blob
    sha1. Returns the lock's source.files (path, size, sha256, lfs)."""
    options = {"recursive": True} if any("/" in n for n in names) else {}
    tree = {f.path: f for f in api.list_repo_tree(model_id, revision=revision, **options)
            if hasattr(f, "size")}
    try:
        rows = verified_tree_files(snap, revision, tree, names)
    except ValueError as e:
        fail(str(e), stage="fetch")
    report["download"]["bytes_fetched"] = sum(row["size"] for row in rows if row["path"] not in cached)
    report["download"]["verified"] = len(rows)
    return rows


def pin_system_metadata(uuid_value, timestamp):
    """Override the builder's default UUID and wall time for every pack in
    this process. LitertLmFileBuilder._build_sections looks up this global."""
    from litert_lm_builder import litertlm_builder as lb

    def populate_system_metadata(system_metadata):
        kept = [m for m in system_metadata if m.key not in ("uuid", "creation_timestamp")]
        return kept + [lb.Metadata(key="uuid", value=uuid_value, dtype=lb.DType.STRING),
                       lb.Metadata(key="creation_timestamp", value=timestamp,
                                   dtype=lb.DType.STRING)]

    lb.populate_system_metadata = populate_system_metadata


def local_checkpoint_files(folder, *, adapter=False):
    names = pick_source_files(p.name for p in folder.iterdir() if p.is_file())
    if adapter and (folder / "adapter_model.bin").is_file():
        names.append("adapter_model.bin")
    return [(name, sha256_file(folder / name)) for name in sorted(names)]


def local_source(folder, files):
    encoded = json.dumps(files, separators=(",", ":")).encode()
    return {"repo": str(folder), "revision": "sha256:" + hashlib.sha256(encoded).hexdigest()}


def gemma4_local_system_metadata(folder, toolchain_id, *, files=None):
    """Identify the exported checkpoint by its input filenames and contents."""
    if files is None:
        files = local_checkpoint_files(folder)
    identity = json.dumps(["gemma4_v2", toolchain_id, files], separators=(",", ":"))
    return {
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, identity)),
        # Local checkpoints have no pinned commit date. Use a reproducible timestamp.
        "creation_timestamp": "1970-01-01T00:00:00.000000+00:00",
    }


def read_system_metadata(path):
    """{key: value} of a bundle header's system metadata (string values)."""
    from litert_lm_builder import litertlm_core
    from litert_lm_builder import litertlm_header_schema_py_generated as schema
    end_at = litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET
    with open(path, "rb") as f:
        head = f.read(1 << 16)
        hdr_end = int.from_bytes(head[end_at:end_at + 8], "little")
        if hdr_end > len(head):
            f.seek(0)
            head = f.read(hdr_end + 64)
    meta = schema.LiteRTLMMetaData.GetRootAs(
        bytearray(head[litertlm_core.HEADER_BEGIN_BYTE_OFFSET:hdr_end]), 0)
    out, sm = {}, meta.SystemMetadata()
    for i in range(sm.EntriesLength()):
        kv = sm.Entries(i)
        value = None
        if kv.ValueType() == schema.VData.StringValue:
            sv = schema.StringValue()
            sv.Init(kv.Value().Bytes, kv.Value().Pos)
            value = sv.Value().decode()
        out[kv.Key().decode()] = value
    return out


def bundle_identity(path, *, sha256=None):
    """sha256, size, per-section sha256 (scripts/section_identity.py) and the
    header's system metadata of a bundle."""
    from section_identity import sections
    return {
        "file": Path(path).name,
        "size": Path(path).stat().st_size,
        "sha256": sha256 or sha256_file(path),
        "sections": [{"index": i, "type": t, "size": s, "sha256": h}
                     for i, (t, s, h) in enumerate(sections(str(path)))],
        "system_metadata": read_system_metadata(path),
    }


def toolchain_info():
    """The exporter stack of this interpreter: id lt<litert-torch>-b<builder>-t<torch>,
    every installed distribution, python, and uv.lock's sha256 when this is the
    pinned environment."""
    import importlib.metadata as md
    import platform
    pkgs = {}
    for d in md.distributions():
        name = re.sub(r"[-_.]+", "-", d.metadata["Name"] or "").lower()
        if name:
            pkgs[name] = d.version
    v = lambda n: pkgs.get(n, "none")  # noqa: E731
    gemma4 = in_gemma4_env()
    pinned = gemma4 or in_pinned_env()
    lock = (gemma4_v2.PROJECT if gemma4 else REPO_ROOT) / "uv.lock"
    exporter = "litert-torch-nightly" if gemma4 else "litert-torch"
    builder = "litert-lm-builder-nightly" if gemma4 else "litert-lm-builder"
    return {
        "id": f"lt{v(exporter)}-b{v(builder)}-t{v('torch')}",
        "python": platform.python_version(),
        "pinned_env": pinned,
        "uv_lock_sha256": sha256_file(lock) if pinned and lock.exists() else None,
        "packages": dict(sorted(pkgs.items())),
    }


def converter_info():
    """convert.py's own sha256 (its guards change bytes) and the repo commit; from the
    package, its version instead (the unpacked copy is no checkout)."""
    if PACKAGE:
        return {"path": "scripts/convert.py", "sha256": sha256_file(Path(__file__)),
                "repo_commit": None, "package": f"hf-to-litertlm {PACKAGE}"}
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    return {"path": "scripts/convert.py", "sha256": sha256_file(Path(__file__)),
            "repo_commit": head.stdout.strip() if head.returncode == 0 else None}


# One field litert-torch 0.9.4 writes that litert-lm-builder 0.18.0 no longer has: the gemma4
# metadata builder sets llm_model_type.gemma4.use_template_for_fc_format (0.9.4
# export_hf/model_ext/gemma4/metadata_builder.py l.54), 0.18.0's Gemma4 message dropped the field
# (0.16.1 and 0.17.1 carry it), and every gemma4 export of the pair dies at the packaging step
# (AttributeError, measured 2026-10-19; google-ai-edge/litert-torch#1329). litert-torch 0.11.1 no longer
# assigns it (#1241), so the shim does nothing with builder 0.20.1.
GEMMA4_FC_LINE = "  llm_metadata.llm_model_type.gemma4.use_template_for_fc_format = True\n"


def builder_compat(report):
    """When the installed builder's Gemma4 message lacks use_template_for_fc_format and the
    installed litert-torch still writes it, run the gemma4 metadata builder without that one
    line (the function recompiled from its own source minus the line, as litert-torch main has
    it). Nothing changes for any other pair; the report and the lock record the skip when the
    gemma4 metadata builder actually runs, so only a gemma4 lock carries it."""
    import importlib
    import inspect
    from litert_lm_builder.runtime.proto import llm_model_type_pb2
    if "use_template_for_fc_format" in llm_model_type_pb2.Gemma4.DESCRIPTOR.fields_by_name:
        return
    try:
        mod = importlib.import_module(
            "litert_torch.generative.export_hf.model_ext.gemma4.metadata_builder")
    except ImportError:
        return
    src = inspect.getsource(mod.build_llm_metadata)
    if src.count(GEMMA4_FC_LINE) != 1:
        return
    scope = {}
    exec(compile(src.replace(GEMMA4_FC_LINE, ""), mod.__file__, "exec"), mod.__dict__, scope)
    without_line = scope["build_llm_metadata"]
    label = "gemma4-use_template_for_fc_format (litert-torch#1329, fixed on main by #1241)"

    def build_llm_metadata(*args, **kwargs):
        compat = report["decisions"].setdefault("compat", [])
        if label not in compat:
            compat.append(label)
        return without_line(*args, **kwargs)

    mod.build_llm_metadata = build_llm_metadata


# Gemma 4 configs written by newer transformers carry the full-attention layers' head size per
# layer: text_config.per_layer_config {"04": {"head_dim": 512}, ...} and no global_head_dim
# (rizhsh/gemma-4-E2B-patent-claim-revision, saved by 5.17.0). That is what 5.19.0's
# Gemma4TextConfig.__post_init__ makes of global_head_dim (and of num_global_key_value_heads when
# attention_k_eq_v is set): one override per full_attention layer. The pinned 5.14.1 reads
# global_head_dim (modeling_gemma4.py l.1194) and stops while it validates such a config:
# validate_architecture's hasattr(self, "head_dim") meets the heterogeneity mixin, which raises
# AmbiguousGlobalPerLayerAttributeError (the nightly probe's FAIL fetch on one E2B and two E4B
# finetunes, 2026-10-23 to 10-26).
# The same configs name the vision tower's rotary type "axial": 5.19.0's Gemma4VisionConfig has
# default_rope_type "axial" and renames a saved "default" to it; 5.14.1 has no "axial" (KeyError when
# the vision tower is built, 2026-10-27) and computes the same inverse frequencies under "default"
# (Gemma4VisionRotaryEmbedding.compute_default_rope_parameters = 5.19.0's
# compute_axial_rope_parameters).
GEMMA4_PER_LAYER_FIELDS = {"head_dim": "global_head_dim",
                           "num_key_value_heads": "num_global_key_value_heads"}


def gemma4_per_layer_fields(text_config):
    """The global fields of the pinned transformers that a Gemma 4 text config's per_layer_config
    stands for ({"global_head_dim": 512}), or None when it is not exactly the newer form: one
    identical override on every full_attention layer and on no other, of head_dim (and of
    num_key_value_heads only when attention_k_eq_v is set), with no global field already set."""
    plc, types = text_config.get("per_layer_config"), text_config.get("layer_types")
    if not isinstance(plc, dict) or not plc or not isinstance(types, list):
        return None
    try:
        layers = {int(k): v for k, v in plc.items()}
    except (TypeError, ValueError):
        return None
    full = {i for i, t in enumerate(types) if t == "full_attention"}
    overrides = list(layers.values())
    if set(layers) != full or not all(isinstance(o, dict) and o == overrides[0] for o in overrides):
        return None
    keys = set(overrides[0])
    if "head_dim" not in keys or not keys <= set(GEMMA4_PER_LAYER_FIELDS):
        return None
    if "num_key_value_heads" in keys and text_config.get("attention_k_eq_v") is not True:
        return None
    fields = {GEMMA4_PER_LAYER_FIELDS[k]: v for k, v in overrides[0].items()}
    if any(f in text_config for f in fields):
        return None
    return fields


def gemma4_config_compat(report):
    """Load configs in this process with the newer Gemma 4 forms turned back into what the pinned
    transformers has: a per_layer_config into the global fields (gemma4_per_layer_fields) and the
    vision rotary type "axial" into "default", so the source loads as google/gemma-4-E2B-it's own
    config does. The files on disk stay as the Hub has them (the lock's source hashes hold); the
    report and the lock record each rewrite when it happens, so only such a lock carries it. Any
    other per_layer_config or rotary type is left for transformers to judge."""
    from transformers import configuration_utils, modeling_rope_utils
    from transformers.models.gemma4 import configuration_gemma4
    pinned = configuration_gemma4.Gemma4TextConfig.__dataclass_fields__
    per_layer = all(f in pinned for f in GEMMA4_PER_LAYER_FIELDS.values())
    axial = ("axial" not in modeling_rope_utils.ROPE_INIT_FUNCTIONS and getattr(
        configuration_gemma4.Gemma4VisionConfig, "default_rope_type", "default") != "axial")
    if not (per_layer or axial):
        return
    base = configuration_utils.PreTrainedConfig
    get_config_dict = base.get_config_dict.__func__

    def record(label):
        compat = report["decisions"].setdefault("compat", [])
        if label not in compat:
            compat.append(label)
            print(f"NOTE: {label}")

    def compat_get_config_dict(cls, *args, **kwargs):
        config_dict, rest = get_config_dict(cls, *args, **kwargs)
        model_type, version = config_dict.get("model_type"), config_dict.get("transformers_version")
        text_config = {"gemma4": config_dict.get("text_config"),
                       "gemma4_text": config_dict}.get(model_type)
        vision_config = {"gemma4": config_dict.get("vision_config"),
                         "gemma4_vision": config_dict}.get(model_type)
        fields = (gemma4_per_layer_fields(text_config)
                  if per_layer and isinstance(text_config, dict) else None)
        if fields:
            layers = sorted(int(k) for k in text_config.pop("per_layer_config"))
            text_config.update(fields)
            record(f"gemma4-per_layer_config {fields} on layers {layers} (written by transformers "
                   f"{version}; read as global fields)")
        rope = vision_config.get("rope_parameters") if isinstance(vision_config, dict) else None
        if axial and isinstance(rope, dict) and rope.get("rope_type") == "axial":
            rope["rope_type"] = "default"
            record(f"gemma4-vision rope_type axial (written by transformers {version}; read as "
                   "default, the pinned name of the same rotary)")
        return config_dict, rest

    base.get_config_dict = classmethod(compat_get_config_dict)


class StageTracker:
    """Which stage the stock export is in — load, trace, convert, quantize,
    bundle — written to convert_report.json when it changes, so a failure or a
    --max-minutes timeout names its stage. The export calls each hooked function
    through its module attribute (export.py: export_lib.load_model; core.py:
    torch.export.export and litert_converter.exported_programs_to_flatbuffer;
    export_lib: quantize_model), so wrapping the attribute is enough."""

    def __init__(self, report):
        self.report = report

    def enter(self, stage):
        if self.report.get("stage") != stage:
            self.report["stage"] = stage
            write_report(self.report)

    def install(self):
        import functools
        import importlib
        import torch
        from litert_torch.generative.export_hf.core import export_lib
        from litert_torch.generative.export_hf.core import litert_lm_builder as hf_bundle
        converter = importlib.import_module("litert_torch._convert.litert_converter")

        def wrap(owner, name, stage, after=None):
            fn = getattr(owner, name)

            @functools.wraps(fn)
            def staged(*a, **k):
                self.enter(stage)
                out = fn(*a, **k)
                if after:
                    self.enter(after)
                return out
            setattr(owner, name, staged)

        wrap(export_lib, "load_model", "load")
        wrap(torch.export, "export", "trace", after="convert")
        wrap(converter, "exported_programs_to_flatbuffer", "convert")
        wrap(export_lib, "quantize_model", "quantize")
        wrap(export_lib, "export_tokenizer", "bundle")
        wrap(hf_bundle, "package_model", "bundle")


@contextmanager
def phi3_longrope_source(source, cfg):
    """Expose the canonical Phi-3 config to every loader while retaining the verified source files."""
    rope = cfg.get("rope_scaling")
    if (cfg.get("model_type") != "phi3" or not isinstance(rope, dict)
            or rope.get("rope_type", rope.get("type")) != "su" or "original_max_position_embeddings" not in cfg):
        yield source, cfg
        return

    # Phi3Config renames su after standardizing RoPE, too late to copy the original context length.
    from tempfile import TemporaryDirectory
    params = {k: v for k, v in rope.items() if k != "type"}
    params.update(rope_type="longrope", original_max_position_embeddings=cfg["original_max_position_embeddings"])
    canonical = dict(cfg, rope_scaling=params)
    with TemporaryDirectory(prefix="phi3-longrope-") as tmp:
        root = Path(tmp)
        for path in Path(source).iterdir():
            if path.name != "config.json":
                (root / path.name).symlink_to(path.resolve())
        (root / "config.json").write_text(json.dumps(canonical))
        yield root, canonical


def longrope_rope(cfg):
    """(rope parameters, original_max_position_embeddings) of a longrope model, else (None, None)."""
    rope = cfg.get("rope_scaling") or cfg.get("rope_parameters") or {}
    if (rope.get("rope_type") or rope.get("type")) != "longrope":
        return None, None
    return rope, cfg.get("original_max_position_embeddings") or rope.get("original_max_position_embeddings")


def install_static_longrope(report, cfg, cache_length):
    """longrope (Phi-3.5, Phi-4-mini): the rotary module's forward runs transformers' dynamic_rope_update, which picks
    the long or short frequencies on the data-dependent `seq_len > original_max_position_embeddings`
    (modeling_rope_utils longrope_frequency_update) and stops torch.export (GuardOnDataDependentSymNode on Eq(u0, 1),
    measured 2026-12-08 on microsoft/Phi-4-mini-reasoning). For every position below original_max_position_embeddings
    that update registers original_inv_freq, the short-factor frequencies the module computed at init (rope_init_fn
    with seq_len None), so when the bundle's context (cache_length) is at most original_max_position_embeddings the
    module's own forward without the wrapper (functools.wraps keeps it as __wrapped__) gives the same values for every
    position the bundle reaches. The unwrapping is done on the loaded model, through export_lib.load_model (the
    export calls it as a module attribute). A longer context is refused: there the long factors would be needed."""
    rope, original = longrope_rope(cfg)
    if rope is None:
        return
    if not original or cache_length > original:
        fail(f"longrope with a {cache_length}-token context past original_max_position_embeddings={original}",
             stage="trace", code=2,
             hint="the export's context must stay within original_max_position_embeddings for the static rotary")
    import types
    import torch
    from litert_torch.generative.export_hf.core import export_lib
    load = export_lib.load_model

    def without_rope_update(forward):
        """The function under transformers' dynamic_rope_update in a decorated forward (torch.no_grad wraps it from
        outside), run under no_grad as before; None when the chain holds no dynamic_rope_update."""
        chain = []
        while hasattr(forward, "__wrapped__"):
            chain.append(forward)
            forward = forward.__wrapped__
        # functools.wraps copies __qualname__ from the wrapped function; the code object keeps its own name
        if not any("dynamic_rope_update" in getattr(getattr(f, "__code__", None), "co_qualname", "") for f in chain):
            return None
        return torch.no_grad()(forward)

    def load_static_longrope(*a, **k):
        artifacts = load(*a, **k)
        n = 0
        for module in artifacts.model.modules():
            if getattr(module, "rope_type", None) != "longrope":
                continue
            forward = without_rope_update(type(module).forward)
            if forward is not None:
                module.forward = types.MethodType(forward, module)
                n += 1
        if not n:
            fail("no longrope rotary module with a dynamic update to replace", stage="load", code=3)
        report["decisions"]["static_longrope"] = {"modules": n, "cache_length": cache_length,
                                                  "original_max_position_embeddings": original}
        print(f"static longrope: {n} rotary modules run their short-factor frequencies without the dynamic update "
              f"(context {cache_length} <= original_max_position_embeddings {original})")
        return artifacts
    export_lib.load_model = load_static_longrope


def uniform_sliding_window(source):
    """The window of a model whose every layer attends through one sliding window (Phi-3, Phi-4-mini), else None.
    Read from the config as transformers loads it, never from config.json alone: the config class fills layer_types
    from sliding_window_pattern (Gemma 3: a 512-token window on five layers of six, which litert-torch masks itself),
    or clears sliding_window when use_sliding_window is false (Qwen2), so a config.json with a window and no
    layer_types is not yet a model that slides on every layer. Mistral is left out: litert-torch builds its mask
    (is_mistral). A config that does not load without remote code gives None, and the export goes on as before."""
    from transformers import AutoConfig
    try:
        # trust_remote_code=False refuses at once (unset, transformers asks on stdin and waits for its timeout)
        loaded = AutoConfig.from_pretrained(str(source), trust_remote_code=False)
    except Exception:  # noqa: BLE001 - not a native transformers config: nothing is changed
        return None
    window = getattr(loaded, "sliding_window", None)
    if not window or getattr(loaded, "model_type", "") == "mistral":
        return None
    if any("sliding" in str(t) for t in getattr(loaded, "layer_types", None) or []):
        return None
    return int(window)


def install_uniform_sliding(report, source, export_kwargs):
    """A model whose every layer slides (Phi-3, Phi-4-mini) builds its mask with transformers'
    create_sliding_window_causal_mask, which litert-torch 0.9.4's export does not supply, so its attention gets no mask
    ("Mask should not be None!", measured 2026-12-08 on microsoft/Phi-3-mini-4k-instruct and
    microsoft/Phi-4-mini-reasoning). transformers' sliding window keeps the keys with kv_idx > q_idx - window
    (masking_utils sliding_window_overlay), so over a context no longer than the window it is the causal mask: the
    loaded model runs with sliding_window None, and a window shorter than the export's context shortens the context
    to the window (Phi-3-mini-4k: 2047), so every position the bundle reaches gets the model's own mask."""
    window = uniform_sliding_window(source)
    if window is None:
        return
    cache = export_kwargs.get("cache_length", EXPORT_DEFAULTS["cache_length"])
    if window < cache:
        export_kwargs["cache_length"] = window
        prefill = export_kwargs.get("prefill_lengths", EXPORT_DEFAULTS["prefill_lengths"])
        export_kwargs["prefill_lengths"] = [p for p in prefill if p <= window] or [min(prefill + [window])]
    from litert_torch.generative.export_hf.core import export_lib
    load = export_lib.load_model

    def load_without_sliding(*a, **k):
        artifacts = load(*a, **k)
        for c in {id(x): x for x in (artifacts.model.config, getattr(artifacts, "model_config", None),
                                     getattr(artifacts, "text_model_config", None)) if x is not None}.values():
            if getattr(c, "sliding_window", None) is not None:
                c.sliding_window = None
        return artifacts
    export_lib.load_model = load_without_sliding
    report["decisions"]["uniform_sliding_window"] = {"window": window, "cache_length": export_kwargs["cache_length"]}
    print(f"sliding window {window} on every layer: context {export_kwargs['cache_length']} <= window, so the "
          "causal mask is the model's own (sliding_window None on the loaded model)")


def deepseek_v2_real_rope(stack):
    """The V2 complex multiply in real arithmetic (aten.polar has no LiteRT lowering)."""
    from unittest.mock import patch

    import torch
    from transformers.models.deepseek_v2 import modeling_deepseek_v2 as v2
    from transformers.models.deepseek_v3 import modeling_deepseek_v3 as v3

    def frequencies(self, x, position_ids):
        # Use V2's own inverse frequencies and scaling, retaining its float32 math.
        cos, sin = v3.DeepseekV3RotaryEmbedding.forward(self, x.float(), position_ids)
        # V3 repeats each table twice. Pack one copy of each in a tensor so
        # V2 attention can move both to the query device with its normal .to().
        half = cos.shape[-1] // 2
        return torch.stack((cos[..., :half], sin[..., :half]), dim=-1)

    def apply_rotary(q, k, frequencies):
        cos, sin = frequencies.unsqueeze(1).unbind(-1)

        def rotate(x):
            real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(-2).type_as(x)

        return rotate(q), rotate(k)

    stack.enter_context(patch.object(v2.DeepseekV2RotaryEmbedding, "forward", frequencies))
    stack.enter_context(patch.object(v2, "apply_rotary_emb", apply_rotary))


@contextmanager
def stock_qwen35_session_state(config):
    """Clear linear attention on the first prefill or decode of a new CPU session."""
    if config.get("model_type") not in ("qwen3_5", "qwen3_5_text"):
        yield
        return

    from unittest.mock import patch
    import torch
    from litert_torch.generative.export_hf.core.cache import LiteRTLMConvCacheLayer
    from litert_torch.generative.export_hf.core.exportable_module import LiteRTExportableModuleForDecoderOnlyLM

    adapt = LiteRTExportableModuleForDecoderOnlyLM.adapt_inputs

    def adapt_inputs(self, *args, **kwargs):
        inputs = adapt(self, *args, **kwargs)
        # Continuation chunks can have zero-filled tails. Only the first position
        # restarts the session, including a one-token prompt entering decode.
        start = inputs["cache_position"][0] == 0
        for layer in inputs["past_key_values"].layers:
            if isinstance(layer, LiteRTLMConvCacheLayer):
                layer.conv_states = torch.where(start, 0.0, layer.conv_states)
                layer.recurrent_states = torch.where(start, 0.0, layer.recurrent_states)
        return inputs

    with patch.object(LiteRTExportableModuleForDecoderOnlyLM, "adapt_inputs", adapt_inputs):
        yield


@contextmanager
def lfm2_moe_session_state():
    """Clear the short-conv state on the first prefill or decode of a new CPU session.

    LiteRT-LM 0.18 can retain the previous Session's state at step zero; dense LFM2 clears it inside its conv
    override, while lfm2_moe keeps the released conv forward, so the inputs are cleared here instead.
    """
    from unittest.mock import patch
    import torch
    from litert_torch.generative.export_hf.core.cache import LiteRTLMConvCacheLayer
    from litert_torch.generative.export_hf.core.exportable_module import LiteRTExportableModuleForDecoderOnlyLM

    adapt = LiteRTExportableModuleForDecoderOnlyLM.adapt_inputs

    def adapt_inputs(self, *args, **kwargs):
        inputs = adapt(self, *args, **kwargs)
        start = inputs["cache_position"][0] == 0
        for layer in inputs["past_key_values"].layers:
            if isinstance(layer, LiteRTLMConvCacheLayer):
                layer.conv_states = torch.where(start, 0.0, layer.conv_states)
        return inputs

    with patch.object(LiteRTExportableModuleForDecoderOnlyLM, "adapt_inputs", adapt_inputs):
        yield


@contextmanager
def stock_lfm2_conv(config, *, int4=False, gpu=False, tracker=None):
    """Adapt ShortConv and select the LFM2 text exporter for every stock quantization recipe.

    The int4 keyword is retained for callers of the original context manager.
    """
    from functools import partial

    if config.get("model_type") == "lfm2_moe":
        if gpu or int4:
            raise ValueError("lfm2_moe supports CPU int8 only")
        # Keep 0.11's channels-last conv cache. Only dense LFM2 needs the
        # legacy CPU signature and the forward override below.
        from lfm2_moe import Lfm2MoeExtension
        with lfm2_moe_session_state():
            yield partial(export_lfm2, tracker=tracker, gpu=False, promote=False, model_extension=Lfm2MoeExtension())
        return
    if config.get("model_type") != "lfm2":
        yield
        return

    from unittest.mock import patch
    import torch
    from litert_torch.generative.export_hf.model_ext.lfm2.short_conv import Lfm2ShortConv

    forward = Lfm2ShortConv.forward

    def conv(self, hidden_states, past_key_values=None, cache_position=None, attention_mask=None, valid_mask=None):
        if cache_position is not None:
            layer = past_key_values.layers[self.layer_idx]
            # The runtime zero-fills unused positions. A slice assignment in
            # the stock fallback lowers to a rank-one PAD on the comparisons.
            first = torch.ones_like(cache_position[:1], dtype=torch.bool)
            valid_mask = torch.cat((first, cache_position[1:] > cache_position[:-1]))
            if gpu:
                from lfm2_gpu import short_conv
                return short_conv(self, hidden_states, layer, cache_position, valid_mask)
            # LiteRT-LM 0.18 can retain the previous Session's state at step zero.
            state = torch.where(cache_position[0] == 0, 0.0, layer.conv_states)
            # CPU keeps the 0.9 channels-first signature. Direct calls with
            # a 0.11 cache also work, with history on axis 1.
            channels_last = state.shape[1] != self.conv.in_channels
            if channels_last:
                state = state.transpose(1, 2)
            projected = self.in_proj(hidden_states * valid_mask.reshape(1, -1, 1))
            b, c, x = projected.transpose(1, 2).chunk(3, dim=1)
            padded = torch.cat((state, b * x), dim=2)
            # A static filter lets the dynamic int8 recipe quantize this
            # depthwise conv. The GPU composite takes the filter as an input.
            y = self.conv(padded) * c
            history = state.shape[2]
            if hidden_states.shape[1] == 1:
                next_state = padded[:, :, -history:]
            else:
                count = valid_mask.float().sum().reshape(1).int()
                indices = count + torch.arange(history, device=padded.device, dtype=torch.int32)
                next_state = torch.index_select(padded, 2, indices)
            layer.conv_states = next_state.transpose(1, 2) if channels_last else next_state
            return self.out_proj(y.transpose(1, 2))
        return forward(self, hidden_states, past_key_values, cache_position, attention_mask, valid_mask)

    with ExitStack() as stack:
        stack.enter_context(patch.object(Lfm2ShortConv, "forward", conv))
        if gpu:
            from lfm2_gpu import prefill_with_activation
            from litert_torch.generative.export_hf.core import exportable_module
            from litert_torch.generative.export_hf.core.external_emb import exportable_module as external

            for prefill in (exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill,
                            external.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder):
                stack.enter_context(patch.object(prefill, "forward", prefill_with_activation(prefill.forward)))
            from litert_torch.generative.export_hf.experimental.composites import sdpa
            stack.enter_context(patch.object(sdpa, "MASK_FILL_VALUE", -65504.0))
        else:
            from litert_torch.generative.export_hf.core.exportable_module import LiteRTExportableModuleForDecoderOnlyLM

            sample = LiteRTExportableModuleForDecoderOnlyLM.get_sample_kv_cache

            def cpu_cache(self, model_config):
                inputs, shapes = sample(self, model_config)
                for layer in inputs["kv_cache"].layers:
                    if getattr(layer, "layer_type", None) == "conv":
                        layer.conv_states = layer.conv_states.transpose(1, 2).contiguous()
                return inputs, shapes

            stack.enter_context(patch.object(LiteRTExportableModuleForDecoderOnlyLM, "get_sample_kv_cache", cpu_cache))
        yield partial(export_lfm2, tracker=tracker, gpu=gpu)


def export_lfm2(*, model, output_dir, tracker, gpu, promote=True, **options):
    """Run the stock text tasks with scalar promotion on the decoder artifact.

    promote=False skips the promotion: lfm2_moe is CPU only, and its router's TOPK_V2 takes a scalar k."""
    from dataclasses import fields, replace
    from tempfile import TemporaryDirectory
    from litert_quantizer import quantizer, recipe as recipes
    from litert_torch.generative.export_hf import export_utils
    from litert_torch.generative.export_hf.core import export_lib, litert_lm_builder
    from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
    from litert_torch.generative.export_hf.export import run_export_tasks
    from gpu_scalars import promote_gpu_scalars

    def export_decoder(source, config, artifacts):
        # Ask the stock decoder task for its float artifact. Only its owner
        # sees this Quantizer and its offset-resolved, in-memory model.
        artifacts = export_lib.export_text_prefill_decode_model(
            source, replace(config, quantization_recipe=None), artifacts)
        if tracker is not None:
            tracker.enter("quantize")
        path = Path(artifacts.prefill_decode_model_path)
        recipe = config.quantization_recipe
        qt = quantizer.Quantizer(str(path), recipe if recipe.endswith(".json") else getattr(recipes, recipe)())
        decoder = qt._float_model
        graphs = {sig.subgraphIndex for sig in decoder.signatureDefs}
        if gpu:
            from lfm2_gpu import remove_prefill_activation
            remove_prefill_activation(decoder)
            graphs.update({
                op.builtinOptions2.decompositionSubgraphIndex
                for index in graphs for op in decoder.subgraphs[index].operators
                if hasattr(op.builtinOptions2, "decompositionSubgraphIndex")
            })
        for index in sorted(graphs) if promote else ():
            promote_gpu_scalars(decoder, decoder.subgraphs[index])
        output = path.with_name(path.stem + "_quantized.tflite")
        qt.quantize().export_model(str(output), overwrite=True)
        return replace(artifacts, prefill_decode_model_path=str(output))

    with TemporaryDirectory(dir=output_dir) as work_dir:
        config_fields = {f.name for f in fields(ExportableModuleConfig)}
        extra = {k: v for k, v in options.items() if k not in config_fields}
        config = ExportableModuleConfig(model=model, output_dir=output_dir, work_dir=work_dir,
                                        extra_kwargs=extra, **{k: v for k, v in options.items() if k in config_fields})
        export_utils.validate_pipeline_config(config)
        tasks = [export_decoder]
        if config.externalize_embedder:
            tasks.append(export_lib.export_embedder_model)
        tasks.extend((export_lib.export_additional_models, export_lib.export_tokenizer, litert_lm_builder.package_model))
        run_export_tasks(tasks, config)


@contextmanager
def stock_mla_cache(config):
    """Adapt the Granite patch's materialized MLA layout to the released cache API."""
    cfg = config.get("text_config") or config
    fields = ("kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim")
    if any(cfg.get(field) is None for field in fields):
        yield
        return

    from litert_torch.generative.export_hf.core import attention, cache
    from transformers import AttentionInterface
    from unittest.mock import patch

    key_width = cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"]
    value_width = cfg["v_head_dim"]

    layer = cache.LiteRTLMCacheLayer
    stock_shape = layer._infer_cache_shape_from_config
    stock_update = layer.update

    def mla_shape(cls, model_config, layer_index, export_config):
        layer_types = getattr(model_config, "layer_types", None)
        if layer_types and layer_types[layer_index] != "full_attention":
            return stock_shape(model_config, layer_index, export_config)
        # MLA decompresses one key and value per query head before updating the cache.
        heads = export_config.batch_size * model_config.num_attention_heads
        length = export_config.cache_length

        def shape(width, time_axis):
            return (1, heads, length, width) if time_axis == 2 else (1, heads, width, length)

        return shape(key_width, export_config.k_ts_idx), shape(value_width, export_config.v_ts_idx), "full_attention"

    def mla_update(self, key_states, value_states, *args, **kwargs):
        if self.is_sliding:
            return stock_update(self, key_states, value_states, *args, **kwargs)
        runtime = {**kwargs, **self.get_cache_runtime_args()}
        positions = runtime.pop("cache_position")
        self.cumulative_length += positions.numel()

        def arrange(states, time_axis, dtype):
            states = states.to(dtype)
            if runtime.get("kv_slice_preprocessed", False):
                return states
            # Fold batch and heads together, preserving this tensor's own head width.
            return states.flatten(0, 1).unsqueeze(0).transpose(2, time_axis)

        self.keys, self.values = cache._update_kv_impl(
            self.keys, self.values, arrange(key_states, self.k_ts_idx, self.keys.dtype),
            arrange(value_states, self.v_ts_idx, self.values.dtype), positions,
            self.k_ts_idx, self.v_ts_idx, **runtime)
        return self.keys, self.values

    def mla_attention(module, query, key, value, attention_mask, scaling=None, softcap=None, **kwargs):
        # The stock dot products accept independent widths. Its final reshape uses
        # the query width again, mixing up heads and tokens when the widths differ.
        batch, heads, length, width = query.shape
        sdpa = attention.scaled_dot_product_attention_transposed
        options = {}
        use_sdpa = kwargs.get("use_sdpa_composite", False) or kwargs.get("sdpa_use_composite", False)
        if kwargs.get("apply_gpu_composites") or use_sdpa:
            sdpa = attention.gpu_sdpa.scaled_dot_product_attention_transposed
            options = dict(param_tensor=kwargs.get("param_tensor"),
                           is_global=kwargs.get("is_global", not getattr(module, "is_sliding", False)),
                           use_sdpa_composite=use_sdpa)
        encoded = sdpa(query.reshape(1, batch * heads, length, width), key, value, head_size=width,
                       k_ts_idx=kwargs["k_ts_idx"], v_ts_idx=kwargs["v_ts_idx"], mask=attention_mask,
                       scale=scaling, softcap=softcap, **options)
        return encoded.reshape(batch, heads, length, value_width).transpose(1, 2), None

    # The registered cache pytree rebuilds the stock layer during tracing. Adapt
    # that class for this export so flatten/unflatten and k_/v_ names stay native.
    with ExitStack() as stack:
        if cfg.get("model_type") == "deepseek_v2":
            deepseek_v2_real_rope(stack)
        stack.enter_context(patch.object(layer, "_infer_cache_shape_from_config", classmethod(mla_shape)))
        if key_width != value_width:
            stack.enter_context(patch.object(layer, "update", mla_update))
            stack.enter_context(patch.dict(AttentionInterface._global_mapping,
                                           lrt_transposed_attention=mla_attention))
        yield


@contextmanager
def granite_int32_router(config):
    """Keep TOPK_V2's native indices for the sequential experts' INT32 masks."""
    if config.get("model_type") != "granitemoe":
        yield
        return

    import torch
    from unittest.mock import patch
    from tfl_ops import tfl_topk_v2
    from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeTopKRouter

    def forward(router, hidden_states):
        logits = torch.nn.functional.linear(hidden_states, router.weight).float()
        values, ids = tfl_topk_v2(logits, router.top_k)
        return ids, values.softmax(dim=-1).type_as(hidden_states), logits

    with patch.object(GraniteMoeTopKRouter, "forward", forward):
        yield


def install_moe_sequential(report, cfg):
    """A mixture-of-experts model other than Gemma: litert-torch 0.9.4's default experts implementation, litert_moe,
    is a custom op whose reference computes GELU-tanh (layers/moe.py _moe_experts_reference, the Gemma 4 FFN) and reads
    config.top_k_experts (Gemma 4's name), so a SiLU MoE stops at the trace (GraniteMoeConfig has no top_k_experts,
    measured 2026-12-08 on ibm-granite/granite-3.0-1b-a400m-instruct) and would compute the wrong activation even when
    the name exists. litert_moe_sequential runs each expert with the module's own act_fn (or
    ACT2FN[config.hidden_activation]) on pre-split weights. The export reads the choice from its config in
    export_lib.load_model, so it is set on the config that call receives."""
    moe = any(cfg.get(k) for k in ("num_experts_per_tok", "num_local_experts", "num_experts"))
    if not moe or str(cfg.get("model_type", "")).startswith("gemma"):
        return
    from litert_torch.generative.export_hf.core import export_lib
    load = export_lib.load_model

    def load_sequential_moe(model_path, export_config, *a, **k):
        export_config.moe_exports_implementation = "litert_moe_sequential"
        return load(model_path, export_config, *a, **k)
    export_lib.load_model = load_sequential_moe
    report["decisions"]["moe_experts"] = "litert_moe_sequential"
    print("moe: litert_moe_sequential (each expert with the model's own activation; litert_moe is Gemma's GELU op)")


def sp_missing_added(tok):
    """The added tokens (id, text) a SentencePiece tokenizer.model does not hold, or [] when the tokenizer is not one.
    litert-torch's export_tokenizer copies tokenizer.model into the bundle whenever the tokenizer's vocab_file is one,
    and that file knows only its own pieces: a Mistral or Llama fine-tune whose chat tokens were added in
    tokenizer.json (NousResearch/Hermes-2-Pro-Mistral-7B: <|im_end|> 32000 and <|im_start|> 32001 over 32,000 pieces)
    gets a bundle that reads "<|im_start|>" as seven text pieces where transformers reads one id (measured
    2026-12-09)."""
    vocab_file = str(getattr(tok, "vocab_file", "") or "")
    if not vocab_file.endswith("tokenizer.model") or not Path(vocab_file).exists():
        return []
    import sentencepiece as spm
    count = spm.SentencePieceProcessor(model_file=vocab_file).get_piece_size()
    return sorted((int(i), t.content) for i, t in getattr(tok, "added_tokens_decoder", {}).items() if int(i) >= count)


def sp_missing_used(tok):
    """The tokens of sp_missing_added that a prompt or a reply uses: they appear in the chat template (its default
    one) or are the eos / bos token. A tokenizer.model that lacks only padding tokens packs as it did."""
    missing = sp_missing_added(tok)
    if not missing:
        return []
    template = single_template(getattr(tok, "chat_template", None))[0] or ""
    special = {getattr(tok, "eos_token", None), getattr(tok, "bos_token", None)} - {None}
    return [(i, t) for i, t in missing if t in template or t in special]


def install_tokenizer_json_for_added(report):
    """Pack the HF tokenizer for missing added tokens and proven BOS/EOS edits.

    SentencePiece can hold special tokens as control IDs while splitting their spellings in prompt text.
    Unsetting vocab_file for the export selects the tokenizer used by apply_chat_template.
    """
    from litert_torch.generative.export_hf.core import export_lib
    export_tokenizer = export_lib.export_tokenizer

    def guarded(source_model_artifacts, *a, **k):
        tok = source_model_artifacts.tokenizer
        used = sp_missing_used(tok)
        template = report["decisions"].get("template") or {}
        edits = template.get("edits") or {}
        literal = edits.get("eos_literal") or edits.get("bos_literal")
        sp_literal = literal and str(getattr(tok, "vocab_file", "")).endswith("tokenizer.model")
        if not (used or sp_literal):
            return export_tokenizer(source_model_artifacts, *a, **k)
        reason = "the chat template writes a literal special token" if sp_literal else f"missing added tokens {used[:3]}"
        print(f"tokenizer: packing the HF tokenizer.json ({reason})")
        vocab_file = tok.vocab_file
        tok.vocab_file = None
        try:
            out = export_tokenizer(source_model_artifacts, *a, **k)
        finally:
            tok.vocab_file = vocab_file
        report["decisions"]["tokenizer_bundle"] = {
            "file": Path(str(getattr(out, "tokenizer_model_path", "") or "")).name or None,
            "sp_lacks_used": len(used), "first": used[:3]}
        return out
    export_lib.export_tokenizer = guarded


def install_sentencepiece_metadata_token_ids(report):
    """Store known special-token IDs when the packed SentencePiece model would read a different sequence."""
    from litert_torch.generative.export_hf.core import litert_lm_builder
    build_metadata = litert_lm_builder.build_llm_metadata

    def guarded(source_model_artifacts, export_config, chat_templates, exported_model_artifacts, *a, **k):
        metadata = build_metadata(
            source_model_artifacts, export_config, chat_templates, exported_model_artifacts, *a, **k)
        # package_model runs after export_tokenizer and uses this path, including any override.
        path = export_config.tokenizer_path_override or getattr(exported_model_artifacts, "tokenizer_model_path", None)
        if not path or str(path).endswith(".json"):
            return metadata

        import sentencepiece as spm
        processor = spm.SentencePieceProcessor(model_file=str(path))
        tok = source_model_artifacts.tokenizer
        changes = []

        def use_id(field, entry, token_id):
            if not entry.HasField("token_str") or not isinstance(token_id, int) or isinstance(token_id, bool):
                return
            text = entry.token_str
            piece_id = processor.piece_to_id(text)
            # LiteRT-LM's TokenToId treats even the literal unknown piece as a miss.
            ids = [piece_id] if piece_id != processor.unk_id() else processor.encode(text, out_type=int)
            if ids == [token_id]:
                return
            entry.token_ids.ids.append(token_id)  # Setting this oneof arm clears token_str.
            changes.append({"field": field, "text": text, "id": token_id})

        use_id("pad_token", metadata.pad_token, getattr(tok, "pad_token_id", None))
        if metadata.start_token.token_str == getattr(tok, "bos_token", None):
            use_id("start_token", metadata.start_token, getattr(tok, "bos_token_id", None))
        # The exporter also emits textual assistant suffixes and punctuation-prefixed stop sequences.
        special_tokens = getattr(tok, "all_special_tokens", ())
        texts = {entry.token_str for entry in metadata.stop_tokens if entry.HasField("token_str")}
        for entry in metadata.stop_tokens:
            if entry.HasField("token_str"):
                if entry.token_str == getattr(tok, "eos_token", None):
                    use_id("stop_tokens", entry, getattr(tok, "eos_token_id", None))
                elif entry.token_str in special_tokens and not any(
                        text and text != entry.token_str and entry.token_str.endswith(text) for text in texts):
                    use_id("stop_tokens", entry, tok.convert_tokens_to_ids(entry.token_str))
        if changes:
            report["decisions"]["sentencepiece_metadata_token_ids"] = changes
            print(f"tokenizer: stored SentencePiece metadata token IDs {changes}")
        return metadata

    litert_lm_builder.build_llm_metadata = guarded


def install_tokenizer_null_guard(report):
    """litert-torch 0.9.4's export_tokenizer saves the HF tokenizer.json and then runs _maybe_patch_tokenizer, which
    reads data.get('pre_tokenizer', {}).get('type'). A tokenizer.json that holds "pre_tokenizer": null (a Llama-style
    BPE whose word marker comes from the normalizer, e.g. microsoft/Phi-tiny-MoE-instruct) raises AttributeError there;
    export_tokenizer's broad except then converts the tokenizer to sentencepiece instead, and that file carries an
    empty piece, so LiteRT-LM refuses the bundle at engine creation ("piece must not be empty", measured 2026-12-09).
    The patch only rewrites a Metaspace pre-tokenizer, so a file whose pre_tokenizer or model is not an object needs
    none: it is skipped and the saved tokenizer.json goes into the bundle as it is. litert-torch main already reads
    data.get('pre_tokenizer') or {} (read 2026-12-09), so this guard can go once the pinned wheel has that."""
    from litert_torch.generative.export_hf.core import export_lib
    patch = export_lib._maybe_patch_tokenizer

    def guarded(tokenizer_path):
        if str(tokenizer_path).endswith(".json"):
            try:
                data = json.loads(Path(tokenizer_path).read_text())
            except (OSError, ValueError):
                return patch(tokenizer_path)
            clear_tokenizer_batch_options(data, tokenizer_path, report)
            if isinstance(data, dict) and not (isinstance(data.get("pre_tokenizer"), dict)
                                               and isinstance(data.get("model"), dict)):
                report["decisions"]["tokenizer_patch"] = "skipped (pre_tokenizer or model is not an object)"
                print("tokenizer: litert-torch's Metaspace patch skipped (tokenizer.json pre_tokenizer is "
                      f"{type(data.get('pre_tokenizer')).__name__}); the HF tokenizer.json goes in as saved")
                return None
            # The patch turns a Metaspace pre-tokenizer into ByteLevel as soon as one vocab piece holds 'Ġ' or 'Ċ',
            # which is meant for a byte-level vocab mislabeled as Metaspace. A SentencePiece-style vocab (Llama 2,
            # Mistral) has a few such pieces among thousands that start with '▁' (TinyDolphin-2.8-1.1b: 1 against
            # 16,409, measured 2026-12-09), and the rewrite would break it: such a vocab keeps its Metaspace.
            vocab = (data.get("model") or {}).get("vocab") if isinstance(data, dict) else None
            if isinstance(vocab, dict) and (data.get("pre_tokenizer") or {}).get("type") == "Metaspace":
                byte_level = sum(1 for k in vocab if "Ġ" in k or "Ċ" in k)
                word_start = sum(1 for k in vocab if k.startswith("▁"))
                if byte_level and word_start > byte_level:
                    report["decisions"]["tokenizer_patch"] = (f"skipped (SentencePiece-style vocab: {word_start} "
                                                              f"pieces start with '▁', {byte_level} hold 'Ġ'/'Ċ')")
                    print(f"tokenizer: litert-torch's ByteLevel patch skipped ({word_start} '▁' pieces against "
                          f"{byte_level} 'Ġ'/'Ċ'); the Metaspace tokenizer.json goes in as saved")
                    return None
        return patch(tokenizer_path)
    export_lib._maybe_patch_tokenizer = guarded


def install_int4_scale_floor(report):
    from gpu_form import install_int4_scale_floor as install

    install(report)


def run_capped(args, out_dir, *, bundle_stem=None):
    """Supervise the plain child and give optional GPU forms their own time."""
    with ExitStack() as stack:
        fused_work = None
        cleanup_failure = None
        fused = getattr(args, "gpu_form", "off") == "retrofit+fused"
        if fused:
            cleanup_errors = []
            try:
                from gpu_form import clear_fused_gpu_form

                clear_fused_gpu_form(out_dir)
            except (Exception, SystemExit) as exc:
                cleanup_errors.append(f"fused output cleanup failed: {exc}")
            try:
                retire_fused_report(out_dir)
            except (Exception, SystemExit) as exc:
                cleanup_errors.append(f"fused report cleanup failed: {exc}")
            if cleanup_errors:
                cleanup_failure = {"status": "skipped", "reason": ". ".join(cleanup_errors)}
            else:
                # The adapter merge can be large. Keep it on the output filesystem.
                with suppress(OSError):
                    out_dir.mkdir(parents=True, exist_ok=True)
                    fused_work = Path(stack.enter_context(TemporaryDirectory(
                        prefix=".gpu-fused-", dir=out_dir, ignore_cleanup_errors=True))).absolute()
        try:
            code, report, fused_result = run_plain_child(args, out_dir, bundle_stem, fused_work)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            if fused:
                report = {"model": args.model, "decisions": {}, "output_dir": str(out_dir)}
                with suppress(OSError, ValueError):
                    report.update(read_conversion_report(out_dir / "convert_report.json"))
                record_fused_gpu_form(report, out_dir, cleanup_failure or gpu_form_failure(exc))
            raise
        if fused:
            if cleanup_failure is not None:
                fused_result = cleanup_failure
            elif fused_result is None:
                fused_result = fused_gpu_form_result(args, report, fused_work, exit_code=code)
            record_fused_gpu_form(report, out_dir, fused_result)
        return code


def read_conversion_report(path):
    report = json.loads(path.read_text())
    if not isinstance(report, dict):
        raise ValueError("expected a conversion report object")
    return report


def retire_fused_report(out_dir):
    """Remove the old report entry before the child can inherit or preserve it."""
    path = out_dir / "convert_report.json"
    try:
        report = read_conversion_report(path)
    except (OSError, ValueError):
        return
    if "gpu_form_fused" in report:
        del report["gpu_form_fused"]
        try:
            write_json(path, report)
        except OSError:
            # A report that cannot be updated must not advertise a retired file.
            path.unlink(missing_ok=True)


def run_plain_child(args, out_dir, bundle_stem, fused_work):
    """Return the plain exit code, report, and any reason to skip fused export."""
    import signal
    run_id = uuid.uuid4().hex
    env = dict(os.environ, **{CAPPED_CHILD_ENV: run_id})
    mode = getattr(args, "gpu_form", "off")
    fused = mode == "retrofit+fused"
    retrofit = mode in ("retrofit", "retrofit+fused")
    if fused:
        env.pop(FUSED_WORK_ENV, None)
        if fused_work is not None:
            env[FUSED_WORK_ENV] = str(fused_work)
    if retrofit:
        path = out_dir / "convert_report.json"

        def report_stamp():
            with suppress(OSError):
                stat = path.stat()
                return stat.st_ino, stat.st_mtime_ns

        previous = report_stamp() if bundle_stem is not None else None
    t0 = time.time()
    timeout_seconds = args.max_minutes * 60 if args.max_minutes else None
    if getattr(args, "card_check", False) and timeout_seconds is not None:
        from card_check import CAPPED_DEADLINE_ENV

        env[CAPPED_DEADLINE_ENV] = str(time.monotonic() + timeout_seconds)
    if timeout_seconds is not None and getattr(args, "image_size", None) not in (None, "512x512"):
        env[vlm_route.RAW_DEADLINE_ENV] = str(time.monotonic() + timeout_seconds)
    proc = subprocess.Popen([sys.executable, *sys.argv], env=env, start_new_session=True)
    try:
        code = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        code = None
    else:
        if not retrofit:
            return code, None, None
    if retrofit:
        previous_report = previous is not None and previous == report_stamp()
        if code is not None:
            # Give the plain conversion its original deadline. Run the optional
            # check after the child has completed its reports and locks.
            try:
                if previous_report:
                    raise ValueError("conversion did not publish a report")
                report = read_conversion_report(path)
            except (OSError, ValueError) as exc:
                with suppress(Exception, SystemExit):
                    from gpu_form import clear_gpu_form
                    clear_gpu_form(out_dir, bundle_stem)
                print_gpu_form(gpu_form_failure(exc))
                if fused:
                    report = {"model": args.model, "decisions": {}}
                    with suppress(OSError, ValueError):
                        report = read_conversion_report(path)
                    result = gpu_form_failure(exc)
                    report.update(output_dir=str(out_dir), gpu_form=result)
                    return code, report, {"status": "failed", "reason": f"conversion report: {result['reason']}"}
            else:
                if fused:
                    report.pop("gpu_form_fused", None)
                finish_gpu_form_report(args, report, bundle_stem=bundle_stem, exit_code=code)
                return code, report, None
            return code, None, None
    else:
        path = out_dir / "convert_report.json"
    timeout = f"timeout after {args.max_minutes:g} min (--max-minutes)"
    try:
        if path.exists():
            report = read_conversion_report(path) if fused else json.loads(path.read_text())
        else:
            report = {"model": args.model, "decisions": {}}
    except (OSError, ValueError) as exc:
        if not fused:
            raise
        report = {"model": args.model, "decisions": {}}
        timeout += f", could not read conversion report: {exc}"
    if retrofit:
        report.pop("gpu_form", None)
    if fused:
        report.pop("gpu_form_fused", None)
        report.setdefault("model", args.model)
    report["output_dir"] = str(out_dir)
    private = next(out_dir.glob(f".finer-{run_id}-*/convert_report.json"), None)
    if private and ((private.parent / "publish.json").exists() or "finer_int8" in report):
        reason = f"{timeout}, possibly half-published finer int8 rebuild"
        print(format_line("bundle", reason,
                          "inspect the public files and .stock copies"), file=sys.stderr)
        return 3, report, {"status": "not_applicable", "reason": reason}
    current = json.loads(private.read_text()) if private else report
    error = failure(current.get("stage") or "fetch", timeout, seconds=round(time.time() - t0),
                    toolchain=(report.get("toolchain") or {}).get("id"))
    if private:
        with (suppress(OSError, ValueError) if fused else nullcontext()):
            record_finer_failure(report, current, error)
        print(error["line"], file=sys.stderr)
        if retrofit:
            finish_gpu_form_report(args, report, bundle_stem=bundle_stem, exit_code=3)
        return 3, report, {"status": "not_applicable", "reason": timeout}
    report["status"] = "failed"
    report["failure"] = error
    retire_report_identities(report, keep_build_locks=getattr(args, "check", False))
    with (suppress(OSError, ValueError) if fused else nullcontext()):
        write_report(report)
    if retrofit:
        with suppress(OSError, ValueError):
            print(report["failure"]["line"], file=sys.stderr)
        bundle = out_dir / f"{bundle_stem}.litertlm" if previous_report else None
        finish_gpu_form_report(args, report, bundle=bundle, bundle_stem=bundle_stem, exit_code=3)
    else:
        print(report["failure"]["line"], file=sys.stderr)
    return 3, report, {"status": "not_applicable", "reason": timeout}


def curated_key(model_id):
    """The scripts/reproduce_llm.sh key of a repo this repo ships with a
    hand-made recipe (recipes/curated_index.json), else None."""
    try:
        return json.loads(CURATED_INDEX.read_text())["models"].get(model_id)
    except (OSError, ValueError, KeyError):
        return None


def vet_adapter_base(report, model_id, files, api, revision, *, inkling_revision=None):
    """Vetting half of the adapter path: resolve the base from
    adapter_config.json and refuse what stock export could not convert
    honestly (gated / remote-code / pre-quantized BASE). Downloads no weights —
    `--check` stops here. Returns (base_id, base_info, base_cfg, gate_backend)."""
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    ac_text = hub_text(model_id, "adapter_config.json", revision)
    if not ac_text:
        fail("could not fetch adapter_config.json", stage="fetch")
    base_id = json.loads(ac_text).get("base_model_name_or_path")
    if not base_id:
        refuse(report, "adapter_no_base",
               "adapter_config.json has no base_model_name_or_path",
               "merge the adapter manually onto its base, then convert the merged repo")
    report["decisions"]["adapter_base"] = base_id
    if not any(f.startswith("adapter_model.") for f in files):
        refuse(report, "no_weights",
               "adapter_config.json present but no adapter_model.* weight file",
               "point at a repo with adapter weights or full PyTorch weights")

    try:
        options = {}
        if base_id in inkling2_route.BASES:
            options["revision"] = inkling_revision or json.loads(ac_text).get("revision")
        base_info = api.model_info(base_id, files_metadata=False, **options)
    except GatedRepoError:
        refuse(report, "adapter_base_gated",
               f"base model {base_id} is gated — its weights are not openly downloadable",
               "adapters on a gated base are not converted, with or without a token")
    except RepositoryNotFoundError:
        refuse(report, "adapter_base_missing",
               f"base model {base_id} not found on the Hub",
               "the adapter's base pointer is dangling; merge manually from a real base")
    if getattr(base_info, "gated", False):
        refuse(report, "adapter_base_gated",
               f"base model {base_id} is gated (gated={base_info.gated!r})",
               "adapters on a gated base are not converted, with or without a token")

    report["decisions"]["adapter_base_revision"] = base_info.sha
    base_cfg_text = hub_text(base_id, "config.json", base_info.sha)
    if not base_cfg_text:
        fail(f"could not fetch base config.json for {base_id}", stage="fetch")
    base_cfg = json.loads(base_cfg_text)
    if base_cfg.get("model_type") == inkling2_route.TYPE:
        return base_id, base_info, base_cfg, None  # The loop route vets and unpacks before merging.
    if (base_cfg.get("model_type") in remote_code.RECIPES
            and not native_model_type(base_cfg.get("model_type"))):
        refuse(report, "remote_code",
               f"base {base_id} is model_type {base_cfg.get('model_type')!r}, which converts only through "
               "its family recipe; an adapter on it would need the repo's code to merge",
               "not converted: merge the adapter into the base yourself, then convert the merged repo")
    if base_cfg.get("auto_map"):
        if native_model_type(base_cfg.get("model_type")):
            report["decisions"]["auto_map"] = "compat_shim_ignored_native_arch"
            print(f"NOTE: base {base_id} declares auto_map but model_type "
                  f"{base_cfg.get('model_type')!r} is native in transformers — the repo "
                  "code is a back-compat shim and is never loaded")
        else:
            refuse(report, "remote_code",
                   f"base {base_id} declares auto_map ({list(base_cfg['auto_map'])}) and "
                   f"model_type {base_cfg.get('model_type')!r} is not in transformers — "
                   "the architecture lives in repo code",
                   "not converted: remote-code architectures are out of scope for the stock exporter")
    elif own_class := repo_only_class(base_cfg, [s.rfilename for s in base_info.siblings or []]):
        refuse(report, "remote_code",
               f"base {base_id} names the class {own_class}, which is not in transformers: model_type "
               f"{base_cfg.get('model_type')!r} would load without the repo's modeling code",
               "not converted: remote-code architectures are out of scope for the stock exporter")
    if base_cfg.get("quantization_config"):
        refuse(report, "pre_quantized",
               f"base {base_id} is already quantized "
               f"({base_cfg['quantization_config'].get('quant_method', '?')}) — "
               "LoRA cannot merge into quantized weights honestly",
               "convert from the full-precision base instead")
    gate_backend = hybrid_gate_backend(report, base_cfg)
    if base_cfg.get("model_type") == "zamba2":
        zamba2_preport_guard(report, base_cfg)

    return base_id, base_info, base_cfg, gate_backend


def download_and_merge_adapter(report, model_id, base_id, out_dir, revision, base_revision):
    """Download half of the adapter path: snapshot the base and the adapter,
    then merge_and_unload (subprocess-isolated) into a temporary hub-format
    dir that the stock export takes as its model arg. Only reached once
    vet_adapter_base has already cleared the base.

    A full model.safetensors sitting in an adapter repo is deliberately
    ignored: measured 2026-08-24, such a dump can be a different training
    checkpoint than the published adapter weights.

    Returns merged_dir. Tokenizer comes from the adapter repo when it ships
    tokenizer_config.json, else from the base; if the adapter's tokenizer
    carries no chat template, the base's template is inherited."""
    from huggingface_hub import snapshot_download

    print(f"adapter repo: merging into base {base_id} (merge-first, in a subprocess)")
    base_dir = Path(snapshot_download(base_id, revision=base_revision))
    adapter_dir = Path(snapshot_download(model_id, revision=revision, allow_patterns=[
        "adapter_config.json", "adapter_model.*", "tokenizer*", "*.model",
        "special_tokens_map.json", "vocab*", "merges.txt",
        "chat_template.jinja", "generation_config.json"]))

    merged_dir = out_dir / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    info_path = out_dir / "merge_info.json"
    proc = subprocess.run(
        [sys.executable, "-c", MERGE_CHILD,
         str(base_dir), str(adapter_dir), str(merged_dir), str(info_path)],
        text=True)
    if proc.returncode != 0 or not info_path.exists():
        fail(f"adapter merge subprocess failed (exit {proc.returncode}); "
             "if the traceback above is an ImportError: uv sync (peft is in uv.lock)",
             stage="load")
    merge_info = json.loads(info_path.read_text())
    info_path.unlink()

    report["decisions"]["adapter"] = {
        "base": base_id, **merge_info, "merged_dir": str(merged_dir),
    }
    return merged_dir


def gemma4_base_files(api, report, source, revision):
    """List a local adapter's base files before downloading any base weights."""
    from huggingface_hub.errors import HfHubHTTPError

    if isinstance(source, Path):
        return None, {p.name for p in source.iterdir() if p.is_file()}
    try:
        info = api.model_info(source, revision=revision)
    except HfHubHTTPError as e:
        fail(f"could not resolve {source} ({type(e).__name__})", stage="fetch", code=2)
    if info.gated:
        refuse(report, "adapter_base_gated", source, GATED_ACTION)
    return info.sha, {s.rfilename for s in info.siblings}


def run_gemma4(args, report, out_dir, name):
    import tempfile
    from contextlib import ExitStack
    from huggingface_hub import HfApi

    report["decisions"].update(route="gemma4_v2", gate_backend="cpu",
                               quantization="int4_block128_channelwise_embeddings")
    if not gemma4_v2.supported_platform():
        fail(gemma4_v2.PLATFORM_REFUSAL, stage="route", code=2, hint=gemma4_v2.PLATFORM_HINT)
    source = Path(args.model).resolve()
    if not source.is_dir():
        fail("the Gemma 4 V2 recipe requires a local model folder", stage="route", code=2)
    if args.recipe != "int4" or args.task in ("asr", "vlm") or args.curated:
        fail("a local Gemma 4 E2B folder converts with one fixed int4 recipe, text only",
             stage="gate", code=2)
    if not args.check:
        available = gemma4_v2.available_ram_bytes()
        report["memory"] = {"available_bytes": available,
                            "minimum_bytes": gemma4_v2.MIN_RAM_GIB * 2**30,
                            "minimum_source": gemma4_v2.RAM_FLOOR_SOURCE}
        if reason := gemma4_v2.ram_refusal(available):
            fail(reason, stage="route", code=2, hint=gemma4_v2.RAM_HINT)

    files = {p.name for p in source.iterdir() if p.is_file()}
    is_adapter = "adapter_config.json" in files
    model, model_sha, model_files = source, None, files
    if is_adapter:
        adapter = gemma4_v2.source_json(source, "adapter_config.json")
        model = gemma4_v2.adapter_base(source, adapter)
        api = HfApi()
        model_sha, model_files = gemma4_base_files(api, report, model, adapter.get("revision"))
        report["decisions"]["adapter"] = {"base": str(model), "revision": model_sha,
                                         "device": "cpu", "merge_dtype": "float32"}
        if not {"adapter_model.safetensors", "adapter_model.bin"}.intersection(files):
            refuse(report, "no_weights", "adapter_config.json has no adapter weights",
                   "pass the LoRA folder with its adapter_model.safetensors or adapter_model.bin")
    cfg = gemma4_v2.source_json(model, "config.json", model_sha)
    report["decisions"]["model_type"] = cfg.get("model_type")
    if not gemma4_v2.is_e2b(cfg):
        fail(gemma4_v2.E2B_ONLY, stage="route", code=2)
    if cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config"):
        refuse(report, "pre_quantized", "Gemma 4 weights are already quantized",
               "pass the full-precision merged checkpoint or a LoRA with a full-precision base")
    names = pick_source_files(model_files)
    if not any(n.endswith((".safetensors", ".bin")) for n in names):
        refuse(report, "no_weights", "no safetensors/bin weight files in the checkpoint",
               "pass the merged checkpoint or a LoRA adapter with a complete base")
    report["decisions"]["lock"] = False
    if args.check:
        report["status"] = "accepted"
        write_report(report)
        print(json.dumps(report, indent=2))
        return

    toolchain = toolchain_info()
    report["toolchain"] = {k: toolchain[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}
    bundle = out_dir / f"{name}_int4.litertlm"
    child = [sys.executable, str(Path(gemma4_v2.__file__).resolve())]
    with ExitStack() as stack:
        if is_adapter:
            try:
                gemma4_v2.validate_adapter(source)
            except ValueError as e:
                fail(str(e), stage="load", hint=(
                    "save or download the adapter again because its weights are incomplete or damaged"))
        export_src = model
        if is_adapter:
            if not isinstance(model, Path):
                export_src, cached = download_source(report, model, model_sha, names)
                verify_source(report, api, model, model_sha, export_src, names, cached)
            if args.keep_merged:
                merged = Path(tempfile.mkdtemp(prefix="gemma4-merged-", dir=out_dir))
            else:
                merged = Path(stack.enter_context(tempfile.TemporaryDirectory(
                    prefix=".gemma4-merged-", dir=out_dir)))
            report["stage"] = "load"
            report["decisions"]["adapter"]["merged_dir"] = str(merged)
            write_report(report)
            if subprocess.run([*child, "merge", str(export_src), str(source),
                               str(merged)]).returncode:
                fail("PEFT CPU merge failed; see the traceback above", stage="load")
            export_src = merged
        export_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(
            prefix=".gemma4-export-", dir=out_dir)))
        report["stage"] = "template"
        try:
            template_proof = gemma4_v2.prepare_template(
                export_src, export_dir / "chat_template.bundle.jinja")
        except ValueError as e:
            fail(str(e), stage="template")
        report["decisions"]["template"] = template_proof
        if not template_proof["pass"]:
            fail(template_proof["reason"], stage="template")
        try:
            export_files = local_checkpoint_files(export_src)
            metadata = gemma4_local_system_metadata(export_src, toolchain["id"], files=export_files)
            if is_adapter:
                family_source = local_source(source, local_checkpoint_files(source, adapter=True))
                family_source["base"] = (local_source(model, local_checkpoint_files(model))
                                         if isinstance(model, Path) else {"repo": model, "revision": model_sha})
            else:
                family_source = local_source(source, export_files)
            if (args.revision or "").startswith("sha256:") and args.revision != family_source["revision"]:
                fail("local checkpoint contents differ from the recorded revision", stage="load")
        except OSError as e:
            fail(f"could not fingerprint the export checkpoint: {e}", stage="load",
                 hint="check that the checkpoint files are readable")
        report["decisions"]["system_metadata"] = metadata
        report["stage"] = "convert"
        report["export_call"] = gemma4_v2.format_export(export_src, export_dir)
        write_report(report)
        print(report["export_call"])
        t0 = time.monotonic()
        proc = subprocess.run([*child, "export", str(export_src), str(export_dir),
                               metadata["uuid"], metadata["creation_timestamp"]],
                              env=dict(os.environ, HF_HUB_OFFLINE="1"))
        report["export_seconds"] = round(time.monotonic() - t0, 1)
        exported = export_dir / "model.litertlm"
        if proc.returncode:
            fail(f"the Gemma 4 exporter exited {proc.returncode}; see the traceback above",
                 stage="convert")
        if not exported.is_file():
            fail("the Gemma 4 exporter produced no model.litertlm", stage="bundle")

        # Use the notebook's structural check against the raw export before moving the bundle.
        report["stage"] = "bundle"
        rewritten = export_dir / "model.fp32.litertlm"
        write_report(report)
        fix = subprocess.run(gemma4_v2.fix_command(sys.executable, exported, rewritten),
                             capture_output=True, text=True)
        print(fix.stdout, end="")
        if fix.returncode:
            lines = fix.stderr.strip().splitlines()
            reason = next((line for line in lines if line.startswith(("refused:", "ERROR:"))),
                          lines[-1] if lines else f"bf16to32.py exited {fix.returncode}")
            fail(reason, stage="bundle", context=fix.stdout + fix.stderr)
        if not rewritten.is_file():
            fail("bf16to32.py produced no checked bundle", stage="bundle")
        fix_report = out_dir / f"{bundle.stem}.bf16to32.json"
        rewritten.with_suffix(".bf16to32.json").replace(fix_report)
        rewritten.replace(bundle)
        report["decisions"]["bf16to32"] = {"report": str(fix_report), "checked_input": True}

    ensure_thought_channel(bundle, report)
    report.update(bundle=str(bundle), bundle_bytes=bundle.stat().st_size,
                  bundle_export_name="model.litertlm")
    # Both existing gate adapters call this recipe's runtime, even if the caller has set a CLI.
    os.environ["LITERT_LM_CLI"] = str(Path(sys.executable).parent / "litert-lm")
    try:
        finish_conversion(args, report, out_dir, bundle, None, None, gate_backend="cpu",
                          family_source=family_source)
    except SystemExit as exc:
        if getattr(args, "card_check", False) and exc.code in (0, 1):
            record_card_check(report, out_dir, bundle)
        raise


def base_model_decision(model_id, override=None):
    """A tokenizer template describes formatting. Base and chat checkpoints can share one."""
    if override is not None:
        return {"detected": override, "by": "--base" if override else "--no-base"}
    name = model_id.rsplit("/", 1)[-1]
    return {"detected": name.lower().endswith("-base"), "by": "name"}


def uses_continuation_gate(decisions):
    template = decisions.get("template") or {}
    return decisions["base_model"]["detected"] or template.get("absent", False)


def main(*, gpu_forms=None):
    # The CLI keeps the optional callbacks pending through its final failure handler.
    with (ExitStack() if gpu_forms is None else nullcontext(gpu_forms)) as gpu_forms:
        try:
            with ExitStack() as sources:
                sources.gpu_forms = gpu_forms
                return convert_model(sources)
        except hub_retry.HubRateLimit as exc:
            what = str(exc)
            line = format_line("fetch", what, hub_retry.HINT)
            if _REPORT is not None:
                _REPORT.update(status="rate_limited", stage="fetch", failure={
                    "stage": "fetch", "what": what, "op": None, "hint": hub_retry.HINT,
                    "line": line, **failure_fields()})
                write_report(_REPORT)
            if not exc.reported:
                print(line, file=sys.stderr)
            sys.exit(hub_retry.EXIT_CODE)


def cleanup_source(path, description, report):
    if report["status"] != "built":  # A successful --no-gate run keeps its source as before.
        shutil.rmtree(path, ignore_errors=True)
        print(f"removed temporary {description} dir {path} (--keep-merged retains it)")


def convert_model(sources):
    global _REPORT
    sys.stdout.reconfigure(line_buffering=True)  # keep stdout in step with the exporter's stderr in a log
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="HF model id (org/name), or a local Gemma 4 E2B, pinned PixAI or Indic Parler-TTS folder")
    ap.add_argument("--revision",
                    help="commit sha, branch or tag to convert (default: main, resolved "
                         "to its commit sha; the lock records the sha)")
    ap.add_argument("--recipe", choices=sorted([*RECIPES, "float32", "float16", "fp16"]),
                    help="Granite Speech NAR supports float32, int8 (default) and mixed int4. "
                         "Whisper and Needle 3 text support float32, int8 (default) and int4. "
                         "Magenta RealTime 3 float16 stores half-precision generator weights with float32 compute. "
                         "RealTime 2 uses the same storage and compute types for its checked float16 sizes. "
                         "Chotu-TTS defaults to float32 and supports int8 vocoder weights. BEN3 fp16 stores half-precision weights. Irodori and Caramel-2 default to fp16 and support float32. "
                         "VoxCPM2 defaults to float32. Its int8 and int4 recipes affect both LMs. "
                         "Parler-TTS defaults to float32. The stock export defaults to int8 (dynamic_wi8_afp32). "
                         "LFM2-MoE supports CPU int8 only. int8-wo = int8 weights "
                         "with float32 compute (weight_only_wi8_afp32); stock int4 = the "
                         "blockwise-32 OCTAV recipe with an int8 embedding; the pinned Aurora2 QAT int4 "
                         "recipe uses a blockwise-32 int4 token embedding; gpu = dynamic int8 for Quark, KLM-1.6 and Olala, "
                         "float16 experts and dynamic int8 dense layers for Aurora, "
                         "dynamic int8 with float32 arithmetic and rank-four Wall Attention for Coatl, "
                         "dynamic int8 fused Granite MoE experts with a separate embedder, "
                         "direct rowwise int8 projection and lookup weights for GPT-2, GPT-NeoX, LFM2, Qwen2, Phi and ERNIE "
                         "(with a separate embedder for ERNIE), "
                         "or FLOAT16 weights with GPU cache and attention composites for other stock decoders")
    ap.add_argument("--granite-topk", choices=("native", "exact"),
                    help="Granite GPU router tie handling (defaults to HF2L_GRANITE_EXACT_TOPK)")
    ap.add_argument("--parakeet-window", type=int, choices=(8,),
                    help="restore the 8 second window on a pinned Parakeet padding export")
    ap.add_argument("--int4", action="store_true", help="alias of --recipe int4")
    ap.add_argument("--out", help="output dir (default: out/<name>)")
    ap.add_argument("--min-correct", type=int, default=6, help="chat question bar (of 8)")
    ap.add_argument("--base", action=argparse.BooleanOptionalAction,
                    help="override pretrained base detection for the exit check (default: name ends in -Base, "
                         "case-insensitive). Models without a chat template always use the continuation gate")
    ap.add_argument("--reference",
                    help="float32 run of the source model (JSON: dtype, prompts[].messages, .decoded_text) "
                         "for the 8-question check: the bar becomes the source model's own score, never above --min-correct")
    ap.add_argument("--source-check", action="store_true",
                    help="before the export, screen the source model in float32 on the 8 questions "
                         "(scripts/source_reference.py --stop-on-degenerate) and refuse it, unconverted, when an "
                         "answer loops: its bundle would fail the check as its source does")
    ap.add_argument("--card-check", action="store_true",
                    help="after building a text bundle, compare its greedy CPU replies on model-card examples "
                         "with the float32 source, without changing the exit gate")
    ap.add_argument("--inkling-base-revision", help="pin the base commit of an Inkling 2 LoRA")
    ap.add_argument("--keep-merged", action="store_true",
                    help="keep the temporary merged dir of an adapter conversion")
    ap.add_argument("--gate-script",
                    help="task-model gate: run this script (args: bundle --backend B "
                         "--litert-lm CLI --out JSON; exit 0 = pass) instead of the "
                         "default exit gate — for finetunes that transform their "
                         "input rather than answer questions (s1-mini/Tashkeel), where "
                         "the generic gate certifies nothing")
    ap.add_argument("--check", action="store_true",
                    help="run the entry gate only — write convert_report.json with "
                         "status 'accepted' and the decisions made so far (revision, "
                         "route, adapter base, params), print it, exit 0; refusals still "
                         "exit 2. No weights are downloaded")
    ap.add_argument("--smoke", action="store_true",
                    help="scripts/check_bundle.py's one-prompt check instead of the default "
                         "gate, the run capped at --max-minutes (45 unless given), the failure "
                         "in convert_report.json — for converting a batch of models")
    ap.add_argument("--max-minutes", type=float,
                    help="kill the run after this many minutes (the report names the stage)")
    ap.add_argument("--no-finer-int8", action="store_true",
                    help="skip the dynamic int8 retry after an eight-question loss against float32")
    ap.add_argument("--finer-int8-minutes", type=float, default=240,
                    help="time limit for CPU sensitivity measurement alone (default 240 minutes)")
    ap.add_argument("--finer-int8-lock", type=Path,
                    help="rebuild the picked int8 recipe from a conversion lock without measuring again")
    ap.add_argument("--curated", action="store_true",
                    help="run this repo's hand-made recipe (recipes/curated_index.json -> "
                         "scripts/reproduce_llm.sh) and write a replayable lock for each bundle")
    ap.add_argument("--curated-key", help="require this shell case when replaying --curated")
    ap.add_argument("--curated-input", action="append", default=[], metavar="REPO@SHA",
                    help="pin an additional input of a multi-repo curated case (recorded for replay)")
    ap.add_argument("--no-gate", action="store_true",
                    help="build and lock only, no exit gate and no check "
                         "(scripts/verify_lock.py rebuilds this way). Waraqa always runs its ONNX checks; OpenOCRv2 refuses it.")
    ap.add_argument("--gpu-form", choices=("off", "retrofit", "retrofit+fused"), default="off",
                    help="make a GPU composite bundle after an int8/int4 text conversion passes; "
                         "retrofit+fused also tries a fused Qwen3 export with GPU_FORM_FUSED_PY")
    ap.add_argument("--upsample", choices=("transpose", "subpixel"),
                    help="BEN3 upsamplers (default: transpose). Subpixel uses CONV_2D and DEPTH_TO_SPACE in float32.")
    ap.add_argument("--parler-max-length", type=int, choices=(parler_route.SHORT_LENGTH, parler_route.MAX_LENGTH),
                    help=f"Parler-TTS decoder positions including the codebook delay (default {parler_route.MAX_LENGTH})")
    ap.add_argument("--size", choices=("small", "base"), help="Magenta RealTime 2 checkpoint size (default small)")
    ap.add_argument("--cache", type=cache_length, metavar="TOKENS",
                    help=f"KV-cache length in tokens for the Qwen3.5 image-text route, the bundle's max_num_tokens "
                         f"(a power of two from {CACHE_MIN} to {CACHE_MAX}; default {CACHE_DEFAULT})")
    ap.add_argument("--image-size", metavar="WxH", type=vlm_route.image_size,
                    help="Qwen3.5 image width and height in pixels, both multiples of 32 (default 512x512)")
    ap.add_argument("--task", choices=("text", "asr", "vlm", "tts", "image-tagger", "ocr-line-reader", "voice-isolation", "forecast", "parler-tts", "kokoro-tts", "kokoro-enroll", "image-segmentation", "mrt3-codec", "mrt2-codec", "segmentation", "document", "multimodal-embed", "overtone"),
                    help="multimodal-embed = pinned Mistral text and image encoders; "
                         "kokoro-enroll = INNO speaker enrollment; kokoro-tts = pinned Kokoro generator and preset voice; "
                         "document = pinned Nemotron Parse 2.0, Pleias-OCR or Mirage CPU graphs; "
                         "segmentation = pinned BEN3 foreground masks and ranking logits; "
                         "overtone = pinned 48 kHz stereo bandwidth extension (base and small, float32); "
                         "mrt2-codec = pinned RealTime 2 MIDI generator, codec and style graphs; "
                         "mrt3-codec = pinned SpectroStream codec, MusicCoCa style graphs and Depthformer generator (stage 2); "
                         "image-segmentation = text-prompted SAM 3 instances; "
                         "forecast = the pinned Chronos-3 numeric forecasters; "
                         "parler-tts = pinned Parler speech synthesis graphs; "
                         "voice-isolation = pinned Inworld offline and streaming graphs (float32 by default); "
                         "ocr-line-reader = Waraqa line recognition with ONNX checks; "
                         "image-tagger = the PixAI ViTDetCls float32 and dynamic-int8 tagger; "
                         "vlm = a Qwen3.5 or Granite Docling v2 fast_vlm image bundle; text = use the text route; "
                         "asr = Qwen3-ASR audio LLM, standalone Speech2TextMetadata bundle or Granite NAR graphs "
                         "(scripts/asr_route.py, "
                         "docs/asr-route.md); tts = VoxCPM2, Gradium Phonon English, a Qwen3-TTS checkpoint or a LoRA release on one -> "
                         ".tflite graphs and host tables (scripts/tts_route.py, docs/tts-route.md). "
                         "Without it, qwen3_5 or granite_docling with vision_config and vision tensors takes the vlm route, "
                         "qwen3_asr or a standalone speech recognition model_type takes the asr route "
                         "and model_type qwen3_tts / spero-tts / vieneu_v3_turbo the tts route")
    ap.add_argument("--voice",
                    help="Kokoro preset (default af_heart), or Qwen3-TTS voice to convert, for a release with one adapter per voice "
                         "(default: the first by name), or the gate's speaker of a CustomVoice "
                         "checkpoint")
    args = ap.parse_args()
    automatic_task = args.task is None
    if args.image_size is not None and (args.task not in (None, "vlm") or args.curated):
        ap.error("--image-size is available for the Qwen3.5 image-text route only")
    if args.parakeet_window is not None and (
            args.task not in (None, "asr") or (args.model, args.revision) not in asr_route.PARAKEET_PADDING):
        ap.error("--parakeet-window requires a listed Parakeet ASR model and its full --revision")
    if args.card_check and args.task not in (None, "text"):
        ap.error("--card-check is for text bundles")
    if not 0 < args.finer_int8_minutes < float("inf"):
        ap.error("--finer-int8-minutes must be finite and positive")
    if args.finer_int8_lock and (args.task != "text" or args.recipe != "int8" or args.int4 or args.curated):
        ap.error("--finer-int8-lock requires --task text --recipe int8")
    trelis = args.model == trelis_stream_route.MODEL
    if (args.curated_key or args.curated_input) and not args.curated:
        ap.error("--curated-key and --curated-input require --curated")
    if args.curated and Path(args.model).is_dir():
        ap.error("--curated requires an indexed Hub ID, not an unpinned local source directory")
    args.build_only = args.no_gate
    args.check_script = args.gate_script
    if args.task == "vlm" and (args.curated or args.gate_script):
        ap.error("--task vlm uses its own image recipe and checks")
    if args.reference and not trelis:  # checked before anything downloads
        other = [f for f, on in (("--gate-script", args.gate_script), ("--smoke", args.smoke),
                                 ("--no-gate", args.no_gate), ("--check", args.check),
                                 ("--task asr", args.task == "asr"),
                                 ("--task tts", args.task == "tts")) if on]
        if other:
            ap.error(f"--reference sets the bar of the 8-question check, which {other[0]} does not run")
        from verify_quality import ReferenceFileError, reference_score
        try:
            reference_score(args.reference)
        except ReferenceFileError as e:
            ap.error(str(e))
    if args.source_check and not trelis:  # the screen stands for the 8-question check of a text bundle
        other = [f for f, on in (("--gate-script", args.gate_script), ("--smoke", args.smoke),
                                 ("--no-gate", args.no_gate), ("--check", args.check),
                                 ("--reference", args.reference), ("--curated", args.curated),
                                 (f"--task {args.task}", args.task in ("asr", "vlm", "tts"))) if on]
        if other:
            ap.error(f"--source-check screens the source model before the 8-question check of a stock text "
                     f"bundle; it does not go with {other[0]}")
    if args.int4 and args.recipe == "gpu":
        ap.error("--int4 and --recipe gpu select different recipes")
    if args.int4:
        args.recipe = "int4"
    args.recipe_given = args.recipe is not None  # the tts route has its own default (scripts/tts_route.py)
    gemma4 = in_gemma4_env()
    if ((args.task == sam3_route.TASK and args.model not in sam3_route.PINS)
            or any(args.task == r.task and args.model != r.model for r in mrt3_route.RELEASES.values())):
        args.task = None  # Let the standard model dispatch inspect this repo.
    # Only the revision default and offline argument check use the known base ID.
    base_vox = voxcpm2_route.selected(args.model, args.task)
    if base_vox and args.revision is None:
        args.revision = voxcpm2_route.REVISION
    voxcpm2 = base_vox and args.check and args.revision == voxcpm2_route.REVISION
    nar = args.model == asr_route.NAR_MODEL and args.task in (None, "asr")
    needle3 = args.model == needle3_route.MODEL and args.task in (None, "text")
    if needle3 and args.revision is None:
        args.revision = needle3_route.REVISION
    phonon = phonon_tts_route.selected(args.model, args.task)
    kokoro = kokoro_route.selected(args.model, args.task)
    parler = args.task == "parler-tts" or (args.task is None and args.model in parler_route.PINS)
    mmembed = args.task == mmembed_route.TASK or (args.task is None and args.model == mmembed_route.MODEL)
    if args.parler_max_length is not None and not parler:
        ap.error("--parler-max-length requires a Parler-TTS checkpoint")
    document = args.task == nemoparse_route.TASK or (
        args.task is None and args.model in (nemoparse_route.MODEL, mirage_route.MODEL, pleias_ocr_route.MODEL))
    ben3 = args.task == segmentation_route.TASK or (args.task is None and args.model == segmentation_route.MODEL)
    sam3 = sam3_route.selected(args.model, args.task)
    magenta = mrt3_route.selected(args.model, args.task)
    isolator = args.task == voice_isolator_route.TASK or (
        args.task is None and args.model == voice_isolator_route.MODEL)
    overtone = args.task == overtone_route.TASK or (args.task is None and args.model == overtone_route.MODEL)
    if args.upsample and not (ben3 and args.model == segmentation_route.MODEL):
        ap.error("--upsample is available for BEN3")
    if args.upsample == "subpixel" and args.recipe not in (None, "float32"):
        ap.error("--upsample subpixel requires the BEN3 float32 recipe")
    if args.size and not (magenta and args.model == mrt3_route.MRT2.model):
        ap.error("--size is available for Magenta RealTime 2")
    if args.recipe == "float16" and not (magenta or trelis):
        ap.exit(2, f"{ap.prog}: error: --recipe float16 is available for Magenta RealTime 3\n")
    # Defer precision checks for TTS candidates until we have inspected the header.
    inspect_tts = args.image_size is None and args.task in (None, "tts") and not (
        args.curated or gemma4 or magenta or voxcpm2 or phonon or parler or sam3 or isolator
        or ben3 or kokoro or document or mmembed or overtone or needle3 or trelis)
    if args.recipe == "fp16" and not (trelis or kokoro or (ben3 and args.model == segmentation_route.MODEL)
                                      or inspect_tts):
        ap.exit(2, f"{ap.prog}: error: --recipe fp16 is available for BEN3 and Kokoro\n")
    # Auto-dispatch can only identify Whisper after reading the pinned Hub config.
    check_whisper = args.recipe == "float32" and not (
        args.task == "asr" or nar or trelis or voxcpm2 or needle3 or phonon or parler or sam3 or magenta or isolator
        or ben3 or kokoro or document or mmembed or overtone)
    if check_whisper and (args.task not in (None, "tts") or args.curated or gemma4):
        ap.error("--recipe float32 is unavailable for the selected route")
    if voxcpm2 or phonon or parler or sam3 or magenta or isolator or ben3 or kokoro or document or mmembed or overtone:
        args.recipe = args.recipe or "float32"
    else:
        args.recipe = args.recipe or ("int4" if gemma4 else "int8")
    args.int4 = args.recipe == "int4"

    folder = Path(args.model)
    local_parler = args.task == "parler-tts" and (
        folder.is_dir() or folder.is_absolute() or args.model.startswith(("./", "../")))
    # --cache is read by the Qwen3.5 image route only: it needs --task vlm, and no route picked by model name,
    # local folder, Gemma 4 or a curated build may run with it, so a value is never dropped without notice.
    other_route = args.curated or gemma4 or folder.is_dir() or any((
            trelis, overtone, nar, base_vox, needle3, phonon, kokoro, parler, mmembed, document, ben3, sam3,
            magenta, isolator))
    if args.image_size is not None and other_route:
        ap.error("--image-size is available for the Qwen3.5 image-text route only (on a Hub repo)")
    if args.cache is not None and (args.task != "vlm" or other_route):
        ap.error("--cache is available for the Qwen3.5 image-text route only (--task vlm on a Hub repo)")
    if local_parler:
        name = parler_route.INDIC.split("/")[-1]
    else:
        local_folder = folder.is_dir() and (gemma4 or pixai_route.pinned_local_source(folder))
        name = folder.resolve().name if local_folder else args.model.split("/")[-1]
    if magenta and args.model == mrt3_route.MRT2.model:
        name += "-" + (args.size or "small")
    out_dir = Path(args.out) if args.out else OUT_ROOT / name
    if args.card_check:
        from card_check import FILE

        try:
            (out_dir / FILE).unlink(missing_ok=True)
        except OSError as exc:
            print(f"card check: could not remove {FILE}: {exc}", file=sys.stderr)
    if args.smoke and args.max_minutes is None:
        args.max_minutes = 45
    retrofit = args.gpu_form == "retrofit"
    fused = args.gpu_form == "retrofit+fused"
    fused_work = os.environ.get(FUSED_WORK_ENV) if fused else None
    if retrofit or fused:
        bundle_stem = f"{name}_{args.recipe}"
    if (args.max_minutes or fused) and not os.environ.get(CAPPED_CHILD_ENV):
        if retrofit or fused:
            sys.exit(run_capped(args, out_dir, bundle_stem=bundle_stem))
        sys.exit(run_capped(args, out_dir))
    if args.finer_int8_lock:
        # Replay writes the same recipe as a retry. Lock before touching its public files.
        lock_finer_output(sources, out_dir)
    report = {
        "model": args.model,
        "revision": None,
        "recipe": args.recipe,
        "output_dir": str(out_dir),
        "status": "started",
        "stage": "fetch",
        "decisions": {},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if magenta:
        release = mrt3_route.RELEASES[args.model]
        try:
            previous = mrt3_route.previous_report(out_dir, release)
        except (OSError, ValueError) as exc:
            print(f"FAIL publish: {exc}", file=sys.stderr)
            sys.exit(3)
        if previous.get("failed_comparison") == release.failure:
            report["failed_comparison"] = release.failure
    elif not args.curated:
        retire_report_identities(report, keep_build_locks=args.check)
    _REPORT = report
    if retrofit and not os.environ.get(CAPPED_CHILD_ENV):
        public_report = report

        def finish_gpu_form_on_exit(_type, exc, _tb):
            if "gpu_form" not in public_report:
                code = exc.code if isinstance(exc, SystemExit) else int(exc is not None)
                finish_gpu_form_report(args, public_report, bundle_stem=bundle_stem, exit_code=code)

        getattr(sources, "gpu_forms", sources).push(finish_gpu_form_on_exit)
    write_report(report)
    # hf_xet stalls on multi-GB downloads on this host; plain HTTP is set before the import
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    hub_retry.install()
    if trelis:
        sys.exit(trelis_stream_route.run(sys.modules[__name__], args, report, out_dir))
    if overtone:
        sys.exit(overtone_route.run(sys.modules[__name__], args, report, out_dir))
    if nar:
        sys.exit(asr_route.run_nar(sys.modules[__name__], args, report, out_dir))
    if base_vox and not re.fullmatch("[0-9a-f]{40}", args.revision):
        refuse(report, "voxcpm2_revision", "expected a full commit SHA", "see docs/voxcpm2.md")
    if voxcpm2:
        sys.exit(voxcpm2_route.run(sys.modules[__name__], args, report, out_dir))
    if phonon:
        sys.exit(phonon_tts_route.run(sys.modules[__name__], args, report, out_dir))
    if kokoro:
        sys.exit(kokoro_route.run(sys.modules[__name__], args, report, out_dir))
    if mmembed:
        sys.exit(mmembed_route.run(sys.modules[__name__], args, report, out_dir))
    if document:
        document_route = {mirage_route.MODEL: mirage_route, pleias_ocr_route.MODEL: pleias_ocr_route}.get(
            args.model, nemoparse_route)
        sys.exit(document_route.run(sys.modules[__name__], args, report, out_dir))
    if ben3:
        sys.exit(segmentation_route.run(sys.modules[__name__], args, report, out_dir))
    if isolator:
        sys.exit(voice_isolator_route.run(sys.modules[__name__], args, report, out_dir))
    if magenta:
        sys.exit(mrt3_route.run(sys.modules[__name__], args, report, out_dir))
    if sam3:
        sys.exit(sam3_route.run(sys.modules[__name__], args, report, out_dir))
    if parler and args.recipe != "float32":
        parler_route.check_precision(sys.modules[__name__], report, args.recipe)
    if local_parler:
        sys.exit(parler_route.run_local(sys.modules[__name__], args, report, out_dir))
    gpu = args.recipe == "gpu"
    if gpu and (gemma4 or args.curated):
        refuse(report, "gpu_composites_unsupported",
               "the GPU recipe requires the stock text decoder export",
               "run the selected route with its own recipe")
    if (not check_whisper and args.task in (None, "image-tagger") and args.model != pixai_route.MODEL
            and folder.is_dir() and pixai_route.pinned_local_source(folder)):
        report["revision"] = args.revision or pixai_route.REVISION
        cfg = json.loads((folder / "config.json").read_text())
        files = {p.name for p in folder.iterdir() if p.is_file()}
        sys.exit(pixai_route.run(sys.modules[__name__], args, report, None, out_dir, cfg, files,
                                 local_source=folder))
    if gemma4 and not args.curated:
        return run_gemma4(args, report, out_dir, name)

    if folder.is_dir() and ((folder / "config.yaml").is_file() or any(folder.glob("*.ckpt"))):
        diarization_route.dispatch(sys.modules[__name__], args, report, out_dir,
                                   {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()})
    # ---------------- entry gate ----------------
    from huggingface_hub import HfApi
    from huggingface_hub.utils import (GatedRepoError, HfHubHTTPError,
                                       RepositoryNotFoundError, RevisionNotFoundError)
    api = HfApi(token=False) if needle3 else HfApi()
    try:
        info = api.model_info(args.model, revision=args.revision, files_metadata=False)
    except GatedRepoError:
        refuse(report, "gated",
               "the repo requires accepting a license/terms before download",
               GATED_ACTION)
    except RevisionNotFoundError as e:
        fail(f"revision {args.revision} not found in {args.model}", stage="fetch",
             context=f"RevisionNotFoundError {e}", code=2)
    except RepositoryNotFoundError as e:
        fail(f"model not found on the Hub: {args.model}", stage="fetch",
             context=f"RepositoryNotFoundError {e}", code=2)
    except HfHubHTTPError as e:
        fail(f"{type(e).__name__}: {first_line(str(e))}", stage="fetch", context=str(e), code=2)
    sha = info.sha
    commit_date = info.last_modified.astimezone(datetime.timezone.utc).isoformat()
    report["revision"] = sha
    report["decisions"]["commit_date"] = commit_date
    print(f"source: {args.model} @ {sha} ({commit_date})")

    key = curated_key(args.model)
    if key:
        report["decisions"]["curated_recipe"] = key
        if args.curated and PACKAGE:
            refuse(report, "curated_needs_repo",
                   f"the hand-made recipe {key} runs from a clone of {REPO_URL}",
                   f"git clone {REPO_URL} && cd hf-to-litertlm && "
                   f"bash scripts/reproduce_llm.sh {key} (REPRODUCE.md)")
        if args.curated:
            import curated_build
            if args.card_check:
                report["decisions"]["params"] = getattr(getattr(info, "safetensors", None), "total", None)
            try:
                sys.exit(curated_build.run(sys.modules[__name__], args, report, api, key, out_dir))
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                fail(str(exc), stage=report["stage"])
        print(f"NOTE: this repo ships a hand-made recipe for {args.model}: "
              f"bash scripts/reproduce_llm.sh {key} (REPRODUCE.md); continuing on the "
              "generic path (--curated runs that recipe instead)")
    elif args.curated:
        fail(f"no curated recipe for {args.model} in recipes/curated_index.json", stage="gate",
             code=2)

    pinned_parler = (args.task in (None, "parler-tts") and parler_route.PINS.get(args.model) == sha)
    if getattr(info, "gated", False) and not pinned_parler:
        refuse(report, "gated",
               f"gated={info.gated!r} — weights are not openly downloadable",
               GATED_ACTION)

    files = {s.rfilename for s in (info.siblings or [])}
    if needle3:
        sys.exit(needle3_route.run(sys.modules[__name__], args, report, out_dir, files))
    if inspect_tts and chotu_route.int8_only(files):
        refuse(report, "chotu_streaming", "int8-only ONNX release requires a float32 reference and predictor",
               "choose a release with a float32 ONNX graph (docs/chotu-tts.md)")
    # Other families also keep a tokenizer in a subdirectory. The checkpoint header decides.
    if (inspect_tts and irodori_route.MODEL in files and any(n in files for n in irodori_route.TOKENIZER)
            and irodori_route.candidate(args.model, sha)):
        sys.exit(irodori_route.run(sys.modules[__name__], args, report, api, out_dir, files))
    cfg_peek = {}
    cfg_text = None
    peek = args.task in (None, "vlm", "image-tagger", "forecast", "parler-tts")
    if peek or ((inspect_tts or args.task == waraqa_route.TASK) and "config.json" in files):
        cfg_text = hub_text(args.model, "config.json", sha)
        try:
            cfg_peek = json.loads(cfg_text or "{}")
        except json.JSONDecodeError as e:
            fail(f"invalid config.json: {e}", stage="fetch", code=2)
        # Check before any config-selected route can start downloading files.
        if args.image_size is not None and (not isinstance(cfg_peek, dict) or not vlm_route.supports(cfg_peek)):
            refuse(report, "image_size", "--image-size requires a Qwen3.5 image-text checkpoint",
                   "leave out --image-size")
        if inspect_tts and chotu_route.candidate(cfg_peek):
            sys.exit(chotu_route.run(sys.modules[__name__], args, report, api, out_dir, files, cfg_peek))
        if inspect_tts and voxcpm2_route.candidate(cfg_peek):
            sys.exit(voxcpm2_route.run(sys.modules[__name__], args, report, out_dir, api, files, cfg_peek))
        if inspect_tts and caramel_route.candidate(cfg_peek):
            sys.exit(caramel_route.run(sys.modules[__name__], args, report, api, out_dir, files, cfg_peek))
        if args.task is None and isinstance(cfg_peek, dict) and cfg_peek.get("model_type") == paddleocr_vl_route.ROUTE:
            sys.exit(paddleocr_vl_route.run(sys.modules[__name__], args, report, info, api, out_dir, cfg_peek, files))
        if args.task is None and isinstance(cfg_peek, dict) and unlimited_ocr_route.supports(cfg_peek):
            sys.exit(unlimited_ocr_route.run(sys.modules[__name__], args, report, info, api, out_dir, cfg_peek, files))
    if args.task == waraqa_route.TASK or (args.task is None and isinstance(cfg_peek, dict)
                                          and "model_type" not in cfg_peek and "adapter_config.json" not in files):
        result = waraqa_route.run(sys.modules[__name__], args, report, api, out_dir, files, cfg_peek)
        if result is not None:
            sys.exit(result)
    if args.task is None and w2v_ctc_route.selected(cfg_peek, files):
        sys.exit(w2v_ctc_route.run(sys.modules[__name__], args, report, info, api, out_dir, files, cfg_peek))
    # Leave the existing config-less NeMo path and its precision checks intact.
    if not pinned_parler and not asr_route.nemo_file(files):
        diarization_route.dispatch(sys.modules[__name__], args, report, out_dir, files, info)
    if inspect_tts and args.task == "tts" and "config.json" not in files and (
            "audiovae.pth" in files or any("lora" in p.lower() or p.startswith("adapter") for p in files)):
        refuse(report, "missing_config", "missing config.json, expected a full checkpoint, not LoRA-only files",
               "provide the full checkpoint")
    if args.recipe == "fp16" or (check_whisper and args.task == "tts"):
        refuse(report, "unsupported_recipe", f"--recipe {args.recipe} requires a supported route",
               "see scripts/convert.py --help")
    if peek:
        if args.task == "vlm" and cfg_peek.get("model_type") == inkling2_route.TYPE:
            inkling2_route.refuse(sys.modules[__name__], report, "recipe", "Inkling 2 exports text only")
        if check_whisper and cfg_peek.get("model_type") != "whisper":
            refuse(report, "unsupported_recipe", "--recipe float32 requires a supported float32 route",
                   "drop --recipe to use this checkpoint's default")
        if args.task in (None, "forecast") and chronos3_route.supports(cfg_peek):
            if args.model in chronos3_route.PINS:
                sys.exit(chronos3_route.run(sys.modules[__name__], args, report, api, out_dir, files))
            if args.task is None:
                print(f"Chronos-3 configuration detected in {args.model}. Only the two pinned Amazon "
                      "checkpoints use the forecast route. Continuing with standard model dispatch.")
        if args.task == "forecast":
            refuse(report, "forecast_config", "forecast requires a pinned Chronos-3 checkpoint and config",
                   chronos3_route.pinned_command(args.model))
        if pinned_parler and not cfg_text:
            refuse(report, "parler_access", "could not read the pinned model configuration",
                   "sign in to Hugging Face with access to this checkpoint")
        if args.task == "parler-tts" or (args.task is None and parler_route.supports(cfg_peek)):
            sys.exit(parler_route.run(sys.modules[__name__], args, report, api, out_dir, cfg_peek))
        if args.task in (None, "image-tagger") and pixai_route.supports(cfg_peek):
            if args.model == pixai_route.MODEL:
                sys.exit(pixai_route.run(sys.modules[__name__], args, report, api, out_dir, cfg_peek, files))
            print(f"PixAI configuration detected in {args.model}. Only {pixai_route.MODEL} uses "
                  "the pinned image tagger. Continuing with standard model dispatch.")
            args.task = None
        elif args.task == "image-tagger":
            refuse(report, "tagger_config", "the source does not declare the PixAI pipeline",
                   f"use {pixai_route.MODEL} --revision {pixai_route.REVISION}")
        if vlm_route.supports(cfg_peek):
            args.task = image_task(args, report, api, files, cfg_peek["model_type"])
    if args.task == "vlm":
        if args.gate_script or args.source_check:
            ap.error("the image route uses its own checks")
        sys.exit(vlm_route.run(sys.modules[__name__], args, report, info, api, out_dir, cfg_peek))
    if args.image_size is not None:
        reason = report["decisions"].get("task_reason", "no Qwen3.5 image route selected")
        refuse(report, "image_size", f"--image-size requires the Qwen3.5 image route. {reason}",
               "leave out --image-size or use an image-text checkpoint")
    if args.cache is not None:
        ap.error("--cache is available for the Qwen3.5 image-text route (--task vlm)")
    if tts_route.wants_tts(args, cfg_peek, files):
        sys.exit(tts_route.run(sys.modules[__name__], args, report, info, api, out_dir))
    if asr_route.wants_asr(args, cfg_peek, files, info):
        sys.exit(asr_route.run(sys.modules[__name__], args, report, info, api, out_dir))

    if args.task is None and "config.json" not in files and "adapter_config.json" not in files:
        pair = openocrv2_route.detect(files, lambda name: openocrv2_route.read_config(args.model, name, sha))
        if pair:
            try:
                sys.exit(openocrv2_route.run(sys.modules[__name__], args, report, api, out_dir, pair,
                                              getattr(info, "card_data", None)))
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                fail(str(exc), stage=report["stage"])

    report["stage"] = "gate"
    report["decisions"]["base_model"] = base_model_decision(args.model, args.base)
    report["decisions"]["task"] = "text"
    merged_dir = base_info = gate_backend = normalized_dir = remote = None
    is_adapter = "adapter_config.json" in files
    if is_adapter:
        options = {"inkling_revision": args.inkling_base_revision} if args.inkling_base_revision else {}
        base_id, base_info, base_cfg, gate_backend = vet_adapter_base(
            report, args.model, files, api, sha, **options)
        if base_cfg.get("model_type") == inkling2_route.TYPE:
            sys.exit(inkling2_route.run(sys.modules[__name__], args, report, info, api, out_dir,
                                        base_cfg, files, base=(base_id, base_info)))
        if gpu:
            check_gpu_family(report, base_cfg)
        if not args.check:
            private_merge = (fused_work and base_cfg.get("model_type") == "qwen3"
                             and args.recipe in ("int4", "int8")
                             and not (args.keep_merged or args.no_gate or args.smoke or args.curated))
            merge_root = Path(fused_work) if private_merge else out_dir
            merged_dir = download_and_merge_adapter(report, args.model, base_id, merge_root,
                                                    sha, base_info.sha)
            if not (args.keep_merged or private_merge):
                sources.callback(cleanup_source, merged_dir, "merged", report)
    elif not any(f.endswith(".safetensors") or f.endswith(".bin") for f in files):
        refuse(report, "no_weights",
               "no safetensors/bin weight files in the repo",
               "point at a repo with full PyTorch weights")

    if not is_adapter:  # adapter path already vetted the BASE's config
        # Use the config that selected the task. A failed lookup must not silently
        # select text, then export a vision checkpoint on a successful second lookup.
        if args.task is not None and cfg_text is None:
            cfg_text = hub_text(args.model, "config.json", sha)
        if not cfg_text:
            fail("could not fetch config.json", stage="fetch", code=2)
        cfg = json.loads(cfg_text)
        if (not cfg.get("model_type") and "configuration_files" not in cfg
                and not any(f.endswith((".safetensors.index.json", ".bin.index.json"))
                            for f in files if "/" not in f)
                and not any(f.endswith((".safetensors", ".bin")) for f in pick_source_files(files))):
            # The stock export fetches only top-level files (pick_source_files). Without a
            # model_type and top-level weights it would fetch the config alone and stop later
            # in the tokenizer load (SteelmanLabs/Dexter-1-0.8B: weights in pretrained_model/).
            nested = sorted({f.split("/", 1)[0] for f in files
                             if "/" in f and f.endswith((".safetensors", ".bin"))})
            where = f"; weights found in subfolders {nested[:4]}" if nested else ""
            refuse(report, "no_model_type",
                   f"config.json has no model_type and the top folder has no weights the stock exporter reads{where}",
                   "not converted: the stock exporter reads a transformers checkpoint in the top folder")
        if cfg.get("model_type") == inkling2_route.TYPE:
            sys.exit(inkling2_route.run(sys.modules[__name__], args, report, info, api, out_dir, cfg, files))
        remote_template = None
        if (cfg.get("model_type") in remote_code.RECIPES
                and not native_model_type(cfg.get("model_type"))):
            # with or without auto_map: vet() refuses a repo whose auto_map is not the measured one
            remote, remote_template = vet_remote_recipe(report, api, args.model, sha, cfg,
                                                        getattr(info, "pipeline_tag", None))
        elif cfg.get("auto_map"):
            if native_model_type(cfg.get("model_type")):
                report["decisions"]["auto_map"] = "compat_shim_ignored_native_arch"
                print(f"NOTE: config declares auto_map but model_type "
                      f"{cfg.get('model_type')!r} is native in transformers — the repo "
                      "code is a back-compat shim and is never loaded")
            else:
                refuse(report, "remote_code",
                       f"config.json declares auto_map ({list(cfg['auto_map'])}) and model_type "
                       f"{cfg.get('model_type')!r} is not in transformers — the architecture "
                       "lives in repo code",
                       "not converted: remote-code architectures are out of scope for the stock exporter")
        elif own_class := repo_only_class(cfg, files):
            refuse(report, "remote_code",
                   f"config.json names the class {own_class}, which is not in transformers: model_type "
                   f"{cfg.get('model_type')!r} would load without the repo's modeling code",
                   "not converted: remote-code architectures are out of scope for the stock exporter")
        if cfg.get("quantization_config"):
            refuse(report, "pre_quantized",
                   f"weights are already quantized ({cfg['quantization_config'].get('quant_method', '?')})",
                   "convert from the full-precision source repo instead")
        if gpu and not (remote and args.recipe in remote.recipes):
            check_gpu_family(report, cfg)
        gate_backend = hybrid_gate_backend(report, cfg)
        if cfg.get("model_type") == "zamba2":
            zamba2_preport_guard(report, cfg)
        normalized_dir = normalize_static_alpha_rope(report, args.model, cfg, out_dir, sha, check=args.check)
        if normalized_dir and not args.keep_merged:
            sources.callback(cleanup_source, normalized_dir, "source", report)
        if cfg.get("model_type") == "qwen3_vl":
            if args.check:
                report["decisions"]["vlm_text_extraction"] = "would_extract_qwen3_text"
            else:
                normalized_dir = extract_qwen3vl_text(report, args.model, cfg, out_dir, sha)
                if normalized_dir and not args.keep_merged:
                    sources.callback(cleanup_source, normalized_dir, "source", report)

    # ---------------- opt-ins ----------------
    params = getattr(getattr(base_info or info, "safetensors", None), "total", None)
    externalize = bool(params and params >= 3e9)
    report["decisions"]["params"] = params

    export_kwargs = dict(EXPORT_DEFAULTS)
    if externalize:
        export_kwargs["externalize_embedder"] = True
    export_kwargs["quantization_recipe"] = RECIPES[args.recipe]
    # The family writer reports its weight format after export. On --check,
    # identify that recipe instead of reporting the stock FLOAT16 format.
    report["decisions"]["quantization"] = (
        f"{remote.script} --recipe {args.recipe}" if remote and (gpu or args.recipe == "int4")
        else QUANT_NAMES[args.recipe])

    # ≥3B models get the reduced prefill ladder the shipped Qwen3.5-4B and
    # granite-4.1-3b use (6 prefill lengths + decode = 7 signatures instead of
    # 12). Three measured reasons: every signature costs engine RAM even if
    # never called (a 12 GB iPhone jetsam-kills a 248k-vocab hybrid 4B at Metal
    # program init with the full ladder — REPRODUCE 2026-08-14 — and iOS kills
    # the DENSE granite-4.1-3b at Metal init with 11 signatures too), and the
    # export's converter passes scale with the merged module, which OOM-killed
    # a full-ladder 4B export on a 128 GB host twice (2026-08-24). No
    # correctness cost: the runtime plans coarser prefill chunks.
    if externalize:
        export_kwargs["prefill_lengths"] = [1024, 256, 64, 16, 4, 1]
        if not remote:
            report["decisions"]["prefill_ladder"] = "reduced_7sig_3b"

    if gpu and not remote:
        export_kwargs.update(stock_gpu_options(report["decisions"]["model_type"]))
        if 1024 not in export_kwargs["prefill_lengths"]:
            export_kwargs["prefill_lengths"] = [1024, *export_kwargs["prefill_lengths"]]
        if report["decisions"]["model_type"] == "gpt_neox":
            source_config = base_cfg if is_adapter else cfg
            context = min(export_kwargs["cache_length"], source_config.get("max_position_embeddings", 2048))
            export_kwargs["cache_length"] = context
            export_kwargs["prefill_lengths"] = sorted({min(n, context) for n in export_kwargs["prefill_lengths"]},
                                                      reverse=True)
        report["decisions"]["apply_gpu_composites"] = True

    report["decisions"]["externalize_embedder"] = (
        "not_on_recipe_path" if remote else export_kwargs.get("externalize_embedder", False))
    granite_topk = args.granite_topk
    if gpu and report["decisions"]["model_type"] == "granitemoe":
        from granite_gpu import EXACT_TOPK_ENV
        if granite_topk is None:
            granite_topk = "exact" if os.environ.get(EXACT_TOPK_ENV) == "1" else "native"
        report["decisions"]["granite_topk"] = granite_topk
        report["decisions"]["quantization"] = "granite_moe_gpu"
    elif granite_topk is not None:
        ap.error("--granite-topk requires a Granite MoE GPU export")
    if gpu and report["decisions"]["model_type"] in {"phi", "ernie4_5", "qwen2", "lfm2", "gpt_neox", "gpt2"}:
        report["decisions"]["quantization"] = "int8_fc_embedding_gpu"
    if export_kwargs["quantization_recipe"] == "none":
        report["decisions"]["quantization"] = "float32"
    if params is None and not export_kwargs.get("externalize_embedder"):
        print("NOTE: param count unavailable from the Hub; not externalizing the embedder")

    if gpu and report["decisions"].get("model_type") == "gpt2":
        # Learned absolute position embeddings bound the usable cache.
        config = base_cfg if is_adapter else cfg
        length = min(export_kwargs["cache_length"], config.get("n_positions", config.get("max_position_embeddings", 1024)))
        export_kwargs["cache_length"] = length
        export_kwargs["prefill_lengths"] = sorted(
            {min(n, length) for n in export_kwargs["prefill_lengths"]}, reverse=True)

    recipe = HYBRID_RECIPE.get(report["decisions"].get("model_type"))
    if recipe and PACKAGE:
        refuse(report, "recipe_needs_repo",
               f"model_type {report['decisions']['model_type']} converts only through its family "
               "recipe and a patched litert-torch checkout, which the package does not carry",
               f"in a clone of {REPO_URL}: {recipe['setup']} ; then "
               f"uv run python scripts/convert.py {args.model}")
    if remote:
        if PACKAGE:
            refuse(report, "recipe_needs_repo",
                   f"model_type {cfg['model_type']} converts only through its family recipe "
                   f"{remote.script}, which the package does not carry",
                   f"in a clone of {REPO_URL}: uv run python scripts/convert.py {args.model}")
        if args.recipe == "int4" and f"{args.model}@{sha}" == remote_code.AURORA2_QAT:
            report["decisions"]["quantization"] = "blockwise-32 int4 experts and blockwise-32 int4 token embedding"
        if args.recipe not in remote.recipes:
            refuse(report, "recipe_no_int4",
                   f"the {cfg['model_type']} recipe was checked with {' and '.join(remote.recipes)} weights only",
                   f"rerun with --recipe {remote.recipes[0]}")
        measured_ref = remote.reference.get(f"{args.model}@{sha}")
        if remote.template_sha256 is None and not remote.chat_in_code:
            report["decisions"]["template"] = {"form": "none", "absent": True}
            if not measured_ref:
                # the continuation check cannot load the repo's code: it compares with continuations measured from it
                refuse(report, "remote_recipe_reference",
                       f"the {cfg['model_type']} recipe has measured float32 continuations only for "
                       f"{', '.join(sorted(remote.reference))}",
                       "not converted: measure the author's continuations for this revision first")
        if measured_ref:
            path = REPO_ROOT / measured_ref
            raw_rows = json.loads(path.read_text()).get("kind") == "continuation_reference"
            # Pretrained releases such as Quark Raw need the raw-text check even
            # when the family supplies a template and the name lacks "-Base".
            if raw_rows and args.base is None and not uses_continuation_gate(report["decisions"]):
                report["decisions"]["base_model"] = {"detected": True, "by": "measured continuations"}
            if not args.reference and raw_rows == uses_continuation_gate(report["decisions"]):
                args.reference = str(path)
                report["decisions"]["reference"] = measured_ref
                print(f"NOTE: the check uses the author's measured float32 run ({measured_ref})")
    # Only the plain stock export includes a verified source-file manifest in its lock.
    stock_lock = not (is_adapter or normalized_dir or recipe or remote or report["decisions"].get(
        "rope_normalization") or report["decisions"].get("vlm_text_extraction"))
    if args.finer_int8_lock and not stock_lock:
        ap.error("--finer-int8-lock requires a stock text export")
    report["decisions"]["lock"] = True

    if automatic_task and not is_adapter and not remote:
        check_text_loader(report, cfg, info)

    if args.check:
        report["status"] = "accepted"
        write_report(report)
        print(json.dumps(report, indent=2))
        sys.exit(0)

    # ---------------- source (pinned commit, every file checked) ----------------
    source_files = None
    if recipe:
        checkout = checked_recipe_checkout(report, recipe, args)
    if stock_lock:
        report["stage"] = "fetch"
        names = pick_source_files(files)
        snap, cached = download_source(report, args.model, sha, names)
        source_files = verify_source(report, api, args.model, sha, snap, names, cached)
        d = report["download"]
        print(f"source: {d['verified']} files verified against the Hub tree "
              f"({d['bytes_fetched']:,} B fetched, {d['files_already_cached']} already cached, "
              f"{d['seconds']} s)")
        export_src, cfg = sources.enter_context(phi3_longrope_source(snap, cfg))
        if export_src != snap:
            report["decisions"].setdefault("compat", []).append("phi3 su -> longrope")
    elif recipe and not (merged_dir or normalized_dir):
        # The family drivers take a checkpoint path and use its basename for the bundle.
        snap, _ = download_source(report, args.model, sha, pick_source_files(files))
        export_src = Path(sources.enter_context(TemporaryDirectory())) / name
        export_src.symlink_to(snap, target_is_directory=True)
    else:
        export_src = merged_dir or normalized_dir or args.model
    # every config load below (template, export, runtime check) goes through it
    gemma4_config_compat(report)

    # ---------------- template lint (warn only) ----------------
    template = remote_template if remote else get_chat_template(export_src, sha)
    if template is None and base_info is not None:
        template = get_chat_template(report["decisions"]["adapter_base"], base_info.sha)
    methods = sorted(set(PY_METHOD_RE.findall(template))) if template else []
    uses_strftime = bool(template and "strftime_now" in template)
    is_think = bool(template and ("<think>" in template or "enable_thinking" in template)) or bool(
        remote and remote.thinking)
    report["decisions"]["template_lint"] = {
        "python_methods": methods, "strftime_now": uses_strftime, "think_model": is_think,
    }
    if methods or uses_strftime:
        print(f"WARNING: chat template uses {methods + (['strftime_now'] if uses_strftime else [])}; "
              "renders on current runtimes (verified 2026-08-24), pre-2026 runtimes may fail "
              "on the first message")

    # ---------------- chat template: the form the 0.18 runtime renders ----------------
    # litert-lm 0.18.0 renders the template on native values: content is a list
    # of text parts and a map has no Python methods. A transformers template then
    # drops the message (Qwen3-1.7B: the runtime's own render of the user turn
    # came back empty, 2026-10-19), raises (SmolLM2: str + list; gemma-4-E2B-it:
    # "map has no method named get", template line 238) or prints the list. The
    # edited template goes into the export only once its runtime render equals
    # transformers' byte for byte (scripts/chat_template_dual.py).
    template_record = template_path = None
    if not recipe and not remote:  # a remote-code recipe proves its own template
        template_record, template_path = prepare_template(report, export_src, out_dir)
        if template_path:
            export_kwargs["jinja_chat_template_override"] = str(template_path)
    elif recipe:
        # Family recipes skip prepare_template. The source comparison still needs to know
        # whether the tokenizer has a template, including a set of named templates.
        raw = template
        if not (template or "").strip():
            from transformers import AutoTokenizer
            raw = AutoTokenizer.from_pretrained(export_src, revision=sha, trust_remote_code=False).chat_template
        report["decisions"]["template"] = (
            {"form": "none", "absent": True} if raw is None or (isinstance(raw, str) and not raw.strip())
            else {"form": "recipe"})

    continuation_source = None
    if uses_continuation_gate(report["decisions"]):
        # Read the original checkpoint even if the exporter needed a normalized config.
        continuation_source = args.model if normalized_dir else export_src
        if args.reference and not remote:
            print("NOTE: --reference applies to chat questions; comparing continuations with the pinned source")

    # ---------------- the source model before the export (--source-check) ----------------
    # A source model whose own answer loops in float32 makes a bundle that fails the exit gate's degenerate test
    # (Grand011/Voidling-67M-Instruct, nanopidor/nodream-1-lite, abcsnoobai/Noobie-1, 2026-12-08; the screen stops
    # Voidling at its third question, as its first loops only past the cut), so it is refused before the export spends
    # its minutes. The screen cuts each reply short unless it starts to loop (that one runs whole and is judged as the
    # gate judges it) and runs only where a reply's end is read as the runtime reads it; a loop it does not see is
    # still named by the gate's source run.
    if args.source_check and continuation_source is not None:
        reason = "the exit check compares raw-text continuations"
        report["source_check"] = {"skipped": reason}
        print(f"source check: {reason}")
    elif args.source_check and not recipe and not remote:
        screen = source_screen(args, report, out_dir, 3200 if is_think else 512,
                               plain=merged_dir is None and normalized_dir is None)
        if screen is None:
            if reason := report["source_check"].get("skipped"):
                print(f"NOTE: --source-check did not run ({reason}); the export goes on")
        elif not screen["applies"]:
            print("source check: does not apply (no special turn end); the export goes on")
        elif screen["loops"]:
            refuse(report, "source_degenerate",
                   f"the source model in float32 loops on {screen['stopped_at']} ({screen['asked']} of 8 asked; "
                   f"{Path(screen['file']).name}): {screen['answer'][:120]!r}",
                   "not converted: its bundle would loop as the source model does; a file of it is not published")
        else:
            print(f"source check: the source model's replies to the 8 questions do not start to loop "
                  f"({screen['seconds']} s)")
    elif args.source_check:
        reason = "the pre-export screen applies to stock text exports"
        report["source_check"] = {"skipped": reason}
        print(f"source check: {reason}")

    # ---------------- export (stock, or family recipe) ----------------
    toolchain = toolchain_info()
    report["toolchain"] = {k: toolchain[k] for k in ("id", "python", "pinned_env", "uv_lock_sha256")}
    lock = lock_path = None
    if remote:
        gate_backend = "cpu"
        report["decisions"]["gate_backend"] = "cpu"
        bundle = convert_via_remote_recipe(report, remote, args.model, sha, out_dir, name, args.recipe)
        if not gpu:
            ensure_thought_channel(bundle, report)
        report["bundle_bytes"] = bundle.stat().st_size
    elif recipe:
        gate_backend = "cpu"
        report["decisions"]["gate_backend"] = "cpu"
        bundle = convert_via_recipe(report, recipe, str(export_src), out_dir, checkout)
        ensure_turn_end_stop(bundle, export_src, report)
        # The same generic guard the stock path runs. Its condition reproduces
        # every hand-made per-family choice here (measured 2026-08-25: fires on
        # granite — which the family flag above already dropped — and on
        # nemotron_h; stays silent on Falcon-H1 and Zamba2, whose templates
        # render their BOS themselves). nemotron_h was the family with the
        # condition and no guard: its bundles (the shipped 4B included) prepend
        # <s> to a template that starts <SPECIAL_10>/<|im_start|>, with
        # add_bos_token False. At 4B the model is robust — gate 7/8 either way,
        # HF greedy identical on 2 of 3 probes — but the mismatch is real and
        # granite-350m showed it bites at small scale.
        ensure_no_spurious_start_token(bundle, export_src, report)
        ensure_thought_channel(bundle, report)
        report["bundle_bytes"] = bundle.stat().st_size
    else:
        src_cfg = base_cfg if is_adapter else cfg
        install_uniform_sliding(report, export_src, export_kwargs)  # before the options print and the lock record
        system_metadata = {
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL,
                                   f"{args.model}@{sha}#{args.recipe}#{toolchain['id']}")),
            "creation_timestamp": commit_date,
        }
        pin_system_metadata(system_metadata["uuid"], system_metadata["creation_timestamp"])
        builder_compat(report)
        tracker = StageTracker(report)
        tracker.install()
        install_static_longrope(report, src_cfg, export_kwargs.get("cache_length", EXPORT_DEFAULTS["cache_length"]))
        if gpu and src_cfg.get("model_type") == "granitemoe":
            report["decisions"]["moe_experts"] = "fused_granite_experts"
        else:
            install_moe_sequential(report, src_cfg)
        install_tokenizer_null_guard(report)
        install_tokenizer_json_for_added(report)
        install_sentencepiece_metadata_token_ids(report)
        if args.int4:
            install_int4_scale_floor(report)

    # Adapter builds have no stock lock to supply the digest at handoff time.
    # Capture the int4 recipe used by the plain export before it starts.
    adapter_recipe_digest = None
    if (fused_work and is_adapter and not (recipe or remote)
            and src_cfg.get("model_type") == "qwen3" and args.recipe == "int4"):
        with suppress(Exception, SystemExit):
            adapter_recipe_digest = recipe_sha256(export_kwargs["quantization_recipe"])

    export_task = None
    gpt2_entered = False

    def build_stock(picked=None, *, recipe_dir=None, expected_digest=None):
        nonlocal export_task, gpt2_entered
        # Install the process-wide hooks just once, then reuse the same verified
        # source, exporter, post-processing and lock writer for the retry.
        lock = lock_path = None
        export_name = out_dir / "model.litertlm"
        exported = export_name
        if picked:
            from int8_picked import output_path, validate_bundle
            exported = output_path(export_name)
            private_recipe = recipe_dir / FINER_RECIPE
            try:
                recipe_digest = write_private_finer_recipe(private_recipe, picked)
            except (OSError, ValueError) as exc:
                fail(f"cannot write finer int8 recipe: {exc}", stage="quantize")
            if args.finer_int8_lock and recipe_digest != expected_digest:
                fail("finer int8 recipe SHA-256 differs from lock", stage="quantize")
            export_kwargs["quantization_recipe"] = str(private_recipe)
            report["decisions"]["quantization"] = "int8-picked"
        destination = exported.parent
        print(f"exporting {export_src} -> {destination}  (stock, opts={export_kwargs})")
        report["stage"] = "load"
        from litert_torch.generative.export_hf.export import export
        t0 = time.time()
        try:
            if src_cfg.get("model_type") == "gpt2" and not gpt2_entered:
                from gpt2_export import gpt2_export
                sources.enter_context(gpt2_export(gpu=gpu))
                gpt2_entered = True
            with stock_mla_cache(src_cfg), stock_lfm2_conv(src_cfg, gpu=gpu, tracker=tracker) as lfm_export:
                if gpu:
                    from gpu_recipe import export_checked
                    export_checked(lfm_export or export, export_src, out_dir, export_kwargs, report, refuse,
                                   config=src_cfg, granite_exact_topk=granite_topk == "exact")
                else:
                    with ExitStack() as stock_export:
                        if src_cfg.get("model_type") == "ernie4_5":
                            from gpu_recipe import gpu_rotary_embedding
                            stock_export.enter_context(gpu_rotary_embedding(src_cfg))
                        stock_export.enter_context(stock_qwen35_session_state(src_cfg))
                        stock_export.enter_context(granite_int32_router(src_cfg))
                        plan = export_bundle(exporter=lfm_export or export, model=str(export_src),
                                             output_dir=str(destination), **export_kwargs)
                        export_task = getattr(plan, "task", None)
        except Exception as e:  # noqa: BLE001 — every failure becomes one FAIL line
            import traceback
            tb = traceback.format_exc()
            sys.stderr.write(tb)
            report["export_seconds"] = round(time.time() - t0)
            report["status"] = "export_failed"
            fail(f"{type(e).__name__}: {e}", stage=report.get("stage") or "load",
                 context=f"{tb}\nmodel_type={report['decisions'].get('model_type')}")
        report["export_seconds"] = round(time.time() - t0)
        report["stage"] = "bundle"
        if not exported.exists():
            report["status"] = "export_failed"
            fail("export finished without producing model.litertlm", stage="bundle")
        ensure_thought_channel(exported, report)
        ensure_turn_end_stop(exported, export_src, report)
        if template_record and (template_record.get("edits") or {}).get("bos_literal"):
            # The proof includes every BOS in the render, including the first.
            dropped = drop_start_token_in_process(exported)
            report["decisions"]["start_token"] = "dropped_template_bos" if dropped else "absent"
        else:
            ensure_no_spurious_start_token(exported, export_src, report, in_process=True)
        if report["decisions"].get("model_type") in HYBRID_EXEC_RETROFIT:
            ensure_executor_metadata(exported, report)
        if picked:
            try:
                validate_bundle(export_name, export_src, picked)
            except Exception as exc:
                exported.unlink(missing_ok=True)
                fail(f"finer int8 validation failed: {exc}", stage="bundle")
        bundle = destination / f"{name}_{args.recipe}.litertlm"
        exported.replace(bundle)
        report["bundle_export_name"] = exported.name
        report["bundle_bytes"] = bundle.stat().st_size
        if template_record and template_record["form"] != "none" and not args.no_gate:
            template_record["runtime"] = check_runtime_template(report, bundle, export_src,
                                                                template_record)
        if stock_lock:
            ident = bundle_identity(bundle)
            pinned = {k: ident["system_metadata"].get(k) for k in system_metadata}
            ident["system_metadata_pinned"] = pinned == system_metadata
            if not ident["system_metadata_pinned"]:
                print(f"WARNING: the bundle header carries {pinned}, not the pinned "
                      f"{system_metadata} — a pack outside this process; the bytes will "
                      "not repeat")
            rq = export_kwargs["quantization_recipe"]
            lock = {
                "lock_version": LOCK_VERSION,
                "task": "text",
                "command": lock_command(args.model, sha, "text", args.recipe, granite_topk=granite_topk),
                "source": {"repo": args.model, "revision": sha, "commit_date": commit_date,
                           "files": source_files},
                "recipe": {
                    "id": args.recipe,
                    "export_kwargs": lock_export_kwargs(export_kwargs, picked),
                    "quantization_recipe_sha256": (recipe_digest if picked else
                                                   None if rq == "none" else recipe_sha256(rq)),
                    "post_export": {k: report["decisions"][k] for k in POST_EXPORT_KEYS
                                    if k in report["decisions"]},
                    "compat": report["decisions"].get("compat", []),
                },
                "template": template_record,
                "toolchain": toolchain,
                "process": {"PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")},
                "converter": converter_info(),
                "bundle": ident,
                "check": None,
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "host": host_info(),
            }
            if granite_topk is not None:
                lock["recipe"]["granite_topk"] = granite_topk
            if gpu and src_cfg.get("model_type") == "lfm2":
                # The GPU kernel reads the taps of one channel from a single vector.
                lock["recipe"]["litert_lm_gpu_version"] = "0.19.0"
            lock_path = destination / f"{name}.lock.json"
            if picked:
                lock["recipe"].update(picked=list(picked), picked_layers=picked)
                lock["command"] += " --finer-int8-lock " + shlex.quote(lock_path.name)
            write_lock(lock_path, lock)
            report["lock"] = str(lock_path)
            print(f"lock: {lock_path} (bundle sha256 {ident['sha256']})")
        return bundle, lock, lock_path

    if not remote and not recipe:
        if args.finer_int8_lock:
            picked, expected_digest = replay_finer_int8(args.finer_int8_lock, report, out_dir)
            with TemporaryDirectory(dir=out_dir, prefix=".finer-") as tmp:
                bundle, lock, lock_path = build_stock(picked, recipe_dir=Path(tmp), expected_digest=expected_digest)
        else:
            bundle, lock, lock_path = build_stock()
    family_source = None
    if not stock_lock:
        family_source = {"repo": args.model, "revision": sha}
        if is_adapter:
            family_source["base"] = {"repo": base_id, "revision": base_info.sha}
    report["bundle"] = str(bundle)
    if (fused_work and (stock_lock or is_adapter) and not (recipe or remote)
            and src_cfg.get("model_type") == "qwen3"):
        def handoff_on_pass(_type, exc, _tb):
            if isinstance(exc, SystemExit) and exc.code == 0 and gpu_form_skip_reason(args, report) is None:
                work = Path(fused_work)
                try:
                    write_fused_handoff(work, report, export_src, src_cfg, export_kwargs["quantization_recipe"], lock,
                                        plain_recipe_digest=adapter_recipe_digest)
                except Exception as err:
                    with suppress(OSError):
                        write_json(work / "handoff.json", {"error": str(err) or type(err).__name__})

        sources.push(handoff_on_pass)
    if args.card_check and export_task in (None, "text_generation"):
        public_report = report
        # The stock report stays public if the retry fails. Run once, against
        # the bundle that remains at the end, before the source callbacks run.
        def check_card_on_exit(_type, exc, _tb):
            status = public_report["status"]
            if isinstance(exc, SystemExit) and (status == "built" or status.startswith(("converted_", "smoke_"))):
                record_card_check(public_report, out_dir, bundle, merged_dir, context=export_kwargs["cache_length"])
        sources.push(check_card_on_exit)
    finish_conversion(args, report, out_dir, bundle, lock, lock_path, recipe=recipe,
                      gate_backend=gate_backend, is_think=is_think, merged_dir=merged_dir,
                      normalized_dir=normalized_dir, continuation_source=continuation_source,
                      family_source=family_source, allow_finer=stock_lock and not args.finer_int8_lock)

    def exit_finer(code):
        if retrofit and not os.environ.get(CAPPED_CHILD_ENV):
            finish_gpu_form_report(args, report, bundle=bundle, exit_code=code)
        sys.exit(code)

    if not needs_finer_int8(args, report, lock):
        exit_finer(1)
    # A multimodal export can also have a text lock. Only resolve a missing
    # plan once the stock result itself qualifies for a retry.
    if not finer_text_export(export_task, src_cfg, export_src, export_kwargs):
        exit_finer(1)

    # The float32 source check that qualifies a retry already requires a parameter count.
    if params and (reason := finer_measurement_skip_reason(params, args.finer_int8_minutes)):
        report["finer_int8"] = dict(tried=False, skipped=reason)
        write_report(report)
        exit_finer(1)
    lock_finer_output(sources, out_dir)
    run_id = os.environ.get(CAPPED_CHILD_ENV, "")
    prefix = f".finer-{run_id}-" if re.fullmatch("[a-f0-9]{32}", run_id) else ".finer-"
    with TemporaryDirectory(dir=out_dir, prefix=prefix) as tmp:
        from copy import deepcopy

        stage = Path(tmp)
        # The exit callback must use the stock report until publication succeeds.
        public_report = deepcopy(report)
        with staged_finer_retry(report, stage, public_report):
            picked = measure_finer_int8(args, report, export_src, bundle)
            candidate, retry_lock, retry_path = build_stock(picked, recipe_dir=stage)
            finer = report["finer_int8"]
            finer["extra_bytes"] = report["bundle_bytes"] - finer["stock_result"]["bundle_bytes"]
            finish_conversion(args, report, out_dir, candidate, retry_lock, retry_path,
                              gate_backend=gate_backend, is_think=is_think)
        publish_finer_retry(report, candidate, stage / "gate.json", retry_path)
        lock = retry_lock
        public_report = report
    print(f"{report['status']}: {bundle} ({report['bundle_bytes']:,} B); "
          f"report: {out_dir / 'convert_report.json'}", flush=True)
    exit_finer(0)


SOURCE_REFERENCE_UNCONDITIONAL_PARAMS = 4_000_000_000
SOURCE_REFERENCE_MAX_PARAMS = 8_500_000_000
GIB = 1 << 30


def cgroup_memory_path(proc, cgroup):
    """Find the cgroup directory and the mount root, including for a mounted subtree."""
    mounts = []
    for line in (proc / "self/mountinfo").read_text().splitlines():
        fields, _, fs = line.partition(" - ")
        if not fs.startswith("cgroup2 "):
            continue
        root, mount = (Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), field))
                       for field in fields.split()[3:5])
        if cgroup.is_relative_to(root):
            mounts.append((root, mount, cgroup.relative_to(root)))
        elif cgroup == Path("/"):  # the process is at the root of its cgroup namespace
            mounts.append((root, mount, Path(".")))
    _, mount, relative = min(mounts, key=lambda entry: len(entry[0].parts))
    return mount / relative, mount


def cgroup_memory_remaining(directory, *, reclaim_inactive):
    """Return the headroom in one cgroup, or None if it has no memory limit."""
    try:
        limit = (directory / "memory.max").read_text().strip()
    except FileNotFoundError:
        # The hierarchy root and cgroups without the memory controller have no memory.max.
        return None
    if limit == "max":
        return None
    current = int((directory / "memory.current").read_text())
    if reclaim_inactive:
        stat = (directory / "memory.stat").read_text()
        current -= int(re.search(r"^inactive_file[ \t]+(\d+)$", stat, re.M)[1])
    return max(0, int(limit) - current)


def available_source_memory(proc=Path("/proc"), *, reclaim_inactive=True):
    """Source loading requires complete probes. Finer int8 uses every readable limit without reclaim."""
    limits = []
    try:
        meminfo = (proc / "meminfo").read_text()
        limits.append(int(re.search(r"^MemAvailable:[ \t]+(\d+)[ \t]+kB$", meminfo, re.M)[1]) * 1024)
    except (OSError, TypeError, ValueError):
        if reclaim_inactive:
            return None
    try:
        lines = (proc / "self/cgroup").read_text().splitlines()
        group = next((line[3:] for line in lines if line.startswith("0::")), None)
        if group is None:
            return min(limits, default=None)
        cgroup, mount = cgroup_memory_path(proc, Path(group))
    except (OSError, TypeError, ValueError):
        return None if reclaim_inactive else min(limits, default=None)

    for directory in (cgroup, *cgroup.parents):
        try:
            if reclaim_inactive and not directory.is_dir():
                return None
            remaining = cgroup_memory_remaining(directory, reclaim_inactive=reclaim_inactive)
            if remaining is not None:
                limits.append(remaining)
        except (OSError, TypeError, ValueError):
            if reclaim_inactive:
                return None
        if directory == mount:
            break
    return min(limits, default=None)


def source_load_skip_reason(params, *, proc=Path("/proc")):
    """Why the float32 source cannot be loaded now, or None when it can."""
    if params and 0 < params <= SOURCE_REFERENCE_UNCONDITIONAL_PARAMS:
        return None
    available = available_source_memory(proc)
    memory = "available memory unreadable" if available is None else f"{available / GIB:.2f} GiB available"
    if not params or params < 0:
        return f"parameter count unavailable (need unknown, {memory})"
    needed = 4 * params + 6 * GIB
    if params > SOURCE_REFERENCE_MAX_PARAMS:
        return (f"a source with {params:,} parameters exceeds the {SOURCE_REFERENCE_MAX_PARAMS:,} ceiling "
                f"(need {needed / GIB:.2f} GiB, {memory})")
    if available is None or available < needed:
        return f"{params:,} parameters need {needed / GIB:.2f} GiB, {memory}"
    return None


def record_card_check(report, out_dir, bundle, merged_dir=None, *, context=None, skip_reason=None):
    """Record an optional diagnostic without changing the conversion verdict."""
    deadline = os.environ.get("HF_TO_LITERTLM_CARD_CHECK_DEADLINE")
    if deadline and float(deadline) - time.monotonic() < 60:
        return  # the conversion's time limit is near: not even the report is written again
    try:
        import card_check

        result = (dict(status="not_run", reason=skip_reason) if skip_reason else
                  card_check.run(report["model"], report.get("revision"), report["decisions"], bundle,
                                 out_dir, merged_dir, sha256=report.get("bundle_sha256"), context=context))
    except (Exception, SystemExit) as exc:
        result = dict(status="failed", reason=f"{type(exc).__name__}: {first_line(str(exc))}")
    report["card_check"] = result
    details = [result["reason"]] if result.get("reason") else []
    if "not_compared" in result.get("counts", {}):
        details.append(f"{result['counts']['not_compared']} not compared")
    with suppress(OSError):
        print(f"card check: {result['status']}" + (f" ({', '.join(details)})" if details else ""))
    try:
        write_report(report)
    except (Exception, SystemExit) as exc:
        with suppress(OSError):
            print(f"card check: could not update convert_report.json: {exc}", file=sys.stderr)


def is_local_model(model):
    """True when the model argument is a local model directory (a config.json in it). A folder of that name that
    holds no model, such as the output folder of `org/model --out org/model`, is not."""
    return (Path(model) / "config.json").is_file()


def source_run_skip_reason(args, report, plain):
    """Why the pinned, unchanged Hub source cannot answer the chat questions here, or None."""
    d = report["decisions"]
    if is_local_model(args.model):
        return "local model"
    if not plain:
        return "merged or edited source"
    if not report.get("revision"):
        return "no pinned revision"
    if remote := d.get("remote_recipe"):
        return f"transformers does not register {remote['model_type']!r}; the architecture requires repo code"
    tmpl = d.get("template") or {}
    if not tmpl or tmpl.get("form") == "none" or tmpl.get("absent"):
        return "no chat template"
    if not tmpl.get("form"):  # an image-text route records its template cases, not a text form
        return "the source run covers text models"
    return source_load_skip_reason(d.get("params"))


SCREEN_SOURCE = "transformers float32 CPU, greedy, scripts/source_reference.py --stop-on-degenerate"


def source_content_form(report):
    template = report["decisions"].get("template") or {}
    return (template.get("basis") or {}).get("c1") or "string"


def source_screen(args, report, out_dir, max_tokens, plain):
    """--source-check, before the export: the source model screened on the 8 questions (scripts/source_reference.py
    --stop-on-degenerate: transformers in float32 on CPU, greedy, the repo's chat template in the content form the
    bundle's template was proven in; each reply cut short unless it starts to loop, when it runs whole; the run
    stops at the first whole answer that loops, exit 4). Recorded as report["source_check"] and returned ({applies,
    loops, asked, stopped_at, answer, thinking_template, turn_end, file, seconds}); None when the source run does not
    apply or the screen fails (the report records the skip reason or last error line). The file is this
    run's own and must name this repo, revision and budget and say the screen wrote it; whether an answer loops is
    read again from its replies (strip_think, and source_reference.py's whole and answer_loops on the prompt and reply
    ids and the end ids), not from the flags stored with them, and must agree with the exit status."""
    if reason := source_run_skip_reason(args, report, plain):
        report["source_check"] = {"skipped": reason}
        return None
    path = out_dir / f"source_check.{report['revision'][:12]}.{uuid.uuid4().hex[:12]}.json"
    form = source_content_form(report)
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "source_reference.py"), args.model, str(path),
           "--revision", report["revision"], "--max-tokens", str(max_tokens), "--content", form,
           "--stop-on-degenerate"]
    print("the source model screened on the 8 questions: " + " ".join(cmd[2:]))
    stage, report["stage"] = report.get("stage"), "generate"
    write_report(report)  # a --max-minutes kill names this stage
    t0 = time.time()
    proc = hub_retry.run_child(cmd, capture_stdout=True)
    sys.stdout.write(proc.stdout)
    hub_retry.check_child(proc)
    report["stage"] = stage
    err = data = None
    looping = []
    try:
        from source_reference import answer_loops, whole  # a package without the script has no screen: no result
        from verify_quality import QUESTIONS, SUFFIX, strip_think
        data = json.loads(path.read_text()) if proc.returncode in (0, 4) else None
        if data is not None and not isinstance(data, dict):
            err = f"{path.name} is not a JSON object"
        elif data and (data.get("model") != args.model or data.get("revision") != report["revision"]):
            err = f"{path.name} names {data.get('model')}@{data.get('revision')}"
        elif data and data.get("source") != SCREEN_SOURCE:
            err = f"{path.name} does not say the screen wrote it"
        elif data and data.get("max_tokens") != max_tokens:
            err = f"{path.name} ran with --max-tokens {data.get('max_tokens')}"
        elif data:
            rows, stop = data["screen_rows"], set(data["stop_ids"])
            applies = data.get("applies")
            if applies is not (data.get("turn_end") is not None) or not isinstance(data.get("thinking_template"), bool):
                err = f"{path.name}: applies {data.get('applies')} with turn end {data.get('turn_end')} and " \
                      f"thinking template {data.get('thinking_template')}"
            elif rows and not applies:
                err = f"{path.name}: replies where the screen does not apply"
            for row in rows:  # each one of the 8 questions, as one user message
                label = next(lb for lb, q, _ in QUESTIONS if row["messages"] == [{"role": "user", "content": q + SUFFIX}])
                ans, ids = strip_think(row["decoded_text"]), row["reply_ids"]
                if answer_loops(ans, row["marked_tokens_inside"], whole(ids, len(row["prompt_ids"]), stop, max_tokens)):
                    looping.append((label, ans))
            if (proc.returncode == 4) != bool(looping):
                err = err or f"{path.name}: exit {proc.returncode} with {len(looping)} answers that loop"
            screen = {"applies": applies, "loops": bool(looping), "asked": len(rows),
                      "stopped_at": looping[0][0] if looping else None,
                      "answer": looping[0][1][:300] if looping else None,
                      "thinking_template": data.get("thinking_template"), "turn_end": data.get("turn_end"),
                      "file": str(path), "seconds": round(time.time() - t0)}
    except (ImportError, OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration) as e:
        err = first_line(f"{path.name}: {type(e).__name__}: {e}")
    if not data or err:
        err = err or (proc.stderr.strip().splitlines() or [f"exit {proc.returncode}"])[-1][:200]
        report["source_check"] = {"error": err, "exit": proc.returncode}
        print(f"NOTE: the source model's screen gave no result ({err})")
        return None
    report["source_check"] = screen
    return screen


def run_reference(args, report, out_dir, stem, options, description):
    path = out_dir / f"{stem}.{report['revision'][:12]}.{uuid.uuid4().hex[:12]}.json"
    form = source_content_form(report)
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "source_reference.py"), args.model, str(path),
           "--revision", report["revision"], *options, "--content", form]
    print(f"the source model on {description}: " + " ".join(cmd[2:]))
    stage, report["stage"] = report.get("stage"), "generate"
    write_report(report)
    proc = hub_retry.run_child(cmd, capture_stdout=True)
    sys.stdout.write(proc.stdout)
    hub_retry.check_child(proc)
    report["stage"] = stage
    return path, proc


def source_reference(args, report, out_dir, max_tokens, plain, gate=None, echo_context=None):
    """The source model's own answers to the 8 questions (scripts/source_reference.py: transformers in float32 on
    CPU, greedy, the repo's chat template in the content form the bundle's template was proven in), for a bundle
    below the bar. Recorded as report["source_reference"] and returned ({score, degenerate, empty, right, file,
    seconds}, with a per-question comparison for a degenerate gate); None when it cannot run or fails.
    The report records the skip reason or the run's last error line. The file is this run's own
    (named by the revision and a random token) and must name this repo and
    revision; the score, the questions answered right and the looping are read again from its answers (verify_quality's
    reference_score, strip_think and degenerate), not from the numbers stored with them."""
    if reason := source_run_skip_reason(args, report, plain):
        report["source_reference"] = {"skipped": reason}
        return None
    options = ["--max-tokens", str(max_tokens)]
    if echo_context:
        options += ["--with-echo", str(echo_context)]
    t0 = time.time()
    path, proc = run_reference(args, report, out_dir, "source_reference", options, "the 8 questions")
    from verify_quality import ReferenceFileError, compare_failures, degenerate, reference_answers, score_answers
    err = data = None
    try:
        data = json.loads(path.read_text()) if proc.returncode == 0 else None
        if data is not None and not isinstance(data, dict):
            err = f"{path.name} is not a JSON object"
        elif data and (data.get("model") != args.model or data.get("revision") != report["revision"]):
            err = f"{path.name} names {data.get('model')}@{data.get('revision')}"
        elif data and not str(data.get("source", "")).endswith(SOURCE_RUN):
            err = f"{path.name} does not say {SOURCE_RUN} wrote it"
        elif data:
            by_label = reference_answers(path)
            answers = by_label.values()
            score, oks = score_answers(by_label)
    except (OSError, ValueError, ReferenceFileError, KeyError, TypeError, AttributeError, StopIteration) as e:
        err = first_line(f"{path.name}: {type(e).__name__}: {e}")
    if not data or err:
        err = err or (proc.stderr.strip().splitlines() or [f"exit {proc.returncode}"])[-1][:200]
        report["source_reference"] = {"error": err, "exit": proc.returncode}
        print(f"NOTE: the source model's run gave no answers ({err}); the failure line says so")
        return None
    source = {"score": score, "degenerate": any(not a.strip() or degenerate(a) for a in answers),
              "empty": sum(not a.strip() for a in answers), "right": sorted(lb for lb, ok in oks.items() if ok),
              "thinking_template": data.get("thinking_template"),
              "turn_end": data.get("turn_end"), "marked": int(data.get("marked") or 0), "file": str(path),
              "seconds": round(time.time() - t0)}
    if gate and gate["degenerate"]:
        source["comparison"] = compare_failures(by_label, oks, gate["questions"])
    report["source_reference"] = source
    return source


def write_json(path, obj):
    """Write a JSON file whole or not at all (a kill mid-write leaves the old file)."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def lost_answers(right, gate):
    """The questions in `right` (labels the source model answers right) that the bundle gets wrong (gate.json's
    questions)."""
    bundle_right = {q["label"] for q in gate.get("questions", []) if q.get("ok")}
    return [label for label in right if label not in bundle_right]


SOURCE_RUN = "scripts/source_reference.py"  # the end of the "source" field the source run writes


def source_run_reference(gate):
    """gate.json's reference when scripts/source_reference.py wrote its file (read from the file's own "source"
    field, not its name), else None."""
    ref = gate.get("reference") if gate else None
    if not ref:
        return None
    try:
        return ref if str(json.loads(Path(ref["path"]).read_text()).get("source", "")).endswith(SOURCE_RUN) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def hold_to_source_answers(gate_json, gate):
    """A gate on a source_reference.py file also needs every question that run answers right: the labels the bundle
    gets wrong of those (gate.json then records them and passed false), else []."""
    ref = source_run_reference(gate)
    lost = lost_answers([label for label, ok in ref["ok"].items() if ok], gate) if ref else []
    if lost:
        gate.update(passed=False, lost=lost)
        write_json(gate_json, gate)
    return lost


def gate_summary(gate, use_mac_verifier, gate_backend):
    """report["gate"] from gate.json."""
    if not gate:
        return None
    g = {k: gate[k] for k in ("score", "of", "degenerate", "passed")}
    g.update({k: gate[k] for k in ("min_correct", "reference", "lost", "source_comparison") if k in gate})
    if not use_mac_verifier:
        g.update(engine="litert-lm CLI (scripts/litert_lm_cli_verifier.py)", backend=gate_backend or "cpu")
    return g


def comparison_missing(args, report, what):
    """True when a failure line must say that the source model was not compared. A refused continuation check already
    says it; a task gate, a given reference or a verifier that ended without a result has its own comparison or its
    own reason."""
    reason = report["source_reference"]["skipped"]
    return (reason not in what and "score" in (report.get("gate") or {})
            and not (args.reference or args.gate_script))


def gate_failure_what(g, min_correct, source=None, harness_exit="?", gate_script=None):
    """A failed continuation check or 8-question check: score, bar and degeneracy; the questions the bundle gets wrong of
    those a source_reference.py run answers right; the source model's own score when it was measured (or why its run
    gave none, or from the reference file the check used)."""
    if g.get("kind") == "continuation":
        if "skipped" in g:
            return g["skipped"]
        if "score" not in g:
            return f"continuation verifier did not finish (exit {harness_exit})"
        if not g["inputs_match"]:
            return "continuation check: source and bundle prompt ids or prefill counts differ"
        return f"continuation check {g['score']}/{g['of']} (bar {g['min_prompts']}/{g['of']})"
    if "score" not in g:
        return f"gate {gate_script or 'harness'} failed (exit {harness_exit})"
    what = (f"8-question check {g['score']}/8 (bar {g.get('min_correct', min_correct)}/8"
            + (", degenerate)" if g.get("degenerate") else ")"))
    if source and "error" in source:
        what += f"; the source model's own run gave no answers: {source['error']}"
    elif source and "score" in source:
        what += f"; the source model in float32: {source['score']}/8" + (", degenerate" if source["degenerate"] else "")
        if source.get("marked"):  # no answer read from a reply with a special token inside: not a loop
            what += f", {source['marked']} replies with control tokens inside"
    elif source_run_reference(g):
        what += f"; the source model in float32: {g['reference']['score']}/8"
    comparison = g.get("source_comparison") or (source or {}).get("comparison", {})
    if comparison:
        new = comparison["newly_degenerate"]
        if new:
            what += f"; {len(new)} newly degenerate"
        else:
            what += "; all degenerate replies also fail in float32"
    lost = g.get("lost") or (source or {}).get("lost") or comparison.get("lost_correct")
    if lost:  # last, and short: the failure line keeps 200 characters
        what += ("; wrong on " + (", ".join(lost) if len(lost) <= 2 else f"{len(lost)} questions")
                 + " the source model answers right")
    return what


def gpu_form_skip_reason(args, report):
    for mode in ("check", "smoke", "no_gate", "curated"):
        if getattr(args, mode, False):
            return f"--{mode.replace('_', '-')}"
    decisions = report.get("decisions") or {}
    task = decisions.get("task") or getattr(args, "task", None)
    if task and task != "text":
        return f"task {task}"
    if decisions.get("route") == "gemma4_v2":
        return "route gemma4_v2"
    if decisions.get("model_type") == "lfm2_moe":
        return "lfm2_moe supports CPU int8 only"
    if args.recipe not in ("int8", "int4"):
        return f"recipe {args.recipe}"
    if report["status"] != "converted_pass":
        return f"conversion status {report['status']}"
    if decisions.get("task") != "text":
        return "the text route was not selected"
    return None


def print_gpu_form(result, *, label="gpu_form"):
    detail = result.get("file") or result.get("reason") or ""
    try:
        print(f"{label}: {result['status']} {' '.join(detail.splitlines())}", flush=True)
    except (OSError, ValueError):
        # Discard any buffered output so Python's shutdown flush preserves the exit code.
        with suppress(AttributeError, OSError, ValueError), open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())


def gpu_form_failure(exc):
    return {"status": "failed", "reason": str(exc) or type(exc).__name__}


def finish_gpu_form_report(args, report, *, bundle=None, bundle_stem=None, exit_code=0):
    try:
        from gpu_form import clear_gpu_form, make_gpu_form

        out_dir = Path(report["output_dir"])
        if bundle is None and isinstance(report.get("bundle"), str):
            bundle = Path(report["bundle"])
        reason = gpu_form_skip_reason(args, report)
        if exit_code or reason or bundle is None:
            clear_gpu_form(out_dir, bundle.stem if bundle is not None else bundle_stem)
            result = {"status": "not_applicable", "reason": reason or (
                f"conversion exited {exit_code}" if exit_code else "no bundle from the text conversion")}
        else:
            result = make_gpu_form(bundle, out_dir)
    except (Exception, SystemExit) as exc:
        result = gpu_form_failure(exc)
    report["gpu_form"] = result
    try:
        write_report(report)
    except (Exception, SystemExit) as exc:
        report["gpu_form"] = gpu_form_failure(exc)
        with suppress(Exception, SystemExit):
            write_report(report)
    print_gpu_form(report["gpu_form"])


def write_fused_handoff(work, report, checkpoint, config, quantization_recipe, lock, *, plain_recipe_digest=None):
    """Pass the final bundle identity and its effective source and recipe to the parent."""
    checkpoint = Path(checkpoint).absolute()
    layers = config.get("num_hidden_layers")
    if type(layers) is not int or layers < 1 or not (checkpoint / "config.json").is_file():
        raise ValueError("expected a local Qwen3 checkpoint and a positive pinned layer count")
    recipe = {"id": report["recipe"], "value": quantization_recipe}
    locked = lock["recipe"] if lock else {}
    if picked := locked.get("picked_layers"):
        staged = work / FINER_RECIPE
        digest = write_private_finer_recipe(staged, picked)
        if digest != locked["quantization_recipe_sha256"]:
            raise ValueError("finer int8 recipe SHA-256 differs from the final lock")
        recipe.update(value=str(staged), sha256=digest)
    elif quantization_recipe.endswith(".json"):
        staged = work / Path(quantization_recipe).name
        shutil.copyfile(quantization_recipe, staged)
        digest = sha256_file(staged)
        expected = locked.get("quantization_recipe_sha256") if lock else plain_recipe_digest
        if not expected or digest != expected:
            raise ValueError("quantization recipe SHA-256 differs from or is missing for the plain export")
        recipe.update(value=str(staged), sha256=digest)
    else:
        recipe["sha256"] = locked.get("quantization_recipe_sha256") or recipe_sha256(quantization_recipe)
    write_json(work / "handoff.json", {
        "checkpoint": str(checkpoint), "model_type": config["model_type"], "layers": layers,
        "recipe": recipe, "plain_sha256": report["bundle_sha256"],
    })


def fused_gpu_form_result(args, report, work, *, exit_code=0):
    out_dir = None
    try:
        from gpu_form import FUSED_PY_ENV, clear_fused_gpu_form, make_fused_gpu_form

        out_dir = Path(report["output_dir"])
        bundle = Path(report["bundle"]) if isinstance(report.get("bundle"), str) else None
        reason = gpu_form_skip_reason(args, report)
        model_type = (report.get("decisions") or {}).get("model_type")
        python = os.environ.get(FUSED_PY_ENV)
        if reason or exit_code or bundle is None:
            result = {"status": "not_applicable", "reason": reason or (
                f"conversion exited {exit_code}" if exit_code else "no bundle from the text conversion")}
        elif model_type != "qwen3":
            result = {"status": "not_applicable", "reason": f"model_type {model_type!r} requires exact 'qwen3' for fused export"}
        elif not python:
            result = {"status": "skipped", "reason": f"{FUSED_PY_ENV} is unset"}
        else:
            if work is None:
                raise ValueError("could not create the private fused export handoff directory")
            path = work / "handoff.json"
            if not path.is_file():
                raise ValueError("plain conversion did not hand off a verified local checkpoint for fused export")
            handoff = json.loads(path.read_text())
            if error := handoff.get("error"):
                raise ValueError(error)
            if handoff["model_type"] != model_type or handoff["recipe"]["id"] != args.recipe:
                raise ValueError("fused export handoff does not match the conversion model type or recipe")
            result = make_fused_gpu_form(bundle, out_dir, report, handoff, python)
    except (Exception, SystemExit) as exc:
        result = gpu_form_failure(exc)
        if out_dir is not None:
            with suppress(Exception, SystemExit):
                clear_fused_gpu_form(out_dir)
    return result


def record_fused_gpu_form(report, out_dir, result):
    """Only the parent publishes the fused result, after its gate has decided."""
    report["output_dir"] = str(out_dir)
    report["gpu_form_fused"] = result
    try:
        write_report(report)
    except (Exception, SystemExit) as exc:
        report.pop("gpu_form_fused", None)
        if result["status"] == "made":
            with suppress(Exception, SystemExit):
                from gpu_form import clear_fused_gpu_form
                clear_fused_gpu_form(out_dir)
        with suppress(OSError, ValueError):
            retire_fused_report(out_dir)
        result = gpu_form_failure(exc)
    print_gpu_form(result, label="gpu_form_fused")


FINER_RECIPE = "recipe-0.1.json"


def lock_export_kwargs(options, picked):
    recorded = dict(options)
    if "jinja_chat_template_override" in recorded:
        recorded["jinja_chat_template_override"] = Path(recorded["jinja_chat_template_override"]).name
    recipe = recorded["quantization_recipe"]
    if recipe.endswith(".json"):
        path = Path(recipe)
        # Generated recipes travel with the lock, including for --out outside the checkout.
        recorded["quantization_recipe"] = (str(path.relative_to(REPO_ROOT))
                                           if not picked and path.is_relative_to(REPO_ROOT) else path.name)
    return recorded


def lock_finer_output(sources, out_dir):
    """Hold the same lock inode through publication, releasing it when the conversion exits."""
    import fcntl

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        handle = sources.enter_context((out_dir / ".finer-int8.lock").open("a"))
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(format_line("quantize", f"skipping finer int8: another conversion is using the directory {out_dir}",
                          "use a separate --out directory or retry later"), file=sys.stderr)
        sys.exit(1)
    except OSError as exc:
        print(format_line("quantize", f"cannot lock finer int8 output directory {out_dir}: {exc}",
                          "check the output directory and retry"), file=sys.stderr)
        sys.exit(3)


def write_private_finer_recipe(path, picked):
    """Regenerate from the picks. Public measurement files are never export inputs."""
    from int8_sensitivity import quantizer_recipe

    recipe = quantizer_recipe(picked, picked)
    data = (json.dumps(recipe, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def replay_finer_int8(path, report, out_dir):
    from int8_sensitivity import write_recipes
    record = json.loads(path.read_text())
    source, recipe = record["source"], record["recipe"]
    if (source["repo"], source["revision"], recipe["id"]) != (report["model"], report["revision"], "int8"):
        fail("finer int8 lock names a different source or recipe", stage="quantize")
    layers = recipe["picked_layers"]
    if not layers or list(layers) != recipe["picked"]:
        fail("finer int8 lock has inconsistent picked layers", stage="quantize")
    write_recipes(out_dir, dict(identity=report, layers=layers, budgets={"0.1": {"float_layers": list(layers)}}))
    return layers, recipe["quantization_recipe_sha256"]


def finer_text_export(task, config, snapshot, options):
    """The text lock also covers auto-detected multimodal exports."""
    if any(section.get(key) is not None for section in (config, config.get("text_config") or {})
           for key in ("vision_config", "audio_config")):
        return False
    if task is None:
        # An exporter wrapper can run the tasks without returning the plan.
        # Use the pinned exporter's resolver on the verified config in that case.
        try:
            from litert_torch.generative.export_hf.export import _resolve_plan
            task = _resolve_plan(str(snapshot), config_dict=config, overrides=options).task
        except Exception:
            return False
    return task == "text_generation"


def needs_finer_int8(args, report, lock):
    """Decide from this conversion's fields alone, before resolving any export plan."""
    gate = report.get("gate") or {}
    source = report.get("source_reference") or {}
    if (args.no_finer_int8 or getattr(args, "reference", None) or "finer_int8" in report
            or report["status"] != "converted_gate_failed" or args.recipe != "int8"
            or lock["task"] != "text" or lock["recipe"].get("id", args.recipe) != "int8"
            or lock["recipe"]["export_kwargs"]["quantization_recipe"] != RECIPES["int8"]
            or gate.get("of") != 8 or gate.get("passed") is not False
            or source.get("degenerate") is not False
            or source.get("score", -1) < gate.get("min_correct", args.min_correct)):
        return False
    check = report.get("check") or {}
    echo = check.get("source_echo") or {}
    return (bool(source.get("lost")) or gate.get("degenerate") is True
            or (check.get("pass") is False and echo.get("carries_word") is True
                and echo.get("degenerate") is False))


def finer_measurement_skip_reason(params, minutes, *, proc=Path("/proc")):
    """Scale the 24-layer Yi-Coder-1.5B-Chat run at the measurement's fixed eight threads."""
    scale = params / 1_480_000_000
    peak = 22_159_314_944 * scale
    seconds = 2_416 * scale
    limit = available_source_memory(proc, reclaim_inactive=False)
    source = "available memory"
    cap = os.environ.get("FINER_INT8_MAX_GIB")
    if cap is not None:
        try:
            capped = float(cap) * GIB
        except ValueError:
            pass
        else:
            if 0 <= capped < float("inf") and (limit is None or capped < limit):
                limit, source = capped, "FINER_INT8_MAX_GIB"
    memory = "unknown" if limit is None else f"{limit / GIB:.3f} GiB"
    print(f"finer int8: {params:,} parameters, estimated peak RSS {peak / GIB:.3f} GiB "
          f"(limit {memory}, {source}), estimated time {seconds:.1f} s (limit {minutes:g} min)", flush=True)
    if limit is None:
        return "memory limit unknown"
    if peak > limit:
        return f"estimated peak RSS {peak / GIB:.3f} GiB exceeds {source} ({memory})"
    if seconds > minutes * 60:
        return f"estimated time {seconds:.1f} s exceeds --finer-int8-minutes {minutes:g}"
    return None


def measure_finer_int8(args, report, snapshot, bundle):
    import resource
    from int8_picked import load_picked_layers
    out_dir = bundle.parent
    finer = report["finer_int8"]
    minutes = args.finer_int8_minutes
    print(f"finer int8: measuring CPU sensitivity (0.1 budget, {minutes:g} min limit)", flush=True)
    cmd = [sys.executable, str(REPO_ROOT / "scripts/int8_sensitivity.py"),
           args.model, report["revision"], str(snapshot), str(out_dir),
           "--stock", str(bundle), "--content", source_content_form(report)]
    start = time.monotonic()
    stderr = ""
    try:
        try:
            result = subprocess.run(cmd, timeout=minutes * 60, check=True, stderr=PIPE, text=True,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            stderr = result.stderr or ""
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr or ""
            raise
        finally:
            finer["seconds"] = round(time.monotonic() - start, 2)
            # CHILDREN survives a killed child but can include an earlier
            # source load. Prefer the child's own high-water mark when reported.
            rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            if match := re.search(r"(?m)^measurement_ru_maxrss=(\d+)$", stderr):
                rss = int(match[1])
            finer["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
            print(f"finer int8: peak RSS {finer['peak_rss_bytes'] / GIB:.3f} GiB", flush=True)
        picked = load_picked_layers(out_dir / FINER_RECIPE, args.model, report["revision"])
        if not picked:
            raise ValueError("no layers picked")
    except subprocess.TimeoutExpired:
        fail(f"finer int8 measurement timed out after {minutes:g} min", stage="quantize", code=1,
             hint="increase --finer-int8-minutes or use --no-finer-int8")
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip().splitlines()[-1] if exc.stderr and exc.stderr.strip() else f"exit {exc.returncode}"
        fail(f"finer int8 measurement failed: {detail}", stage="quantize")
    except (OSError, ValueError, KeyError) as exc:
        fail(f"finer int8 measurement failed: {exc}", stage="quantize")
    finer["picked"] = list(picked)
    return picked


def record_finer_failure(stock, retry, error):
    finer = retry["finer_int8"]
    summary = dict(tried=True, picked=finer["picked"], failure=error)
    if finer.get("lost_shared"):
        summary["lost_shared"] = finer["lost_shared"]
    if retry.get("gate") is not None:
        summary["gate"] = retry["gate"]
    stock["finer_int8"] = summary
    write_report(stock)


@contextmanager
def staged_finer_retry(report, stage, stock):
    """Keep all interim report writes private, including those from fail()."""
    from int8_picked import staged_outputs

    keys = ("status", "failure", "gate", "gate_seconds", "check", "chat_turns", "source_reference",
            "source_echo", "bundle_bytes", "bundle_sha256", "export_seconds")
    result = {k: report.pop(k) for k in keys if k in report}
    report["finer_int8"] = dict(tried=True, picked=[], stock_result=result)
    report.pop("lock", None)
    report.update(status="started", stage="quantize")
    try:
        with staged_outputs(stage):
            write_report(report)
            yield
    except (SystemExit, Exception) as exc:
        error = report.get("failure")
        if not error:
            error = failure(report.get("stage") or "generate", f"finer int8 rebuild: {exc}", **failure_fields())
            print(error["line"], file=sys.stderr)
        record_finer_failure(stock, report, error)
        sys.exit(exc.code if isinstance(exc, SystemExit) and exc.code else 3)


def check_finer_answers(finer, gate):
    """Report losses on shared answers without changing the gate's score threshold."""
    source = finer["stock_result"]["source_reference"]
    shared = [label for label in source["right"] if label not in source["lost"]]
    lost = finer["lost_shared"] = lost_answers(shared, gate)
    if lost:
        print("finer int8 rebuild lost answers correct in float32 and stock: " + ", ".join(lost),
              file=sys.stderr)
    if gate["degenerate"] or any(q.get("degenerate") for q in gate["questions"]):
        fail("finer int8 rebuild has a degenerate answer where float32 was clean", stage="generate", code=1)


def save_stock(path):
    saved = path.with_name(path.name + ".stock")
    saved.unlink(missing_ok=True)
    try:
        os.link(path, saved)
    except OSError:
        shutil.copyfile(path, saved)


def publish_finer_retry(report, candidate, gate, lock):
    """Publish only a passing rebuild. A partial publication is left for inspection."""
    bundle = Path(report["bundle"])
    public_gate = bundle.parent / gate.name
    public_lock = bundle.parent / lock.name
    public_report = bundle.parent / "convert_report.json"
    pending = candidate.parent / "publish.json"
    report["lock"] = str(public_lock)
    report["finer_int8"]["stock_bundle"] = bundle.name + ".stock"
    try:
        write_json(pending, report)
        save_stock(bundle)
        save_stock(public_lock)
    except Exception as exc:
        print(format_line("bundle", f"finer int8 publication preparation failed: {exc}",
                          "check the output directory and retry"), file=sys.stderr)
        sys.exit(3)

    files = ((candidate, bundle), (gate, public_gate), (lock, public_lock), (pending, public_report))
    try:
        for index, (staged, target) in enumerate(files):
            os.replace(staged, target)
    except Exception as exc:
        new = ", ".join(path.name for _, path in files[:index]) or "none"
        stock = ", ".join(path.name for _, path in files[index:])
        print(format_line("bundle", f"half-published finer int8 rebuild: replace of {target.name} failed: {exc}. "
                          f"New: {new}. Still stock: {stock}",
                          "inspect the public files and the .stock bundle and lock"), file=sys.stderr)
        sys.exit(3)


def finish_conversion(args, report, out_dir, bundle, lock, lock_path, *, recipe=None, allow_finer=False,
                      gate_backend=None, is_think=False, merged_dir=None, normalized_dir=None,
                      continuation_source=None, family_source=None):
    if args.no_gate:
        report.setdefault("chat_turns", skip_chat_turns("--no-gate"))
        report["status"] = "built"
        report["stage"] = None
        if family_source:
            write_family_lock(args, report, bundle, family_source)
        else:
            write_report(report)
        print(f"built (no gate): {bundle} ({report['bundle_bytes']:,} B)")
        sys.exit(0)

    # ---------------- exit gate ----------------
    from check_bundle import check as check_bundle, read_source_echo
    # The CLI uses the bundle's context. Only a stock lock records the cache length used by the export.
    echo_context = (lock or {}).get("recipe", {}).get("export_kwargs", {}).get("cache_length")
    plain_source = merged_dir is None and normalized_dir is None
    needs_gate_reference = False
    eight_questions_passed = False

    def measure_gate_reference(with_echo=None):
        nonlocal needs_gate_reference
        needs_gate_reference = False
        # The stock run checked this source file against the pinned model and revision.
        # Recompute only comparisons that depend on the new bundle's answers.
        cached = report.get("finer_int8", {}).get("stock_result", {}).get("source_reference")
        if cached and "right" in cached:
            source = report["source_reference"] = dict(cached)
            source.pop("comparison", None)
            if gate["degenerate"]:
                from verify_quality import compare_failures, reference_answers
                answers = reference_answers(source["file"])
                oks = {label: label in source["right"] for label in answers}
                source["comparison"] = compare_failures(answers, oks, gate["questions"])
        else:
            source = source_reference(args, report, out_dir, max_tokens, plain=plain_source, gate=gate,
                                      echo_context=with_echo)
        if source:
            source["lost"] = lost_answers(source["right"], gate)
        return source

    def source_echo(prompt):
        if not echo_context:
            return None
        form = source_content_form(report)
        match = dict(model=args.model, revision=report.get("revision"), context=echo_context, content_form=form)
        stock = report.get("finer_int8", {}).get("stock_result", {})
        for key in ("source_reference", "source_echo"):
            if path := (stock.get(key) or {}).get("file"):
                answer = read_source_echo(path, prompt, **match)
                if answer is not None:
                    return answer
        if needs_gate_reference:
            source = measure_gate_reference(with_echo=echo_context)
            answer = read_source_echo(source["file"], prompt, **match) if source else None
            if answer is not None or "finer_int8" not in report:
                return answer
        if args.reference:
            answer = read_source_echo(args.reference, prompt, **match)
            if answer is not None:
                return answer
        if reason := source_run_skip_reason(args, report, plain_source):
            report["source_echo"] = {"skipped": reason}
            if not args.reference:
                report.setdefault("source_reference", {"skipped": reason})
            return None
        path, proc = run_reference(args, report, out_dir, "source_echo", ["--echo-only", str(echo_context)],
                                   "the echo prompt")
        report["source_echo"] = {"file": str(path), "exit": proc.returncode}
        # A newly eligible echo is diagnostic. It cannot turn a previously failing echo into a pass.
        if params > SOURCE_REFERENCE_UNCONDITIONAL_PARAMS:
            return None
        return read_source_echo(path, prompt, **match) if proc.returncode == 0 else None

    cli = resolve_litert_lm_cli()
    retrofit = getattr(args, "gpu_form", "off") == "retrofit" and not os.environ.get(CAPPED_CHILD_ENV)
    if retrofit:
        gate = None
    gate_json = (bundle.parent if "finer_int8" in report else out_dir) / "gate.json"
    gate_json.unlink(missing_ok=True)  # a gate that ends without writing it must not be read as an earlier run's
    t0 = time.time()
    proc = gate_seconds = None
    continuation = continuation_source is not None and not (args.smoke or args.gate_script)
    decisions = report.get("decisions") or {}
    params = decisions.get("params")
    # A recipe-selected continuation reference supplies the rows without loading the source model.
    measured_reference = decisions.get("reference")
    if args.smoke:
        report["stage"] = "engine-load"
        result = check_bundle(bundle, source_echo=source_echo)
        report["gate"] = {"smoke": result}
        passed = result["pass"]
    elif args.gate_script:
        print(f"exit gate: task gate {args.gate_script}"
              + (f" --backend {gate_backend}" if gate_backend else ""))
        gate_cmd = [sys.executable, args.gate_script, str(bundle),
                    "--backend", gate_backend or "cpu", "--out", str(gate_json)]
        if cli:
            gate_cmd += ["--litert-lm", cli]
        proc = subprocess.run(gate_cmd, text=True)
        gate = json.loads(gate_json.read_text()) if gate_json.exists() else None
        report["gate"] = {"script": args.gate_script, "passed": proc.returncode == 0}
        if gate:
            report["gate"].update({k: gate[k] for k in ("match_hf", "n") if k in gate})
        passed = proc.returncode == 0
    elif continuation and not measured_reference and (reason := source_load_skip_reason(params)):
        reason = f"continuation source size limit: {reason}"
        passed = False
        report["gate"] = {"kind": "continuation", "passed": False, "skipped": reason}
        report["source_reference"] = {"skipped": reason}
    elif continuation:
        report["stage"] = "generate"
        write_report(report)
        own_gate = out_dir / f".gate.{uuid.uuid4().hex[:12]}.json"
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "verify_continuation.py"), str(bundle),
               str(continuation_source), "--revision", report["revision"], "--json", str(own_gate)]
        if report["decisions"].get("remote_recipe") and args.reference:
            # remote code is not loaded here: the recipe's continuations measured from the author's code
            cmd += ["--reference", str(Path(args.reference).resolve())]
        print("exit gate: raw-text continuations against the float32 source (CPU, greedy)", flush=True)
        try:
            proc = hub_retry.run_child(cmd)
            hub_retry.check_child(proc)
        except hub_retry.HubRateLimit:
            own_gate.unlink(missing_ok=True)
            raise
        gate = json.loads(own_gate.read_text()) if own_gate.is_file() else {}
        passed = proc.returncode == 0 and gate.get("passed") is True
        report["gate"] = {k: v for k, v in gate.items() if k != "prompts"}
        report["gate"].update(kind="continuation", passed=passed)
        if "unreadable" in (gate.get("source_paragraph") or {}):  # a faithful copy of a source that writes nonsense still passes the check
            report["source_unreadable"] = gate["source_paragraph"]["unreadable"]
        if not gate:
            reason = f"continuation verifier did not finish (exit {proc.returncode})"
            report["source_reference"] = {"skipped": reason}
        if own_gate.is_file():
            own_gate.replace(gate_json)
    else:
        max_tokens = 3200 if is_think else 512
        # the verifier writes this run's own file, read before it becomes gate.json: another run with the same
        # output directory cannot put its answers in this run's result
        own_gate = gate_json.parent / f".gate.{uuid.uuid4().hex[:12]}.json"
        gate_cmd = [sys.executable, str(VERIFY), str(bundle),
                    "--max-tokens", str(max_tokens), "--min-correct", str(args.min_correct),
                    "--json", str(own_gate)]
        if "finer_int8" in report:
            gate_cmd += ["--name", out_dir.name]
        if args.reference:
            gate_cmd += ["--reference", str(Path(args.reference).resolve())]
        env = None
        use_mac_verifier = (bool(recipe) and sys.platform == "darwin"
                            and DEFAULT_VERIFIER.is_file() and os.access(DEFAULT_VERIFIER, os.X_OK))
        if use_mac_verifier:
            if gate_backend:
                gate_cmd += ["--backend", gate_backend]
        else:
            gate_cmd += ["--verifier", str(CLI_VERIFIER), "--backend", gate_backend or "cpu"]
            env = dict(os.environ, LITERT_LM_CLI=cli or "")
        print("exit gate: " + " ".join(gate_cmd[1:]))
        proc = subprocess.run(gate_cmd, text=True, env=env)
        gate = json.loads(own_gate.read_text()) if proc.returncode != 127 and own_gate.exists() else None
        gate_seconds = round(time.time() - t0)
        passed = proc.returncode == 0
        if gate and hold_to_source_answers(own_gate, gate) and passed:  # before it is published as gate.json
            passed = False  # a source run's reference holds each answer it gives, not only as many
            print(f"   convert.py: the count passes, but the bundle is wrong on {', '.join(gate['lost'])}, which "
                  f"the source model answers right: FAIL")
        if "image_gate" in report:
            image = report["image_gate"]
            combined = dict(gate or {}, text_passed=bool(gate and passed and gate["passed"]),
                            image=image)
            combined["passed"] = combined["text_passed"] and image["passed"]
            write_json(own_gate, combined)
        if "finer_int8" in report:
            if not gate:
                fail(f"finer int8 rebuild: verifier produced no gate (exit {proc.returncode})",
                     stage="generate", code=1)
            report["gate"] = gate_summary(gate, use_mac_verifier, gate_backend)  # kept if the check below exits
            check_finer_answers(report["finer_int8"], gate)
            passed = passed and gate["passed"] is True and gate["of"] == 8
            gate["model"] = report["bundle"]
            write_json(own_gate, gate)
        if own_gate.exists():
            own_gate.replace(gate_json)
        report["gate"] = gate_summary(gate, use_mac_verifier, gate_backend)
        # If the echo also needs a comparison, ask it during the same float32 load.
        needs_gate_reference = not passed and gate and not args.reference
        if not passed and not gate:
            reason = f"the 8-question verifier produced no result (exit {proc.returncode})"
            report["source_reference"] = {"skipped": reason}
        eight_questions_passed = bool(passed and gate and gate["of"] == 8
                                      and gate["passed"] and not gate["degenerate"])
        report["stage"], report["gate_seconds"] = "generate", gate_seconds  # the source run has its own seconds
        write_report(report)  # a --max-minutes kill in the one-prompt check keeps this gate's result and stage
    report["gate_seconds"] = gate_seconds if gate_seconds is not None else round(time.time() - t0)

    # ---------------- check (the pinned CLI loads it and the user's text reaches the model) ----------------
    startup_failed = not continuation and proc is not None and proc.returncode == 127
    if startup_failed or (continuation and proc is None):
        report["check"] = None
    elif continuation:
        # The same eight prefills prove the engine loads and sees the input. An echo instruction
        # would make instruction following a second exit gate on a pretrained checkpoint.
        checked = {"kind": "continuation", "backend": "cpu", "seconds": report["gate_seconds"], "pass": passed}
        report["check"] = checked
        if lock is not None:
            lock["check"] = checked
    else:
        checked = report["gate"]["smoke"] if args.smoke else check_bundle(
            bundle, source_echo=source_echo, gate_passed=eight_questions_passed)
        report["check"] = {k: checked[k] for k in ("engine", "backend", "seconds", "answer_head", "pass",
                                                   "arithmetic")}
        if "source_echo" in checked:
            report["check"]["source_echo"] = checked["source_echo"]
            report["check"]["echo_replies"] = checked["echo_replies"]
        if lock is not None:
            lock["check"] = {k: checked[k] for k in ("engine", "backend", "prompt", "answer_head",
                                                     "pass", "seconds", "arithmetic")}
            if "source_echo" in checked:
                lock["check"]["source_echo"] = checked["source_echo"]

    if "chat_turns" not in report:
        task = decisions.get("task") or (lock or {}).get("task") or getattr(args, "task", None) or "text"
        if task != "text":
            report["chat_turns"] = skip_chat_turns(f"task {task} does not use the text chat check")
        elif args.smoke:
            report["chat_turns"] = skip_chat_turns("--smoke")
        elif not passed or report.get("image_gate", {}).get("passed") is False:
            report["chat_turns"] = skip_chat_turns("an earlier gate failed")
        elif not checked["pass"]:
            report["chat_turns"] = skip_chat_turns("the echo check failed")
        else:
            report["stage"] = "generate"
            write_report(report)
            report["chat_turns"] = check_chat_turns(bundle, errors_only=continuation)
            if report["chat_turns"].get("skipped"):
                print(f"three-turn chat: not completed: {report['chat_turns']['skipped']}")
    chat = report["chat_turns"]
    chat_failed = chat["passed"] is False
    gate_field = {"gate": {"file": gate_json.name, "sha256": sha256_file(gate_json)}} if gate_json.is_file() else {}
    if lock is not None and (report["check"] is not None or gate_field):
        lock.update(gate_field)
        write_lock(lock_path, lock)

    if needs_gate_reference:
        measure_gate_reference()

    if args.smoke:
        report["status"] = "smoke_pass" if passed else "smoke_failed"
    elif not passed or not report.get("image_gate", {}).get("passed", True):
        report["status"] = "converted_gate_failed"
    elif not checked["pass"] or chat_failed:
        report["status"] = "converted_check_failed"
    else:
        report["status"] = "converted_pass"
    report["stage"] = None
    image_failed = report.get("image_gate", {}).get("passed") is False
    if startup_failed:
        report["failure"] = failure(
            "generate", "the 8-question check could not start its verifier or the litert-lm command (exit 127)",
            hint="restore the pinned litert-lm command in the conversion environment and rerun the gate",
            **failure_fields())
    elif args.smoke or (passed and not checked["pass"]):
        report["failure"] = checked.get("failure") and {**checked["failure"], **failure_fields()}
    elif passed and chat_failed:
        what, hint = chat_turn_failure(chat)
        report["failure"] = {"stage": "generate", "what": what, "op": None, "hint": hint,
                             "line": format_line("generate", what, hint), **failure_fields()}
    elif not passed:
        g = report["gate"] or {}
        source = report.get("source_reference") or {}
        what = gate_failure_what(g, args.min_correct, source,
                                 proc.returncode if proc else "?", args.gate_script)
        failed = failure("generate", what, **failure_fields())
        if ("score" in source and source["score"] < g.get("min_correct", args.min_correct)
                and not source["degenerate"]):
            if source.get("lost"):
                failed["hint"] += ". The source model itself is below the bar in float32"
            elif source.get("lost") == [] and not g.get("degenerate") and checked and checked["pass"]:
                failed["hint"] = ("the source model itself is below the bar in float32 and the file keeps every "
                                  "answer it gets right: not a conversion fault")
            failed["line"] = format_line(failed["stage"], failed["what"], failed["hint"])
        report["failure"] = failed
    if image_failed:
        prior = report.get("failure")
        hint = "see image_gate in convert_report.json"
        if prior:  # keep the earlier failure's stage and hint, name both checks
            report["failure"] = failure(prior["stage"], f"{prior['what']}, image check failed",
                                        hint=f"{prior['hint']}; {hint}" if prior.get("hint") else hint,
                                        **failure_fields())
        else:
            report["failure"] = failure("generate", "image check failed", hint=hint, **failure_fields())
    if report.get("failure") and (reason := (report.get("source_reference") or {}).get("skipped")):
        failed = report["failure"]
        if comparison_missing(args, report, failed["what"]):
            failed["what"] += f"; no comparison with the source model: {reason}"
        failed["line"] = format_line(failed["stage"], failed["what"], failed["hint"])
    digest = report["bundle_sha256"] = sha256_file(bundle)
    if "finer_int8" in report:
        if report["status"] != "converted_pass":
            failed = report.get("failure") or failure("generate", "echo check failed", **failure_fields())
            failed["what"] = "finer int8 rebuild: " + failed["what"]
            failed["line"] = format_line(failed["stage"], failed["what"], failed["hint"])
            report["failure"] = failed
            print(failed["line"], file=sys.stderr)
            sys.exit(1)
        return  # The caller publishes all four files together.
    tmp = None
    lock_note = ""
    if lock is None and report["status"] == "converted_pass":
        if lock_path is None:
            model = Path(report["model"])
            name = model.resolve().name if in_gemma4_env() else model.name
            lock_path = out_dir / f"{name}.lock.json"
        if os.path.lexists(lock_path):
            lock_note = f"; existing lock at {lock_path}, no identity written"
        else:
            tmp = out_dir / f".{lock_path.name}.{uuid.uuid4().hex}"
            report["lock"] = str(lock_path)
    new_lock = None
    try:
        if family_source and report["status"] in ("converted_pass", "smoke_pass"):
            new_lock = write_family_lock(args, report, bundle, family_source)
        else:
            write_report(report)
        print(f"{report['status']}: {bundle} ({report['bundle_bytes']:,} B); "
              f"report: {out_dir / 'convert_report.json'}{lock_note}", flush=True)
        if report.get("failure"):
            print(report["failure"]["line"], file=sys.stderr)
        if tmp is not None:
            write_lock(tmp, {
                "kind": "identity-only",
                "source": {"repo": report["model"], "revision": report["revision"]},
                "converter": converter_info(),
                "bundle": {"file": bundle.name, "size": bundle.stat().st_size, "sha256": digest},
                **gate_field,
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            })
            tmp.replace(lock_path)
    except BaseException:
        if new_lock:
            new_lock.unlink(missing_ok=True)
            report.pop("lock", None)
        if tmp is not None:
            lock_path.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            report.pop("lock", None)
        raise
    if allow_finer and report["status"] == "converted_gate_failed" and args.recipe == "int8" and not args.no_finer_int8:
        return
    code = 0 if report["status"] in ("converted_pass", "smoke_pass") else 1
    if retrofit:
        finish_gpu_form_report(args, report, bundle=bundle, exit_code=code)
    sys.exit(code)


def prepare_template(report, export_src, out_dir):
    """Prove the template the export would embed (the tokenizer's chat_template, its
    "default" one for a set of named templates) renders on the runtime as transformers
    renders it (scripts/chat_template_dual.py), with the edits that needs (.get ->
    indexing, the dual form), and write the edited template for the export's
    jinja_chat_template_override (always for a named set, which the export would
    otherwise read whole). Returns (lock record, path or None); a template that cannot
    be proven, or a named set with no default, stops the run before the export (no
    bundle)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(export_src))
    tmpl, named = single_template(tok.chat_template)
    if named is not None and tmpl is None:
        # a set of named templates without a "default" one: the builder would stop at packaging, an hour in
        report["decisions"]["template"] = {"form": "named", "names": named}
        fail(f"the tokenizer holds named chat templates {named} and no 'default' one; the export embeds a single "
             "template (litert-torch's builder stops at packaging on the set)", stage="template")
    if tmpl is None:
        # Only a missing or blank template counts as absent.
        raw = tok.chat_template
        absent = raw is None or (isinstance(raw, str) and not raw.strip())
        report["decisions"]["template"] = {"form": "none", **({"absent": True} if absent else {})}
        return {"form": "none", "reason": "the tokenizer has no single string chat template"}, None
    report["stage"] = "template"
    # The engine supplies a kept metadata BOS outside the Jinja render.
    start_token = ""
    if tok.bos_token:
        try:
            counts = start_token_counts(tmpl, tok.bos_token)
            if counts and counts[0] == counts[1]:
                start_token = tok.bos_token
        except Exception:  # the post-export guard also leaves an unrenderable probe unverified
            pass
    proof, final = prove(tmpl, tokenizer=tok, start_token=start_token)
    record = {k: proof.get(k) for k in ("form", "edits", "original_sha256", "final_sha256", "classes",
                                        "basis", "cases", "oracle", "macro", "macro_sha256", "fields", "history")}
    report["decisions"]["template"] = {k: record[k] for k in ("form", "edits", "classes", "basis", "history")}
    if proof.get("fields"):
        report["decisions"]["template"]["fields"] = proof["fields"]
        print(f"chat template: transformers' render needs {sorted(proof['fields'])}, which the runtime does not "
              "send and renders empty; compared with transformers' render with each set to \"\" on every message")
    if not proof["pass"]:
        fail(f"content read left unwrapped: {proof['unwrapped']}" if proof.get("unwrapped")
             else proof["reason"], stage="template")
    if named is not None:
        # the export reads tokenizer.chat_template (the whole set) unless it gets the override: always write it
        record["named"] = {"names": named, "embedded": "default"}
        report["decisions"]["template"]["named"] = record["named"]
        print(f"chat template: named templates {named}; the 'default' one goes into the bundle")
    if final == tmpl and named is None:
        print(f"chat template: unchanged (the runtime renders it as transformers does; basis "
              f"{proof['basis']})")
        return record, None
    path = out_dir / "chat_template.bundle.jinja"
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(final)
    comparison = ("c3 keeps the assistant think block" if record["history"].get("kept_think_block")
                  else "the edited template renders transformers' prompt byte for byte")
    print(f"chat template: {record['form']} ({record['edits']}; the original on the runtime: "
          f"{proof['classes']}; {comparison}, "
          f"basis {proof['basis']}) -> {path.name}")
    return record, path


def runtime_error_line(err, code):
    """The line that says why the runtime process failed. The last stderr line is often a LiteRT INFO line printed
    while the engine is torn down (Phi-tiny-MoE 2026-12-09: "INFO: [accelerator_registry.cc:43] DestroyAccelerator"
    after "engine.cc:854] Failed to create engine: INTERNAL: piece must not be empty."). An absl error line
    (E<digits> ... ]) wins, then the last line that names an error, then the last line."""
    for line in reversed(err):
        m = re.match(r"E\d{4} [\d:.]+\s+\d+ \S+\] (.+)", line.strip())
        if m:
            return m.group(1)
    for line in reversed(err):
        s = line.strip()
        if not s.startswith(("INFO", "WARNING", "I0000", "W0000")) and re.search(r"Error|Failed|INTERNAL", s):
            return s
    return err[-1] if err else f"exit {code}"


def read_runtime_renders(bundle, vlm_image=None):
    """Load the packed bundle in a separate CPU process and return its engine renders."""
    cmd = [sys.executable, str(REPO_ROOT / "scripts/chat_template_dual.py"), "--runtime-render", str(bundle)]
    if vlm_image:
        cmd += ["--vlm-image", str(vlm_image)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=CHAT_TURN_TIMEOUT if vlm_image else None)
    except subprocess.TimeoutExpired:
        fail(f"packed image bundle checks timed out after {CHAT_TURN_TIMEOUT} seconds", stage="engine-load")
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        fail("runtime render failed: " + runtime_error_line(err, proc.returncode),
             stage="engine-load", context=proc.stderr[-4000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def check_runtime_template(report, bundle, export_src, record):
    """The prompt the runtime builds is the prompt the proof compared with:
    litert-lm's Conversation.render_message_to_string (scripts/chat_template_dual.py
    --runtime-render, its own process) against transformers' apply_chat_template
    of the model's own template on c1-c3 — with string content, or with parts for
    a case whose basis is parts (a template with its own list branch) — the
    bundle's start token in front when it keeps one, whole or as the increment
    after the history. Anything else stops the run."""
    import jinja2
    from transformers import AutoTokenizer
    from chat_template_dual import ANS, RUNTIME_CASES, THINK_BLOCK, cases, reference_messages
    tok = AutoTokenizer.from_pretrained(str(export_src))
    before = datetime.datetime.now(datetime.timezone.utc)
    got = read_runtime_renders(bundle)
    after = datetime.datetime.now(datetime.timezone.utc)
    # The engine may read the UTC or the local clock, and a run can span midnight on either.
    clocks = [{}]
    if "strftime_now" in (single_template(tok.chat_template)[0] or ""):
        days = {t.date(): t for now in (before, after) for t in (now, now.astimezone())}
        clocks = [{"strftime_now": t.strftime} for t in days.values()]
    start = tok.bos_token if report["decisions"].get("start_token") == "kept_matches_reference" else ""
    edits = record.get("edits") or {}
    block = (record.get("history") or {}).get("kept_think_block")
    result = {}
    for name, turns, _ in cases(""):
        if name not in RUNTIME_CASES:
            continue
        form = record["basis"].get(name, "string")
        msgs = reference_messages(turns, form, record.get("fields"), edits.get("from_value"))
        for clock in clocks:
            full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **clock)
            expected = {full: form}
            if name == "c3" and block and THINK_BLOCK.fullmatch(block) and full.count(ANS) == 1:
                expected = {full.replace(ANS, block + ANS): form + " with kept think block"}
            if got[name] and start + got[name] in expected:
                result[name] = expected[start + got[name]]
                break
            # Some templates reject a history without a user. Only the whole match counts then.
            if len(msgs) < 2 or not got[name]:
                continue
            try:
                hist = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=False, **clock)
            except jinja2.exceptions.TemplateError as e:
                print(f"chat template: {name}: the history alone does not render ({e}); whole match only")
                continue
            if hist and hist + got[name] in expected:
                result[name] = expected[hist + got[name]] + " increment"
                break
        else:
            fail(f"the runtime's prompt for {name} is not what transformers renders ({form} "
                 f"basis): {got[name][:120]!r}", stage="template")
    literal_tokens = [name for name in ("eos", "bos") if edits.get(f"{name}_literal")]
    if literal_tokens or report["decisions"].get("tokenizer_bundle"):
        # the eos string is now text in the prompt, or the bundle carries tokenizer.json in place of tokenizer.model:
        # the runtime's tokenizer must read each prompt as transformers does (the eos and chat tokens as their ids,
        # not as pieces), or the same text is a different prompt
        what = "+".join(literal_tokens) + " literal" if literal_tokens else "tokenizer.json bundle"
        ids = got.get("_ids") or {}
        names = list(result)
        for kind in literal_tokens:
            token = getattr(tok, f"{kind}_token")
            if not any(token and token in got[name] for name in names):
                fail(f"{kind} literal: no runtime prompt of {', '.join(names)} carries {token!r}, "
                     "so its token was not checked", stage="template")
        for name in names:
            want = tok(got[name], add_special_tokens=False)["input_ids"]
            if ids.get(name) != want:
                fail(f"{what}: the runtime tokenizes the {name} prompt to other ids than transformers "
                     f"(runtime {str(ids.get(name))[:80]}, transformers {str(want)[:80]})", stage="template")
        if literal_tokens:
            result.update({f"{kind}_literal_ids": "equal" for kind in literal_tokens})
        else:
            result["prompt_ids"] = "equal"
    report["decisions"]["template_runtime"] = result
    print(f"chat template: verified the runtime prompts against transformers ({result})")
    return result


def recipe_sha256(recipe):
    """sha256 of the quantization recipe the export resolves: the file's bytes
    for a .json recipe, else the canonical JSON of litert_quantizer's named
    recipe (the export calls recipe_lib.<name>())."""
    if recipe.endswith(".json"):
        return sha256_file(recipe)
    from quant_recipes import named_recipe_sha256
    return named_recipe_sha256(recipe)


def host_info():
    import platform
    return {"platform": platform.platform(), "machine": platform.machine()}


def write_family_lock(args, report, bundle, source):
    """Publish the replayable lock after this route has finished writing the bundle."""
    decisions = report["decisions"]
    recipe = {"id": args.recipe}
    script = decisions.get("recipe") or decisions.get("route")
    if script:
        recipe["export"] = script
    converter = converter_info()
    if PACKAGE:
        converter["repo_commit"] = (REPO_ROOT / "CONVERTER_COMMIT").read_text().strip()
    if not converter["repo_commit"]:
        raise ValueError("cannot identify the converter commit for the build lock")
    lock = {
        "lock_version": LOCK_VERSION, "kind": "family-build", "task": "text",
        "command": lock_command(source["repo"], source["revision"], "text", args.recipe,
                                granite_topk=decisions.get("granite_topk")),
        "source": source, "recipe": recipe, "converter": converter,
        "toolchain": toolchain_info(), "bundle": bundle_identity(bundle, sha256=report.get("bundle_sha256")),
    }
    # A checked pass reserves the model name for its identity-only file.
    # Keep it (and any unrelated pre-existing lock) byte for byte.
    path = bundle.parent / (Path(source["repo"]).name + ".lock.json")
    if report["status"] == "converted_pass" or os.path.lexists(path):
        path = bundle.with_suffix(".lock.json")
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        write_lock(tmp, lock)
        report["lock"] = str(path)
        report["decisions"]["lock"] = True
        write_report(report)
        os.link(tmp, path)
    except BaseException:
        report.pop("lock", None)
        raise
    finally:
        tmp.unlink(missing_ok=True)
    return path


def retire_report_identities(report, *, keep_build_locks=False):
    """Retire locks published with the previous family report, including after a timeout."""
    for path in Path(report["output_dir"]).glob("*.lock.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        previous_build = (not keep_build_locks and record.get("kind") == "family-build"
                          and isinstance(record.get("source"), dict)
                          and isinstance(record.get("recipe"), dict)
                          and record["source"].get("repo") in (report["model"], str(Path(report["model"]).resolve()))
                          and record["recipe"].get("id") == report.get("recipe"))
        if record.get("kind") == "identity-only" or previous_build:
            path.unlink()
            if report.get("lock") == str(path):
                del report["lock"]


def lock_command(model, revision, task, recipe, *, granite_topk=None, cache=None):
    args = [*COMMAND.split(), model, "--revision", revision, "--task", task, "--recipe", recipe]
    if granite_topk is not None:
        args += ["--granite-topk", granite_topk]
    if cache is not None and cache != CACHE_DEFAULT:
        args += ["--cache", str(cache)]
    return shlex.join(args)


CACHE_DEFAULT, CACHE_MIN, CACHE_MAX = vlm_route.CACHE_DEFAULT, 1024, 262144


def cache_length(text):
    """argparse type of --cache: a power of two from CACHE_MIN to CACHE_MAX."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if not CACHE_MIN <= value <= CACHE_MAX or value & (value - 1):
        raise argparse.ArgumentTypeError(f"{value} is not a power of two from {CACHE_MIN} to {CACHE_MAX}")
    return value


def write_lock(path, lock):
    Path(path).write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    # The export orders sets of strings by their hash (litert-torch 0.9.4
    # build_llm_metadata iterates `expanded_stop_tokens = set()` into
    # LlmMetadata.stop_tokens), and Python randomizes string hashes per
    # process: two runs wrote the same stop tokens in two orders (2026-10-19,
    # Qwen3-1.7B, LlmMetadata 4,449 B both times, every other section equal).
    # Rerun under a fixed seed before anything else happens.
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        os.execve(sys.executable, [sys.executable, *sys.argv],
                  dict(os.environ, PYTHONHASHSEED=HASH_SEED))
    with ExitStack() as gpu_forms:
        try:
            main(gpu_forms=gpu_forms)
        except Exception as e:  # noqa: BLE001 — anything not already a FAIL line becomes one
            import traceback
            tb = traceback.format_exc()
            sys.stderr.write(tb)
            fail(f"{type(e).__name__}: {e}", stage=(_REPORT or {}).get("stage") or "fetch",
                 context=tb)
