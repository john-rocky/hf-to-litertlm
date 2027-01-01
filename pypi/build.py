#!/usr/bin/env python3
"""Build the hf-to-litertlm wheel and sdist into pypi/dist/.

    python3 pypi/build.py

The package is a launcher (hf_to_litertlm/cli.py) plus hf_to_litertlm/payload.zip: the files in
PAYLOAD, read from this checkout's HEAD, and MANIFEST.json (each file's sha256 and the commit).
The launcher unpacks them and runs scripts/convert.py with `uv run --frozen`, so PAYLOAD must hold
every file the one-command path opens. A package or payload file with uncommitted changes stops the
build: the wheel is always a commit of this repo.
"""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                          check=True).stdout


PAYLOAD = [
    ".python-version", "pyproject.toml", "uv.lock", "LICENSE",
    "scripts/convert.py", "scripts/source_files.py", "scripts/verify_lock.py", "scripts/curated_build.py", "scripts/check_bundle.py",
    "scripts/verify_quality.py", "scripts/litert_lm_cli_verifier.py", "scripts/verify_continuation.py", "scripts/source_text.py",
    "scripts/chat_template_dual.py", "scripts/chat_turns.py", "scripts/failure_line.py", "scripts/failure_hints.json",
    "scripts/hub_retry.py",
    "scripts/int8_picked.py", "scripts/int8_sensitivity.py", "scripts/int8_prompts.py", "scripts/install_bundle.py",
    "scripts/gpu_form.py",
    "scripts/chronos3_route.py", "chronos3_work/export.py", "chronos3_work/check.py", "chronos3_work/forecast.py",
    "chronos3_work/fixtures/reference.py", "chronos3_work/fixtures/series.csv", "tools/gpu_graph/fc_int8.py",
    "scripts/mrt3_route.py", "docs/mrt3.md", "docs/mrt2.md",
    "mrt2_work/source-sha256.json", "mrt2_work/mrt2_small-float16.json", "mrt2_work/mrt2_base-float16.json", "mrt2_work/ATTRIBUTION.md", "mrt3_work/variants.py",
    *("mrt3_work/" + name for name in (
        "generator_check.py", "generator-float16.json", "generator_int8.py", "generator_lower.py", "generator_reference.py", "generator_source.py", "generator_trace.py",
        "build.py", "check.py", "codec_source.py", "host.py", "interface.py", "inspect_graphs.py", "limits.py",
        "lower.py", "quantizer.py", "reference.py", "source_inputs.py", "trace.py", "source-sha256.json",
        "ATTRIBUTION.md", "LICENSE", "source/pyproject.toml", "source/uv.lock", "fixtures/sources.json",
        "phone/once.cc", "phone/ordinals.py", "phone/build_phone.py", "phone/compare.py", "phone/compare_rollout.py",
        "phone/run-pixel.sh", "phone/RUN.md", "phone/fixtures/libri1/rollout.json", "phone/fixtures/vibeace/rollout.json")),
    *("mrt3_work/phone/paged/" + name for name in (
        "build.sh", "bench_common.h", "cache_file.h", "weight_pages.h", "lrt_path.cc", "once.cc", "LICENSE-MIT")),
    *(f"mrt3_work/fixtures/{clip}.wav" for clip in ("libri1", "vibeace", "nutcracker", "humpback")),
    "scripts/sam3_route.py", "scripts/check_gpu_graph.py", "docs/sam3.md",
    *("sam3_work/" + f for f in ("contract.py", "segment.py", "reference.py", "check.py", "backbone.py",
                                "heads.py", "flatbuffer.py", "quantize.py", "source-sha256.json")),
    *(f"sam3_work/fixtures/{name}.png" for name in ("chelsea", "camera", "coffee", "horse")),
    "scripts/mirage_route.py", "docs/mirage.md", "unlimitedocr2_work/lev_fast.py",
    *("mirage_work/" + name for name in ("graph.py", "vision.py", "decoder.py", "export.py", "run.py",
                                         "check.py", "reference_cpu.py", "reference.json", "ATTRIBUTION.md",
                                         "phone.cc", "prepare.py", "build_android.sh", "gpu_probe.py")),
    *(f"mirage_work/fixtures/{name}.png" for name in ("receipt", "page_en", "title_en_p448", "para_en_photo")),
    "scripts/needle3_route.py", "scripts/needle3_writer.py", "needle3_work/cases.json",
    "nemoparse_work/graph.h", "scripts/nemoparse_route.py", "docs/nemoparse.md",
    *("nemoparse_work/" + name for name in ("graph.py", "vision.py", "decoder.py", "export.py", "run.py",
                                            "check.py", "page.py", "phone.cc", "build_android.sh", "reference.json", "ATTRIBUTION.md")),
    "scripts/mmembed_route.py", "scripts/mmembed_writer.py", "docs/mmembed.md",
    "embedding_engine_work/gate_embedding_engine.py",
    *("mmembed_work/" + f for f in ("source.json", "assets.json", "texts.txt", "reference.py", "check.py", "host.py", "webgpu.py")),
    "scripts/segmentation_route.py", "docs/segmentation-route.md", "irodori_tts_work/graph_tools.py",
    "scripts/diarization_route.py", "docs/diarization.md",
    *("diarization_work/" + name for name in (
        "ATTRIBUTION.md", "audio.py", "check.py", "checkpoint.py", "decision.py", "export.py",
        "run.py", "score.py", "source.py", "reference/original.py", "reference/pyproject.toml",
        "reference/uv.lock", "phone.py", "phone_check.sh", "build_android.sh", "phone.cc",
        "segment.h", "audio/pins.json")),
    *(f"diarization_work/audio/{clip}.{ext}" for clip in ("brief", "single", "pauses", "overlap", "bilingual")
      for ext in ("wav", "rttm")),
    *("ben3_work/" + name for name in ("export.py", "check.py", "quantize.py", "gpu_graph.py")),
    *(f"ben3_work/fixtures/{name}" for name in ("astronaut.png", "camera.png", "chelsea.png",
        "clock_motion.png", "coffee.png", "cola.jpg", "glass.jpg", "rocket.jpg", "SOURCES.md")),
    "scripts/voxcpm2_route.py", "docs/voxcpm2.md",
    *("tts/voxcpm2/" + f for f in ("sources.json", "pyproject.toml", "uv.lock", "reference.py", "graph.py",
                                   "export.py", "vae.py", "expand_int4.py", "speak.py", "compare.py", "score.py", "phone.cc", "build.sh")),
    "scripts/chotu_route.py", "docs/chotu-tts.md",
    *("chotu_tts_work/" + f for f in (
        "pyproject.toml", "uv.lock", "sentences.json", "export.py", "patterns.py", "gate.py",
        "score.py", "metrics.py", "stream.py", "phone.py", "phone_check.sh", "phone/build.sh", "phone/stream.cc")),
    "scripts/caramel_route.py", "docs/caramel-tts.md",
    *("caramel_tts_work/" + f for f in (
        "sources.json", "structure.json", "pyproject.toml", "uv.lock", "sentences.json", "LICENSE", "NOTICE",
        "export.py", "caramel_litert.py", "reference.py", "compare_latents.py", "score.py",
        "phone_check.sh", "phone.py")),
    "scripts/irodori_route.py", "docs/irodori-tts.md",
    # graph_tools.py is already included by the segmentation route.
    *("irodori_tts_work/" + f for f in (
        "sources.json", "structure.json", "pyproject.toml", "uv.lock", "environment.py",
        "wrappers.py", "dit_wrappers.py", "export_shared_graphs.py", "export_dit.py",
        "export_tokenizer.py", "irodori_tts_litert.py", "irodori_pdd.py", "pdd_reference.py",
        "reference.py", "compare_latents.py", "score_ja.py", "phone_check.sh",
        "phone/build.sh", "phone/dit.cc", "phone/fixtures.py")),
    "scripts/phonon_tts_route.py", "docs/phonon-tts.md", "tts/asr_score.py",
    *("phonon_tts_work/" + f for f in ("sources.json", "pyproject.toml", "uv.lock", "reference.py",
                                        "export.py", "speak.py", "compare.py", "score.py", "NOTICE.txt",
                                        "phone/runtime.json", "phone/build.sh", "phone/synthesize.cc", "phone/graph.h",
                                        "phone/tokenizer/Cargo.toml", "phone/tokenizer/Cargo.lock", "phone/tokenizer/src/lib.rs")),
    "scripts/kokoro_route.py", "scripts/wemm_writer.py", "docs/kokoro.md",
    *("kokoro_work/" + f for f in ("export.py", "speak.py", "reference.py", "compare.py", "source-sha256.json",
                                     "gate_texts.json", "inno_export.py", "enroll.py", "check_enrollment.py", "INNO-ATTRIBUTION.md",
                                     "INNO-ENCODER-LICENSE.txt", "phone/prepare.py", "phone/speak.cc", "phone/build.sh")),
    "scripts/parler_route.py",
    *("parler_work/" + f for f in ("contract.py", "export.py", "check.py", "speak.py", "reference.py",
                                    "source/pyproject.toml", "source/uv.lock")),
    "scripts/voice_isolator_route.py", "docs/voice-isolator.md",
    *("voice_isolator_work/" + name for name in ("export.py", "host.py", "reference.py", "check.py",
                                                 "pyproject.toml", "uv.lock", "source-sha256.json", "NOTICE")),
    "scripts/overtone_route.py", "docs/overtone.md",
    *("overtone_work/" + name for name in (
        "pyproject.toml", "uv.lock", "source-sha256.json", "export.py", "check.py", "host.py", "fft.py",
        "phone_check.sh", "phone.py")),
    "scripts/waraqa_route.py", "docs/waraqa.md",
    *("waraqa_work/" + f for f in (
        "pyproject.toml", "uv.lock", "LICENSE", "NOTICE", "ATTRIBUTION.md", "lines.json", "render.py",
        "reader.py", "export.py", "read_lines.py", "preprocess.py", "bidi.py", "reference.py",
        "score.py", "phone.py", "phone_check.sh")),
    *(f"waraqa_work/lines/line{i:02}.png" for i in range(1, 17)),
    "scripts/openocrv2_route.py", "docs/openocrv2.md",
    *("openocr_work/" + name for name in (
        "pyproject.toml", "uv.lock", "contract.py", "graph.py", "export_det.py", "export_rec.py",
        "reference.py", "check.py", "score.py", "ocr.py", "helpers.py", "phone.py", "phone_check.sh")),
    "scripts/pixai_route.py", "pixai_work/export.py", "pixai_work/check.py",
    "pixai_work/fixtures/reference.py", "pixai_work/fixtures/render.py",
    "pixai_work/fixtures/cat.png", "pixai_work/fixtures/cup.png", "pixai_work/fixtures/night.png",
    "pixai_work/fixtures/sailboat.png",
    "scripts/vieneu_route.py", "docs/tts-route.md",
    *("tts/vieneu/" + f for f in ("__init__.py", "graphs.py", "codec.py", "export.py", "runner.py",
                                  "reference.py", "score.py", "gate.py", "sources.json",
                                  "source/pyproject.toml", "source/uv.lock")),
    "scripts/tts_route.py", "scripts/quantizer_compat.py",
    *("tts/" + f for f in ("export_qwen3_tts.py", "mtp_ops.py", "gate_qwen3_tts.py",
                           "reference_qwen3_tts.py", "qwen3_tts_runner.py", "pyproject.toml", "uv.lock")),
    *("qwen3tts_work/qtok12/" + f for f in ("__init__.py", "configuration_qwen3_tts_tokenizer_v2.py",
                                           "modeling_qwen3_tts_tokenizer_v2.py")),
    "scripts/paddleocr_vl_route.py", "scripts/paddleocr_vl_export.py", "scripts/ocr_check.py",
    "scripts/unlimited_ocr_route.py", "docs/unlimited-ocr.md",
    *("unlimitedocr1_work/" + f for f in (
        "compare.py", "environments.sh", "export_ring1.py", "original.py", "pack.py", "quant_decoder.py",
        "requirements-bundle.txt", "requirements-export-nodeps.txt", "requirements-export.txt",
        "requirements-externalize.txt", "requirements-reference.txt", "score.py", "sections.py",
        "uocr1_decoder.py", "uocr1_fixed.jinja", "uocr_vision.py", "vision_export.py", "vision_pair.py",
        "vision_shapes.json")),
    *("unlimitedocr2_work/" + f for f in ("build_bundle.py", "executor_pbtext.py", "readback.py", "uocr_decoder.py")),
    "tools/externalize/externalize_repo.sh", "tools/externalize/fetch_tools.sh",
    *("tools/externalize/lib/" + f for f in (
        "dw_floor.py", "executor_skeleton.py", "float_floor.py", "hub_file.py", "make_report.py",
        "run_tool.py", "sections_check.py", "sha256_item.py", "tflite_breakdown.py")),
    "docs/paddleocr-vl.md", "ocr_pages/render.py", "ocr_pages/pages.json", "ocr_pages/ATTRIBUTION.md",
    "ocr_pages/phone_check.sh", "ocr_pages/phone_check.py", "ocr_pages/page.c", "ocr_pages/build_reader.sh",
    *(f"ocr_pages/{name}.png" for name in (
        "paragraph", "table", "notice", "label", "meeting", "dense", "photo", "chinese", "vietnamese",
        "japanese", "korean", "hindi", "nepali", "bengali", "thai", "arabic", "russian")),
    "scripts/pleias_ocr_route.py",
    *("pleias_ocr_work/" + f for f in ("source.json", "export.py", "engine.py", "shapes.py", "check.py")),
    "scripts/source_reference.py",  # convert.py runs it (the source model's run, --source-check) and imports it
    "scripts/gpu_scalars.py", "scripts/gpt2_export.py", "scripts/lfm2_gpu.py", "scripts/neox_gpu.py",
    "scripts/runtime_tokenizer.py", "scripts/qwen2_gpu.py", "scripts/gpu_recipe.py", "scripts/suppress_logits.py", "tools/gpu_graph/gpu_graph_retrofit.py",
    "scripts/bundle_types.py", "scripts/inline_weights.py", "scripts/quant_recipes.py", "scripts/tfl_ops.py",
    "scripts/granite_gpu.py", "scripts/granite_topk.py", "recipes/fp16_gpu.json", "recipes/granite_moe_gpu.json",
    "recipes/lfm25_int8_linears_only.json", "recipes/ernie_gpu_int8.json",
    "scripts/section_identity.py", "tools/chat_template_prefix/desk_render.py", "tools/chat_template_prefix/examples/conv_three_turns.json",
    "scripts/remote_code.py",  # convert.py imports it (the remote-code family recipes need a clone)
    "recipes/qwen3_int4_block32_octav.json", "recipes/curated_index.json",
    "lfm_work/add_executor_metadata.py", "granite_work/drop_start_token.py",
    "scripts/vlm_route.py", "scripts/add_executor_metadata.py", "qwen35_work/qwen35_hybrid_litert_torch.patch",
    "qwen35vl_work/build_qwen35vl_bundle.py", "qwen35vl_work/convert_qwen35_vision.py",
    "qwen35vl_work/export_qwen35vl_decoder.py", "qwen35vl_work/fixtures.py", "qwen35vl_work/hf_oracle_gen.py",
    "qwen35vl_work/mrope.py", "qwen35vl_work/suite_gate_vl.py", "qwen35vl_work/vision_quant_ab.py", "qwen35vl_work/vision_ops.py", "minicpm5_work/quantize_minicpm5.py",
    "scripts/granite_docling_route.py", "scripts/build_smolvlm_bundle.py", "tools/vlm_text_ckpt/make_text_ckpt.py",
    "wevisone_work/tools/wv_patch.py", "docling_v2_work/quantization.py", "docling_v2_work/grouped_graph.py",
    "docling_v2_work/vision_graph.py", "docling_v2_work/vision.py", "docling_v2_work/decoder.py", "docling_v2_work/source.py", "docling_v2_work/compare.py",
    "docling_v2_work/ATTRIBUTION.md", "docling_v2_work/LICENSE",
    *(f"docling_v2_work/fixtures/{name}" for name in
      ("prompts.json", "paragraph.png", "table.png", "list.png", "formula.png")),
    "scripts/inkling2_route.py", "docs/inkling2-route.md",
    *("inkling2/" + name for name in (
        "pyproject.toml", "uv.lock", "reference/pyproject.toml", "reference/uv.lock",
        "prompts.json", "recipes/int4.json", "recipes/int8.json", "reference_model.py",
        "export_model.py", "mapped.py", "experts.py", "trim_mapping.c", "trim_mapping.py", "evaluate.py", "merge.py", "lora_layout.py")),
    # the speech recognition route (convert.py imports asr_route; asr/ is its second uv project)
    "scripts/trelis_stream_route.py", "docs/trelis-stream.md",
    *("trelis_stream_work/" + name for name in ("export.py", "fixed.py", "host.py", "tables.py", "check.py",
        "clips.py", "source-sha256.json", "features.cpp", "phone_check.py", "phone_check.sh", "phone/build.sh",
        "phone/runner.cpp", "phone/asr_features.h", "phone/runtime.h")),
    "scripts/haas_route.py", "docs/haas.md",
    *("haas_work/" + name for name in (
        "archive.py", "build.py", "check.py", "export.py", "fixtures.py", "gate.py", "graph.py",
        "speaker.py", "transcribe.py", "golden.json", "layout.json", "shapes.txt", "speaker.json",
        "Apache-2.0.txt", "NOTICE.txt", "ReDimNet2.txt", "phone.py", "phone_check.sh",
        "build_runner.sh", "haas_asr_runner.cc", "reference/clips.py", "reference/original.py",
        "reference/pyproject.toml", "reference/uv.lock")),
    "scripts/w2v_ctc_route.py", "docs/wav2vec2-ctc.md",
    *("w2v_ctc_work/" + name for name in (
        "check.py", "decision.py", "export.py", "languages.py", "layout.py", "original.py", "run.py",
        "reference/pyproject.toml", "reference/uv.lock", "NOTICE.txt", "MIT.txt", "CC-BY-4.0.txt",
        "phone.py", "phone_check.sh", "runner.cc", "build.sh")),
    "scripts/asr_route.py", "asr/export_parakeet_tdt.py", "asr/export_cohere_asr_v2.py", "asr/nemo_to_hf.py",
    "asr/export_cohere_asr.py", "asr/export_whisper.py", "scripts/granite_nar_writer.py", "asr/granite_nar.py",
    "asr/check_granite_nar.py", "asr/granite_nar_reference.json", "docs/granite-nar.md",
    "scripts/qwen3_asr_route.py", "scripts/qwen3_asr_gate.py", "asr/export_qwen3_asr.py",
    "asr/qwen3_asr_clips.py", "asr/fleurs_test.json", "qwen3_asr17_work/common.py",
    "qwen3_asr17_work/templates.py", "qwen3_asr17_work/export_bundle.py", "qwen3_asr17_work/encoder_window.py",
    "qwen3_asr17_work/THIRD_PARTY_NOTICES.md",
    "asr/pack_speech2text.py", "asr/smoke.py",
    "asr/pyproject.toml", "asr/uv.lock", "scripts/paired_asr.py", "asr/original.py", "asr/compare_whisper.py",
    "asr/reference/pyproject.toml", "asr/reference/uv.lock",
    "scripts/gemma4_v2.py", "recipes/gemma4_v2/pyproject.toml", "recipes/gemma4_v2/uv.lock",
    "recipes/gemma4_v2/int4_block128.json",
    "notebooks/unsloth_gemma4_e2b/requirements.txt",
    "notebooks/unsloth_gemma4_e2b/gemma4_to_litertlm.py",
    "notebooks/unsloth_gemma4_e2b/bf16to32.py",
]
# `hf-to-litertlm fast` runs tools/fast/fast.py, which opens any file of its package
PAYLOAD += ["tools/fast/fast.py", *git("ls-tree", "-r", "--name-only", "HEAD", "--", "tools/fast/fast").splitlines()]
PACKAGE_FILES = ["pyproject.toml", "README.md", "hf_to_litertlm/__init__.py",
                 "hf_to_litertlm/__main__.py", "hf_to_litertlm/cli.py"]


def payload_zip():
    """payload.zip from HEAD's blobs and git modes, entries sorted, every timestamp 1980-01-01."""
    dirty = git("status", "--porcelain", "--", *PAYLOAD, *(f"pypi/{p}" for p in PACKAGE_FILES)).strip()
    if dirty:
        sys.exit("FAIL build: package or payload files differ from HEAD -> next: commit them\n" + dirty)
    commit = git("rev-parse", "HEAD").strip()
    modes = {}
    for line in git("ls-tree", "HEAD", "--", *PAYLOAD).splitlines():
        meta, rel = line.split("\t", 1)
        modes[rel] = int(meta.split()[0], 8) & 0o777
    files = {}
    for rel in PAYLOAD:
        files[rel] = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                                    capture_output=True, check=True).stdout
        if rel.endswith(".py"):
            compile(files[rel], rel, "exec")
    manifest = {"repo": "https://github.com/john-rocky/hf-to-litertlm", "commit": commit,
                "files": {rel: hashlib.sha256(b).hexdigest() for rel, b in sorted(files.items())}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, data in [("MANIFEST.json", (json.dumps(manifest, indent=2) + "\n").encode())] + \
                sorted(files.items()):
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = modes.get(rel, 0o644) << 16
            z.writestr(info, data)
    return buf.getvalue(), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=HERE / "dist")
    parser.add_argument("--wheel", action="store_true", help="build only the wheel")
    args = parser.parse_args()
    data, manifest = payload_zip()
    dist = args.out_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="hf-to-litertlm-build-") as td:
        stage = Path(td)
        for rel in PACKAGE_FILES:
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / rel, stage / rel)
        shutil.copyfile(REPO / "LICENSE", stage / "LICENSE")
        (stage / "hf_to_litertlm" / "payload.zip").write_bytes(data)
        cmd = ["uv", "build", "--out-dir", str(dist)]
        if args.wheel:
            cmd.append("--wheel")
        subprocess.run([*cmd, str(stage)], check=True)
    print(f"payload: {len(manifest['files'])} files at {manifest['commit'][:12]}, "
          f"payload.zip {len(data):,} B sha256 {hashlib.sha256(data).hexdigest()}")
    for f in sorted(dist.iterdir()):
        print(f"{f.name}  {f.stat().st_size:,} B  sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
