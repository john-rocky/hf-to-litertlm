# hf-to-litertlm

Convert open-weight Hugging Face LLMs and VLMs into `.litertlm` files for Google's LiteRT-LM runtime (Android, iOS, macOS, Windows, Linux). There are 129 published conversions below, most with speeds measured on a phone and a Mac.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/john-rocky/hf-to-litertlm/main/docs/images/speed-dark.svg">
  <img alt="Scatter plot of decode speed against model size for the published conversions measured on a phone, colored by CPU, GPU or NPU. Speed falls as models get larger." src="docs/images/speed-light.svg" width="860">
</picture>
</p>

If you want an open model in an Android or iPhone app, look for it in the [list of converted models](#converted-models) first. If it isn't there, [ask for it](https://github.com/john-rocky/hf-to-litertlm/issues/new?template=model-request.yml) with the model's Hugging Face link. I reply on the issue with the converted file, the recipe and the measured numbers, or the reason it couldn't be converted. Two SDKs already load these files by repo name: [react-native-litert-lm](https://github.com/hung-yueh/react-native-litert-lm) and [flutter_edge_ai](https://github.com/DenisovAV/flutter_edge_ai).

## Try a published model

On a Mac, before it goes on a phone (needs [uv](https://docs.astral.sh/uv/)):

```bash
uvx litert-lm@0.20.1 run \
  --from-huggingface-repo=litert-community/LFM2.5-1.2B-Instruct \
  LFM2.5-1.2B-Instruct_int4_gpu.litertlm \
  --prompt="What is 17 + 25? Answer briefly."
```

To use a published conversion in an Android app, add [hfmodels-android](https://github.com/john-rocky/hfmodels-android) with one Gradle dependency and a few lines of Kotlin ([code](docs/apps.md#android)). In an iPhone app, it loads through [swift-litert-lm](https://github.com/john-rocky/swift-litert-lm) ([code](docs/apps.md#iphone)).

## Make a finished file faster on a GPU

In a clone of this repository (needs [uv](https://docs.astral.sh/uv/)):

```bash
uv run tools/fast/fast.py look model.litertlm                    # what would change; writes nothing
uv run tools/fast/fast.py file model.litertlm faster.litertlm
```

This writes a second `.litertlm` file with the same weights and a new graph, checks it against the old one, and leaves yours as it is. How much a file gains depends on the model and on the file it starts from: a 4-bit G9v3-3B replies 1.25 times as fast on the GPU of an M5 Max, and some files gain little. See [what it changes and how to time both files](tools/fast/README.md).

The same tool can put [a draft model](tools/fast/DRAFTS.md) into the file, which makes many replies faster still. It can write [a smaller 4-bit file](tools/fast/SMALLER.md) from the original model, also of [a mixture of experts](tools/fast/EXPERTS.md), and let it [learn from the original](tools/fast/TUNE.md). Answers can change then: the tool also checks whether a new file has lost [right answers](tools/fast/SMALLER.md#before-the-new-file-replaces-another) or [a language](tools/fast/LANGUAGES.md).

The large Nemotron 3 and 3.5 models have a script of their own, [`nemotron_h_fast.py`](tools/nemotron_h_fast/README.md): on the GPU of an M5 Max, Nemotron 3.5 Lightning 30B-A3B then replies 1.29 times as fast.

To change a file in place instead, with a way back and no room needed for a second one, there is [`decode_form.py`](docs/decode-form.md). It changes the reply part only, in files that already compute a layer's queries, keys and values with one matrix.

## Make a finished `.tflite` file faster

For speech, embedding and image models. In a clone of this repository (needs [uv](https://docs.astral.sh/uv/)):

```bash
uv run tools/faster_tflite/faster.py auto model.tflite --out trial
```

It works on the finished file alone, without the original model. `auto` tries the changes that the tool knows, compares the answers with those of the original after each one, times both, and writes `trial/model.new.tflite` if something helped. A model with one fixed length can gain most, by shorter forms for inputs that are mostly padding today. With `--backend gpu16` and inputs of your own, it also repairs the usual places where the 16-bit floats of a GPU give wrong answers. Every change is a command of its own too: see [which command for which problem](tools/faster_tflite/README.md#which-command-for-which-problem).

## Needle 3 text

```bash
uv run python scripts/convert.py Cactus-Compute/needle3 --recipe int8
```

The [Needle 3 route](docs/needle3.md) converts the pinned 121M safetensors checkpoint to a 256-token CPU bundle with its SentencePiece tokenizer. Choose float32, dynamic int8 or blockwise int4. The gate compares eight single-turn tool calls with the expected JSON. See the [CPU results and WebGPU refusals](needle3_work/RESULTS.md).

## Speaker diarization and segmentation

```bash
uv run --frozen python scripts/convert.py pyannote-community/speaker-diarization-community-1 --revision 8a527374977391da736e0daaef26855d949d9685 --out out/diarization
uv run --frozen python out/diarization/run.py conversation.wav
```

The [diarization route](docs/diarization.md) recognizes PyanNet segmentation checkpoints and self-contained pyannote.audio pipelines with WeSpeakerResNet34 and VBx. It checks LiteRT against a separately locked CPU reference. The runner reads a 16 kHz mono WAV and writes RTTM.

## Kokoro speech synthesis

```bash
uv run python scripts/convert.py hexgrad/Kokoro-82M --voice af_heart --out out/kokoro
uv run python kokoro_work/speak.py out/kokoro hello.wav --phonemes 'həlˈO.'
```

The route writes three variable-length LiteRT graphs and a preset voice pack. It supports float32 and smaller fp16 or int8 decoder weights. The optional INNO converter builds a voice pack from a local recording. See the [text frontend, eight-sentence comparison, enrollment and Android command](docs/kokoro.md).

## Convert a finetune

```bash
uvx hf-to-litertlm <org>/<model>
```

That runs `convert.py` from PyPI and writes the `.litertlm` file under `./out`. The hybrid families (granite-4.0-h, Falcon-H1, Zamba2 and Nemotron-H) need a clone, and the package tells you when:

```bash
git clone https://github.com/john-rocky/hf-to-litertlm
cd hf-to-litertlm
uv sync
uv run python scripts/convert.py <org>/<model>
uv run python scripts/verify_lock.py out/<model>/<model>.lock.json
uv run litert-lm run out/<model>/*.litertlm --prompt "Hello"
```

`verify_lock.py` rebuilds the `.litertlm` file from its lock file and prints MATCH when the bytes are the same.

[OpenOCRv2 detection and CTC recognition](docs/openocrv2.md) converts a compatible checkpoint into two LiteRT files and compares ordered lines, boxes and crop text on the page suite.

The [Inkling 2 Mini route](docs/inkling2-route.md) selects `inkling2_loop` checkpoints, including ModelOpt NVFP4 / MXFP8 weights, and PEFT LoRAs on Inkling 2 Mini or Mini-Base automatically. It builds a text-only bundle and checks 128 greedy predictions against the original on Linux CPU.

`convert.py` handles finetunes of Qwen3.5, LFM2.5, MiniCPM5, granite-4.0-h, Falcon-H1 and Nemotron-H, and every dense architecture the stock exporter handles. LoRA and PEFT repos merge automatically. It refuses gated, remote-code and pre-quantized repos and says why; for KLM and Raon-1-nano, remote-code architectures, it carries its own writer of each model and converts them without running the repo's code. For a chat model with a template it asks 8 test questions and reports a failure if fewer than 6 are right (or fewer than the source model's own score, when a measured run of it gives a lower one). For base checkpoints and models with no chat template it compares eight plain-text continuations with the original model in float32 on CPU. [All the flags and steps](docs/convert.md) are in the docs.

A Gemma 4 E2B finetune saved in a local folder (merged weights or a LoRA adapter) converts on Linux x86-64: `uvx hf-to-litertlm <folder>` ([details](pypi/README.md)). It needs at least 22 GiB of available memory, and a container with a 24 GiB limit worked.

Add `--gpu-form retrofit` to a gated int8 or int4 text conversion to also write `<bundle-stem>_composites.litertlm`, `gpu_form.json` and `gpu_form_retrofit.json` under the output directory’s `gpu_form/` subfolder. The report’s `gpu_form` entry identifies the composite bundle with `dir` set to `gpu_form` and `file` set to the basename. The converter checks that the original weight buffers match byte for byte, all eight freshly generated greedy CPU answers from both bundles are non-empty and match at up to 512 new tokens (a question whose original answer is empty, as when a thinking model runs out of room, is asked again of both bundles with 1,712), and the graph has cache-update composites and a `param_tensor` input in every prefill and decode signature. The GPU path requires LiteRT-LM 0.19.0 or newer. The plain bundle stays in place and determines the conversion result.

[LiteRT CLI](https://github.com/google-ai-edge/LiteRT-CLI#7-run-and-benchmark-a-generative-llm-model-using-litert-lm-cli) also takes a repo id: after `pip install -U litert-cli-nightly`, `litert lm run <org>/<model>` converts the checkpoint once with the stock exporter, caches the `.litertlm` file and runs it.

## Converted models

The list runs from LFM2.5-230M to Qwen3.5-122B-A10B: chat, reasoning, vision, OCR, speech to text and translation. Each speed is tokens per second on the fastest backend verified on that class of device, taken from the repo's `litertlm_manifest.json`. A range is the spread across runs, and a dash means not measured yet.

<details>
<summary>Show all the conversions</summary>

<!-- models-table:start -->
| Model | Params | Task | Phone: decode tok/s | Mac: decode tok/s | Recipe |
|---|---:|---|---|---|---|
| [KLM-1.6-Chat](https://huggingface.co/litert-community/KLM-1.6-Chat) | 0.099B | chat, thinking | — | — | [recipe](REPRODUCE.md#klm-16-chat--a-remote-code-hybrid-gated-deltanet-2-attention-every-fourth-block-n-gram-rows-block-attention-residuals-written-again-for-litert-torch-and-converted-by-scriptsconvertpy-without-the-repos-code-2026-12-08) |
| [LFM2.5-230M](https://huggingface.co/litert-community/LFM2.5-230M) | 0.23B | chat | iPhone 17 Pro GPU 161.7 | M4 Max GPU 561.2 | [recipe](REPRODUCE.md#lfm25-230m-the-smallest-decoder--a-template-the-runtime-cannot-parse-and-a-shape-that-kills-the-gpu-shader-compile) |
| [gemma-3-270m-it-NPU](https://huggingface.co/mlboydaisuke/gemma-3-270m-it-NPU-LiteRT) | 0.268B | chat, Qualcomm NPU only (compiled on the device) | Galaxy S26 NPU 190.8–192.9 | — | [recipe](REPRODUCE.md#gemma-3-270m-it-qualcomm-npu-srq-compiled-on-the-device--the-rope-ranges-raised-to-the-cache-end) |
| [MNN-Pocket-0.3B](https://huggingface.co/litert-community/MNN-Pocket-0.3B) | 0.303B | chat (en, zh), tool calls as JSON text | Galaxy S26 NPU 157.4–158.0 | M5 Max GPU 569.8 | [recipe](REPRODUCE.md#mnn-pocket-03b--a-03b-chatml-model-as-one-int8-file-litert-torchs-stock-export_hf-with-gpu-composites-prefill-signatures-of-128-and-1024-tokens-a-4096-token-kv-cache-the-source-tokenizerjson-and-a-chat-template-that-takes-content-parts-2026-11-06) |
| [granite-4.0-h-350m](https://huggingface.co/litert-community/granite-4.0-h-350m) | 0.35B | chat | Galaxy S26 CPU 97.6 | — | [recipe](REPRODUCE.md#granite-40-h-350m-fp16--int8--and-the-start_token-lesson) |
| [LFM2.5-350M](https://huggingface.co/litert-community/LFM2.5-350M) | 0.35B | chat | Galaxy S26 GPU 106.9 | M4 Max GPU 425.9 | [recipe](REPRODUCE.md#lfm25-350m--the-litert-lm-modelslfm2-configuration-replaces-the-vendor-template-and-the-4-section-export-needs-a-quantizer-that-keeps-every-section) |
| [Falcon-H1-0.5B-Instruct](https://huggingface.co/litert-community/Falcon-H1-0.5B-Instruct) | 0.5B | chat | Galaxy S26 CPU 32.1–40.5 | M4 Max GPU 127.5 | [recipe](REPRODUCE.md#falcon-h1-attention--mamba2-in-parallel-every-layer--first-fully-hybrid-family-in-litert-form) |
| [sarashina2.2-0.5b-instruct-v0.1](https://huggingface.co/litert-community/sarashina2.2-0.5b-instruct-v0.1) | 0.5B | chat, Japanese | Galaxy S26 GPU 36.2–36.5 | M4 Max GPU 197.8 | [recipe](REPRODUCE.md#sarashina22-05b--1b-instruct-sb-intuitions-japanese--a-sentencepiece-vocab-whose-chat-specials-are-control-pieces-and-a-bos-the-model-never-saw) |
| [LFM2-700M](https://huggingface.co/litert-community/LFM2-700M) | 0.74B | chat | Galaxy S26 GPU 73.3 | M4 Max GPU 348.3 | [recipe](REPRODUCE.md#lfm2-700m--the-first-generation-lfm2-template-fails-at-render-and-on-this-checkpoint-the-int8-file-keeps-the-exporters-default-recipe-convolutions-quantized) |
| [granite-4.0-h-1b](https://huggingface.co/litert-community/granite-4.0-h-1b) | 1B | chat | Galaxy S26 GPU 25.0 | M4 Max GPU 134.7 | [recipe](REPRODUCE.md#granite-40-h-mamba2--attention-hybrid--first-mamba2-hybrid-on-the-released-runtime) |
| [OLMo-2-1B-Instruct](https://huggingface.co/litert-community/OLMo-2-1B-Instruct) | 1B | chat | Galaxy S26 GPU 48.8 | M4 Max GPU 150.1 | [card](cards/olmo2-1b-litert.md) |
| [sarashina2.2-1b-instruct-v0.1](https://huggingface.co/litert-community/sarashina2.2-1b-instruct-v0.1) | 1B | chat, Japanese | Galaxy S26 GPU 50.5 | M4 Max GPU 159.4 | [recipe](REPRODUCE.md#sarashina22-05b--1b-instruct-sb-intuitions-japanese--a-sentencepiece-vocab-whose-chat-specials-are-control-pieces-and-a-bos-the-model-never-saw) |
| [K2-Horizon-0.9B](https://huggingface.co/litert-community/K2-Horizon-0.9B) | 1.08B | chat, thinking, tool calls | — | M5 Max GPU 327.0 | [recipe](dense_30b_work/README.md) |
| [LFM2.5-1.2B-Instruct](https://huggingface.co/litert-community/LFM2.5-1.2B-Instruct) | 1.2B | chat | Galaxy S26 GPU 54.5 | M4 Max GPU 318.3 | [recipe](REPRODUCE.md#lfm25-family-hybrid-shortconv--attention) |
| [LFM2.5-1.2B-JP](https://huggingface.co/litert-community/LFM2.5-1.2B-JP) | 1.2B | chat, Japanese | iPhone 17 Pro GPU 70.0 | M4 Max GPU 316.0 | [recipe](REPRODUCE.md#lfm25-family-hybrid-shortconv--attention) |
| [Zamba2-1.2B-instruct](https://huggingface.co/litert-community/Zamba2-1.2B-instruct) | 1.2B | chat | Galaxy S26 GPU 11.6 | M4 Max GPU 74.0 | [recipe](REPRODUCE.md#zamba2-mamba2-backbone--a-shared-lora-specialized-transformer-block--and-the-metaspace-tokenizer-trap) |
| [granite-3.0-1b-a400m-instruct](https://huggingface.co/litert-community/granite-3.0-1b-a400m-instruct) | 1.33B | chat, tool calling | Galaxy S26 GPU 27.1–27.4 | M4 Max GPU 146.2–146.5 | [recipe](REPRODUCE.md#granite-30-1b-a400m-instruct--a-32-expert-moe-with-silu-experts-every-expert-for-every-token-each-layers-experts-as-two-fully-connected-layers-the-decode-logits-padded-for-the-gpu-sampler-fp32-gpu-activations-declared-2026-10-21) |
| [Falcon-H1-1.5B-Deep-Instruct](https://huggingface.co/litert-community/Falcon-H1-1.5B-Deep-Instruct) | 1.5B | chat | Galaxy S26 CPU 11.3–12.0 | M4 Max GPU 51.7 | [recipe](REPRODUCE.md#falcon-h1-attention--mamba2-in-parallel-every-layer--first-fully-hybrid-family-in-litert-form) |
| [Falcon-H1-1.5B-Instruct](https://huggingface.co/litert-community/Falcon-H1-1.5B-Instruct) | 1.5B | chat | Galaxy S26 GPU 20.8 | M4 Max GPU 102.9 | [recipe](REPRODUCE.md#falcon-h1-attention--mamba2-in-parallel-every-layer--first-fully-hybrid-family-in-litert-form) |
| [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/litert-community/Qwen2.5-Coder-1.5B-Instruct) | 1.54B | code | Galaxy S26 GPU 44.3 | M4 Max GPU 137.8 | [recipe](REPRODUCE.md#qwen25-coder-15b-instruct--a-15b-code-model-at-112-gb-and-why-the-size-is-the-recipe) |
| [LFM3-1.7B](https://huggingface.co/litert-community/LFM3-1.7B-LiteRT) | 1.73B | local agents, tool calls (XML), optional thinking | Galaxy S26 CPU 35.5 | — | [recipe](REPRODUCE.md#lfm3-17b--a-short-convolution--sliding-window--global-attention-hybrid-as-four-text-files-int4-on-the-mlp-gate-and-up-projections-with-int8-elsewhere-or-int8-everywhere-each-with-a-2048--or-4096-token-cache-2026-10-29) |
| [LFM3-1.7B-Base](https://huggingface.co/litert-community/LFM3-1.7B-Base-LiteRT) | 1.73B | text continuation and few-shot prompts (the pre-trained base of LFM3-1.7B) | Galaxy S26 CPU 35.1 | — | [recipe](REPRODUCE.md#lfm3-17b-base--the-lfm3-17b-recipe-on-the-pre-trained-weights-as-four-text-files-int4-on-the-mlp-gate-and-up-projections-with-int8-elsewhere-or-int8-everywhere-each-with-a-2048--or-4096-token-cache-2026-11-08) |
| [LFM2-2.6B](https://huggingface.co/litert-community/LFM2-2.6B) | 2.57B | chat | Galaxy S26 GPU 27.8 | M4 Max GPU 163.8 | [recipe](REPRODUCE.md#lfm2-26b--a-model-that-reasons-when-it-chooses-a-thought-channel-kept-on-and-an-int4-zero-scale-fix-that-has-to-clear-the-blocks-too) |
| [LFM2-2.6B-Exp](https://huggingface.co/litert-community/LFM2-2.6B-Exp) | 2.57B | chat | Galaxy S26 GPU 27.6 | M4 Max GPU 161.8 | [recipe](REPRODUCE.md#lfm2-26b-exp--lfm2-26bs-recipe-unchanged-for-a-checkpoint-that-reasons-although-its-card-does-not-say-so) |
| [G9v3-3B](https://huggingface.co/litert-community/G9v3-3B) | 2.99B | chat | iPhone 18 Pro GPU 57.7 | M4 Max GPU 138.7 | [recipe](REPRODUCE.md#g9v3-3b--a-dense-3b-with-a-thinking-switch-gptq-calibrated-int4-on-a-mac-and-a-gpu-activation-type-declared-per-file) |
| [Falcon-H1-3B-Instruct](https://huggingface.co/litert-community/Falcon-H1-3B-Instruct) | 3B | chat | Galaxy S26 GPU 11.6 | M4 Max GPU 65.3 | [recipe](REPRODUCE.md#falcon-h1-attention--mamba2-in-parallel-every-layer--first-fully-hybrid-family-in-litert-form) |
| [Ministral-3-3B-Instruct-2512](https://huggingface.co/litert-community/Ministral-3-3B-Instruct-2512) | 3B | chat | iPhone 18 Pro GPU 48.9 | M4 Max GPU 144.1 | [card](cards/ministral3-3b-litert.md) |
| [granite-4.0-micro](https://huggingface.co/litert-community/granite-4.0-micro) | 3.4B | chat | Galaxy S26 GPU 20.8 | M4 Max GPU 111.3 | [recipe](REPRODUCE.md#granite-40-micro--a-granitemoehybrid-checkpoint-with-no-mamba-layer-rewritten-to-the-dense-granite-layout-first) |
| [granite-4.1-3b](https://huggingface.co/litert-community/granite-4.1-3b) | 3.4B | chat, tool calling | Galaxy S26 GPU 16.1 | M4 Max GPU 86.3 | [recipe](REPRODUCE.md#granite-41-3b-dense--and-the-bos-a-converted-file-must-not-prepend) |
| [Agents-A1-4B](https://huggingface.co/litert-community/Agents-A1-4B) | 4B | agentic research, tool calls | Galaxy S26 CPU 11.9 | M4 Max GPU 67.2 | [recipe](REPRODUCE.md#2026-09-21--agents-a1-4b-internscience-the-qwen35-4b-recipe-on-an-agentic-finetune-tools--thinking-template) |
| [FastContext-1.0-4B-SFT](https://huggingface.co/litert-community/FastContext-1.0-4B-SFT) | 4B | chat | Galaxy S26 GPU 20.5 | M4 Max GPU 73.8 | [card](cards/fastcontext-4b-litert.md) |
| [Oc-e-Non-v1](https://huggingface.co/mlboydaisuke/Oc-e-Non-v1-LiteRT) | 4B | chat, short answers | Galaxy S26 GPU 18.0–18.2 | — | [recipe](REPRODUCE.md#oc-e-non-v1--a-qwen3-4b-instruct-2507-derivative-as-int8-and-mixed-int4-files-from-one-export-with-the-released-litert-torch-0100-gpu-composites-for-litert-lm-019-2026-11-15) |
| [Qwen3.5-4B](https://huggingface.co/litert-community/Qwen3.5-4B) | 4B | chat | iPhone 17 Pro GPU 11.4 | M4 Max GPU 68.5 | [recipe](REPRODUCE.md#qwen35-gateddeltanet--attention-hybrid--first-qwen35-in-litert-form) |
| [Qwen3.5-4B-3D-Coder](https://huggingface.co/litert-community/Qwen3.5-4B-3D-Coder) | 4B | coding, Three.js 3D scenes | iPhone 18 Pro GPU 10.5 | M4 Max GPU 48.6 | [recipe](REPRODUCE.md#2026-11-02--qwen35-4b-3d-coder-the-qwen35-4b-recipe-with-a-kv-cache-sized-for-the-models-long-answers-mixed-int4-at-16384-and-32768-tokens) |
| [granite-4.1-8b](https://huggingface.co/litert-community/granite-4.1-8b) | 8.38B | chat | Galaxy S26 GPU 5.4 | M4 Max GPU 58.3 | [recipe](REPRODUCE.md#granite-41-8b--the-lightweight-export-path-for-an-8b-and-the-gpu-composite-graph-by-rewrite) |
| [Ministral-3-8B-Instruct-2512](https://huggingface.co/litert-community/Ministral-3-8B-Instruct-2512) | 8.49B | chat | Galaxy S26 GPU 5.7 | M5 Max GPU 80.5 | [recipe](REPRODUCE.md#ministral-3-8b-instruct-2512--a-text-tower-out-of-a-vision-checkpoint-the-lightweight-export-path-for-an-8b-and-the-gpu-composite-graph-by-rewrite) |
| [Ornith-1.0-9B](https://huggingface.co/litert-community/Ornith-1.0-9B) | 8.95B | agentic coding | — | M4 Max GPU 44.9 | [recipe](REPRODUCE.md#2026-10-16--ornith-10-9b-a-qwen35-9b-finetune-on-the-9b-hybrid-recipe-with-thinking-off-in-the-template) |
| [Ornith-1.5-9B](https://huggingface.co/litert-community/Ornith-1.5-9B) | 8.95B | agentic coding | — | M4 Max GPU 45.6 | [recipe](REPRODUCE.md#2026-10-16--ornith-15-9b-the-same-9b-hybrid-recipe-plus-one-step-that-puts-the-model-repos-tokenizerjson-in-the-file) |
| [Qwen3.5-9B](https://huggingface.co/litert-community/Qwen3.5-9B) | 8.95B | chat | — | M4 Max GPU 46.1 | [recipe](REPRODUCE.md#2026-10-16--qwen35-9b-the-9b-hybrid-recipe-the-repos-tokenizerjson-in-the-tokenizer-section-the-qwen35-4b-thinking-switch-in-the-metadata) |
| [Ministral-3-14B-Instruct-2512](https://huggingface.co/litert-community/Ministral-3-14B-Instruct-2512) | 13.5B | chat | — | M5 Max GPU 61.5 | [recipe](tools/fast/README.md) |
| [MiniCPM5-15B-A2.5B-GPU](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-GPU-LiteRT) | 15B | chat, Mac GPU | — | M4 Max GPU 124.9–138.7 | [recipe](REPRODUCE.md#minicpm5-15b-a25b-gpu-files-made-from-openbmbs-litert-lm-file-2026-12-08-and-2026-12-15-utc) |
| [Qwen3.8-27B](https://huggingface.co/litert-community/Qwen3.8-27B) | 26.9B | chat | — | M4 Max GPU 18.2 | [recipe](REPRODUCE.md#2026-10-22--qwen38-27b-the-9b-hybrid-recipe-at-27b-exported-from-an-f32-copy-of-the-checkpoint-and-quantized-from-the-float-tflite-without-a-float-litertlm) |
| [granite-4.2-30b](https://huggingface.co/litert-community/granite-4.2-30b) | 29.3B | chat, thinking, tool calls | — | M5 Max GPU 25.4 | [recipe](dense_30b_work/README.md) |
| [North-Mini-Code-1.0](https://huggingface.co/litert-community/North-Mini-Code-1.0) | 30.5B | code, tool calls, thinking | — | M5 Max GPU 122.8 | [recipe](north_mini_k2_mova_work/README.md) |
| [Qwen3-30B-A3B](https://huggingface.co/litert-community/Qwen3-30B-A3B) | 30.5B | chat, thinking (LiteRT-LM built from source) | — | M4 Max GPU 101.5 | [recipe](REPRODUCE.md#qwen3-30b-a3b--a-48-layer-moe-decoder-written-with-the-litert-tensor-api-each-layers-128-silu-experts-in-one-moe-custom-op-with-int4-blockwise-weights-int8-attention-and-lm_head-a-4096--or-2048-token-cache-for-a-litert-lm-built-with-two-open-litert-pull-requests-2026-11-03) |
| [Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/litert-community/Qwen3-Coder-30B-A3B-Instruct) | 30.5B | code, tool calls (LiteRT-LM built from source) | — | M4 Max GPU 101.6 | [recipe](REPRODUCE.md#qwen3-coder-30b-a3b-instruct--the-qwen3-30b-a3b-decoder-steps-with-the-sources-chat-template-rewritten-for-litert-lm-the-xml-tool-call-patterns-and-the-generic_model-type-a-4096--or-2048-token-cache-for-a-litert-lm-built-with-two-open-litert-pull-requests-2026-11-09) |
| [NVIDIA-Nemotron-3.5-Lightning-30B-A3B](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B) | 31.6B | chat, thinking, tool calls | — | M5 Max GPU 108.0 | [recipe](REPRODUCE.md#nvidia-nemotron-35-lightning-30b-a3b-for-litert-lm-0210-int4-experts-int8-for-the-other-linear-layers-and-the-token-table-2026-12-23) |
| [Nemotron-3-Nano-30B-A3B](https://huggingface.co/litert-community/Nemotron-3-Nano-30B-A3B) | 31.6B | chat, thinking | — | M4 Max GPU 75.2 | [recipe](REPRODUCE.md#nemotron-3-nano-30b-a3b--a-52-layer-hybrid-decoder-mamba-2-mixture-of-experts-attention-written-with-the-litert-tensor-api-each-layers-128-squared-relu-experts-in-one-moe-custom-op-as-its-gelu_tanh-with-a-scaled-input-and-output-int4-blockwise-experts-int8-projections-and-lm_head-fp32-activations-a-4096-token-cache-for-litert-lm-0191-2026-11-10) |
| [Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/litert-community/Nemotron-Labs-Cascade-3-30B-A3B) | 31.6B | chat, thinking | — | M5 Max GPU 108.2 | [recipe](REPRODUCE.md#nemotron-labs-cascade-3-30b-a3b--nemotron-3-nano-30b-a3bs-steps-on-another-checkpoint-of-the-same-architecture-the-same-pack-tensor-api-writer-and-file-check-with-the-checkpoints-own-chat-template-guarded-and-tokenizer-int4-blockwise-experts-int8-projections-and-lm_head-fp32-activations-a-4096-token-cache-for-litert-lm-0191-2026-12-19) |
| [Qwen3-32B](https://huggingface.co/litert-community/Qwen3-32B) | 32.8B | chat, thinking | — | M4 Max GPU 13.2 | [recipe](REPRODUCE.md#qwen3-32b--a-dense-32b-as-one-int8-file-from-the-released-litert-torch-0100-an-f32-copy-of-the-checkpoint-the-fused-projections-written-once-as-a-file-gpu-composites-int8-per-channel-weights-int4-failed-the-accuracy-check-for-litert-lm-0191s-gpu-backend-2026-11-09) |
| [Qwen3.5-35B-A3B](https://huggingface.co/litert-community/Qwen3.5-35B-A3B) | 35B | chat, thinking (LiteRT-LM built from source) | — | M4 Max GPU 69.3 | [recipe](REPRODUCE.md#qwen35-35b-a3b--the-40-layer-hybrid-moe-text-decoder-through-litert-torchs-export_hf-each-layers-256-silu-experts-in-one-moe-custom-op-with-int4-blockwise-weights-int8-attention-and-lm_head-a-4096-token-cache-for-a-litert-lm-built-with-two-open-litert-pull-requests-2026-11-10) |
| [Qwen3.6-35B-A3B](https://huggingface.co/litert-community/Qwen3.6-35B-A3B) | 35B | chat, thinking (LiteRT-LM built from source) | — | M4 Max GPU 81.6 | [recipe](REPRODUCE.md#qwen36-35b-a3b--the-40-layer-hybrid-moe-text-decoder-through-litert-torchs-export_hf-each-layers-256-silu-experts-in-one-moe-custom-op-with-int8-weights-a-4096-token-cache-a-cpu-file-and-two-gpu-files-for-a-litert-lm-built-with-two-open-litert-pull-requests-2026-11-13) |
| [K2-Horizon-MoVA-36B-A4B](https://huggingface.co/litert-community/K2-Horizon-MoVA-36B-A4B) | 37.4B | chat, thinking, tool calls | — | M5 Max GPU 63.0 | [recipe](north_mini_k2_mova_work/README.md) |
| [Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/litert-community/Kimi-Linear-48B-A3B-Instruct) | 49.1B | chat (LiteRT-LM built from source) | — | M4 Max GPU 61.0 | [recipe](REPRODUCE.md#kimi-linear-48b-a3b-instruct--the-27-layer-hybrid-moe-decoder-kimi-delta-attention-and-mla-written-with-a-graph-writer-for-litert-torch-the-256-silu-experts-of-each-moe-layer-in-one-moe-custom-op-with-int8-per-channel-weights-a-4096-token-cache-for-a-litert-lm-built-with-two-open-litert-pull-requests-2026-11-15) |
| [gpt-oss-120b](https://huggingface.co/litert-community/gpt-oss-120b) | 117B | chat, reasoning | — | M4 Max GPU 66.7 | [recipe](REPRODUCE.md#gpt-oss-120b--a-36-layer-moe-decoder-written-with-the-litert-tensor-api-each-layers-128-experts-in-one-moe-custom-op-with-int4-blockwise-weights-and-gelu-tanh-form-in-place-of-the-sources-clamped-swiglu-int8-attention-and-lm_head-a-4096-token-cache-for-litert-lm-0191-from-pypi-2026-11-10) |
| [Qwen3.5-122B-A10B](https://huggingface.co/litert-community/Qwen3.5-122B-A10B) | 122B | chat, thinking (LiteRT-LM built from source) | — | M4 Max GPU 39.5 | [recipe](REPRODUCE.md#qwen35-122b-a10b--a-48-layer-hybrid-moe-decoder-gated-deltanet-and-gated-attention-written-with-the-litert-tensor-api-each-layers-256-silu-experts-in-one-moe-custom-op-with-int4-blockwise-weights-int8-projections-and-lm_head-a-4096-token-cache-for-a-litert-lm-built-with-two-open-litert-pull-requests-2026-11-10) |
| [Falcon-H1-Tiny-R-0.6B](https://huggingface.co/litert-community/Falcon-H1-Tiny-R-0.6B) | 0.62B | reasoning | iPhone 17 Pro CPU 29.4 | M4 Max GPU 97.8 | [recipe](REPRODUCE.md#2026-09-01--falcon-h1-tiny-r-06b-the-familys-first-reasoning-release-and-the-size-where-two-family-assumptions-break) |
| [LFM2.5-1.2B-Thinking](https://huggingface.co/litert-community/LFM2.5-1.2B-Thinking) | 1.2B | reasoning | iPhone 17 Pro GPU 69.7 | M4 Max GPU 317.9 | [recipe](REPRODUCE.md#lfm25-family-hybrid-shortconv--attention) |
| [Spark-X2.5-1.7B](https://huggingface.co/litert-community/Spark-X2.5-1.7B) | 1.71B | reasoning | Galaxy S26 GPU 38.2 | M4 Max GPU 103.6 | [recipe](REPRODUCE.md#spark-x25-17b--4b-sparkllm-team-thinking--a-remote-code-architecture-exported-by-patching-the-vendor-file-not-re-implementing-it) |
| [Spark-X2.6-1.7B](https://huggingface.co/litert-community/Spark-X2.6-1.7B) | 1.71B | reasoning | iPhone 18 Pro GPU 51.5 | M4 Max GPU 151.5 | [recipe](REPRODUCE.md#spark-x26-17b--4b-sparkllm-team-thinking--the-x25-recipe-on-new-weights-a-mixed-int4-17b-file-and-a-gpu-graph-rewrite) |
| [MiniCPM5-2B](https://huggingface.co/mlboydaisuke/MiniCPM5-2B-LiteRT) | 2.52B | chat, hybrid thinking | Galaxy S26 GPU 16.1–18.6 | M4 Max GPU 92.8 | [card](cards/minicpm5-2b-litert.md) |
| [MiniTranslator-2B](https://huggingface.co/litert-community/MiniTranslator-2B) | 2.52B | translation, Chinese, English and 20 more languages | — | M5 Max GPU 166.7 | [recipe](REPRODUCE.md#minitranslator-2b-int8-with-gpu-composites-for-litert-lm-020-2026-12-16) |
| [LFM2.5-2.6B](https://huggingface.co/litert-community/LFM2.5-2.6B) | 2.6B | reasoning | Galaxy S26 GPU 20.9 | M4 Max GPU 161.6 | [recipe](REPRODUCE.md#lfm25-26b-the-thinking-flagship) |
| [Ministral-3-3B-Reasoning-2512](https://huggingface.co/litert-community/Ministral-3-3B-Reasoning-2512) | 3B | reasoning | Galaxy S26 GPU 22.3 | M4 Max GPU 95.8 | [card](cards/ministral3-3b-reasoning-litert.md) |
| [Nanbeige4.1-3B](https://huggingface.co/litert-community/Nanbeige4.1-3B) | 3B | reasoning | Galaxy S26 GPU 21.9 | M4 Max GPU 90.1 | [card](cards/nanbeige4.1-3b-litert.md) |
| [Nanbeige4.2-3B](https://huggingface.co/litert-community/Nanbeige4.2-3B) | 3B | reasoning | Galaxy S26 CPU 4.1 | M4 Max GPU 39.7 | [card](cards/nanbeige4.2-3b-litert.md) |
| [SmolLM3-3B](https://huggingface.co/litert-community/SmolLM3-3B) | 3B | chat, optional thinking | iPhone 18 Pro GPU 43.9 | M4 Max GPU 131.8 | [card](cards/smollm3-3b-litert.md) |
| [Mordant-3B-Think](https://huggingface.co/mlboydaisuke/Mordant-3B-Think-LiteRT) | 3.4B | image-prompt writing, thinking | Galaxy S26 GPU 9.6–10.1 | M4 Max GPU 71.9 | [recipe](REPRODUCE.md#granite-41-finetune-conversion--the-bos-guard-goes-generic-and-the-family-fact-meets-its-first-exception) |
| [granite-4.2-3b](https://huggingface.co/litert-community/granite-4.2-3b) | 3.66B | reasoning | iPhone 18 Pro GPU 47.8 | M5 Max GPU 173.5 | [card](cards/granite-4.2-3b-litert.md) |
| [Phi-4-mini-reasoning](https://huggingface.co/litert-community/Phi-4-mini-reasoning) | 3.8B | math reasoning | Galaxy S26 GPU 12.8–19.1 | M4 Max GPU 114.9 | [card](cards/phi4-mini-reasoning-litert.md) |
| [Nemotron-3-Nano-4B](https://huggingface.co/litert-community/Nemotron-3-Nano-4B) | 3.97B | reasoning | Galaxy S26 CPU 11.9–12.9 | M4 Max GPU 83.3 | [recipe](REPRODUCE.md#nemotron-h-mamba2--mlp--attention-three-layer-kinds--and-the-registry-trap) |
| [NVIDIA-Nemotron-Labs-Dory1.0-4B](https://huggingface.co/litert-community/NVIDIA-Nemotron-Labs-Dory1.0-4B) | 3.98B | reasoning | Galaxy S26 GPU 17.3 | M4 Max GPU 88.2 | [recipe](REPRODUCE.md#nvidia-nemotron-labs-dory10-4b--a-looped-ngpt-model-the-loop-unrolled-with-a-kv-cache-per-pass-gptq-int4-on-the-data-free-scales-an-mlp-normalization-that-fits-fp16-and-gpu-composites-in-the-int4-graph) |
| [Jan-nano](https://huggingface.co/litert-community/Jan-nano) | 4B | tool-use agent (MCP) | Galaxy S26 GPU 20.4 | M4 Max GPU 69.0 | [card](cards/jan-nano-litert.md) |
| [Polaris-4B-Preview](https://huggingface.co/litert-community/Polaris-4B-Preview) | 4B | reasoning | Galaxy S26 GPU 20.3 | M4 Max GPU 69.1 | [card](cards/polaris-4b-litert.md) |
| [Qwen3-4B-Thinking-2507](https://huggingface.co/litert-community/Qwen3-4B-Thinking-2507) | 4B | reasoning | Galaxy S26 GPU 15.3 | M4 Max GPU 92.1 | [card](cards/qwen3-4b-thinking-litert.md) |
| [Spark-X2.5-4B](https://huggingface.co/litert-community/Spark-X2.5-4B) | 4.11B | reasoning | Galaxy S26 CPU 5.5–5.6 | M4 Max GPU 53.6 | [recipe](REPRODUCE.md#spark-x25-17b--4b-sparkllm-team-thinking--a-remote-code-architecture-exported-by-patching-the-vendor-file-not-re-implementing-it) |
| [Spark-X2.6-4B](https://huggingface.co/litert-community/Spark-X2.6-4B) | 4.11B | reasoning | Galaxy S26 CPU 5.3 | M4 Max GPU 91.2 | [recipe](REPRODUCE.md#spark-x26-17b--4b-sparkllm-team-thinking--the-x25-recipe-on-new-weights-a-mixed-int4-17b-file-and-a-gpu-graph-rewrite) |
| [DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/litert-community/DeepSeek-R1-Distill-Qwen-7B) | 7B | reasoning | Galaxy S26 GPU 8.5–10.3 | M4 Max GPU 79.1 | [card](cards/r1-distill-qwen-7b-litert.md) |
| [Olmo-3-7B-Think](https://huggingface.co/litert-community/Olmo-3-7B-Think) | 7.3B | reasoning | Galaxy S26 GPU 7.0 | M4 Max GPU 79.9 | [recipe](REPRODUCE.md#olmo-3-7b-think--a-sliding-window-dense-7b-whose-int4-scales-need-a-lower-bound-and-a-gpu-composite-rewrite-that-does-not-apply) |
| [Falcon-H1R-7B](https://huggingface.co/litert-community/Falcon-H1R-7B) | 7.59B | reasoning | — | M5 Max GPU 70.0 | [recipe](REPRODUCE.md#2026-10-15--falcon-h1r-7b-the-familys-reasoning-7b-on-the-same-patch-a-lightweight-export-and-int4-scales-clamped-before-quantizing) |
| [NVIDIA-Nemotron-3.5-Bolt-E4B](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Bolt-E4B) | 8B | chat, optional thinking | Galaxy S26 GPU 15.2 | M4 Max GPU 89.2 | [recipe](REPRODUCE.md#nvidia-nemotron-35-bolt-e4b--nvidias-post-trained-gemma-4-e4b-as-a-text-only-int4-file-with-a-2048-token-cache-and-prefill-signatures-of-128-512-and-1024-tokens-int4-block-scales-floored-at-2-14-gpu-composites-with-the-options-that-flag-would-add-passed-off-and-a-snapdragon-sm8850-npu-file-2026-10-26) |
| [NVIDIA-Nemotron-Nano-9B-v2](https://huggingface.co/litert-community/NVIDIA-Nemotron-Nano-9B-v2) | 8.89B | reasoning | — | M4 Max GPU 45.5 | [recipe](REPRODUCE.md#nvidia-nemotron-nano-9b-v2--the-9b-on-the-nemotron-h-recipe-nvidias-dt-limit-instead-of-transformers-lower-clamp-and-a-template-litert-lm-018-can-parse) |
| [granite-docling-258M](https://huggingface.co/litert-community/granite-docling-258M) | 0.26B | document to DocTags | Galaxy S26 CPU 28.6–33.5 | M4 Max CPU 64.0 | [card](cards/granite-docling-258m-litert.md) |
| [LFM2.5-VL-450M](https://huggingface.co/litert-community/LFM2.5-VL-450M) | 0.45B | chat + image | Galaxy S26 GPU 103.1 | M4 Max GPU 360.0 | [recipe](REPRODUCE.md#lfm25-vl-3b--16b--450m--lfm2-hybrid-text--siglip2-vision-native-runtime-image-support) |
| [LLaVA-OneVision-0.5B](https://huggingface.co/litert-community/LLaVA-OneVision-0.5B) | 0.5B | chat + image | Galaxy S26 GPU 83.9 | M4 Max GPU 239.3 | [card](cards/llava-onevision-0.5b-litert.md) |
| [SmolVLM2-500M](https://huggingface.co/litert-community/SmolVLM2-500M) | 0.5B | chat + image | Galaxy S26 GPU 79.8 | M4 Max CPU 63.9 | [card](cards/smolvlm2-500m-litert.md) |
| [Qwen3.5-0.8B](https://huggingface.co/litert-community/Qwen3.5-0.8B) | 0.8B | chat; separate image file | iPhone 17 Pro GPU 65.8 | M4 Max GPU 161.8 | [recipe](REPRODUCE.md#qwen35-gateddeltanet--attention-hybrid--first-qwen35-in-litert-form) |
| [OvisOCR2](https://huggingface.co/mlboydaisuke/OvisOCR2-LiteRT) | 0.85B | document OCR | iPhone 17 Pro GPU 48.5 | M4 Max GPU 140.9 | [recipe](REPRODUCE.md#ovisocr2--an-ocr-finetune-rides-the-08b-vision-recipe-unchanged) |
| [Xiaomi-OCR-0](https://huggingface.co/litert-community/Xiaomi-OCR-0) | 0.873B | OCR: pages, text, tables, formulas, fields | iPhone 18 Pro GPU 71.8 | M4 Max CPU 41.2 | [recipe](REPRODUCE.md#xiaomi-ocr-0--an-ocr-vlm-as-a-fast_vlm-file-that-reads-one-tall-768--1344-picture-the-checkpoints-12-layer-vit-exported-at-that-size-with-fixed-layernorm-scales-and-the-qwen35-text-hybrid-decoder-on-the-qwen35-recipe-2026-11-03) |
| [PaddleOCR-VL-1.6](https://huggingface.co/litert-community/PaddleOCR-VL-1.6) | 0.9B | OCR, 109 languages | Galaxy S26 GPU 111.7 | M4 Max GPU 208.3 | [card](cards/paddleocr-vl-1.6-litert.md) |
| [InternVL3-1B](https://huggingface.co/litert-community/InternVL3-1B) | 1B | chat + image | Galaxy S26 GPU 111.9 | M4 Max CPU 94.0 | [card](cards/internvl3-1b-litert.md) |
| [InternVL3_5-1B](https://huggingface.co/litert-community/InternVL3_5-1B) | 1B | chat + image | Galaxy S26 GPU 77.0 | M4 Max GPU 176.2 | [card](cards/internvl3_5-1b-litert.md) |
| [MiniCPM-OCR-1.0](https://huggingface.co/litert-community/MiniCPM-OCR-1.0) | 1.3B | OCR: text, tables, formulas, fields | Galaxy S26 CPU 43.5–45.1 | M4 Max GPU 139.3 | [recipe](REPRODUCE.md#minicpm-ocr-10--an-ocr-vlm-as-a-fast_vlm-file-the-4-vit-re-authored-in-plain-torch-the-qwen35-text-hybrid-decoder-on-the-qwen35-recipe-and-page-tiles-through-one-extra-context-variable-2026-10-29) |
| [MiniCPM-V-4.7-1B](https://huggingface.co/litert-community/MiniCPM-V-4.7-1B) | 1.55B | chat + image | iPhone 18 Pro GPU 73.7 | M4 Max GPU 158.4 | [recipe](REPRODUCE.md#2026-10-13--minicpm-v-47-1b-a-qwen35-text-hybrid-vlm-as-a-fast_vlm-file-the-window-merger-vit-re-authored-in-plain-torch-and-a-chat-template-whose-second-turn-matches-upstream-token-for-token) |
| [LFM2.5-VL-1.6B](https://huggingface.co/litert-community/LFM2.5-VL-1.6B) | 1.6B | chat + image | Galaxy S26 GPU 54.2 | M4 Max GPU 275.3 | [recipe](REPRODUCE.md#lfm25-vl-3b--16b--450m--lfm2-hybrid-text--siglip2-vision-native-runtime-image-support) |
| [LFM3-VL-2B](https://huggingface.co/litert-community/LFM3-VL-2B-LiteRT) | 1.92B | questions about an image (en), optional thinking | Galaxy S26 GPU 37.9 | M4 Max GPU 179.0 | [recipe](REPRODUCE.md#lfm3-vl-2b--a-hybrid-vlm-as-a-fast_vlm-file-the-vision-tower-re-written-for-one-512--512-picture-with-the-runtimes-u8-input-taken-back-exactly-and-the-text-decoder-with-int4-or-fp16-weights-2026-10-29) |
| [InternVL3-2B](https://huggingface.co/litert-community/InternVL3-2B) | 2B | chat + image | Galaxy S26 GPU 46.9 | M4 Max CPU 50.0 | [card](cards/internvl3-2b-litert.md) |
| [InternVL3_5-2B](https://huggingface.co/litert-community/InternVL3_5-2B) | 2B | chat + image | Galaxy S26 GPU 40.2 | M4 Max GPU 137.2 | [card](cards/internvl3_5-2b-litert.md) |
| [Ovis2.5-2B](https://huggingface.co/litert-community/Ovis2.5-2B) | 2B | chat + image | Galaxy S26 GPU 39.8 | M4 Max GPU 142.6 | [card](cards/ovis2_5-2b-litert.md) |
| [Qwen2-VL-2B](https://huggingface.co/litert-community/Qwen2-VL-2B) | 2B | chat + image | Galaxy S26 GPU 46.3 | M4 Max GPU 139.1 | [card](cards/qwen2-vl-2b-litert.md) |
| [SmolVLM2-2.2B](https://huggingface.co/litert-community/SmolVLM2-2.2B) | 2.2B | chat + image | Galaxy S26 GPU 36.1 | M4 Max GPU 134.7 | [card](cards/smolvlm2-2.2b-litert.md) |
| [Qwen3.5-2B](https://huggingface.co/litert-community/Qwen3.5-2B) | 2.27B | chat; separate image file | iPhone 17 Pro GPU 33.9 | M5 Max GPU 225.5 | [recipe](REPRODUCE.md#qwen35-gateddeltanet--attention-hybrid--first-qwen35-in-litert-form) |
| [WeVisOne-VL-2B](https://huggingface.co/litert-community/WeVisOne-VL-2B) | 2.44B | boxes, points, counts and OCR on an image | Galaxy S26 GPU 22.5 | M5 Max GPU 191.7 | [recipe](REPRODUCE.md#wevisone-vl-2b--qwen3-vls-deepstack-carried-exactly-in-an-8196-wide-image-embedding-m-rope-positions-computed-in-the-graph-from-the-1-d-position-and-an-image-flag-float16-and-int8-files-2026-10-25) |
| [North-Micro-Vision-Instruct](https://huggingface.co/litert-community/North-Micro-Vision-Instruct) | 2.48B | chat + image, 11 languages | Galaxy S26 GPU 23.3 | M5 Max GPU 175.4 | [card](cards/north-micro-vision-instruct-litert.md) |
| [LFM2.5-VL-3B](https://huggingface.co/litert-community/LFM2.5-VL-3B) | 3B | chat + image | Galaxy S26 GPU 27.0 | M4 Max GPU 143.2 | [recipe](REPRODUCE.md#lfm25-vl-3b--16b--450m--lfm2-hybrid-text--siglip2-vision-native-runtime-image-support) |
| [Unlimited-OCR](https://huggingface.co/litert-community/Unlimited-OCR) | 3.34B | OCR: pages, text, tables, formulas | Galaxy S26 CPU 20.2–20.5 | Mac GPU 107.4–109.1 | [recipe](REPRODUCE.md#unlimited-ocr--an-ocr-vlm-with-a-mixture-of-experts-decoder-as-a-fast_vlm-file-that-reads-one-1024--1024-page-per-request-the-vision-pair-of-the-unlimited-ocr-2-recipe-and-the-12-layer-deepseek-v2-decoder-with-its-sliding-window-attention-as-a-kv-cache-of-277-fixed-and-128-ring-slots-2026-11-15) |
| [Unlimited-OCR-2](https://huggingface.co/litert-community/Unlimited-OCR-2) | 3.34B | OCR: pages, text, tables, formulas | iPhone 18 Pro GPU 98.3 | M4 Max GPU 180.8 | [recipe](REPRODUCE.md#unlimited-ocr-2--an-ocr-vlm-with-a-mixture-of-experts-decoder-as-a-fast_vlm-file-that-reads-one-1024--1024-page-per-request-the-deepencoder-sam-vit-b-and-clip-l-re-authored-for-that-size-and-the-12-layer-deepseek-v2-decoder-with-its-dash-attention-written-statically-for-one-page-and-a-kv-cache-of-288-fixed-and-128-ring-slots-2026-11-04) |
| [InternVL3_5-4B](https://huggingface.co/litert-community/InternVL3_5-4B) | 4B | chat + image | Galaxy S26 GPU 18.7 | M4 Max GPU 86.5 | [card](cards/internvl3_5-4b-litert.md) |
| [Mage-VL](https://huggingface.co/litert-community/Mage-VL) | 4.7B | chat + image | Galaxy S26 GPU 17.1 | M5 Max GPU 141.9 | [card](cards/magevl-litert.md) |
| [Mage-VL-Cowork](https://huggingface.co/litert-community/Mage-VL-Cowork) | 4.74B | GUI agent step: screenshot + instruction -> next action | iPhone 18 Pro GPU 35.2–35.3 | M4 Max GPU 94.3–94.8 | [recipe](REPRODUCE.md#mage-vl-cowork--a-gui-agent-vlm-as-a-fast_vlm-file-that-reads-one-1920--1088-screenshot-the-24-layer-vit-in-255-row-attention-chunks-the-qwen3-4b-decoder-int4-with-an-exact-fp16-rotary-path-2026-11-04) |
| [WeVisOne-VL-4B](https://huggingface.co/litert-community/WeVisOne-VL-4B) | 4.83B | boxes, points, counts and OCR on an image | Galaxy S26 GPU 15.1–15.3 | M4 Max GPU 89.0–89.2 | [recipe](REPRODUCE.md#wevisone-vl-4b--wevisone-vl-2bs-layout-at-the-4bs-widths-10244-wide-image-rows-an-int4-decoder-with-the-gpu-kv-cache-composites-2026-11-10) |
| [Muse-Glimmer-30B](https://huggingface.co/litert-community/Muse-Glimmer-30B-LiteRT) | 29.8B | chat + image (one picture at 448 × 448) | — | M4 Max GPU 18.3 | [recipe](REPRODUCE.md#muse-glimmer-30b--a-dense-52-layer-decoder-through-export_hf-behind-a-text-only-wrapper-int4-with-its-kv-cache-shortened-to-2048-tokens-in-the-int4-file-and-a-vision-tower-re-authored-for-one-448--448-picture-and-lifted-to-rank-4-for-the-gpu-2026-10-31) |
| [Qwen2.5-VL-72B-Instruct](https://huggingface.co/litert-community/Qwen2.5-VL-72B-Instruct-LiteRT) | 73.4B | chat + image (one picture at 448 × 448) | — | M4 Max GPU 8.6 | [recipe](REPRODUCE.md#qwen25-vl-72b-instruct--the-80-layer-text-decoder-written-with-the-litert-tensor-api-one-tensor-at-a-time-int4-a-2048-token-cache-prefill-32--128--1024-and-the-vision-tower-re-authored-for-one-448--448-picture-and-lifted-to-rank-4-for-the-gpu-2026-10-31) |
| [Tashkeel-350M-v2](https://huggingface.co/mlboydaisuke/Tashkeel-350M-v2-LiteRT) | 0.34B | Arabic diacritization | Galaxy S26 CPU 67.2–69.0 | M4 Max CPU 97.2 | [recipe](REPRODUCE.md#granite-40-h-finetune-conversion-tashkeel-350m-v2--the-recipe-rides-derivatives-unchanged) |
| [cohere-transcribe-2.0-nano](https://huggingface.co/litert-community/cohere-transcribe-2.0-nano) | 0.46B | speech to text (English) | — | — | [card](cards/cohere-transcribe-2.0-nano-litert.md) |
| [S1-mini](https://huggingface.co/mlboydaisuke/S1-mini-LiteRT) | 0.6B | ASR transcript normalization | iPhone 17 Pro GPU 32.0 | M4 Max GPU 144.6 | [card](cards/s1-mini-litert.md) |
| [decider-0.8b](https://huggingface.co/litert-community/decider-0.8b-LiteRT) | 0.752B | typed decisions with calibrated probabilities (System One) | Galaxy S26 CPU 36.9 | M4 Max CPU 42.5 | [recipe](REPRODUCE.md#decider-08b-mapika--a-system-one-decision-model-on-the-qwen35-08b-hybrid-recipe-the-readout-is-the-recipe-2026-09-23) |
| [Fun-ASR-Nano-2512](https://huggingface.co/litert-community/Fun-ASR-Nano-2512) | 0.83B | speech to text (zh / en / ja) | Galaxy S26 GPU 51.4 | M4 Max GPU 143.0 | [card](cards/fun-asr-nano-2512-litert.md) |
| [LFM3-Audio-2B](https://huggingface.co/litert-community/LFM3-Audio-2B-LiteRT) | 2B | speech to text, questions about audio (en); speech output through LiteRT graphs | Galaxy S26 GPU 40.6 | M4 Max GPU 167.9 | [recipe](REPRODUCE.md#lfm3-audio-2b--speech-and-text-in-text-out-through-one-generic_model-litertlm-file-int4-decoder-audio-encoder-with-fp16-weights-and-speech-out-as-litert-graphs-for-a-host-loop-with-a-galaxy-s26-npu-file-for-the-depth-decoder-2026-10-29) |
| [Confucius4-R2T2](https://huggingface.co/mlboydaisuke/Confucius4-R2T2-LiteRT) | 2.04B | streaming speech to text (zh / en / ja) | — | — | [card](cards/confucius4-r2t2-litert.md) |
| [Hy-MT2-1.8B](https://huggingface.co/litert-community/Hy-MT2-1.8B) | 2.04B | translation, 33 languages | Galaxy S26 GPU 26.3–27.5 | M4 Max GPU 150.7 | [recipe](REPRODUCE.md#2026-08-27--hy-mt2-18b-conversion-one-config-bake-closes-the-sweeps-real-gap-and-the-engines-start_token-prepend-gets-proven) |
| [Qwen3-ASR-1.7B](https://huggingface.co/litert-community/Qwen3-ASR-1.7B) | 2.04B | speech to text (scored on zh / en / ja) | Galaxy S26 GPU 26.8–29.4 | — | [card](cards/qwen3-asr-1.7b-litert.md) |
| [LFM3-Omni-2B](https://huggingface.co/litert-community/LFM3-Omni-2B-LiteRT) | 2.17B | questions about a picture or a recording (en); speech output through LiteRT graphs | Galaxy S26 GPU 27.0 | M4 Max GPU 84.3–139.0 | [recipe](REPRODUCE.md#lfm3-omni-2b--text-one-picture-and-audio-in-through-one-generic_model-litertlm-file-the-decoder-rescaled-per-input-channel-then-dynamic-int8-and-speech-out-as-litert-graphs-for-a-host-loop-with-the-depth-decoder-of-a-whole-speech-frame-in-one-graph-for-the-phone-gpu-2026-10-29-the-one-frame-graph-2026-11-01) |
| [VibeVoice-ASR-BitNet](https://huggingface.co/litert-community/VibeVoice-ASR-BitNet) | 2.2B | speech to text | Galaxy S26 GPU 51.2 | M4 Max GPU 138.6 | [card](cards/vibevoice-asr-bitnet-litert.md) |
| [decider-2b-vision](https://huggingface.co/litert-community/decider-2b-vision-LiteRT) | 2.21B | decisions from an image with calibrated option probabilities (System One) | Galaxy S26 GPU 8.6 | — | [recipe](REPRODUCE.md#decider-2b-vision-mapika--a-vision-system-one-model-on-the-qwen35-2b-hybrid-recipe-the-authors-m-rope-positions-are-derived-inside-the-graph-2026-09-29) |
| [granite-speech-5.0-2b](https://huggingface.co/litert-community/granite-speech-5.0-2b) | 2.31B | speech to text and speech translation (en, fr, de, es, pt, ja) | Galaxy S26 GPU 25.9 | M4 Max GPU 109.9 | [recipe](REPRODUCE.md#granite-speech-50-2b--speech-in-text-out-through-one-generic_model-litertlm-file-the-log-mel-front-end-the-conformer-and-the-q-former-projector-as-one-audio-encoder-graph-with-fp16-weights-for-a-36-second-window-and-the-40-layer-granite-language-model-with-int8-weights-2026-11-06) |
| [qwen3_asr_1.7b_ko](https://huggingface.co/mlboydaisuke/qwen3_asr_1.7b_ko-LiteRT) | 2.35B | speech to text (Korean) | — | — | [recipe](REPRODUCE.md#a-finetune-in-qwens-original-layout-teamunivaqwen3_asr_17b_ko-korean-2026-12-08) |
| [VibeVoice-ASR-Streaming-1.5B](https://huggingface.co/litert-community/VibeVoice-ASR-Streaming-1.5B) | 2.8B | streaming speech to text | Galaxy S26 GPU 51.7 | M4 Max GPU 139.6 | [card](cards/vibevoice-asr-streaming-1.5b-litert.md) |
| [Shieldstral-1.0-3B](https://huggingface.co/litert-community/Shieldstral-1.0-3B) | 3B | safety classifier, text + image | Galaxy S26 GPU 10.8 | M5 Max GPU 179.6 | [recipe](REPRODUCE.md#shieldstral-10-3b-a-single-token-safety-classifier-not-a-chat-model) |
<!-- models-table:end -->

</details>

Conversions without a manifest and the non-chat ones (encoders, embeddings, text to speech, image generation) are in [REPRODUCE.md](REPRODUCE.md).

## Granite Docling v2 image bundles

The single-tile route accepts the 500M and 2B checkpoints. Both use CPU vision. The 500M produced incorrect output with GPU vision on a Pixel 11 Pro (PowerVR) running LiteRT-LM v0.19.0.

```sh
uv run python scripts/convert.py ibm-granite/granite-docling-v2-500m --revision 5c755096c2bda47ca448794fb842f758dd959a58 --task vlm
uv run python scripts/convert.py ibm-granite/granite-docling-v2-2b --revision 1188de9c73d1944d15bbd03ea8691fffe9d1ac09 --task vlm
docling_v2_work/phone_check.sh SERIAL out/granite-docling-v2-500m/granite-docling-v2-500m-VL_int8.litertlm gpu
```

The phone check compares each page's first 32 tokens with the source model's. Text tokens must match exactly. A box coordinate may differ by up to 2 of 512 units, and the report lists each such shift. With the 500M on a Pixel 8a, the text of all four pages matched the source exactly. On one page, box coordinates came out one unit off: one coordinate with the GPU decoder and three with the CPU decoder. On a Pixel 11 Pro with the GPU decoder, the first 32 tokens matched exactly.

The 2B bundle has six prefill signatures and one decode signature. On x86-64 with LiteRT-LM v0.19.0 (2026-12-15), CPU decoding with CPU vision peaked at 17.65 GiB RSS on the paragraph with caching disabled. The CPU phone check now shares packed weights across signatures in its temporary remote directory. The same host run peaked at 5.24 GiB building the cache and 6.22 GiB reopening it. Allow space for the 3.21 GiB bundle plus the cache (3.28 GiB on x86-64).

For either 2B decoder, the script requires 7 GiB of `MemAvailable` before transfer and before each page. This rounds up the host CPU measurement. Android and GPU memory use can differ. With the GPU decoder and CPU vision, the Pixel 11 Pro passed all four pages. The uncached 11 Pro CPU run and the 8a GPU run both rebooted under memory pressure. The 8a started below the script's free-memory threshold, so the script would now refuse the run.

## Qwen3.5 image bundles

```sh
uv sync --frozen
uv run python scripts/convert.py qvac/VisionPsy2-850M --revision b7281d837ca9cc9e76c956cdb37ee050ad0fffe8
```

For a native `qwen3_5` checkpoint with a nonempty `vision_config` and vision tensors in its pinned safetensors checkpoint, the default command selects the image route. Use `--task text` for the decoder alone or `--task vlm` to require image support. The image route builds a fast_vlm bundle with the source tokenizer, fp16 vision encoder, int8 vision adapter and int8 decoder.

The default picture is 512 × 512 pixels. Use `--image-size 544x1216` for a picture 544 pixels wide and 1216 high. Both dimensions must be positive multiples of 32. Each 32 × 32 block uses one image token. The image must leave at least 1,024 cache slots for text, so the default 4,096-token cache fits up to 3,072 image tokens. Use `--task vlm --cache 8192` for a larger cache. `--cache` sets the decoder's KV length and the bundle's `max_num_tokens`. It accepts powers of two from 1,024 to 262,144, though 1,024 leaves no room for an image. The lock records both the picture size and cache length.

The decoder needs at least one linear-attention layer. The decoder uses the source model’s three-axis positions and resumes text positions after the longer side of each merged image grid. `--recipe int4` stores the decoder's linear layers as int4 in blocks of 32 and leaves the token table, the output head and the vision files as they are (the two small `in_proj_a` and `in_proj_b` projections of each linear-attention layer stay float, as at int8), for a checkpoint whose int8 bundle is too large for the target phone. Its checks and passing scores are the same. The bundle now carries the source processor's template, or the tokenizer's when the processor has none, including any default system message. The tokenizer used for the float32 text reference must have the same default template. Thinking is off by default, including for a source that defaults to thinking on. Each occurrence of the complete literal `<|vision_start|><|image_pad|><|vision_end|>` in the template becomes `<|vision_start|><image_soft_token><|vision_end|>`. The image probes use one image per conversation.

Before downloading weights, the route compares the processor's renders with MiniJinja under the runtime's settings. For a text or image+text turn, with or without an explicit system message, the generation prompt must match byte for byte after image-marker mapping. LiteRT-LM 0.18 needs each live follow-up to extend the previous render. The bundle keeps the think block that an earlier assistant turn had when generated, including its reasoning when supplied. A template that emits no block for an ordinary reply keeps that behavior. The report shows each assistant prefix and the exact blocks removed to recover the source render. A lost prefix, an unrecognized history difference or incompatible Session wrappers stop the conversion before weights (exit 2). Use `--check` to run these checks alone.

After packing, the CPU engine renders the eight conversations that end with a generation prompt, with any history supplied at creation. It also sends three text questions in one live conversation and records each render, reply text and channels in `chat_turns`. A packed prompt mismatch or a failed live check stops the conversion (exit 3). The bundle also includes Session user, model and system wrappers. The user prefix carries any default system message. The model prefix preserves the exact assistant generation prompt, including an optional closed, empty think block and its trailing newlines. The system wrapper is checked on an explicit system turn. The decoder exporter is fetched at the revision in the report and patched from this checkout.

The CPU check scores each of eight text answers with its question's expected-answer rule: a regex, or for 0.9 against 0.11, that the answer says 0.9 is larger. The passing score is the lower of `--min-correct` (default 6) and the source model's float32 score. For images, the check compares three prompts on each of three COCO val2017 photos with greedy float32 answers generated by the source model with its own three-axis positions. All nine CLI answers must succeed and contain text; on the black image an empty answer counts. Both sides are compared with surrounding whitespace removed. At most one may differ at the first token. The median matching prefix must reach three tokens and exceed both the median against the other two photos' answers for the same prompt and the median for the same prompts on a black image. An exact match earns the full 48-token window. The report records each comparison. The conversion lock records the verified source files, toolchain, patched decoder exporter, calibration fixtures, prompt template and bundle sections.

When a photo differs from the bundle’s picture size, the image check compares the source model and the bundle at a fixed input size. It stretches the RGB photo to the bundle’s width and height with Pillow bicubic interpolation and gives both models the same lossless PNG. After the verdict, a separate comparison runs on the original photos for information only. When possible, the report adds the bundle’s answers and scores or explains why the comparison did not finish. An app gets the checked behavior by giving the bundle a picture already at its input size.

## PixAI image tagger

```sh
uv run python scripts/convert.py pixai-labs/pixai-tagger-v1.0 --revision 9fe10addf9326e292da8a85a98ea74cd91b41771
```

The command runs the pinned PixAI pipeline on four drawings, exports float32 and dynamic-int8 LiteRT graphs, then checks each on CPU. Both accept a single 1008×1008 RGB image as NHWC float32 in [0, 1] after aspect-preserving resize and black padding. They return 30,877 logits in the order of `config.json`'s `tags`. Outputs and per-image comparisons are under `out/pixai-tagger-v1.0/`. [Input, output and check criteria](docs/pixai-tagger.md)

## Chronos-3 time-series forecasts

The pinned base and large checkpoints export LiteRT forecasts for a single numeric series. The CPU check compares the raw quantile heads and scores held-out forecasts against the PyTorch source. [Commands, input contract and measurements](docs/chronos3.md)

## Multimodal embeddings

[Convert Mistral Multimodal Embed 1B](docs/mmembed.md) with `--task multimodal-embed` for text-to-image or image-to-text search. The route writes two LiteRT graphs and a text EmbeddingEngine bundle. The CPU check compares all 24 vectors and both retrieval directions against the pinned reference.

## Overtone stereo bandwidth extension

```sh
uv run --frozen python scripts/convert.py mrfakename/overtone --revision 779a51098736eab030fc2985e0e359009a55e47a --out out/overtone
```

The command exports base and small as float32 LiteRT graphs. It runs the NumPy host on all five 48 kHz stereo card inputs and checks the complete waveforms and restored 9–24 kHz band against the pinned PyTorch pipeline on CPU. [Host interface, limits and results](docs/overtone.md)

## Speech recognition models

[Trelis streaming transcription](docs/trelis-stream.md) exports ten LiteRT graphs with a NumPy host for 480 ms chunks and checks them against PyTorch on 40 LibriSpeech clips.

[Qwen3-ASR](docs/asr-route.md#qwen3-asr-audio-bundles) checkpoints in the native transformers layout
convert with `uv run --frozen python scripts/convert.py <org>/<model> --revision <sha> --task asr`.
LiteRT-LM runs the audio-in bundle on CPU and the converter compares it with the original model on the same clips.

The same command converts Parakeet TDT, Cohere Transcribe and [Whisper and Distil-Whisper](docs/asr-route.md#whisper-and-distil-whisper) checkpoints. MediaPipe's `AudioTranscriber` runs the file ([example](docs/convert.md#speech-recognition-models)).

[Granite Speech 4.1 NAR](docs/granite-nar.md) transcribes a clip in one parallel editing pass. Run `uv run python scripts/convert.py ibm-granite/granite-speech-4.1-2b-nar --smoke` for LiteRT graphs and a CPU host.

## Haas KDA speech recognition

Convert a Japanese FastConformer TDT checkpoint with a Kimi Delta Attention prediction network
using `uv run --frozen python scripts/convert.py <org>/<model> --revision <sha> --out out/ja`.
The [Haas route](docs/haas.md) exports fp16 LiteRT graphs, the checkpoint tokenizer and
`transcribe.py`. It checks float32 and fp16 against the author's model on Linux CPU.
Only the ten-second window goes to the Android check.

## wav2vec 2.0 CTC transcription and forced alignment

For native Transformers `Wav2Vec2ForCTC` checkpoints with a plain `vocab.json`, run
`uv run --frozen python scripts/convert.py <org>/<model> --revision <sha> --out <out>`.
The [CTC route](docs/wav2vec2-ctc.md) exports fp16 LiteRT weights and checks frame labels, greedy text
and word boundaries against the float32 original on FLEURS. Run `python <out>/run.py speech.wav`
for text or add `--transcript words.txt` for word timings in seconds.

## Text-to-speech models

The same command converts Qwen3-TTS 12 Hz checkpoints (0.6B and 1.7B, Base and CustomVoice) and LoRA releases on them (cloud0day3/spero-1) to `.tflite` graphs and host tables, checked against the author's own qwen-tts output; `tts/qwen3_tts_runner.py` speaks with them ([docs/tts-route.md](docs/tts-route.md)).

The VieNeu v3 Turbo route exports a cached backbone in float32 and int8, an acoustic predictor and a 48 kHz MOSS decoder. Its eight-sentence Vietnamese check compares preset speech against the author’s CPU pipeline. [Commands and measurements](docs/tts-route.md#vieneu-tts-v3-turbo)

[VoxCPM2](docs/voxcpm2.md) supports full BF16 and float32 checkpoints for 48 kHz default-voice speech. Run `uv run --frozen python scripts/convert.py ORG/MODEL --revision SHA --task tts --recipe int8 --out OUT` (also float32 and int4). On Linux x86-64 CPU, VoxCPM2 and AlephTTS int8 both passed with zero Whisper errors in 106 words. The gate saves the first text and diffusion calls for Android replay. Both matched exactly on Linux CPU and passed on a Pixel 8a CPU and GPU.

Gradium Phonon 31M English exports a cached backbone, one-step flow head and streaming Mimi decoder. Both float32 and INT8 produce 24 kHz speech with the bundled default voice. [Phonon commands and comparison](docs/phonon-tts.md)

## Chotu-TTS

| Model | Output | Automatic check |
|---|---|---|
| [Chotu-TTS](docs/chotu-tts.md) | One streaming LiteRT graph, a voice manifest and a 24 kHz Python runner | Ten sentences, exact chunk lengths, waveform SNR, float range and Whisper word errors |

```sh
uv run --frozen python scripts/convert.py KingNish/Chotu-TTS-v0.3 --revision f3b54cf7c861d5bc3e5c64942873edb71480dba8 --out out/chotu
```

KingNish's Apache-2.0 checkpoint supplies the float32 ONNX reference. Voice files stay in the source repository and are excluded from the published bundle. The default is float32. Use `--recipe int8` to quantize large vocoder projections while keeping duration prediction in float32. [Runner, CPU measurements and license](docs/chotu-tts.md)

## Caramel-2

| Family | Output | CPU check |
|---|---|---|
| [Caramel-2](docs/caramel-tts.md) | Nine LiteRT graphs and a Python runner for two English voices at 48 kHz | Eight sentences, patch counts, final latents and Whisper word errors |

```sh
uv run --frozen python scripts/convert.py naklecha/caramel-2 --revision c9d3330b16626cbbf49339387c67386326aed792 --out out/caramel
```

[Cloudy](https://cloudy.so) (Cloudy Softwares Inc.) distilled Caramel-2 from OpenBMB's VoxCPM2. Keep the Apache-2.0 LICENSE and NOTICE with every copy and credit Cloudy. The command defaults to fp16 weights and also accepts `--recipe float32`. On Linux CPU, both recipes matched all 147 reference patches. Whisper counted six edits in 71 words for each recipe and for the reference. [Runner and CPU measurements](docs/caramel-tts.md)

## Irodori-TTS v5 Small

| Family | Output | CPU check |
|---|---|---|
| [Irodori-TTS v5 Small](docs/irodori-tts.md) | Seven LiteRT graphs and a Python runner for 48 kHz Japanese speech | Eight sentences, final latents and Whisper character errors |

```sh
uv run --frozen python scripts/convert.py dena-ai/Irodori-TTS-v5-Small-PDD-4step --revision a18e2a2f21398e3b870af86110804d551a6d216c --out out/irodori
```

The command reads the checkpoint header to select rectified flow, MeanFlow or PDD. It stores most weights in fp16 by default. Use `--recipe float32` for full precision. [Supported layouts, speech check and phone fixtures](docs/irodori-tts.md)

## Parler-TTS Mini

The checked Mini v1.1 conversion builds five float32 LiteRT graphs and two tokenizers. Given text and a voice description, the default 896-position decoder synthesizes up to 454,144 samples of mono speech at 44,100 Hz (10.30 s). Use `--parler-max-length 96` for the original one-second profile. [Graph interfaces and WAV example](docs/parler-tts.md)

```sh
uv run python scripts/convert.py parler-tts/parler-tts-mini-v1.1 --revision fbb2dd281092c5b414ef29cf9d8895f386f1feef
```

With the original 96-position profile, float32 matched all 783 reference codebook tokens on each of five text and voice pairs on the host CPU.

| Prompt | Mean log-mel distance |
| --- | ---: |
| Good morning. | 7.4496e-05 |
| The rain has stopped. | 3.8073e-05 |
| Where is the station? | 2.6289e-05 |
| Please take a seat. | 2.5473e-05 |
| See you tomorrow. | 1.1987e-05 |

On a Pixel 11 Pro (96-position profile, LiteRT CPU, 2 threads, 2026-12-14), each of the five graphs ran once on the “Good morning.” fixture inputs and matched the host LiteRT outputs within 5e-5 (the largest difference was in the decoder-step logits, and the DAC waveform matched within 4e-7).

Int8 is unavailable because its decoder already picks a different first token for “Good morning.” The source model’s own PyTorch dynamic int8 decoder also diverges.

Indic requires approved Hub access (HTTP 401) and was not checked.

## Decode speed ceiling

`scripts/roofline.py` gives an estimated decode ceiling for a `.litertlm` or `.tflite` file on a device: memory bandwidth divided by the weight bytes counted for one decode token. Given a measured decode speed, it also prints that speed as a share of the ceiling. Standard library only.

```sh
python scripts/roofline.py model.litertlm --device pixel8a --decode-tok-s TOKENS_PER_SECOND
```

Replace `model.litertlm` with your file and `TOKENS_PER_SECOND` with the decode speed you measured on that device, or leave `--decode-tok-s` out.

The count is the constant tensors that the operators of the `decode` signature read, each buffer once. A buffer is left out only when every use of it is the table input of a gather or embedding lookup; a buffer any other operator reads counts once. KV cache, activations and prefill are not counted, and the estimate does not model how a CPU, GPU or NPU backend runs its kernels beyond memory bandwidth and these constant bytes. The device presets (`s26`, `pixel8a`, `pixel11pro`) are bandwidth figures from memory speed and bus width; each preset's sources are in the script, and `--bandwidth-gbps` takes your own figure. `--json` prints JSON.

It stops with an error when a `.tflite` has no signature named exactly `decode`, when a `.litertlm` does not hold exactly one TFLite section with that signature, or when the count is zero.

## Reproduce a published model

```bash
bash scripts/reproduce_llm.sh --list
bash scripts/reproduce_llm.sh olmo2-1b        # -> out/olmo2-1b/model.litertlm
```

Each model's recipe and device measurements are in [REPRODUCE.md](REPRODUCE.md).

## Convert a new architecture

A dense LLM starts from `scripts/export_simple_template.py`, a single-image VLM from the closest `scripts/ship_*.sh`, and a hybrid SSM and attention family from the recipes in `granite_work/`, `falcon_h1_work/`, `zamba2_work/` and `nemotron_h_work/`. The [details](docs/convert.md#convert-a-new-architecture) are in the docs.

## Setup

`uv sync` installs the exact package versions in `uv.lock`. A [pip install](docs/convert.md#setup) works too, and some families need another toolchain.

## Deployment manifests

Every repo in the list ships a `litertlm_manifest.json`, so an app can read which file fits a device, with its backend, RAM budget and measured speed. The format is in [manifest/SCHEMA.md](manifest/SCHEMA.md), and [readers/](readers/) has TypeScript and Dart code that reads it. The same file can [build a Google Play on-device AI pack](docs/manifests.md#deployment-manifests).

## Used in other projects

- [react-native-litert-lm](https://github.com/hung-yueh/react-native-litert-lm) takes a repo name from the list and picks the file, backend and sampler defaults from its manifest.
- [flutter_edge_ai](https://github.com/DenisovAV/flutter_edge_ai) reads a repo's manifest and returns the `.litertlm` file that fits the platform.
- [local_assistant_v2](https://github.com/taslimmuhammed/local_assistant_v2), an Android assistant app, converts EmbeddingGemma by the recipe in [`embedding_engine_work/`](embedding_engine_work/).

I wrote the two manifest resolvers and sent them as pull requests ([#25](https://github.com/hung-yueh/react-native-litert-lm/pull/25), [#469](https://github.com/DenisovAV/flutter_edge_ai/pull/469)), and both projects ship them now.

## License

Code: Apache-2.0. Converted model files inherit their base model's license.

This is an independent open-source project, not affiliated with or endorsed by Google. LiteRT and LiteRT-LM are Google projects, and `.litertlm` is their runtime's model file format.

## Magenta RealTime 2 MIDI music generator

Run `uv run python scripts/convert.py google/magenta-realtime-2 --task mrt2-codec --size small` to build the MIDI-conditioned generator, SpectroStream codec and MusicCoCa style graphs on Linux CPU. [RealTime 2 interface and checks](docs/mrt2.md)

## Inworld Voice Isolator

Export offline and stateful realtime voice isolation for 48 kHz mono speech. The command checks both float32 LiteRT graphs against the pinned PyTorch implementation, including a 10.77-second continuous stream.

```sh
uv run --frozen python scripts/convert.py inworld/voice-isolator --revision 9b0285b3fe8403aa8e2f1dbb2165a80a4294c970 --out out/voice-isolator
```

The output includes a NumPy host for framing, spectral correction and overlap-add. The offline graph uses one-second windows. The realtime graph carries attention and Mamba state in 50-frame blocks. The optional dynamic int8 recipe failed the quiet-chunk checks. [Streaming interface, checks and replay](docs/voice-isolator.md)

## Magenta RealTime 3 audio codec, style embeddings and music generator

Convert the 48 kHz stereo SpectroStream encoder, quantizer and decoder to streaming float32 LiteRT graphs. The same command includes Google’s five MusicCoCa style graphs and the Depthformer music generator. Add `--recipe float16` for a roughly 4.68 GB generator with float32 arithmetic.

```sh
uv run python scripts/convert.py google/magenta-realtime-3 --revision d432ee581d834114ee99e1b11cca1b1d91f5b61b
```

| Linux CPU source comparison | Measured result |
|---|---|
| Float32 codec, four clips | 25,600/25,600 tokens identical, zero dequantized embedding error, lowest per-channel SNR 111.97 dB for both source-code and default decoding |
| MusicCoCa, four text prompts and one audio prompt | 60/60 tokens identical, maximum embedding error 0 |
| Float32 music generator, 20 clip–prompt pairs | 12,000/12,000 generated tokens identical, maximum fixed-input logit error 8.5830688e-05 |
| Dynamic int8 generator, same 20 pairs | 3.50%–22.83% token agreement per pair, 0/20 reaching 95% |
| Dynamic int8 codec, after one mixed-precision retry | 32.47–44.27% token agreement per clip against a 95% requirement. The converter refuses int8. |

The generator comparison covers the greedy step (temperature 0, top-k 1) with the measured conditioning, including every step’s logits and a continuation from the returned state. The upstream default sampler (temperature 1.3, top-k 40) samples differently by design. The converted weights carry Google’s attribution and CC BY 4.0 licence notice. [Streaming interface, per-clip results and licences](docs/mrt3.md)

## Arabic line recognition

[Waraqa and compatible readers](docs/waraqa.md) always run CPU checks against the source ONNX reader, even with `--no-gate`. The converter writes a checked float32 LiteRT file, a dynamic int8 file only when it passes, and a command to read line images in logical order.

## PaddleOCR-VL page images

The conversion command supports Linux x86-64 and macOS arm64, the two platforms with `litert-converter` wheels in the root `uv.lock`. The measured runs used Linux x86-64 CPU.

Run `uv run --frozen python scripts/convert.py PaddlePaddle/PaddleOCR-VL-1.8 --revision 104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5 --out out/page` or supply a compatible finetune. The converter builds one fast_vlm file for a single 560×560 page and checks `OCR:` on every page against the float32 source on CPU. Only `OCR:` replies contribute to readability and pooled edits and characters.

Both engines also run `Table Recognition:` on the table page. This extra check can only fail a conversion. Detection ignores code fences. Any HTML table tag, any OTSL cell tag or two pipe rows anywhere (including separators) trigger the check. So do two records with the same delimiter (comma, tab or semicolon) and the same field count of at least two. The detector checks adjacent lines separately and parses CSV records across the whole reply and within each blank-line-separated block, including quoted fields that span lines. The bundle must independently meet the page limit and kept-units rule on the complete raw replies to that prompt. If the original lacks this structure, `table_probes` records both replies and a reason without affecting the score. Errors or crashes on either side always fail. See [PaddleOCR-VL](docs/paddleocr-vl.md) for the accepted layouts, page limits, lock replay and optional three-page Android check.

## Unlimited-OCR page images

This route was tested on Linux x86-64 CPU. It has not been tested on macOS arm64.
The pinned Schift checkpoint **passed the CPU check on all nine pages**
with zero text edits. From a clone, run

```sh
uv run --frozen python scripts/convert.py schift-io/schift-ocr-1-beta --revision 8fc26dce9ef6c0307a9067ee39a97ae15ccd1cbf --out out/schift
```

The Baidu base checkpoint **failed the CPU check** on Linux x86-64 CPU.
The following command builds a reproducible bundle and lock, then exits 1
with `converted_check_failed`. Two of eight pages failed. The notice split
two boxes into four. The words stayed the same, but comparing text by box
counted 72 edits, exceeding both the page and pool limits. On the dense
page two right edges moved by 37 and 27 units, beyond the 20-unit limit.

```sh
uv run --frozen python scripts/convert.py baidu/Unlimited-OCR --revision 17613a82366d5139300f00cf8984aef90dbfe57f --out out/ocr
```

The converter builds one fast_vlm file for a single 1024×1024 page.
The CPU check compares the displayed text in each box, the preamble and
the bounding boxes from `document parsing.` with the float32 original. See [Unlimited-OCR](docs/unlimited-ocr.md)
for the input format, limits and lock replay.

## Pleias-OCR document recognition

```sh
uv run --frozen python scripts/convert.py PleIAs/Pleias-OCR --revision 1b64b7684b082493708657aab7dd6fb39103ef70 --out out/pleias
```

This pinned CPU route exports 14 float32 LiteRT files from 12 PyTorch checkpoints. It runs the original Python page pipeline on eight sample pages and checks Markdown character error rate, line counts and graph outputs. See [Pleias-OCR](docs/pleias-ocr.md) for the runner, fixed shapes, dependencies and lock replay.

## Mirage document OCR

Run `uv run python scripts/convert.py Cactus-Compute/mirage --task document` for four static LiteRT graphs and a CPU runner.
Read a page with `uv run python out/mirage/run.py out/mirage page.png --ocr-only`. Omit `--ocr-only` to also generate a scene description.
Float32 and mixed `--recipe int8` reproduced all 68 OCR strings and boxes on eight pages against an independent PyTorch implementation using the original Mirage weights.
See [the Mirage route](docs/mirage.md) for the pinned source, CPU measurements, GPU limitations and Android kit.

## NVIDIA Nemotron Parse 2.0 documents

Run `uv run python scripts/convert.py nvidia/NVIDIA-Nemotron-Parse-2.0 --task document` for a CPU document parser with separate LiteRT vision, cross-attention cache and token graphs. The default float32 route matched the author’s text and line order on all four Docling fixtures. The optional int8 recipe trades some accuracy for a smaller download. See [page inference, memory measurements and Android checks](docs/nemoparse.md).

## BEN3 background removal

With the `segmentation` extra installed (`uv sync --extra segmentation`), `--task segmentation` converts the pinned `PramaLLC/BEN3` generator to one 1024 × 1024 LiteRT graph with three foreground masks and their ranking logits. Use `--upsample subpixel` with float32 to replace all three transposed convolutions. FP32 passed all eight CPU comparisons. FP16 retained the selected mask on 8/8 photos at 208.51 MiB. [Build command and per-photo results](docs/segmentation-route.md)

## SAM 3 image segmentation

Convert the pinned `facebook/sam3` image detector from your local snapshot. One image and one short noun phrase produce instance masks, xyxy boxes in original image coordinates and confidence scores. The checked conversion compares 18 LiteRT graphs against Transformers 5.14.1 on CPU. The example uses float32.

```sh
SAM3_SNAPSHOT=/path/to/3c879f39826c281e95690f02c7821c4de09afae7 uv run python scripts/convert.py facebook/sam3 --revision 3c879f39826c281e95690f02c7821c4de09afae7 --recipe float32 --out out/sam3-float32
```

Float32 and int8 passed all eight image–phrase pairs on LiteRT 2.2.0 CPU on 2026-12-14. Keeping the final 1×1 semantic projection in float32 reduced the `camera-elephant` semantic difference from 2,997 to 2,523 of 262,144 pixels (0.962448%), within the 1% limit.

Both precisions require the source instance count. At float32 every matched mask needs IoU ≥ 0.99 and at most 0.1% of the original image's pixels changed. At int8 the limits are IoU ≥ 0.95 and at most 1% changed. The same changed-pixel allowance applies independently to the semantic map on every pair. Only the float32 query logits, presence logits and boxes have a raw maximum absolute error limit of 0.001.

All float32 instance and semantic masks matched the source pixel for pixel.

| Image and phrase | Instances (source / int8) | Instance IoU | Changed instance pixels (% of image) | Semantic IoU | Changed semantic pixels (% of image) |
| --- | ---: | ---: | ---: | ---: | ---: |
| chelsea-cat | 1 / 1 | 0.995053 | 493 (0.364375%) | 0.997423 | 269 (0.198817%) |
| chelsea-airplane | 0 / 0 | — | — | 0.999445 | 75 (0.055432%) |
| camera-person | 1 / 1 | 0.996143 | 308 (0.117493%) | 0.998090 | 156 (0.059509%) |
| camera-elephant | 0 / 0 | — | — | 0.974150 | 2,523 (0.962448%) |
| coffee-coffee-cup | 1 / 1 | 0.995875 | 158 (0.065833%) | 0.998899 | 56 (0.023333%) |
| coffee-bicycle | 0 / 0 | — | — | 0.995805 | 984 (0.410000%) |
| horse-horse | 1 / 1 | 0.998869 | 49 (0.037348%) | 0.999117 | 39 (0.029726%) |
| horse-refrigerator | 0 / 0 | — | — | 0.999355 | 84 (0.064024%) |

In the int8 recipe, 558 fully connected and convolution operators read int8 weights and quantize their inputs at runtime. Embeddings and the final semantic projection retain float32. Keeping this projection in float32 adds 736 bytes to the 18-graph set. The graph folder includes the tokenizer and SAM License.

The largest float32 corner error was 0.0000611 pixels. At both precisions the repository static GPU checker found 18 rank violations in the DETR decoder and four `GATHER_ND` violations in the mask head. The other 16 graphs each had zero violations. CPU inference is supported. GPU execution, video tracking, geometry prompts and weight-only quantization are outside the route. [Host usage, per-instance limits and fixture credits](docs/sam3.md)

The local `facebook/sam3.1` revision `daa63191845a41281374e725f4c9e51c7a824460` contains `sam3.1_multiplex.pt`. Transformers 5.14.1 raised this error when loading it as an image model, so conversion is offered only for `facebook/sam3`.

```text
OSError: Error no file named model.safetensors, or pytorch_model.bin, found in directory hub-files/facebook/sam3.1/daa63191845a41281374e725f4c9e51c7a824460.
```
