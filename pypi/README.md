# hf-to-litertlm

One command from a Hugging Face model repo to a `.litertlm` bundle for Google's
[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) runtime, on a pinned toolchain. Rebuilding from
the lock file it writes gives the same bytes.

```bash
uvx hf-to-litertlm <org>/<model>                              # -> out/<model>/: <model>_int8.litertlm, <model>.lock.json, convert_report.json
uvx hf-to-litertlm verify out/<model>/<model>.lock.json       # rebuild from the lock: MATCH = the same bytes
uvx hf-to-litertlm check out/<model>/<model>_int8.litertlm    # litert-lm 0.20.1, CPU: load + an echo prompt -> PASS / FAIL
uvx hf-to-litertlm nvidia/parakeet-tdt-0.6b-v3 --smoke        # speech recognition: a Speech2TextMetadata .litertlm (from 0.1.2)
uvx hf-to-litertlm ./my-finetune                              # Gemma 4 E2B finetune in a local folder, Linux x86-64 (from 0.1.3)
```

`uvx` needs [uv](https://docs.astral.sh/uv/); `pip install hf-to-litertlm` pulls uv in as a dependency
and gives the same `hf-to-litertlm` command. `hf-to-litertlm <org>/<model>` is tested on macOS arm64 only. On an M4 Max
(128 GB), a 1.7B model took 3 to 4 minutes, the gate included, and peaked at 25 GB of RAM;
gemma-4-E2B-it took 7 minutes and 64 GB
([locks/refs/CHANGELOG.md](https://github.com/john-rocky/hf-to-litertlm/blob/main/locks/refs/CHANGELOG.md)).

- **Toolchain for `hf-to-litertlm <org>/<model>`.** litert-torch 0.11.1, litert-lm-builder 0.20.1, litert-lm 0.20.1, torch 2.13.0 and
  transformers 5.14.1, and every other package at the version in the repository's `uv.lock`. The package
  carries the converter scripts with that `pyproject.toml` and `uv.lock` and runs them with
  `uv run --frozen --project ~/.cache/hf-to-litertlm/<version>/`, which gives the environment `uv sync`
  makes in a clone of the repository; `out/` is written in the current directory. So a lock the package
  wrote verifies in a clone, and a clone's lock verifies from the package, when both have the same
  `uv.lock` and the same Python patch version (the reference locks record 3.12.11). The first run
  installs the environment (about 1.5 GB on macOS arm64, 1.6 GB once a model has been converted; uv
  also fetches a Python 3.12 if none is installed). Model files download into the Hugging Face cache.
- **The lock** (`<model>.lock.json`) records the Hub commit, the size and sha256 of every file the export
  read, the export call, every package version, and the sha256 of the bundle and of each of its sections.
  litert-lm-builder writes a random uuid and the current time into every bundle header
  ([google-ai-edge/LiteRT-LM#4064](https://github.com/google-ai-edge/LiteRT-LM/issues/4064)); the
  converter takes the timestamp from the source commit and the uuid from the source, the recipe and the
  toolchain instead. The export runs under `PYTHONHASHSEED=0`, because litert-torch writes the stop
  tokens in set iteration order
  ([google-ai-edge/litert-torch#1346](https://github.com/google-ai-edge/litert-torch/issues/1346)).
  A lock verifies only on the toolchain that wrote it: when the Python version or a package version
  differs, `verify` stops with `FAIL toolchain` and lists the differences.
- **Checked before it is called done.** The chat gate asks eight short questions with known answers (17 + 25, the
  capital of Japan, …) on the pinned litert-lm CLI, CPU, greedy, scored for the answer and for degenerate
  output; pass = 6 of 8. For base checkpoints and models with no chat template the gate compares eight raw-text continuations with the
  source model in float32 on CPU. Refused with a JSON reason, among others: repos gated behind an access request,
  architectures that need the repo's own Python code, pre-quantized weights, repos without full weights.
  A LoRA / PEFT adapter repo is merged into its base and then exported (that route writes no lock yet).
- **A chat template LiteRT-LM can render.** LiteRT-LM renders chat templates on native values:
  a map has no Python methods, and a message's content is a list of text parts. When the model's template
  does not render the way transformers renders it, the converter edits it (`.get` → indexing, the parts
  → one string) and keeps the edit only if the prompt renders byte-identical to transformers on three
  test conversations (four when the template reads `enable_thinking`). The lock records the edits.
- **One line when it fails.** `FAIL <stage>: <op or first error line> -> next: <hint>`. Exit 0 means
  the requested mode succeeded. For Speech2Text, `converted_pass` means the full comparison passed,
  `smoke_pass` means `--smoke` passed, `built` means `--no-gate` finished the build and `accepted`
  means `--check` passed entry checks. Exit 1 means the gate or check failed, exit 2 means the converter
  refused or stopped before downloading weights, and exit 3 means a later operational failure, including
  failure to run the original model. `verify` exits 0 on MATCH. The `check` subcommand exits 0 on PASS.

Rebuilt byte for byte from their locks in a clone, on macOS arm64: `Qwen/Qwen3-1.7B`,
`HuggingFaceTB/SmolLM2-1.7B-Instruct` and `google/gemma-4-E2B-it` (gate 8/8, 7/8 and 8/8). From this
package, `Qwen/Qwen3-1.7B` converted to the bytes that its lock in
[`locks/refs/`](https://github.com/john-rocky/hf-to-litertlm/tree/main/locks/refs) records (gate 8/8),
and a clone rebuilt the package's lock to the same bytes.

**Speech recognition (from 0.1.2).** The standalone route accepts Parakeet TDT (`parakeet_tdt`),
Whisper and Distil-Whisper (`whisper`), and Cohere Transcribe (`cohere_asr` and `cohere_asr_v2`).
The `model_type` picks the route, and `--task asr` names it. The output is one `.litertlm` with
Speech2TextMetadata, the checkpoint's own tokenizer and one `.tflite` with `encode` and `decode`
signatures. Parakeet TDT also has `decode_1`. The Whisper route transcribes in English and supports
float32, dynamic int8 (default) and blockwise int4. The route refuses Parakeet CTC, Parakeet RNN-T,
Moonshine and streaming Nemotron with a reason.

The check runs the bundle on CPU with MediaPipe 1.2.0 `AudioTranscriber` and compares it with a
float32 CPU run of the original checkpoint on the same 73 pinned English LibriSpeech recordings.
`--smoke` uses the first recording. The bundle may make at most one additional word error per 100
reference words. The original must have at most 30% WER overall, and each original and bundle
transcript must contain words. The bundle may exceed 50% WER on a clip only when the original does
too. The packer and MediaPipe use the separate
`asr/uv.lock` environment, which pins litert-lm-builder 0.19.0 and mediapipe 1.2.0. The original uses
the root lock for Whisper and the on-demand reference environment for Parakeet and Cohere.
[Speech recognition route documentation](https://github.com/john-rocky/hf-to-litertlm/blob/main/docs/asr-route.md)

**Gemma 4 E2B finetunes in a local folder (from 0.1.3).** `uvx hf-to-litertlm ./my-finetune` converts the Gemma 4 E2B finetune in `./my-finetune` to `out/my-finetune/my-finetune_int4.litertlm` and writes no lock file. It needs Linux x86-64 and at least 22 GiB of available memory (a container with a 24 GiB limit worked). The folder holds merged weights that are not quantized, with their tokenizer and chat template, or a LoRA adapter whose `adapter_config.json` names, by Hugging Face id, a base that is not quantized. The converter stops with one line that says what to do next, before any weight file is downloaded: on any other platform, with less memory, with a folder that holds another Gemma 4 size or another model, or with an adapter whose `adapter_config.json` does not name its base. The `.litertlm` file is text only, with a 2,048-token KV cache. It carries the folder's tokenizer unchanged. The chat template is edited only as far as LiteRT-LM's renderer needs (for the templates tested here, `.get(...)` written as indexing) and checked on test conversations against the prompts that transformers renders from the original template. A template the converter cannot fix this way stops the conversion. An adapter folder that lacks a tokenizer or a chat template takes each missing one from the base. The converter then asks the file the same eight questions as `hf-to-litertlm <org>/<model>` does (litert-lm 0.19.2, CPU, pass = 6 of 8).

On a Google Colab T4 runtime with High-RAM, [Unsloth's Gemma 4 E2B text notebook](https://github.com/unslothai/notebooks/blob/2362e6c4e2024c494277fdf84a289c2e001eae53/nb/Gemma4_(E2B)-Text.ipynb) ran unchanged and saved a LoRA on the attention and MLP layers to `gemma_4_lora`. A pre-release build of 0.1.3 converted `gemma_4_lora` in about 17 minutes, the first-run installs and the eight questions included, and the file got 7 of 8 right on Colab's CPU. On a T4 runtime with standard RAM, an earlier pre-release build found 9.9 GiB of available memory and stopped at the memory check. The public LoRA [3ndetz/zoomerlm-gemma4-e2b](https://huggingface.co/3ndetz/zoomerlm-gemma4-e2b) was also tested in two forms: merged into `unsloth/gemma-4-E2B-it`, and as its adapter folder with `base_model_name_or_path` in its `adapter_config.json` set to `unsloth/gemma-4-E2B-it`. In a linux/amd64 Docker container (x86-64 emulated on an Apple-silicon Mac), both files got 8 of 8 right; the adapter folder's file, made byte for byte the same on Colab, got 7 of 8 right on Colab's CPU. A file made by an earlier pre-release build, identical to the merged folder's file except for its header, also ran on a Pixel 11 Pro's CPU and GPU with LiteRT-LM from its main branch and missed a question on each.

The hybrid families that need a patched litert-torch checkout (granite-4.0-h, Falcon-H1, Zamba2,
Nemotron-H) and the hand-made recipes of the repository's published conversions (`--curated`) run from
a clone of [the repository](https://github.com/john-rocky/hf-to-litertlm); the package refuses both
before any weight file is downloaded and names the clone (a model that has a hand-made recipe still
converts on the generic path).

The design, the lock format and how to raise the toolchain:
[docs/one-command-lock.md](https://github.com/john-rocky/hf-to-litertlm/blob/main/docs/one-command-lock.md).
