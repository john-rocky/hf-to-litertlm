# Haas KDA speech recognition

Use a clone with uv and Python 3.12. Run from the repository root.

```bash
uv sync --frozen
uv run --frozen python scripts/convert.py third-intelligence/Haas-ja-v1.5 --revision 47249ad0723ee1c8863f5c992325f7e83c69c6d0 --out out/ja
uv run --frozen python scripts/verify_lock.py out/ja/Haas-ja-v1.5.lock.json
uv run --frozen python out/ja/transcribe.py clip.wav --mode intended
```

Use a repository with a single top-level NeMo archive and no `config.json`. The [existing ASR path](asr-route.md) handles repositories tagged `automatic-speech-recognition`. For an untagged speech model, add `--task asr`. The NeMo `--check` command reads metadata only. Its provisional Parakeet settings do not identify the decoder.

Conversion runs the ASR preflight before downloading weights. After verification, only the decoder target in the archive's `model_config.yaml` selects the KDA reader. Other NeMo archives continue through the existing reader, including its support for nested files.

The KDA reader checks the internal model configuration and the complete state dictionary before export. The prediction network must be `haas_asr.prednet.KDATransducerDecoder`. The joint predicts a token or blank and a duration. The encoder is a FastConformer with relative attention. Optional features are layer-zero speaker conditioning and the learned intended-mode input.

The archive may contain only the model configuration, one checkpoint and the referenced tokenizer assets. The repository may also contain `config.yaml` or `config.yml`, Git metadata, documentation, notices and illustrations. The reader refuses converted or additional model files. No sidecar YAML is required.

Omit `--recipe` to keep fp16 weights. The gate tests both float32 and fp16 weights against the original on CPU with float32 activations. An explicit `--recipe int8` also tests dynamic int8 weights and keeps them only on a pass. The shared NeMo path rejects explicit float32 and fp16 recipes before downloading an archive.

A lock replay passes `--no-gate` to rebuild the stored artifacts for byte comparison. A rebuild alone has status `built`. Int8 always runs the gate, including on replay.

## Transcription

Copy the graphs, runner.json, transcribe.py, tokenizer.model, notices and optional intended.f32 together. The runner needs ai-edge-litert, numpy and sentencepiece. Supply mono 16 kHz PCM16 WAV or a one-dimensional float32 NPY array. Use `--enroll speaker.wav` on a conditioned model to take the first five seconds of an isolated speaker. An explicit switch disables both terms of the biased projection. The unconditioned mode needs no enrollment.

Each window starts with fresh state. Input through ten seconds uses the short graphs. Longer input uses consecutive thirty-second cuts and the smallest fitting graph pair for the last window. Text is concatenated without a separator. A segment under 320 samples is dropped because normalization needs two frames. A fixed cut can split a word. The gate covers single windows including joined recordings. It does not measure continuous long-form transcription, streaming, or robustness to arbitrary enrollment audio.

## Comparison

The separate [reference lock](../haas_work/reference/uv.lock) pins the public [Haas-ASR source](https://github.com/third-intelligence/Haas-ASR/tree/b4c7a4febb51c91ca8ec9d11e1851ae61022866c), NeMo 2.7.3 and PyTorch 2.10.0. On Linux the reference uses the CPU wheel. The converter reads the checkpoint with `weights_only=True`, limits class names, and stages validated data for the author’s CPU torch backend. It records card licence metadata without making a licence decision.

[Japanese FLEURS test](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) is CC BY 4.0. The converter checks the parquet digest in asr/fleurs_test.json. In ascending sentence ID and filename order, use unique prompts and take ten short female, 26 short male, twenty long female and four long male recordings. Add five pairs lasting 25–30 seconds from the first disjoint unused prompts in nested order. The focus control uses five seconds from recording 17808260654685775088 for enrollment and its next ten seconds mixed at equal RMS with 7913874092090795538. The focus and control require exact matches to the author. Gate-off outputs must be byte-identical with zero and real embeddings.

For each mode, require at least 95% identical ID sequences on speech, at most 0.005 absolute CER increase, at most 1% character edits against the source output and agreement on emptiness for silence, noise and tone. A source CER above 15% is inconclusive and fails. Use raw FLEURS text and the paired ASR character scorer (NFKC, lowercase, remove punctuation and whitespace). See `check/comparison.json` for both outputs, IDs, first differences and edit counts.

## Linux x86-64 CPU measurements

For the pinned 1.5 checkpoint above, each mode used 65 Japanese speech sequences and 3,032 normalized truth characters. The last column counts character edits between the two transcriptions.

| Weights | Mode | Identical ID sequences | Source errors | LiteRT errors | Output edits |
| --- | --- | ---: | ---: | ---: | ---: |
| float32 | verbatim | 65/65 | 109 | 109 | 0 |
| fp16 | verbatim | 65/65 | 109 | 109 | 0 |
| int8 | verbatim | 60/65 | 109 | 106 | 7 |
| float32 | intended | 65/65 | 103 | 103 | 0 |
| fp16 | intended | 65/65 | 103 | 103 | 0 |
| int8 | intended | 60/65 | 103 | 104 | 5 |

All three non-speech checks and both speaker conditions agreed with the original in both modes. The int8 ID match rate was 92.31% in each mode, so the converter discarded the int8 graphs. No physical phone measurements were taken.

## Android

```bash
haas_work/build_runner.sh out/runner
export HAAS_RUNNER="$PWD/out/runner/android/haas_asr_runner"
export HAAS_RUNNER_LIBS="$PWD/out/runner/android/libs"
haas_work/phone_check.sh "$SERIAL" out/ja cpu fp16
haas_work/phone_check.sh "$SERIAL" out/ja gpu fp16
```

Set `NDK` to the Android NDK directory for the build. Optionally set `HAAS_REMOTE_DIR` to a new dedicated directory under /data/local/tmp. The script removes the directory it creates. Only the ten-second mel, encoder and decoder graphs go to the phone. The thirty-second pair and enrollment are checked on the desk only. Use `fp16` for the default conversion or `int8` for a passed `--recipe int8` conversion. Before transfer, the script checks the SHA-256 of `check/comparison.json` against both the conversion report and lock. It requires ten distinct waveform hashes and verifies the waveforms and first-mode token IDs against that comparison. The runner uses default mode with conditioning off, warms up once, and times ten clips. The backend applies to the encoder. Mel and decoding use CPU. The phone check needs at least nine exact token sequences and all ten results. A GPU run needs delegated GPU nodes. The measured timings, peak memory and delegation counts go in `check/phone_<variant>_<backend>.json`.
