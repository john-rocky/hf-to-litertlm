# The TTS route (`--task tts`)

For description-conditioned Parler-TTS checkpoints, see the [Parler-TTS route and CPU results](parler-tts.md).

```bash
uv sync
uv sync --frozen --project tts        # the reference environment (qwen-tts 0.1.1, transformers 4.57.3)
uv run python scripts/convert.py cloud0day3/spero-1 --task tts            # a LoRA release on Qwen3-TTS 1.7B
uv run python scripts/convert.py Qwen/Qwen3-TTS-12Hz-0.6B-Base --task tts # a plain Qwen3-TTS checkpoint
uv run python tts/qwen3_tts_runner.py out/spero-1/spero-1-litert "Hello there." --voice spero-f1 --out hello.wav
```

`--task tts` is taken by default when `config.json` says `model_type` `qwen3_tts` or `spero-tts`. The route is
`scripts/tts_route.py`; its docstring lists the steps.

## What it converts

| model_type | what | voice |
|---|---|---|
| `qwen3_tts`, `tts_model_type` `base` | Qwen3-TTS 12 Hz Base (0.6B, 1.7B) and finetunes saved in that layout | x-vector; none ships, the gate enrolls one LibriSpeech clip |
| `qwen3_tts`, `tts_model_type` `custom_voice` | Qwen3-TTS 12 Hz CustomVoice | the config's named speakers (`--voice`) |
| `spero-tts` | a LoRA release on a Qwen3-TTS base (`weights/manifest.json`, format `spero-lora-v1`) | the release's x-vector per voice (`--voice`, default the first by name) |

Refused with a reason: `tts_model_type` `voice_design` (it speaks from instruct text, which the host loop does not
build), the 25 Hz codec, ONNX-only and pickled-weights releases, every other model type.

## Why it is not a .litertlm

Qwen3-TTS speaks in 12.5 Hz frames of 16 codec tokens: the talker (a Qwen3 decoder) predicts the first codebook, a
5-layer code predictor fills the other 15 from the talker's last hidden state, and the frame's next input is the sum
of 16 embeddings plus the text track. LiteRT-LM's omni runtime runs this as one `.litertlm` since v0.20.1
(`omni_runner --model_name=qwen3-tts`; litert-community/Qwen3-TTS-12Hz-0.6B-Base ships `qwen3_tts_int8_v2.litertlm`),
but with the 0.6B sizes fixed: `kHiddenDim = 1024` in `omni/text2speech/qwen3_tts/common.h`, and litert-torch's
`model_ext/qwen3_tts` export (0.9.4 and main, read 2026-12-08) writes the 0.6B talker and code predictor only. A
1.7B checkpoint (talker width 2048, a projection in front of the code predictor) fits neither, so the route writes a
folder of `.tflite` graphs and host tables that every size takes, in the layout of the 0.6B repo's `legacy/` files:

| file | what |
|---|---|
| `talker/model.tflite`, `talker/model_quantized.tflite` | talker, `prefill_32` and `decode`, float32 and the `--recipe` form (int4 = blockwise-32 OCTAV, the default; int8 = dynamic_wi8_afp32) on every op but the output projection, which stays float32; the logits carry the last hidden state after the 3072 codec logits |
| `mtp.tflite` | code predictor, all 15 steps in one call with in-graph argmax and table gather (`noise` input: zeros = greedy, T x Gumbel = sampling); `small_to_mtp_projection` inside when the talker is wider (1.7B) |
| `codec_partA_T200.tflite`, `codec_partB_T64.tflite` | 12 Hz codec decoder in two halves with their own windows: codes -> hidden (RVQ and a transformer with a 72-frame sliding window over 8 layers: 200 frames a call, 136 of left context) and hidden -> PCM (a frame-local convnet: 64 frames a call, 8 of left context) |
| `tables/` | codec embedding, text projection, text embedding (fp16), code predictor embeddings (fp16) |
| `voices/<name>.npy` | the release's x-vectors (adapter releases) |
| `qwen3_tts_litert.json`, `tokenizer.json` | sizes, token ids, file names |

`tts/qwen3_tts_runner.py` is the host loop: the author's `generate()` prefill rows, suppressed control tokens,
repetition penalty 1.05, min_new_tokens 2, greedy or top-k 50 / T 0.9 sampling.

For a newly exported 1.7B CustomVoice predictor on Android LiteRT 2.4.2, use GPU options
`backend = OPENCL`, `precision = FP32` and `constantTensorSharing = true`. The repeated predictor steps
share their float32 FC weights. On Mesa llvmpipe (Linux WebGPU/Vulkan, 2026-12-14), default precision
changed the first residual code of a saved frame. FP32 reproduced all 15. The predictor still takes one call per frame.

The codec windows were measured on 199-frame greedy runs of Qwen3-TTS-12Hz-0.6B-Base, chunked decode against
one-shot decode (correlation, the lowest of four sentences): the whole decoder in one window of 64 frames with 25
of left context (the 0.6B release's form) 0.970, 128 / 72 0.9992, 200 / 136 1.000000; the convnet half alone on
one-shot hidden states, 64 / 8 1.000000. So only the transformer half needs the long window.

For LiteRT 2.4.2 GPU decoding, select FP32 for both codec models. Part A selects a finite
attention bias (−10,000) for blocked keys. Part B keeps the frame axis on the two ConvNeXt
output projections before multiplying by the learned channel scales. Both changes preserve
the existing graph signatures and window sizes.

## Adapter releases (spero-tts)

The manifest names the base and its commit, an anchor adapter and one adapter per voice (`stack_on_anchor`), each
with rank, alpha and sha256, and `voices.safetensors` with one x-vector per voice. The route checks every sha256,
merges `W + alpha / rank * B @ A` for the anchor and the voice into the base in float32 (the author's CPU path) and
converts the merged checkpoint as a plain `qwen3_tts` one. One run converts one voice.

## The gate

`tts/reference_qwen3_tts.py` runs the author's qwen-tts 0.1.1 (its own `generate()`, float32, CPU) on eight English
sentences (106 words, `--smoke`: the first), on the same checkpoint the export read: greedy (the frames the graphs
must equal) and with the model's own sampling (top-k 50, T 0.9 on both levels) for two seeds (the speech
yardstick). Greedy decoding is not a speech yardstick for Qwen3-TTS: the author's own greedy run of
Qwen3-TTS-12Hz-0.6B-Base, with an enrolled LibriSpeech voice, went silent or dropped the second sentence on 3 of 4
texts. `tts/gate_qwen3_tts.py` then checks each part against it on the author's own inputs:

- text side: the tokenizer's ids equal; the talker's prefill rows and text track within 1e-3
- talker and code predictor, teacher-forced on the reference frames: the share of frames whose first code equals
  the reference, and of residual codes equal; bars 0.98 / 0.98 for the float32 talker (the conversion is the
  author's model); recorded for the quantized one
- codec: the reference codes through the LiteRT codec against the reference waveform, correlation >= 0.99
- free run (float32 talker): the graphs' own greedy generation, the author's `generate()` as is: frames equal to
  the reference and the first that differs (recorded)
- speech (`tts/asr_score.py`, tts/ environment): each talker form speaks each sentence for two seeds, the first
  code sampled as the model does (top-k 50, T 0.9) and the residual codes greedy (the folded code predictor runs
  its 15 steps in one call, so the host cannot apply the author's top-k between them), with LiteRT-LM's stop
  criteria
  (`omni/text2speech/qwen3_tts/qwen3_tts_stop_criteria.h`, v0.20.1: a first code generated 4 times in a row while
  text is still fed is masked out of the next frame; after the text, 8 in a row end the utterance; at most 8 frames
  per text token + 40), which the runner applies by default; Whisper small.en transcribes the author's sampled
  audio and each form's; each form's corpus WER may exceed the author's by 0.05 at most. Under greedy decoding the
  int4 talker of Qwen3-TTS-12Hz-0.6B-CustomVoice dropped "I think we are going to miss the train" (1 of 8
  sentences; corpus WER 0.0849 against the author's 0.0), with or without the stop criteria

The quantized talker's code agreement is recorded without a bar, because it does not tell good speech from bad. On
spero-1 (4 sentences, greedy, Whisper small.en): blockwise-32 OCTAV int4 kept 0.89-0.94 of the first codes and 0.20-0.23 of
the residual ones and gave the author's own transcripts (corpus WER 0.0769, the author's 0.0769); dynamic int8 kept
0.94-1.00 and 0.42-0.51 and cut one sentence short (0.1923; 0.25 with attention left float32). So the quantized
form's speech is judged as speech, and int4 is the route's default talker form (`--recipe int8` gives the other).

`tts_gate.json` and `tts_asr.json` hold every number; `<out>/tts_work/gate_wavs/` the audio.
