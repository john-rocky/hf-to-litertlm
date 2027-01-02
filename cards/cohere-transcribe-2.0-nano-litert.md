---
license: apache-2.0
library_name: litert-lm
pipeline_tag: automatic-speech-recognition
base_model: CohereLabs/cohere-transcribe-2.0-nano
base_model_relation: quantized
language:
- en
tags:
- litert
- litert-lm
- mediapipe
- tflite
- asr
- speech-recognition
- on-device
- cohere-transcribe
---

# Cohere Transcribe 2 nano for LiteRT-LM and MediaPipe

This repository is a conversion of [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) to one 451 MB `.litertlm` file for MediaPipe's `AudioTranscriber` and LiteRT-LM's speech-to-text runtime. It transcribes English speech, with punctuation, in 30-second windows. It was run on the CPU of a Pixel 11 Pro (Android 17) with LiteRT-LM v0.19.0 and on the CPU of an x86-64 Ubuntu 24.04 server with MediaPipe 1.2.0 (2026-12-08).

## Run it (MediaPipe, Python)

```bash
pip install mediapipe==1.2.0 soundfile
# Linux: MediaPipe's wheel needs libEGL.so.1, libGLESv2.so.2 and, through OpenCV, libGL.so.1.
# Debian/Ubuntu: apt-get install libegl1 libgles2 libgl1
```

```python
import numpy as np, soundfile as sf
from mediapipe.tasks.python.audio import audio_transcriber
from mediapipe.tasks.python.core import base_options
x, sr = sf.read("speech_16k_mono.wav", dtype="float32")
opts = audio_transcriber.AudioTranscriberOptions(
    base_options=base_options.BaseOptions(model_asset_path="cohere-transcribe-2.0-nano_int8.litertlm",
                                          delegate=base_options.BaseOptions.Delegate.CPU),
    sample_rate_hz=sr)
with audio_transcriber.AudioTranscriber.create_from_options(opts) as t:
    print(t.transcribe(np.ascontiguousarray(x), end_of_stream=True).text)
```

The file uses LiteRT-LM's Whisper model type. On the Pixel 11 Pro it ran with LiteRT-LM's `omni_runner`, built from the v0.19.0 source, in one folder with its `libwebgpu_dawn.so` and this file copied as `model.litertlm`:

```bash
mkdir -p cache
LD_LIBRARY_PATH=. ./omni_runner --backend=cpu --model_name=whisper --model_path=model.litertlm \
  --cache_dir=cache --audio_path=speech_16k_mono.wav --output_path=transcript.txt
```

## When it does not work

- **Another language.** The language is set when the file is written, and this file is set to English. Another of the 14 languages on the source model's card needs a new file; hf-to-litertlm's exporter `asr/export_cohere_asr_v2.py` takes a `--language` option for it (see [the converter's notes](https://github.com/john-rocky/hf-to-litertlm/blob/3c4dc07bd240fc003ab346ead7dfa27185c8484c/docs/asr-route.md#cohere-transcribe-2-cohere_asr_v2-the-whisper-type)). Only English audio was tested.
- **A session language on LiteRT-LM's main branch** (read from its source as of 2026-12-07, not run). If a `Speech2TextSessionConfig` sets `language`, even `en`, the Whisper session rebuilds the prompt from Whisper's control tokens. This file's tokenizer has no `<|translate|>`, so the session falls back to Whisper's language table (token ids from 50258), outside the file's 16,384-token vocabulary. Leave the session language unset. LiteRT-LM v0.19.0 and MediaPipe 1.2.0 read the prompt from the file only.
- **Word timestamps.** This file has none: the source model's CTC and boundary heads were not exported.
- **Not tested:** a GPU, iOS, and MediaPipe outside Linux. There is no phone speed figure yet.

## Accuracy

| Device and runtime | Audio | Word error rate |
|---|---|---|
| Ubuntu server CPU (Intel Xeon Platinum 8488C, 16 vCPUs), MediaPipe 1.2.0 | 73 LibriSpeech dev-clean clips ([hf-internal-testing/librispeech_asr_dummy](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy)), 1.6–29.4 s each, 481.0 s in all | 2.78% (32 errors in 1,150 words) |
| same | 3 files of 59.6–70.1 s, each made of consecutive clips of that set with 0.3 s gaps, one transcribe call per file | 2.01% (9 errors in 448 words) |
| Pixel 11 Pro CPU (Android 17), LiteRT-LM v0.19.0 | the first 3 of the 73 clips | — |

On the Pixel 11 Pro the transcripts matched the reference words.

On the Ubuntu server, the 73 transcribe calls took 93.8 s. Speed is still being tuned (updates follow).

Against the source model in transformers (greedy, float32, the same English prompt), on the first 8 of the 73 clips: 7 transcripts are identical, and the 29.4 s clip differs by 3 word edits from the source model's 66-word transcript.

## How it was made

Made with [hf-to-litertlm](https://github.com/john-rocky/hf-to-litertlm) from the source model at revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`:

```bash
uv run python scripts/convert.py CohereLabs/cohere-transcribe-2.0-nano --revision 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8 --task asr
```

On a clean checkout of commit [`3c4dc07`](https://github.com/john-rocky/hf-to-litertlm/commit/3c4dc07bd240fc003ab346ead7dfa27185c8484c), the converter's `scripts/verify_lock.py` rebuilt the file from its build lock and got the same bytes. The converter rebuilds the model in plain PyTorch over the checkpoint's weights. On the first clip, from the same float32 input features, those modules differ from the transformers implementation by at most 3.4e-7 in the encoder output over the clip's frames and 1.82e-5 in the decoder logits, with the same argmax at every position. The int8 graph in this file decodes the same 25 tokens as those modules on that clip.

| File | Bytes | sha256 |
|---|---|---|
| `cohere-transcribe-2.0-nano_int8.litertlm` | 451,279,680 | `728798b83f9c634cc300f91ba3c105fdf6a3f83e0f0194d4ddfcd7bee1d6d299` |

The file holds one TFLite model with int8 weights and float32 activations, the source repo's `tokenizer.json`, and LiteRT-LM's Speech2Text metadata (front end, prompt and stop token).

## License

Apache 2.0, as stated on the [source model's card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
