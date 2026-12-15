# Parler-TTS speech synthesis

Parler-TTS Mini v1.1 takes the words to speak and a separate voice description. The checked conversion builds five fixed-shape float32 LiteRT graphs and two tokenizers. Its 96-position decoder produces up to 87 audio frames, about one second of speech. Longer utterances can end mid-word. [Checked command and CPU measurements](../README.md#parler-tts-mini)

## Use a local Indic Parler-TTS checkpoint

For an existing local copy of `ai4bharat/indic-parler-tts`, pass the directory with `--task parler-tts` and the full revision. The converter checks the SHA-256 of each of the seven inputs against the pinned release before loading the model. These are `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer.model`, `tokenizer_config.json` and `special_tokens_map.json`. Extra files in the directory are ignored.

The checkpoint includes the encoder and audio codec. Only the public Flan-T5 tokenizer needs a separate download. To prepare both environments and cache its four files ahead of an offline run, use the following commands from the repository root.

```sh
uv sync --frozen
uv sync --frozen --project parler_work/source
uv run --frozen python -c 'from huggingface_hub import hf_hub_download
from scripts.parler_route import DESCRIPTION_FILES, DESCRIPTION_MODEL, DESCRIPTION_REV
for name in DESCRIPTION_FILES:
    hf_hub_download(DESCRIPTION_MODEL, name, revision=DESCRIPTION_REV, token=False)'
```

```sh
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
uv run --frozen python scripts/convert.py /path/to/ckpt --task parler-tts \
  --revision 660bc53c64ae83150613264111708a0465211237
uv run --frozen python scripts/verify_lock.py out/indic-parler-tts/indic-parler-tts.lock.json
```

The lock records the upstream ID, revision and input hashes. Replay uses the original absolute directory. The five Indic checks cover English, Hindi and Tamil under the same 87-frame limit. Greedy decoding can produce quiet or truncated audio even when every token matches. Check intelligibility separately before using the graphs for speech.

## Speak with the graphs

```sh
uv run python parler_work/speak.py out/parler-tts-mini-v1.1 \
  'Good morning.' 'A woman speaks clearly at a moderate pace.' --out morning.wav
```

The host writes a 44,100 Hz mono PCM16 WAV. The Flan-T5 tokenizer accepts up to 32 voice-description tokens including EOS. The checkpoint tokenizer accepts up to 64 spoken-text tokens.

| Graph | Inputs and outputs |
| --- | --- |
| `encoder-f32.tflite` | Encodes 32 description IDs and a validity mask into 32 × 1,024 hidden states and 24 layers of cross-attention keys and values. |
| `prompt-f32.tflite` | Looks up one prompt token and adds its positional embedding to produce a 1 × 1,024 decoder input. |
| `audio-f32.tflite` | Sums the embeddings of nine delayed audio codes and adds their shared positional embedding to produce a 1 × 1,024 decoder input. |
| `step-f32.tflite` | Takes an embedded position, masks, cached history and cross-attention keys and values. Returns the new keys and values and nine sets of 1,088 logits. |
| `dac.tflite` | Looks up nine vectors of 87 codebook IDs and synthesizes 44,544 waveform samples. Five validity masks preserve convolution boundaries after early EOS. The host keeps 512 samples per real frame. |

The host processes the prompt prefix, then feeds each greedy prediction into the next decoder step. It applies the source codebook delay pattern and ordered EOS rule before passing the aligned codes to DAC.

## Reproduce the checks

The reference uses Parler 0.2.2 at `d108732cd57788ec86bc857d99a6cabd66663d68`, Transformers 4.46.1 and CPU PyTorch 2.6.0. Its own `generate(do_sample=False, max_length=96)` supplies the expected tokens and waveform. The five `check/pair-*.npz` files also contain tokenized inputs, encoder outputs and the top two greedy candidates and their margin. [Parler source](https://github.com/huggingface/parler-tts/tree/d108732cd57788ec86bc857d99a6cabd66663d68) · [Description tokenizer](https://huggingface.co/google/flan-t5-large/tree/0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a)

The CPU check requires encoder maximum absolute error ≤ 1e-4 and same-token DAC maximum absolute error ≤ 1e-3. Missing and extra frames count as token disagreements. One difference can pass only for equal lengths when the decoder picks the source runner-up with a top-two margin below 1e-4. Each independently generated clip must have mean log-mel distance below 1e-4. The metric zero-extends the shorter waveform, takes a 1,024-sample periodic Hann window with hop 256, then averages absolute natural-log power differences across 80 triangular mel bands with power floor 1e-6.

`check/compare.json` holds the five per-pair measurements and static operator analysis for each graph. The lock records the pinned inputs, source environment, converter scripts, toolchain and SHA-256 of every shipped artifact. Rebuild and compare all seven files with the following command.

```sh
uv run python scripts/verify_lock.py out/parler-tts-mini-v1.1/parler-tts-mini-v1.1.lock.json
```
